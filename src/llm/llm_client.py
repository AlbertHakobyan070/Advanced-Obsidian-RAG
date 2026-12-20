"""
llm_client.py — One interface, any OpenAI- or Anthropic-compatible backend.

The rest of the pipeline NEVER imports a vendor SDK directly, so the whole
generation layer swaps by editing one line in config.yaml.

    from src.llm.llm_client import LLMClient
    llm = LLMClient.from_config(cfg)                  # role="generation"

Two ways to name a backend, and they coexist:

1. PROVIDER REGISTRY (preferred). `providers:` in config.yaml holds named
   backends; a role points at one by name:

       providers:
         minimax:
           kind: anthropic                    # wire protocol, not vendor
           base_url: "https://api.minimax.io/anthropic"
           model: "MiniMax-M3"
           api_key_env: MINIMAX_API_KEY       # the NAME of an env var
           api_key_prefix: "sk-cp-"           # Token Plan key type
       generation:
         provider: minimax

   Keys are NEVER stored in config.yaml — a provider names the environment
   variable holding its key, and .env (gitignored) is loaded at startup. Add a
   provider for any service exposing an OpenAI-compatible /v1/chat/completions
   or an Anthropic-compatible endpoint: MiniMax, Moonshot/Kimi, xAI, OpenAI,
   a local KoboldCPP, an office proxy. `kind` selects the wire protocol only.

2. LEGACY (unchanged, still fully supported). The three names `openai`,
   `anthropic` and `local` are RESERVED and always take the original code
   path with their original env vars (OPENAI_API_KEY / ANTHROPIC_API_KEY).
   Never add a registry entry under those names — existing configs, including
   the Docker bundle, depend on them resolving the old way.

Per-role: any config section may carry `provider:` / `temperature:` /
`max_tokens:`, so a role can run on its own backend. Only `generation` is
used today; HyDE drafts with the generation client. `<role>.model` overrides
the provider's default model. `<role>.effort` / `<role>.refusal_fallback`
apply to Claude models only (see _anthropic_request). A `providers:` entry's
`thinking_headroom` is added to every call's max_tokens, except for a Claude
model that never thinks here (see complete()).

stream() is complete() as a stream of text deltas, for POST /query/stream.

Local note (KoboldCPP serving Gemma-4-E4B-it-Q8):
    KoboldCPP exposes an OpenAI-compatible API at /v1, so we reuse the OpenAI
    SDK and just point base_url at it with a dummy key. Context length must be
    set when LAUNCHING KoboldCPP (--contextsize N); it cannot be set per-request.
"""
from __future__ import annotations

import base64
import copy
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any

from src.utils.config_loader import Config
from src.utils.logger import get_logger

log = get_logger(__name__)

# The image types complete(images=...) sends. Both wire protocols accept these.
IMAGE_MIMES = ("image/png", "image/jpeg", "image/gif", "image/webp")

# <role>.effort: how hard a Claude model thinks before it answers (output_config.effort).
EFFORTS = ("low", "medium", "high", "xhigh", "max")
# An OpenAI-compatible `reasoning_effort` value. A `providers:` entry lists the ones its
# endpoint documents (`reasoning_efforts:`); only a listed one is sent, so an endpoint that
# never heard of the parameter never gets it.
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# Server-side refusal fallback (beta): when a safety classifier declines, the API re-runs
# the request inside the same call on the model Anthropic recommends for that refusal
# category. On by default for the models the claude-api skill opts in; Claude Haiku has
# none. <role>.refusal_fallback: false turns it off.
FALLBACK_MODELS = frozenset({"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2",
                             "claude-opus-5", "claude-fable-5-1"})
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Claude models that still take a sampling parameter (temperature): the ones before
# Claude Opus 4.7, Sonnet 5 and Haiku 5.5. Every later model refuses it with a 400,
# so an id not listed here, a future one included, gets none.
_SAMPLING_CLAUDE = ("claude-3", "claude-opus-4-0", "claude-opus-4-1", "claude-opus-4-2025",
                    "claude-opus-4-5", "claude-opus-4-6", "claude-sonnet-4-0",
                    "claude-sonnet-4-2025", "claude-sonnet-4-5", "claude-sonnet-4-6",
                    "claude-haiku-4-5")
# Claude models that get no output_config.effort, and the level two older ones lack.
# On Opus 4.5 effort needed a beta header (effort-2025-11-24) this client does not
# send; it is GA from Opus 4.6 on, `max` included, and `xhigh` came with Opus 4.7 (the
# claude-api skill). Sending an unsupported one would be a 400 on every question.
_NO_EFFORT = ("claude-3", "claude-opus-4-0", "claude-opus-4-1", "claude-opus-4-2025",
              "claude-opus-4-5", "claude-sonnet-4-0", "claude-sonnet-4-2025",
              "claude-sonnet-4-5", "claude-haiku-4-5")
_EFFORT_GAPS = {"claude-opus-4-6": ("xhigh",), "claude-sonnet-4-6": ("xhigh",)}
# Claude models that think only when a request asks, which this client never does: the
# ones before Claude Opus 5, Sonnet 5 and Haiku 5.5. They get no thinking_headroom,
# which would only push max_tokens past a smaller output limit (Haiku 4.5's is 64K).
_NO_DEFAULT_THINKING = _SAMPLING_CLAUDE + ("claude-opus-4-7", "claude-opus-4-8")
# The anthropic SDK refuses a plain (non-streaming) request that has no timeout of its
# own when it expects it to take more than 10 minutes, at 128,000 tokens an hour: above
# 21,333 max_tokens. Such a call goes as a stream instead (_complete_anthropic).
_NONSTREAMING_MAX_TOKENS = 128_000 * 600 // 3600
# An OpenAI-compatible finish_reason in Anthropic's names, as LLMResponse.usage does for
# its keys. Any other value passes through as it came.
_STOP_REASONS = {"stop": "end_turn", "length": "max_tokens"}
# How long one attempt may wait for a reply (seconds; for a stream, between two chunks)
# and how many times a failed attempt is retried. The SDK defaults are 600 s and 2
# retries: three attempts, up to 30 minutes in which a backend that accepts the
# connection and never answers holds one API worker, and a burst of them can hold the
# whole pool. A `providers:` entry, or the role (<role>.timeout_s / <role>.max_retries,
# which wins), sets its own. A per-call timeout (complete(timeout=)) still bounds one call.
DEFAULT_TIMEOUT_S = 300.0
DEFAULT_MAX_RETRIES = 1


def _plain_request_limit(timeout) -> int:
    """The most max_tokens a plain request may ask for under the client's `timeout` (an
    httpx.Timeout, or seconds), by the SDK's own estimate behind _NONSTREAMING_MAX_TOKENS:
    128,000 tokens an hour. A plain request's timeout bounds the whole reply, so one
    expected to take longer would time out and be retried at full cost: at the default
    300 s that is anything above 10,666 (a knowledge-map role's 6,000 max_tokens plus
    8,000 of thinking_headroom is expected to take about 394 s). Never above the SDK's
    own limit; that limit alone when the client has no read timeout."""
    seconds = getattr(timeout, "read", timeout)
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        return _NONSTREAMING_MAX_TOKENS
    return min(_NONSTREAMING_MAX_TOKENS, int(128_000 * seconds // 3600))


def _net_setting(value, default, what: str, *, whole: bool):
    """A timeout_s / max_retries value from config, checked, or `default` when absent."""
    if value is None:
        return default
    ok = (not isinstance(value, bool) and isinstance(value, (int, float))
          and (value >= 0 if whole else 0 < value < float("inf"))
          and (not whole or float(value).is_integer()))
    if not ok:
        raise ValueError(f"{what} = {value!r} must be "
                         + ("a whole number, 0 or more" if whole else "a number of seconds above 0"))
    return int(value) if whole else float(value)


def net_settings(cfg: Config, role: str, spec: dict | None = None, name: str = "") -> dict[str, Any]:
    """{"timeout_s", "max_retries"} for a role on a backend: the role's value, else the
    `providers:` entry's, else the defaults above."""
    spec = spec or {}
    out = {}
    for key, default, whole in (("timeout_s", DEFAULT_TIMEOUT_S, False),
                                ("max_retries", DEFAULT_MAX_RETRIES, True)):
        role_v = cfg.get(f"{role}.{key}")
        where = f"{role}.{key}" if role_v is not None else f"providers.{name}.{key}"
        out[key] = _net_setting(role_v if role_v is not None else spec.get(key), default,
                                where, whole=whole)
    return out


class RefusalError(RuntimeError):
    """The model declined to answer (stop_reason "refusal"): an error, never an empty answer."""


class EmptyReplyError(RuntimeError):
    """The model replied with no answer text: an empty reply, no choice at all, a tool
    call, max_tokens spent before any text, or (from the generator) nothing but reasoning
    or a confidence line. An error, never an empty answer. Its own
    class because the request itself worked: a caller that re-asks (the knowledge-map
    steps) treats it as a rejected reply, not a failed request."""


def _is_claude(model: str) -> bool:
    return str(model).startswith("claude-")


def _takes_sampling(model: str) -> bool:
    """False for a Claude model that refuses temperature/top_p/top_k (_SAMPLING_CLAUDE)."""
    return not _is_claude(model) or str(model).startswith(_SAMPLING_CLAUDE)


def _effort_for(model: str, effort: str | None) -> str | None:
    """`effort` when `model` is a Claude model that takes that level, else None."""
    if not effort or not _is_claude(model) or str(model).startswith(_NO_EFFORT):
        return None
    if any(str(model).startswith(m) and effort in gaps for m, gaps in _EFFORT_GAPS.items()):
        return None
    return effort


def efforts_for(protocol: str, model: str, reasoning_efforts=()) -> list[str]:
    """The effort levels a backend and model take: a Claude model's own on the Anthropic
    protocol (output_config.effort), an OpenAI-compatible entry's `reasoning_efforts`, else
    none. A configured value that is not a known level is left out."""
    if protocol == "anthropic":
        return [e for e in EFFORTS if _effort_for(model, e)]
    return [e for e in (reasoning_efforts or ()) if e in REASONING_EFFORTS]


def _headroom_for(model: str, headroom: int) -> int:
    """The provider's thinking_headroom for a call to `model`: none for a Claude model
    that never thinks here (_NO_DEFAULT_THINKING)."""
    if _is_claude(model) and str(model).startswith(_NO_DEFAULT_THINKING):
        return 0
    return headroom


def _field(obj: Any, name: str) -> Any:
    """obj[name] for a dict, else the attribute. anthropic 0.87 has no type for a
    `fallback` block or a `fallback_message` usage entry, so it keeps them as dicts or
    as models with extra fields; a typed model would name `from` as `from_`."""
    if isinstance(obj, dict):
        return obj.get(name)
    value = getattr(obj, name, None)
    return getattr(obj, name + "_", None) if value is None else value


def _finish(stream: Generator[str, None, Any]) -> Any:
    """Read a stream() generator to its end and return what it returns."""
    while True:
        try:
            next(stream)
        except StopIteration as stop:
            return stop.value


def _refusal_message(model: str, details: Any) -> str:
    """The RefusalError text. stop_details is informational and may be absent; anthropic
    0.87 keeps it as a plain dict (an extra field)."""
    get = details.get if isinstance(details, dict) else (lambda k: getattr(details, k, None))
    msg = f"{model} declined to answer (refusal, category {get('category') or 'not given'})"
    if get("explanation"):
        msg += f": {get('explanation')}"
    if get("recommended_model"):
        msg += f"; the API suggests retrying on {get('recommended_model')}"
    return msg


@dataclass
class LLMResponse:
    """One completion. `provider` is the wire protocol (openai | anthropic |
    local), not the registry name. `usage` uses Anthropic's key names —
    input_tokens / output_tokens — for BOTH protocols: the OpenAI branch
    renames prompt_tokens / completion_tokens, so callers never branch.

    `model` is the model that wrote the text: a refusal fallback or a routing
    proxy can make it another than the one asked for. `usage` counts every
    attempt the call made, a declined one before a fallback included."""
    text: str
    model: str
    provider: str
    usage: dict[str, Any] | None = None
    # Why the model stopped, in Anthropic's names for both protocols (an OpenAI
    # finish_reason "length" reads "max_tokens", "stop" reads "end_turn"); None when
    # the endpoint gave none. "max_tokens" means the text is cut off, not finished.
    stop_reason: str | None = None
    # {"from": the model asked for, "to": the model that answered} when the
    # server-side refusal fallback answered; None otherwise.
    fallback: dict[str, str] | None = None


class LLMClient:
    """Provider-agnostic chat completion wrapper."""

    # True only for a `providers:` entry marked `vision: true`; complete()
    # refuses images otherwise. A class attribute, so a client built with
    # __new__ (tests) is text-only too.
    vision: bool = False
    # <role>.effort and <role>.refusal_fallback, read only for a Claude model on an
    # anthropic-kind provider. Class attributes too, so a __new__ client sends what it always did.
    effort: str | None = None
    refusal_fallback: bool = True
    # False only for a `providers:` entry marked `stream: false`: its endpoint cannot
    # stream, so POST /query/stream takes complete() and sends the answer as one delta.
    streams: bool = True
    # A `providers:` entry's thinking_headroom: tokens added to every call's max_tokens,
    # because a model's thinking counts against it (always on for Claude Opus 5.5).
    # The audit's 500 and HyDE's 200 then stay the text's own budget. A Claude model
    # that never thinks here gets none (_headroom_for).
    thinking_headroom: int = 0
    # OpenAI-compatible entries only (see __init__).
    reasoning_efforts: tuple[str, ...] = ()
    max_tokens_param: str = "max_tokens"
    # Per attempt, and the retries after it (DEFAULT_TIMEOUT_S / DEFAULT_MAX_RETRIES).
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_retries: int = DEFAULT_MAX_RETRIES

    def __init__(
        self,
        provider: str,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        default_temperature: float = 0.1,
        default_max_tokens: int = 1500,
        backend: str | None = None,
        vision: bool = False,
        effort: str | None = None,
        refusal_fallback: bool = True,
        streams: bool = True,
        thinking_headroom: int = 0,
        reasoning_efforts: tuple[str, ...] = (),
        max_tokens_param: str = "max_tokens",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ):
        # `provider` is the wire protocol used by complete(); `backend` is the
        # configured registry alias (minimax, freellmapi, ...).  Keeping both
        # prevents per-request backend comparisons from collapsing every
        # OpenAI-compatible service into the label "openai".
        self.provider = provider
        self.backend = backend or provider
        self.vision = vision
        self.model = model
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self.effort = effort
        self.refusal_fallback = refusal_fallback
        self.streams = streams
        self.thinking_headroom = thinking_headroom
        # OpenAI-compatible only: the `reasoning_effort` levels this endpoint takes, and the
        # name its max-tokens parameter goes out under (OpenAI's own API deprecated
        # max_tokens for max_completion_tokens).
        self.reasoning_efforts = tuple(reasoning_efforts)
        self.max_tokens_param = max_tokens_param
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.base_url = base_url        # None = the SDK's default endpoint; HyDE's cache key names it
        self._client = self._build_client(provider, api_key, base_url)
        log.info(
            "LLMClient ready: backend=%s provider=%s model=%s",
            self.backend, provider, model,
        )
        if effort and provider != "anthropic" and effort in self.reasoning_efforts:
            pass                                    # sent as reasoning_effort
        elif effort and not (provider == "anthropic" and _is_claude(model)):
            log.info("effort=%r is not one %s on %s takes: it runs without it",
                     effort, model, self.backend)
        elif effort and _effort_for(model, effort) is None:
            log.info("%s does not take effort=%r: it runs without it", model, effort)

    # ---- construction -------------------------------------------------

    # Names that always take the legacy path below. A registry entry under one
    # of these would silently redirect every pre-registry config.
    RESERVED_PROVIDERS = ("openai", "anthropic", "local")

    @classmethod
    def from_config(cls, cfg: Config, role: str = "generation") -> "LLMClient":
        """
        Build a client for a config section ("generation" by default).

        Resolution order: a `providers:` registry entry whose name matches
        `<role>.provider` wins; otherwise the reserved legacy names apply.
        An unset `<role>.provider` means "anthropic", which then needs
        ANTHROPIC_API_KEY — so a caller that wants "fall back to the
        generation client" must check for the unset key itself.
        """
        provider = cfg.get(f"{role}.provider", "anthropic")
        temperature = cfg.get(f"{role}.temperature", 0.1)
        max_tokens = cfg.get(f"{role}.max_tokens", 1500)
        claude = cls._role_settings(cfg, role)

        registry = cfg.get("providers", {}) or {}
        if provider in registry and provider not in cls.RESERVED_PROVIDERS:
            return cls._from_registry(
                cfg, role, provider, registry[provider], temperature, max_tokens, **claude
            )
        if provider not in cls.RESERVED_PROVIDERS and registry:
            raise ValueError(
                f"{role}.provider = {provider!r} is not in the `providers:` "
                f"registry and is not one of {cls.RESERVED_PROVIDERS}. "
                f"Known providers: {sorted(registry)}"
            )

        if provider == "anthropic":
            return cls(
                provider="anthropic",
                model=cfg.get(f"{role}.model", "claude-sonnet-4-20250514"),
                api_key=cfg.require_secret("ANTHROPIC_API_KEY"),
                default_temperature=temperature,
                default_max_tokens=max_tokens,
                **claude,
            )
        if provider == "openai":
            return cls(
                provider="openai",
                model=cfg.get(f"{role}.model", "gpt-4o-mini"),
                api_key=cfg.require_secret("OPENAI_API_KEY"),
                base_url=cfg.get(f"{role}.base_url"),
                default_temperature=temperature,
                default_max_tokens=max_tokens,
                **claude,
            )
        if provider == "local":
            return cls(
                provider="local",
                model=cfg.get(f"{role}.local.model", "local-model"),
                api_key=cfg.get(f"{role}.local.api_key", "local"),
                base_url=cfg.get(f"{role}.local.base_url", "http://localhost:5001/v1"),
                default_temperature=temperature,
                default_max_tokens=max_tokens,
                **claude,
            )
        raise ValueError(f"Unknown LLM provider: {provider!r}")

    def efforts(self) -> list[str]:
        """The effort levels this client's backend and model take: a Claude model's own
        (output_config.effort), an OpenAI-compatible entry's `reasoning_efforts`, else none."""
        return efforts_for(self.provider, self.model, self.reasoning_efforts)

    @classmethod
    def from_provider_override(
        cls,
        cfg: Config,
        provider: str,
        model: str | None = None,
        role: str = "generation",
        effort: str | None = None,
    ) -> "LLMClient":
        """_override_client(), with a per-request `effort` that replaces <role>.effort.
        One the backend and model do not take is refused with what they do take, never
        dropped: the caller asked for it by name."""
        client = cls._override_client(cfg, provider, model, role)
        if effort is None:
            return client
        if effort not in REASONING_EFFORTS:
            raise ValueError(f"effort {effort!r} must be one of {', '.join(REASONING_EFFORTS)}")
        allowed = client.efforts()
        if not allowed:
            raise ValueError(f"{client.backend} / {client.model} takes no effort setting")
        if effort not in allowed:
            raise ValueError(f"{client.backend} / {client.model} does not take effort "
                             f"{effort!r}; it takes {', '.join(allowed)}")
        client.effort = effort
        return client

    @classmethod
    def _override_client(
        cls,
        cfg: Config,
        provider: str,
        model: str | None = None,
        role: str = "generation",
    ) -> "LLMClient":
        """Build a request-local client for a configured backend.

        Registry backends use their own default model, not ``<role>.model``:
        that role value belongs to the process-wide default backend and may be
        invalid for the requested one.  ``model`` is the only per-request model
        override.  The supplied ``Config`` is read only and is never copied or
        mutated.

        Reserved legacy providers remain available and retain their established
        construction rules.  For them, ``model`` overrides the configured role
        model when supplied.
        """
        temperature = cfg.get(f"{role}.temperature", 0.1)
        max_tokens = cfg.get(f"{role}.max_tokens", 1500)
        claude = cls._role_settings(cfg, role)
        registry = cfg.get("providers", {}) or {}

        if provider in registry and provider not in cls.RESERVED_PROVIDERS:
            return cls._from_registry(
                cfg,
                role,
                provider,
                registry[provider],
                temperature,
                max_tokens,
                model_override=model,
                inherit_role_model=False,
                **claude,
            )
        if provider not in cls.RESERVED_PROVIDERS and registry:
            raise ValueError(
                f"{role}.provider = {provider!r} is not in the `providers:` "
                f"registry and is not one of {cls.RESERVED_PROVIDERS}. "
                f"Known providers: {sorted(registry)}"
            )

        if provider == "anthropic":
            return cls(
                provider="anthropic",
                model=model or cfg.get(
                    f"{role}.model", "claude-sonnet-4-20250514"
                ),
                api_key=cfg.require_secret("ANTHROPIC_API_KEY"),
                default_temperature=temperature,
                default_max_tokens=max_tokens,
                backend=provider,
                **claude,
            )
        if provider == "openai":
            return cls(
                provider="openai",
                model=model or cfg.get(f"{role}.model", "gpt-4o-mini"),
                api_key=cfg.require_secret("OPENAI_API_KEY"),
                base_url=cfg.get(f"{role}.base_url"),
                default_temperature=temperature,
                default_max_tokens=max_tokens,
                backend=provider,
                **claude,
            )
        if provider == "local":
            return cls(
                provider="local",
                model=model or cfg.get(f"{role}.local.model", "local-model"),
                api_key=cfg.get(f"{role}.local.api_key", "local"),
                base_url=cfg.get(
                    f"{role}.local.base_url", "http://localhost:5001/v1"
                ),
                default_temperature=temperature,
                default_max_tokens=max_tokens,
                backend=provider,
                **claude,
            )
        raise ValueError(f"Unknown LLM provider: {provider!r}")

    @staticmethod
    def _role_settings(cfg: Config, role: str) -> dict[str, Any]:
        """<role>.effort and <role>.refusal_fallback, checked here so a typo fails at
        startup instead of as a 400 on the first question. Absent or null = the
        model's own effort, and the refusal fallback on."""
        effort = cfg.get(f"{role}.effort")
        if effort is not None and effort not in EFFORTS:
            raise ValueError(f"{role}.effort = {effort!r} must be null or one of "
                             f"{', '.join(EFFORTS)}")
        fallback = cfg.get(f"{role}.refusal_fallback")
        if fallback is None:
            fallback = True
        elif not isinstance(fallback, bool):
            raise ValueError(f"{role}.refusal_fallback = {fallback!r} must be true or false")
        # The role's timeout_s / max_retries, else the defaults; a `providers:` entry's
        # own values come in at _from_registry, under the role's.
        return {"effort": effort, "refusal_fallback": fallback, **net_settings(cfg, role)}

    @classmethod
    def _from_registry(
        cls,
        cfg: Config,
        role: str,
        name: str,
        spec: dict,
        temperature: float,
        max_tokens: int,
        model_override: str | None = None,
        inherit_role_model: bool = True,
        effort: str | None = None,
        refusal_fallback: bool = True,
        timeout_s: float | None = None,       # resolved again below, the entry's under the role's
        max_retries: int | None = None,
    ) -> "LLMClient":
        """Build a client from a `providers:` entry.

        The provider owns the backend facts (endpoint, model, which env var
        holds its key); the role may override `model` to run a different model
        on the same backend. That override is logged, because pointing a role
        at a new provider while leaving a stale `<role>.model` behind is the
        one way to misconfigure this quietly — the model name simply gets
        rejected by the new endpoint.
        """
        spec = spec or {}
        kind = str(spec.get("kind", "openai")).lower()
        if kind not in ("openai", "anthropic"):
            raise ValueError(
                f"providers.{name}.kind = {kind!r}; expected 'openai' or "
                f"'anthropic' (the wire protocol, not the vendor)"
            )
        # Absent (or null) = false. Anything but a real bool is refused, so a
        # quoted "true" can never send images to a model that drops them.
        vision = spec.get("vision")
        if vision is None:
            vision = False
        elif not isinstance(vision, bool):
            raise ValueError(
                f"providers.{name}.vision = {vision!r} must be true or false")
        # Absent (or null) = true. false = the endpoint cannot stream (see `streams`).
        streams = spec.get("stream")
        if streams is None:
            streams = True
        elif not isinstance(streams, bool):
            raise ValueError(
                f"providers.{name}.stream = {streams!r} must be true or false")
        # Absent = none sent. Each listed level must be a known reasoning_effort value.
        efforts = spec.get("reasoning_efforts") or []
        if (not isinstance(efforts, list)
                or any(e not in REASONING_EFFORTS for e in efforts)):
            raise ValueError(
                f"providers.{name}.reasoning_efforts = {efforts!r} must be a list of "
                f"{', '.join(REASONING_EFFORTS)}")
        tokens_param = spec.get("max_tokens_param") or "max_tokens"
        if tokens_param not in ("max_tokens", "max_completion_tokens"):
            raise ValueError(
                f"providers.{name}.max_tokens_param = {tokens_param!r} must be "
                f"max_tokens or max_completion_tokens")
        # Absent (or null) = 0: max_tokens goes out as the caller set it.
        headroom = spec.get("thinking_headroom")
        if headroom is None:
            headroom = 0
        elif isinstance(headroom, bool) or not isinstance(headroom, int) or headroom < 0:
            raise ValueError(
                f"providers.{name}.thinking_headroom = {headroom!r} must be a whole "
                f"number of tokens, 0 or more")

        spec_model = spec.get("model")
        role_model = (
            cfg.get(f"{role}.model") if inherit_role_model else model_override
        )
        model = role_model or spec_model
        if not model:
            raise ValueError(
                f"No model for role {role!r}: set providers.{name}.model "
                f"or {role}.model"
            )

        # Keys come from the environment, never from config.yaml. A provider
        # with no api_key_env is a keyless local endpoint (KoboldCPP, Ollama,
        # a localhost proxy) — the OpenAI SDK still wants a non-empty string.
        key_env = spec.get("api_key_env")
        if key_env:
            raw_key = (cfg.secret(key_env) if spec.get("api_key_optional")
                       else cfg.require_secret(key_env))
            expected_prefix = str(spec.get("api_key_prefix") or "")
            if (raw_key and expected_prefix
                    and not raw_key.startswith(expected_prefix)):
                raise RuntimeError(
                    f"{key_env} has the wrong credential type for "
                    f"providers.{name}; expected a key beginning with "
                    f"{expected_prefix!r}"
                )
            api_key = raw_key or "not-needed"
        else:
            api_key = "not-needed"

        if role_model and spec_model and role_model != spec_model:
            log.warning(
                "%s.model=%r overrides providers.%s.model=%r — make sure %s "
                "actually serves that model",
                role, role_model, name, spec_model, name,
            )
        log.info("LLMClient[%s]: provider=%s kind=%s model=%s", role, name, kind, model)

        return cls(
            provider=kind,
            model=model,
            api_key=api_key,
            base_url=spec.get("base_url"),
            default_temperature=temperature,
            default_max_tokens=max_tokens,
            backend=name,
            vision=vision,
            effort=effort,
            refusal_fallback=refusal_fallback,
            streams=streams,
            thinking_headroom=headroom,
            reasoning_efforts=tuple(efforts),
            max_tokens_param=tokens_param,
            **net_settings(cfg, role, spec, name),
        )

    def _build_client(self, provider: str, api_key, base_url):
        if provider == "anthropic":
            try:
                import anthropic
            except ImportError as e:
                raise ImportError("pip install anthropic") from e
            # base_url matters here too: several providers (MiniMax among them)
            # expose an Anthropic-compatible endpoint alongside their /v1 one.
            kwargs: dict[str, Any] = {"api_key": api_key, "timeout": self.timeout_s,
                                      "max_retries": self.max_retries}
            if base_url:
                kwargs["base_url"] = base_url
            return anthropic.Anthropic(**kwargs)
        # openai + local both use the OpenAI SDK
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("pip install openai") from e
        kwargs: dict[str, Any] = {"api_key": api_key, "timeout": self.timeout_s,
                                  "max_retries": self.max_retries}
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAI(**kwargs)

    # ---- completion ---------------------------------------------------

    def complete(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        images: list[tuple[bytes, str]] | None = None,
        json_mode: bool = False,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> LLMResponse:
        """Single-turn system+user completion. Synchronous.

        `json_mode` asks an OpenAI-compatible endpoint for a JSON object
        (response_format); the Anthropic branch ignores it.

        `timeout` (seconds) bounds each attempt of this call only, through the
        SDK client's with_options: the SDK keeps its own retries unless
        `max_retries` sets this call's (0 = one attempt, for a step that
        has a fallback, such as HyDE's raw query).

        `max_tokens` (else the role's default) is the text's budget: the provider's
        thinking_headroom is added on top, since thinking counts against the
        max_tokens the endpoint gets (none for a Claude model that never thinks
        here). A reply cut off there comes back with stop_reason "max_tokens".

        `images` = [(bytes, mime), ...] go with the user message, and only to a
        client marked vision: true: some OpenAI-compatible endpoints drop image
        parts without a word, so anything else is refused before any call."""
        temp = self.default_temperature if temperature is None else temperature
        maxtok = ((self.default_max_tokens if max_tokens is None else max_tokens)
                  + _headroom_for(self.model, self.thinking_headroom))
        if images:
            if not self.vision:
                raise ValueError(
                    f"refusing to send images to {self.backend}: "
                    f"providers.{self.backend} is not marked vision: true")
            bad = sorted({mime for _, mime in images if mime not in IMAGE_MIMES})
            if bad:
                raise ValueError(f"unsupported image type {', '.join(bad)}; "
                                 f"expected one of {', '.join(IMAGE_MIMES)}")

        target = self
        if timeout is not None or max_retries is not None:
            if not hasattr(self._client, "with_options"):
                raise NotImplementedError(
                    f"the {self.provider} client has no with_options, so it cannot take a "
                    f"per-call timeout: upgrade the "
                    f"{'anthropic' if self.provider == 'anthropic' else 'openai'} package")
            opts: dict[str, Any] = {}
            if timeout is not None:
                opts["timeout"] = timeout
            if max_retries is not None:
                opts["max_retries"] = max_retries
            # A copy for this call only: the shared client is never changed under a concurrent call.
            target = copy.copy(self)
            target._client = self._client.with_options(**opts)
        if self.provider == "anthropic":
            return target._complete_anthropic(system, user, temp, maxtok, images=images,
                                              call_timeout=timeout is not None)
        return target._complete_openai_compatible(system, user, temp, maxtok, images=images,
                                                  json_mode=json_mode)

    def stream(self, system: str, user: str, temperature: float | None = None,
               max_tokens: int | None = None) -> Generator[str, None, LLMResponse]:
        """complete() as a stream: yields the answer text as it arrives and RETURNS the
        LLMResponse (whole text, usage), so a caller writes
        `resp = yield from llm.stream(...)`. Same request as complete(), text only.
        A refusal raises once the stream ends, after any partial text was yielded:
        a caller that showed that text must take it back."""
        temp = self.default_temperature if temperature is None else temperature
        maxtok = ((self.default_max_tokens if max_tokens is None else max_tokens)
                  + _headroom_for(self.model, self.thinking_headroom))
        if self.provider == "anthropic":
            return (yield from self._stream_anthropic(system, user, temp, maxtok))
        return (yield from self._stream_openai_compatible(system, user, temp, maxtok))

    def _anthropic_request(self, system, user, temp, maxtok, images=None):
        """(messages resource, kwargs) for one call, streamed or not.

        A Claude model from Opus 4.7, Sonnet 5 and Haiku 5.5 on gets no sampling
        parameter: it answers temperature/top_p/top_k with a 400. Older Claude models
        (_SAMPLING_CLAUDE) keep the temperature. A Claude model gets
        output_config.effort when <role>.effort is set and it takes that level
        (_effort_for) and, on FALLBACK_MODELS with <role>.refusal_fallback on, the
        server-side refusal fallback, which lives on the beta resource. Any other
        model on this protocol (MiniMax) gets the temperature, exactly as before."""
        content: Any = user
        if images:
            content = [{"type": "image",
                        "source": {"type": "base64", "media_type": mime,
                                   "data": base64.b64encode(data).decode("ascii")}}
                       for data, mime in images] + [{"type": "text", "text": user}]
        kw: dict[str, Any] = {"model": self.model, "system": system, "max_tokens": maxtok,
                              "messages": [{"role": "user", "content": content}]}
        if _takes_sampling(self.model):
            kw["temperature"] = temp
        if not _is_claude(self.model):
            return self._client.messages, kw
        effort = _effort_for(self.model, self.effort)
        if effort:
            kw["output_config"] = {"effort": effort}
        if self.refusal_fallback and self.model in FALLBACK_MODELS:
            # anthropic 0.87 has no `fallbacks` parameter: extra_body sends it as the API names it.
            kw.update(betas=[FALLBACK_BETA], extra_body={"fallbacks": "default"})
            return self._client.beta.messages, kw
        return self._client.messages, kw

    def _complete_anthropic(self, system, user, temp, maxtok, images=None,
                            call_timeout: bool = False) -> LLMResponse:
        if not call_timeout and maxtok > _plain_request_limit(getattr(self._client, "timeout", None)):
            # The SDK expects this reply to outlast the client's timeout (it refuses one
            # past 10 minutes as a plain request): the same request as a stream, read to
            # its end, gives the same LLMResponse, and the timeout then bounds each read.
            # The client's timeout is the one it was built with, timeout_s, or the one
            # set on it for good (knowledge_map.request_timeout_s, llm_step.py). A call
            # with its own timeout (complete(timeout=), the audit's) stays plain, as the
            # SDK allows, so that timeout bounds the whole wait; on a stream it would
            # bound each read.
            return _finish(self._stream_anthropic(system, user, temp, maxtok, images=images))
        api, kw = self._anthropic_request(system, user, temp, maxtok, images=images)
        return self._anthropic_response(api.create(**kw), max_tokens=maxtok)

    def _stream_anthropic(self, system, user, temp, maxtok, images=None):
        api, kw = self._anthropic_request(system, user, temp, maxtok, images=images)
        details = None
        with api.stream(**kw) as stream:
            # What stream.text_stream yields, read off the events themselves so a
            # refusal's stop_details survive: the SDK's final message drops them.
            for event in stream:
                if event.type == "content_block_delta" and event.delta.type == "text_delta":
                    yield event.delta.text
                elif event.type == "message_delta":
                    details = getattr(event.delta, "stop_details", None) or details
            final = stream.get_final_message()
        if final.stop_reason is None:
            # The body ended before message_delta/message_stop, as when a proxy closes
            # the stream cleanly after its upstream failed: the text is cut off.
            raise RuntimeError(f"{self.model}'s stream ended before the message was finished "
                               f"(no stop_reason): the answer is incomplete")
        return self._anthropic_response(final, details, max_tokens=maxtok)

    def _anthropic_response(self, resp, stop_details=None, *, max_tokens: int) -> LLMResponse:
        """The LLMResponse for a finished message. Only text blocks are the answer:
        thinking blocks are not, nor is the `fallback` block marking a refusal
        fallback. A refusal raises, and so does a reply without any text, whether it
        spent max_tokens first or just ended: neither is an empty answer. A reply cut off after some
        text returns it with stop_reason "max_tokens", for the caller to mark."""
        text = "".join(
            block.text for block in resp.content if getattr(block, "type", "") == "text"
        )
        served = getattr(resp, "model", None) or self.model
        switched = False
        for block in resp.content:
            # A refusal fallback's switch point: {"type": "fallback", "from": {"model"},
            # "to": {"model"}}. A stream's final message keeps message_start's model, the
            # one asked for, so the last switch names the model that answered.
            if getattr(block, "type", "") == "fallback":
                switched = True
                served = _field(_field(block, "to"), "model") or served
        stop = getattr(resp, "stop_reason", None)
        if stop == "refusal":
            raise RefusalError(_refusal_message(
                served, getattr(resp, "stop_details", None) or stop_details))
        if stop == "max_tokens" and not text.strip():
            raise EmptyReplyError(f"{served} spent all {max_tokens} max_tokens before writing "
                                  f"any answer text: {self._room_advice()}")
        if not text.strip():
            raise EmptyReplyError(f"{served} returned an empty reply (stop_reason {stop!r})")
        usage, iterations = None, []
        if getattr(resp, "usage", None):
            # Top-level usage covers only the attempt that wrote this message; a
            # declined attempt before a refusal fallback is in usage.iterations.
            iterations = _field(resp.usage, "iterations") or []
            usage = {key: (sum(_field(i, key) or 0 for i in iterations) if iterations
                           else getattr(resp.usage, key))
                     for key in ("input_tokens", "output_tokens")}
        fallback = None
        # The served-by signal is a fallback_message attempt: a turn the API routes
        # straight to the fallback model (sticky routing) carries no fallback block.
        if switched or any(_field(i, "type") == "fallback_message" for i in iterations):
            fallback = {"from": self.model, "to": served}
            log.warning("%s declined; %s answered through the server-side refusal fallback",
                        self.model, served)
        return LLMResponse(text=text, model=served, provider=self.provider, usage=usage,
                           stop_reason=stop, fallback=fallback)

    def _room_advice(self) -> str:
        """What gives a reply that ran out of max_tokens more room: thinking_headroom
        exists only on a providers: entry, and thinking and effort are Claude's."""
        backend = getattr(self, "backend", None) or self.provider
        room = ("max_tokens" if backend in self.RESERVED_PROVIDERS
                else f"max_tokens or providers.{backend}.thinking_headroom")
        if _is_claude(self.model):
            return f"a Claude model's thinking counts against it: raise {room}, or lower the effort"
        return f"raise {room}"

    def _openai_request(self, system, user, temp, maxtok, images=None) -> dict[str, Any]:
        content: Any = user
        if images:
            # Same part shape as ocr_vlm.py's page OCR.
            content = [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {
                    "url": f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"}}
                for data, mime in images]
        body = {"model": self.model, "temperature": temp, self.max_tokens_param: maxtok,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": content}]}
        if self.effort and self.effort in self.reasoning_efforts:
            body["reasoning_effort"] = self.effort
        return body

    def _stream_openai_compatible(self, system, user, temp, maxtok):
        parts: list[str] = []
        refusal: list[str] = []
        usage, model, chunks, finish = None, None, 0, None
        with self._client.chat.completions.create(
                **self._openai_request(system, user, temp, maxtok),
                stream=True, stream_options={"include_usage": True}) as stream:
            for chunk in stream:
                chunks += 1
                model = getattr(chunk, "model", None) or model
                if getattr(chunk, "usage", None):       # the last chunk, the one without choices
                    usage = {"input_tokens": chunk.usage.prompt_tokens,
                             "output_tokens": chunk.usage.completion_tokens}
                choice = chunk.choices[0] if chunk.choices else None
                finish = getattr(choice, "finish_reason", None) or finish
                # The SDK does not validate chunks: a choice may come without a delta.
                delta = getattr(choice, "delta", None)
                refusal.append(getattr(delta, "refusal", None) or "")
                text = getattr(delta, "content", None)
                if text:
                    parts.append(text)
                    yield text
        if not chunks:
            # Every real stream carries at least one chunk: this endpoint answered
            # stream=true some other way (one JSON completion, say), and its text is
            # lost. Not an empty answer: say how to fix it.
            raise RuntimeError(
                f"{getattr(self, 'backend', None) or self.provider} ({self.model}): the "
                f"stream carried no chunk at all. If this endpoint cannot stream, set "
                f"`stream: false` on its providers: entry")
        text = "".join(parts)
        # A missing finish_reason is NOT refused here, unlike the Anthropic stream's missing
        # stop_reason: OpenAI-compatible local servers leave it out of every chunk
        # (tests/test_llm_claude_stream.py pins that such a stream is still an answer).
        self._check_openai_reply(text, finish, maxtok, refusal="".join(refusal))
        return LLMResponse(text=text, model=model or self.model,
                           provider=self.provider, usage=usage,
                           stop_reason=_STOP_REASONS.get(finish, finish))

    def _who(self) -> str:
        return f"{getattr(self, 'backend', None) or self.provider} ({self.model})"

    def _check_openai_reply(self, text: str, finish, maxtok: int, refusal=None) -> None:
        """What the Anthropic path refuses, the OpenAI-compatible one refuses too: a refusal,
        a filtered or tool-call reply and an empty one are errors, never an empty answer."""
        if refusal:
            raise RefusalError(f"{self._who()} declined to answer: {str(refusal)[:300]}")
        if finish == "content_filter":
            raise RefusalError(f"{self._who()}'s reply was stopped by the provider's content filter"
                               + (" after part of the answer" if text.strip() else ""))
        if text.strip():
            return
        if finish == "length":
            raise EmptyReplyError(f"{self._who()} spent all {maxtok} max_tokens before writing "
                                  f"any answer text: {self._room_advice()}")
        if finish in ("tool_calls", "function_call"):
            raise EmptyReplyError(f"{self._who()} answered with a tool call instead of text")
        raise EmptyReplyError(f"{self._who()} returned an empty reply (finish_reason {finish!r})")

    def _complete_openai_compatible(self, system, user, temp, maxtok,
                                    images=None, json_mode=False) -> LLMResponse:
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        resp = self._client.chat.completions.create(
            **self._openai_request(system, user, temp, maxtok, images=images), **extra)
        choices = getattr(resp, "choices", None) or []
        if not choices:
            # A filtering proxy can answer 200 with no choice at all.
            raise EmptyReplyError(f"{self._who()} returned no choices: nothing was generated")
        message = getattr(choices[0], "message", None)
        text = getattr(message, "content", None) or ""
        finish = getattr(choices[0], "finish_reason", None)
        self._check_openai_reply(text, finish, maxtok, refusal=getattr(message, "refusal", None))
        usage = None
        if getattr(resp, "usage", None):
            usage = {
                "input_tokens": resp.usage.prompt_tokens,
                "output_tokens": resp.usage.completion_tokens,
            }
        # A routing proxy (FreeLLMAPI's "auto") reports the model that actually answered.
        return LLMResponse(text=text, model=getattr(resp, "model", None) or self.model,
                           provider=self.provider, usage=usage,
                           stop_reason=_STOP_REASONS.get(finish, finish))
