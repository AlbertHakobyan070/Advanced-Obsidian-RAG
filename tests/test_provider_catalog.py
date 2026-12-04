"""The built-in LM provider catalog (0.35) and what it drives.

- src/llm/provider_catalog.py: one registry of provider presets (endpoint, protocol, key env, docs,
  the `reasoning_effort` levels the provider documents, its max-tokens parameter). No model ids:
  those come from the provider's live /models list, so the catalog never ships a stale one.
- LLMClient: a `providers:` entry's `reasoning_efforts` and `max_tokens_param`, and a per-request
  effort that is refused with a readable error where the backend does not take it.
- manage_api: the catalog merged with config.yaml and .env state, a provider block written into
  config.yaml (comments kept, read back before it is kept), the live model list, the key allowlist.

Offline: fake SDK clients, temp config files; no network.
"""
import re

import pytest
import yaml

from src.llm import provider_catalog as PC
from src.llm.llm_client import EFFORTS, REASONING_EFFORTS, LLMClient
from src.utils.config_loader import Config


# ---- the catalog ------------------------------------------------------------------------------

def test_every_entry_is_complete_and_consistent():
    ids = [e["id"] for e in PC.CATALOG]
    assert len(ids) == len(set(ids))
    for e in PC.CATALOG:
        assert re.fullmatch(r"[a-z][a-z0-9_]{1,30}", e["id"]), e["id"]
        assert e["id"] not in LLMClient.RESERVED_PROVIDERS, e["id"]
        assert e["group"] in PC.GROUPS, e
        assert e["kind"] in ("openai", "anthropic"), e
        assert e["label"] and e["description"], e
        url = e["base_url"]
        assert url.startswith("https://") or re.match(r"http://(localhost|127\.0\.0\.1):\d+", url), url
        env = e.get("api_key_env")
        assert env is None or re.fullmatch(r"[A-Z][A-Z0-9_]{2,63}", env), env
        assert set(e.get("reasoning_efforts") or ()) <= set(REASONING_EFFORTS), e
        assert e.get("max_tokens_param", "max_tokens") in ("max_tokens", "max_completion_tokens")
        assert "model" not in e, f"{e['id']}: model ids come from the live list, not the catalog"
        assert e.get("docs_url") is None or e["docs_url"].startswith("https://"), e


def test_the_requested_providers_are_in_it():
    for want in ("deepseek", "kimi", "huggingface", "openai_api", "mistral", "grok", "nvidia_nim",
                 "openrouter", "opencode_zen", "groq", "gemini_api", "claude", "ollama"):
        assert PC.entry(want), want


def test_local_servers_need_no_key_and_hosted_ones_do():
    for e in PC.CATALOG:
        if e["group"] == "local":
            assert e.get("api_key_env") is None or e.get("api_key_optional"), e["id"]
        else:
            assert e.get("api_key_env"), e["id"]


def test_a_block_carries_the_catalog_facts_and_the_chosen_model():
    block = PC.provider_block("openai_api", model="gpt-x")
    assert block == {"label": "OpenAI", "kind": "openai", "base_url": "https://api.openai.com/v1",
                     "model": "gpt-x", "api_key_env": "OPENAI_API_KEY",
                     "max_tokens_param": "max_completion_tokens",
                     "reasoning_efforts": ["low", "medium", "high"]}
    assert PC.provider_block("ollama", model="llama3", base_url="http://127.0.0.1:11435/v1")["base_url"] \
        == "http://127.0.0.1:11435/v1"
    with pytest.raises(ValueError, match="model"):
        PC.provider_block("openai_api", model="")
    with pytest.raises(ValueError, match="not in the catalog"):
        PC.provider_block("nope", model="m")


# ---- the LLM client -----------------------------------------------------------------------------

def _client(spec, effort=None, model="m1"):
    cfg = Config({"providers": {"p": {"kind": "openai", "base_url": "http://127.0.0.1:9/v1",
                                      "model": model, **spec}},
                  "generation": {"provider": "p", "max_tokens": 100}}, ".")
    return LLMClient.from_provider_override(cfg, "p", model=None, effort=effort)


def test_reasoning_effort_goes_out_only_where_the_provider_lists_it():
    c = _client({"reasoning_efforts": ["low", "high"]}, effort="high")
    assert c._openai_request("s", "u", 0.1, 50)["reasoning_effort"] == "high"
    assert c.efforts() == ["low", "high"]
    plain = _client({})
    assert "reasoning_effort" not in plain._openai_request("s", "u", 0.1, 50)
    assert plain.efforts() == []


def test_a_per_request_effort_the_backend_does_not_take_is_refused():
    with pytest.raises(ValueError, match="does not take effort 'max'.*low, high"):
        _client({"reasoning_efforts": ["low", "high"]}, effort="max")
    with pytest.raises(ValueError, match="takes no effort"):
        _client({}, effort="low")


def test_max_completion_tokens_replaces_max_tokens_when_the_entry_says_so():
    body = _client({"max_tokens_param": "max_completion_tokens"})._openai_request("s", "u", 0.1, 77)
    assert body["max_completion_tokens"] == 77 and "max_tokens" not in body
    assert _client({})._openai_request("s", "u", 0.1, 77)["max_tokens"] == 77


def test_bad_registry_values_fail_at_build_time():
    with pytest.raises(ValueError, match="reasoning_efforts"):
        _client({"reasoning_efforts": ["turbo"]})
    with pytest.raises(ValueError, match="max_tokens_param"):
        _client({"max_tokens_param": "tokens"})


def test_claude_efforts_come_from_the_claude_rules():
    cfg = Config({"providers": {"claude": {"kind": "anthropic", "model": "claude-opus-5-5",
                                           "api_key_env": "TEST_NO_SUCH_KEY_ENV", "api_key_optional": True}},
                  "generation": {"provider": "claude"}}, ".")
    c = LLMClient.from_provider_override(cfg, "claude", effort="max")
    assert c.effort == "max" and c.efforts() == list(EFFORTS)


# ---- manage_api ---------------------------------------------------------------------------------

CFG_TEXT = """\
# head comment
providers:
  freellmapi:                       # the local proxy
    kind: openai
    base_url: "http://localhost:3001/v1"
    model: "auto"

  # ---- vendors ----
  claude:
    kind: anthropic
    model: "claude-opus-5-5"
    api_key_env: ANTHROPIC_API_KEY

generation:
  provider: freellmapi
"""


def test_adding_a_provider_writes_a_block_and_keeps_every_comment(tmp_path, management_module):
    path = tmp_path / "c.yaml"
    path.write_text(CFG_TEXT, encoding="utf-8")
    management_module._add_provider_block(path, "groq", PC.provider_block("groq", model="openai/gpt-oss-120b"))
    text = path.read_text(encoding="utf-8")
    for comment in ("# head comment", "# the local proxy", "# ---- vendors ----"):
        assert comment in text
    data = yaml.safe_load(text)
    assert data["providers"]["groq"]["model"] == "openai/gpt-oss-120b"
    assert data["providers"]["groq"]["reasoning_efforts"] == ["low", "medium", "high"]
    assert list(data["providers"]) == ["freellmapi", "claude", "groq"]
    assert data["generation"] == {"provider": "freellmapi"}
    with pytest.raises(ValueError, match="already"):
        management_module._add_provider_block(path, "claude", {"kind": "anthropic", "model": "x"})


def test_a_models_entry_is_appended_to_the_picker_list(tmp_path, management_module):
    path = tmp_path / "c.yaml"
    path.write_text(CFG_TEXT, encoding="utf-8")
    m = management_module
    m._pin_provider_model(path, "claude", "claude-haiku-5-5")      # no models: yet
    m._pin_provider_model(path, "claude", "claude-sonnet-5-5")
    m._pin_provider_model(path, "claude", "claude-sonnet-5-5")     # already there: no change
    models = yaml.safe_load(path.read_text(encoding="utf-8"))["providers"]["claude"]["models"]
    assert models == [{"id": "claude-haiku-5-5"}, {"id": "claude-sonnet-5-5"}]


def test_the_catalog_view_marks_what_is_configured_and_keyed(monkeypatch, tmp_path, management_module):
    cfg = Config({"providers": {"groq": {"kind": "openai", "base_url": "https://api.groq.com/openai/v1",
                                         "model": "openai/gpt-oss-20b", "api_key_env": "GROQ_API_KEY"}}},
                 tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_value_1234")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    rows = {r["id"]: r for r in management_module._catalog_view(cfg)}
    assert rows["groq"]["configured"] is True and rows["groq"]["config"]["model"] == "openai/gpt-oss-20b"
    assert rows["groq"]["key"] == {"env": "GROQ_API_KEY", "present": True, "tail": "1234"}
    assert rows["deepseek"]["configured"] is False and rows["deepseek"]["key"]["present"] is False
    assert "gsk_secret" not in repr(rows)                            # only the last four, ever


def test_catalog_key_names_can_be_saved_before_the_provider_is_added(tmp_path, management_module):
    cfg = Config({"providers": {}}, tmp_path)
    allowed = management_module._known_key_envs(cfg)
    assert {"DEEPSEEK_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"} <= allowed


def test_the_live_model_list_tries_v1_when_the_root_404s(monkeypatch, management_module):
    calls = []

    class NotFound(Exception):
        status_code = 404

    def fake_list(kind, base_url, api_key):
        calls.append(base_url)
        if not base_url.endswith("/v1"):
            raise NotFound("404 page not found")
        return ["b-model", "a-model"]

    monkeypatch.setattr(management_module, "_sdk_model_ids", fake_list)
    out = management_module._live_models("openai", "http://127.0.0.1:1234", None)
    assert out["models"] == ["a-model", "b-model"] and out["base_url"] == "http://127.0.0.1:1234/v1"
    assert calls == ["http://127.0.0.1:1234", "http://127.0.0.1:1234/v1"]


# ---- serve_api: the effort levels the picker shows ---------------------------------------------

def test_provider_rows_and_model_branches_carry_their_effort_levels(monkeypatch):
    import serve_api as S
    cfg = Config({"providers": {
        "claude": {"kind": "anthropic", "model": "claude-opus-5-5",
                   "models": ["claude-opus-5-5", "claude-sonnet-4-5"]},
        "g": {"kind": "openai", "model": "x", "reasoning_efforts": ["low", "high"], "models": ["x"]},
        "p": {"kind": "openai", "model": "y"}}}, ".")
    monkeypatch.setitem(S._STATE, "cfg", cfg)
    rows = {r["name"]: r for r in S._provider_catalog()}
    assert rows["claude"]["efforts"] == list(EFFORTS)
    assert rows["g"]["efforts"] == ["low", "high"] and rows["p"]["efforts"] == []
    branches, _ = S._model_branches(cfg)
    by = {(b["provider"], b["model"]): b["efforts"] for b in branches}
    assert by[("claude", "claude-sonnet-4-5")] == []           # Sonnet 4.5 takes no effort here
    assert by[("g", "x")] == ["low", "high"]
