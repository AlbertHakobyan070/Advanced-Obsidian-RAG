"""The built-in catalog of LM providers (0.35): one registry every console surface reads.

An entry holds what does not change per user: the wire protocol (`kind`), the endpoint, the env
var a key lives in, the docs page, the `reasoning_effort` levels the provider documents and the
name of its max-tokens parameter. It holds NO model ids: those churn monthly, so the console
reads the provider's live `GET {base_url}/models` list and the user picks one. Adding a provider
writes `provider_block()` into config.yaml's `providers:`, which stays the runtime source of truth
(the LLM client reads only config.yaml).

Endpoints, key names and effort levels were checked against each provider's own docs on
2026-12-04 (the URLs are in `docs_url`). Left out on purpose: Perplexity (its chat-completions
path changed on 2026-09-27), Cohere (its compatibility API wants a `developer` role for the system
prompt, which this client does not send), SambaNova (endpoint not confirmed), Alibaba Qwen (the
URL carries your own workspace id): any of them can be added as a custom endpoint.
"""
from __future__ import annotations

from typing import Any

# The console's three groups, in display order.
GROUPS = {
    "local": "On this machine",
    "direct": "From the model maker",
    "router": "Routers and hosting",
}

CATALOG: tuple[dict[str, Any], ...] = (
    # ---- local servers: keyless or an optional key ----
    {"id": "freellmapi", "group": "local", "label": "FreeLLMAPI (local proxy)", "kind": "openai",
     "base_url": "http://localhost:3001/v1", "api_key_env": "FREELLMAPI_API_KEY",
     "api_key_optional": True,
     "description": "A local proxy in front of free-tier providers. Chat needs the proxy's own "
                    "key, from its dashboard's Keys page."},
    {"id": "ollama", "group": "local", "label": "Ollama", "kind": "openai",
     "base_url": "http://localhost:11434/v1", "docs_url": "https://docs.ollama.com/api/openai-compatibility",
     "description": "The models you pulled with Ollama, through its OpenAI-compatible endpoint."},
    {"id": "lmstudio", "group": "local", "label": "LM Studio", "kind": "openai",
     "base_url": "http://localhost:1234/v1", "docs_url": "https://lmstudio.ai/docs/developer/openai-compat",
     "description": "The models LM Studio's local server has loaded."},
    {"id": "llamacpp", "group": "local", "label": "llama.cpp server", "kind": "openai",
     "base_url": "http://localhost:8080/v1",
     "docs_url": "https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md",
     "description": "A llama-server instance. Started on another port? Change it under Advanced."},
    {"id": "vllm", "group": "local", "label": "vLLM", "kind": "openai",
     "base_url": "http://localhost:8000/v1", "docs_url": "https://docs.vllm.ai/en/latest/serving/online_serving/",
     "description": "A vLLM OpenAI-compatible server."},
    {"id": "kobold", "group": "local", "label": "KoboldCpp", "kind": "openai",
     "base_url": "http://localhost:5001/v1",
     "description": "KoboldCpp's OpenAI-compatible endpoint."},

    # ---- the model makers' own APIs ----
    {"id": "openai_api", "group": "direct", "label": "OpenAI", "kind": "openai",
     "base_url": "https://api.openai.com/v1", "api_key_env": "OPENAI_API_KEY",
     "max_tokens_param": "max_completion_tokens", "reasoning_efforts": ("low", "medium", "high"),
     "docs_url": "https://developers.openai.com/api/docs/quickstart",
     "description": "OpenAI's API, which needs a platform API key, not a ChatGPT subscription. "
                    "Each model takes its own subset of effort levels."},
    {"id": "claude", "group": "direct", "label": "Claude (Anthropic API)", "kind": "anthropic",
     "base_url": "https://api.anthropic.com", "api_key_env": "ANTHROPIC_API_KEY",
     "extra": {"thinking_headroom": 8000},
     "docs_url": "https://platform.claude.com/docs/en/about-claude/models/overview",
     "description": "Anthropic's API, which needs an API key, not a Claude Pro/Max subscription. "
                    "Effort follows each Claude model's own levels."},
    {"id": "gemini_api", "group": "direct", "label": "Google Gemini", "kind": "openai",
     "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "api_key_env": "GEMINI_API_KEY",
     "reasoning_efforts": ("minimal", "low", "medium", "high"),
     "docs_url": "https://aistudio.google.com/docs/openai",
     "description": "Gemini through Google's OpenAI-compatible endpoint (an AI Studio key). "
                    "Gemini 3 and 4 always think; effort sets how much."},
    {"id": "deepseek", "group": "direct", "label": "DeepSeek", "kind": "openai",
     "base_url": "https://api.deepseek.com", "api_key_env": "DEEPSEEK_API_KEY",
     "reasoning_efforts": ("none", "low", "high", "max"),
     "docs_url": "https://api-docs.deepseek.com/",
     "description": "DeepSeek's API. Effort none turns thinking off; low, high and max turn it on."},
    {"id": "kimi", "group": "direct", "label": "Kimi (Moonshot)", "kind": "openai",
     "base_url": "https://api.moonshot.ai/v1", "api_key_env": "MOONSHOT_API_KEY",
     "reasoning_efforts": ("low", "high", "max"),
     "docs_url": "https://platform.kimi.ai/docs/guide/start-using-kimi-api",
     "description": "Moonshot's international API. Effort works on the K3 models only."},
    {"id": "grok", "group": "direct", "label": "Grok (xAI)", "kind": "openai",
     "base_url": "https://api.x.ai/v1", "api_key_env": "XAI_API_KEY",
     "reasoning_efforts": ("low", "high"),
     "docs_url": "https://docs.grok.com/docs/overview",
     "description": "xAI's API, which needs an x.ai API key, not an X Premium subscription."},
    {"id": "mistral", "group": "direct", "label": "Mistral", "kind": "openai",
     "base_url": "https://api.mistral.ai/v1", "api_key_env": "MISTRAL_API_KEY",
     "docs_url": "https://docs.mistral.ai/getting-started/models/models_overview/",
     "description": "Mistral's La Plateforme API."},
    {"id": "minimax", "group": "direct", "label": "MiniMax", "kind": "anthropic",
     "base_url": "https://api.minimax.io/anthropic", "api_key_env": "MINIMAX_API_KEY",
     "docs_url": "https://platform.minimax.io/docs/api-reference/text-anthropic-api",
     "description": "MiniMax through its Anthropic-compatible endpoint. A Token Plan key (sk-cp-) "
                    "and a pay-as-you-go key are different products."},
    {"id": "zai", "group": "direct", "label": "Z.ai (GLM)", "kind": "openai",
     "base_url": "https://api.z.ai/api/paas/v4/", "api_key_env": "ZAI_API_KEY",
     "docs_url": "https://docs.z.ai/guides/overview/quick-start",
     "description": "Zhipu's GLM models through Z.ai's international API."},

    # ---- routers and inference hosts: many vendors' models behind one key ----
    {"id": "openrouter", "group": "router", "label": "OpenRouter", "kind": "openai",
     "base_url": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY",
     "docs_url": "https://openrouter.ai/docs/quickstart",
     "description": "One key for many vendors' models, named vendor/model."},
    {"id": "opencode_zen", "group": "router", "label": "OpenCode Zen", "kind": "openai",
     "base_url": "https://opencode.ai/inference/openai/v1", "api_key_env": "OPENCODE_API_KEY",
     "docs_url": "https://opencode.ai/docs/zen/",
     "description": "OpenCode's model gateway. A Console key works from other apps; its free "
                    "models need OpenCode itself."},
    {"id": "huggingface", "group": "router", "label": "Hugging Face", "kind": "openai",
     "base_url": "https://router.huggingface.co/v1", "api_key_env": "HF_TOKEN",
     "docs_url": "https://huggingface.co/docs/inference-providers/index",
     "description": "The Inference Providers router. The token needs the \"Make calls to Inference "
                    "Providers\" permission; add :fastest or :cheapest to a model id to pick a host."},
    {"id": "groq", "group": "router", "label": "Groq", "kind": "openai",
     "base_url": "https://api.groq.com/openai/v1", "api_key_env": "GROQ_API_KEY",
     "reasoning_efforts": ("low", "medium", "high"),
     "docs_url": "https://console.groq.com/docs/models",
     "description": "Fast hosted open models. Effort works on its reasoning models (GPT-OSS, Qwen)."},
    {"id": "nvidia_nim", "group": "router", "label": "NVIDIA NIM", "kind": "openai",
     "base_url": "https://integrate.api.nvidia.com/v1", "api_key_env": "NVIDIA_API_KEY",
     "docs_url": "https://docs.api.nvidia.com/nim/reference/llm-apis",
     "description": "build.nvidia.com's hosted catalog. Some listed models are not chat models."},
    {"id": "together", "group": "router", "label": "Together AI", "kind": "openai",
     "base_url": "https://api.together.ai/v1", "api_key_env": "TOGETHER_API_KEY",
     "docs_url": "https://docs.together.ai/docs/openai-api-compatibility",
     "description": "Hosted open models, named org/model."},
    {"id": "fireworks", "group": "router", "label": "Fireworks AI", "kind": "openai",
     "base_url": "https://api.fireworks.ai/inference/v1", "api_key_env": "FIREWORKS_API_KEY",
     "reasoning_efforts": ("low", "medium", "high"),
     "docs_url": "https://docs.fireworks.ai/getting-started/quickstart",
     "description": "Hosted open models. Each model takes its own subset of effort levels."},
    {"id": "cerebras", "group": "router", "label": "Cerebras", "kind": "openai",
     "base_url": "https://api.cerebras.ai/v1", "api_key_env": "CEREBRAS_API_KEY",
     "docs_url": "https://inference-docs.cerebras.ai/quickstart",
     "description": "Very fast hosted open models. The free tier has a smaller context window."},
)

_BY_ID = {e["id"]: e for e in CATALOG}


def entry(provider_id: str) -> dict[str, Any] | None:
    """The catalog entry for `provider_id`, or None."""
    return _BY_ID.get(provider_id)


def provider_block(provider_id: str, model: str, base_url: str | None = None) -> dict[str, Any]:
    """The `providers.<id>` mapping config.yaml gets for a catalog entry: its facts plus the
    model the user picked (and their base_url, when they changed it under Advanced)."""
    e = entry(provider_id)
    if e is None:
        raise ValueError(f"{provider_id!r} is not in the catalog")
    model = str(model or "").strip()
    if not model:
        raise ValueError(f"{provider_id}: pick a model first (Test lists the provider's models)")
    block: dict[str, Any] = {"label": e["label"], "kind": e["kind"],
                             "base_url": str(base_url or e["base_url"]).strip(), "model": model}
    if e.get("api_key_env"):
        block["api_key_env"] = e["api_key_env"]
    if e.get("api_key_optional"):
        block["api_key_optional"] = True
    if e.get("max_tokens_param"):
        block["max_tokens_param"] = e["max_tokens_param"]
    if e.get("reasoning_efforts"):
        block["reasoning_efforts"] = list(e["reasoning_efforts"])
    block.update(e.get("extra") or {})
    return block
