"""The code's fallback for a config key equals the value the configs ship.

A config without the key (every install from before it existed; the public repo
ships no config.yaml) must behave as shipped, so each row's default is both what
the code falls back on and what both config files carry. Later tasks append rows.
"""
from pathlib import Path

import pytest
import yaml

from src.generation.generator import Generator
from src.profiles import DEFAULT_PROFILES
from src.utils.config_loader import Config

ROOT = Path(__file__).resolve().parents[1]

# (dotted key, the code's fallback when the key is missing)
DEFAULTS = [
    ("retrieval.rerank_pool", 40),
    ("retrieval.cross_encoder_backend", "torch"),
    ("retrieval.cross_encoder_onnx_file", "onnx/model_quint8_avx2.onnx"),
    ("generation.verify_citations", False),
    ("generation.audit_mode", None),
    ("generation.audit.min_coverage", 0.5),
    ("retrieval.warm_on_boot", False),
    ("generation.audit.timeout_s", 45),
    ("profiles", DEFAULT_PROFILES),
    ("mcp.codemode.enabled", False),
    ("mcp.codemode.timeout_s", 45),
    ("mcp.codemode.memory_mb", 256),
    ("mcp.codemode.disk_mb", 64),
    ("mcp.codemode.max_output_chars", 20000),
    ("mcp.codemode.max_script_chars", 20000),
    ("mcp.codemode.max_calls", 40),
    ("mcp.codemode.allow", ["POST /search", "POST /evidence_pack", "POST /graph/expand",
                            "GET /chunks/{chunk_id}", "GET /outline", "GET /outline/{source}",
                            "GET /stats", "GET /health", "GET /api/documents", "GET /api/vault/search"]),
    ("retrieval.rerank_top_k", 7),
]

# (dotted key, what config.example.yaml ships) for keys whose code fallback does NOT yet
# equal the shipped value, so they cannot be DEFAULTS rows: pinned so the example cannot
# drift unnoticed while the owner decides which side moves. Only the example is read:
# config.yaml ships generated_mode route on the dev machine.
#   graph.enabled             graph_expand.py and graph_twin.py fall back to True
#   retrieval.metadata_boost  HybridRetriever (init and from_config) falls back to True
#   retrieval.scope_lanes     RAGPipeline (init and from_config) falls back to True
#   generation.max_tokens     LLMClient.from_config falls back to 1500
#   retrieval.generated_mode  RAGPipeline.from_config falls back to drop, RAGPipeline()
#                             and retrieve() to off
EXAMPLE_PINS = [
    ("graph.enabled", False),
    ("retrieval.metadata_boost", False),
    ("retrieval.scope_lanes", False),
    ("generation.max_tokens", 2500),
    ("retrieval.generated_mode", "drop"),
]

_MISSING = object()


@pytest.mark.parametrize("name", ["config.example.yaml", "config.yaml"])
def test_code_defaults_equal_shipped_config(name):
    if not (ROOT / name).is_file():
        pytest.skip(f"no {name} in this checkout")
    # Parsed directly: load_config would also load .env and configure the taxonomy.
    cfg = Config(yaml.safe_load((ROOT / name).read_text(encoding="utf-8")) or {}, ROOT)
    for key, default in DEFAULTS:
        got = cfg.get(key, _MISSING)
        # type too: YAML false would equal a default of 0
        assert (type(got), got) == (type(default), default), f"{name}: {key} = {got!r}, want {default!r}"


def test_the_example_config_ships_the_pinned_values():
    cfg = Config(yaml.safe_load((ROOT / "config.example.yaml").read_text(encoding="utf-8")) or {}, ROOT)
    for key, value in EXAMPLE_PINS:
        got = cfg.get(key, _MISSING)
        assert (type(got), got) == (type(value), value), \
            f"config.example.yaml: {key} = {got!r}, pinned {value!r}"


def test_the_reranker_falls_back_to_the_shipped_rerank_top_k():
    """REGRESSION: Reranker.from_config fell back to 5 while the pipeline and both configs
    say 7. No change at runtime (the pipeline passes its own k), but a direct caller of
    rerank() got 5. The pipeline's own default is read against the row too."""
    import inspect

    from src.pipeline import RAGPipeline
    from src.retrieval.reranker import Reranker
    want = dict(DEFAULTS)["retrieval.rerank_top_k"]
    assert Reranker(model_name="x").top_k == want
    assert Reranker.from_config(Config({}, ROOT)).top_k == want
    assert inspect.signature(RAGPipeline.__init__).parameters["rerank_top_k"].default == want


def test_the_pipeline_falls_back_to_the_shipped_rerank_pool(monkeypatch):
    """Both code fallbacks against the row: RAGPipeline's own default, and from_config's with
    no key. The embedder, LLM client, retriever, HyDE, generator and graph are stand-ins, as in
    tests/test_rerank_pool.py, so no model or index is loaded."""
    import inspect
    from types import SimpleNamespace

    import src.pipeline as P
    want = dict(DEFAULTS)["retrieval.rerank_pool"]
    assert inspect.signature(P.RAGPipeline.__init__).parameters["rerank_pool"].default == want
    stand_in = SimpleNamespace(from_config=lambda *args, **kwargs: SimpleNamespace())
    for name in ("Embedder", "LLMClient", "HyDE", "Generator", "GraphExpander"):
        monkeypatch.setattr(P, name, stand_in)
    monkeypatch.setattr(P, "HybridRetriever", SimpleNamespace(
        from_config=lambda *a, **k: SimpleNamespace(bm25_index=ROOT / "no-such-bm25.pkl")))
    monkeypatch.setattr(P, "configure_logging", lambda **kwargs: None)
    assert P.RAGPipeline.from_config(Config({}, ROOT)).rerank_pool == want


def test_generator_falls_back_to_the_shipped_min_coverage():
    """The fallback inside the code itself, read against the DEFAULTS row: no config file."""
    want = dict(DEFAULTS)["generation.audit.min_coverage"]
    llm = object()                      # never called: building a Generator makes no LLM call
    assert Generator(llm).audit_min_coverage == want
    assert Generator.from_config(Config({}, ROOT), llm).audit_min_coverage == want


def test_generator_falls_back_to_the_shipped_audit_timeout():
    want = dict(DEFAULTS)["generation.audit.timeout_s"]
    llm = object()                      # never called
    assert Generator(llm).audit_timeout_s == want
    assert Generator.from_config(Config({}, ROOT), llm).audit_timeout_s == want
