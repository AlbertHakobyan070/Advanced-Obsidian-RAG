"""retrieval.rerank_pool: how many fused candidates, best first, reach the reranker.

The cut happens before the rerank, so a capped call scores fewer pairs; it never
drops below the call's top_k; per call beats preset beats config; and every
decompose branch is cut the same way. Offline: a stub retriever returning 50 ranked
docs and a reranker that records what it was sent; nothing is loaded.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import RAGPipeline
from src.retrieval.reranker import Reranker
from src.retrieval.retriever import RetrievedDoc
from src.utils.config_loader import Config

ROOT = Path(__file__).resolve().parents[1]


class _Reranker:
    mode = "cross_encoder"
    instruction = None
    max_length = 512
    model_name = "stub"

    def __init__(self):
        self.sent = []          # (question, ids sent, top_k), one per rerank call

    def rerank(self, question, docs, top_k=None, mode=None, instruction=None):
        self.sent.append((question, [d.id for d in docs], top_k))
        return docs[:top_k]

    @staticmethod
    def scoring_query(query, mode, instruction=None):
        return query


class _Hyde:
    @staticmethod
    def expand_with_info(question, enabled=None):
        return question, "off"

    @staticmethod
    def code_intent_signal(question):
        return None


class _Retriever:
    dense_top_k = sparse_top_k = 20
    omnisearch = None
    hype_enabled = False
    lane_weights: dict = {}
    metadata_boost = False
    rrf_k = 60

    def retrieve(self, query, **kwargs):
        """50 docs in fused order, each id tagged with the text it was retrieved for."""
        return [RetrievedDoc(id=f"{query}-{i}", text="t", metadata={"source_file": f"{query}-{i}.md"})
                for i in range(50)]


def _pipeline(**kw):
    rr = _Reranker()
    kw.setdefault("rerank_top_k", 5)
    return RAGPipeline(retriever=_Retriever(), reranker=rr, hyde=_Hyde(), generator=None, **kw), rr


def _first(q, n):
    return [f"{q}-{i}" for i in range(n)]


def test_default_reranks_the_first_40_and_zero_scores_the_whole_pool():
    rag, rr = _pipeline()                   # the shipped default, selected on the dev split
    _, info = rag.search("q")
    assert [ids for _, ids, _ in rr.sent] == [_first("q", 40)]
    assert info["rerank_pool"] == 40
    rag, rr = _pipeline(rerank_pool=0)
    _, info = rag.search("q")
    assert [ids for _, ids, _ in rr.sent] == [_first("q", 50)]
    assert info["rerank_pool"] == 0


def test_cap_sends_only_the_first_n_in_fused_order():
    rag, rr = _pipeline()
    top, _ = rag.search("q", rerank_pool=20)
    assert [ids for _, ids, _ in rr.sent] == [_first("q", 20)]
    assert [d.id for d in top] == _first("q", 5)


def test_call_beats_preset_beats_config():
    rag, rr = _pipeline(rerank_pool=30, presets={"p": {"rerank_pool": 25}, "all": {"rerank_pool": 0}})
    rag.search("q", preset="p", rerank_pool=20)
    rag.search("q", preset="p")
    rag.search("q")
    rag.search("q", preset="all")           # a preset's 0 lifts the configured cap too
    assert [len(ids) for _, ids, _ in rr.sent] == [20, 25, 30, 50]


def test_zero_per_call_lifts_a_configured_cap():
    rag, rr = _pipeline(rerank_pool=20)
    _, info = rag.search("q", rerank_pool=0)
    assert [len(ids) for _, ids, _ in rr.sent] == [50] and info["rerank_pool"] == 0


def test_cap_never_drops_below_top_k():
    rag, rr = _pipeline()
    top, info = rag.search("q", rerank_pool=5, top_k=10)
    assert [ids for _, ids, _ in rr.sent] == [_first("q", 10)]
    assert info["rerank_pool"] == 10 and len(top) == 10


def test_cap_applies_to_each_decompose_branch():
    rag, rr = _pipeline(decomposer=SimpleNamespace(enabled=False, split=lambda q: ["a", "b"]))
    _, info = rag.search("q", decompose=True, rerank_pool=12)
    assert rr.sent == [(q, _first(q, 12), 12) for q in ("q", "a", "b")]
    assert info["decompose"]["branch_pools"] == [50, 50, 50]      # the fused pools, as before
    assert info["reranked"] == [12, 12, 12]


def test_echo_reports_cap_and_pairs_scored():
    rag, _ = _pipeline(rerank_pool=0)       # uncapped config, so the bare search scores all 50
    _, info = rag.search("q", rerank_pool=20)
    assert info["rerank_pool"] == 20 and info["reranked"] == [20] and info["candidates"] == 50
    _, info = rag.search("q")
    assert info["rerank_pool"] == 0 and info["reranked"] == [50] and info["candidates"] == 50
    _, info = rag.search("q", rerank_pool=20, rerank="none")
    assert info["reranked"] == [0]          # none scores nothing: it only cuts the fused order


def test_rerank_none_in_any_case_scores_no_pairs_in_any_branch():
    rag, _ = _pipeline(decomposer=SimpleNamespace(enabled=False, split=lambda q: ["a", "b"]))
    _, info = rag.search("q", decompose=True, rerank="NONE", rerank_pool=12)
    assert info["reranked"] == [0, 0, 0]    # one per branch; the Reranker lowercases the mode too


def test_query_forwards_rerank_pool_to_search():
    rag, rr = _pipeline()
    rag.generator = SimpleNamespace(generate=lambda q, docs, max_tokens=None: SimpleNamespace())
    rag.query("q", rerank_pool=20)
    assert [ids for _, ids, _ in rr.sent] == [_first("q", 20)]


def test_negative_config_value_raises():
    for bad in (-1, 2.5, "20", True, None):
        with pytest.raises(ValueError, match="retrieval.rerank_pool"):
            _pipeline(rerank_pool=bad)


def test_top_k_below_one_is_refused_not_read_as_the_default():
    """REGRESSION: `top_k or ... or self.rerank_top_k` read an explicit 0 as unset and
    returned the default. HTTP refuses it (ge=1); a CLI, MCP or Python caller did not."""
    rag, rr = _pipeline()
    for bad in (0, -1):
        with pytest.raises(ValueError, match=f"top_k must be >= 1, got {bad}"):
            rag.search("q", top_k=bad)
    assert rr.sent == []
    rag, rr = _pipeline(presets={"p": {"rerank_top_k": 0}})       # a preset's 0 too
    with pytest.raises(ValueError, match="top_k must be >= 1, got 0"):
        rag.search("q", preset="p")
    assert rr.sent == []


class _EmptyRetriever(_Retriever):
    def retrieve(self, query, **kwargs):
        return []


def test_an_empty_pool_under_a_cap_or_a_branch_still_returns_nothing():
    """A per-file cap and a decompose branch rerank the whole pool, len(pool), which is 0
    when retrieval found nothing: that must stay an empty answer now that the reranker
    refuses a top_k below 1. With the real reranker, which is the one that refuses."""
    rag = RAGPipeline(retriever=_EmptyRetriever(), reranker=Reranker(model_name="x", mode="none"),
                      hyde=_Hyde(), generator=None, rerank_top_k=5,
                      decomposer=SimpleNamespace(enabled=False, split=lambda q: ["a", "b"]))
    assert rag.search("q", max_per_file=2)[0] == []
    assert rag.search("q", decompose=True)[0] == []


def _stub_the_heavy_builders(monkeypatch):
    """As in tests/test_relevance_gate.py: stand-ins for the embedder, the LLM client,
    the retriever (no bm25 file, so no provenance check) and the rest; the reranker,
    gate and context lanes are real, and so is the config read."""
    import src.pipeline as P
    stand_in = SimpleNamespace(from_config=lambda *args, **kwargs: SimpleNamespace())
    for name in ("Embedder", "LLMClient", "HyDE", "Generator", "GraphExpander"):
        monkeypatch.setattr(P, name, stand_in)
    monkeypatch.setattr(P, "HybridRetriever", SimpleNamespace(
        from_config=lambda *a, **k: SimpleNamespace(bm25_index=ROOT / "no-such-bm25.pkl")))
    monkeypatch.setattr(P, "configure_logging", lambda **kwargs: None)


def _built(data):
    return RAGPipeline.from_config(Config(data, ROOT))


def test_the_build_reads_the_key_and_refuses_a_bad_value(monkeypatch):
    _stub_the_heavy_builders(monkeypatch)
    assert _built({}).rerank_pool == 40                         # no key: behaves as shipped
    assert _built({"retrieval": {"rerank_pool": 20}}).rerank_pool == 20
    for bad in (-1, "20", 2.5, True, None):
        with pytest.raises(ValueError, match=r"retrieval\.rerank_pool"):
            _built({"retrieval": {"rerank_pool": bad}})


def test_a_bad_preset_value_fails_the_build_and_a_bad_call_value_the_call():
    with pytest.raises(ValueError, match=r"^retrieval\.presets\.p\.rerank_pool must"):
        _pipeline(presets={"p": {"rerank_pool": -3}})
    rag, rr = _pipeline(presets={"p": {"rerank_pool": 25}})
    with pytest.raises(ValueError, match=r"^rerank_pool must"):
        rag.search("q", preset="p", rerank_pool=-1)
    assert rr.sent == []


def test_presets_that_are_not_a_mapping_fail_the_build_naming_the_key():
    for bad in (["code", "synthesis"], "code"):
        with pytest.raises(ValueError, match=r"^retrieval\.presets must be a mapping of preset name -> overrides"):
            _pipeline(presets=bad)


def test_search_info_names_the_reranker_that_ran():
    """The bench's per-row `reranker` field reads these two keys of the real search info."""
    rag, rr = _pipeline()
    rr.backend, rr.max_length = "onnx", 256
    _, info = rag.search("q")
    assert (info["reranker_backend"], info["reranker_max_length"]) == ("onnx", 256)
