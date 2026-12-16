"""Reranker switch tests (session 16).

Run:  python -m pytest tests/ -q

Covers the config surface for swapping the cross-encoder (model / max_length /
device). Deliberately loads NO model: bge-reranker-v2-m3 is 2.2 GB and ~145s to
load on CPU, so anything that touches a real model belongs in a benchmark, not
the test suite. The lexical and none modes are exercised for real, since they
need no model at all.
"""
import sys
import threading
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from src.retrieval.reranker import (
    KNOWN_RERANKERS,
    Reranker,
    RerankerExecutionError,
)
from src.retrieval.retriever import RetrievedDoc
from src.utils.config_loader import Config

ROOT = Path(__file__).resolve().parents[1]


def cfg_of(data):
    return Config(data, ROOT)


def docs(*texts):
    return [RetrievedDoc(id=f"d{i}", text=t, metadata={})
            for i, t in enumerate(texts)]


def test_defaults_match_the_shipped_config():
    r = Reranker.from_config(cfg_of({}))
    assert r.model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert r.max_length == 512
    assert r.device is None          # auto
    assert r.mode == "cross_encoder"


def test_switching_model_and_length_from_config():
    r = Reranker.from_config(cfg_of({"retrieval": {
        "cross_encoder_model": "BAAI/bge-reranker-v2-m3",
        "cross_encoder_max_length": 1024,
    }}))
    assert r.model_name == "BAAI/bge-reranker-v2-m3"
    assert r.max_length == 1024


@pytest.mark.parametrize("given,expected", [
    ("auto", None), ("AUTO", None), ("", None), (None, None),
    ("cpu", "cpu"), ("cuda", "cuda"), ("cuda:1", "cuda:1"), ("  CUDA:0 ", "cuda:0"),
])
def test_device_normalisation(given, expected):
    """'auto' must become None so sentence-transformers picks for itself."""
    r = Reranker.from_config(cfg_of({"retrieval": {"cross_encoder_device": given}}))
    assert r.device == expected


def test_known_rerankers_are_well_formed():
    """The console renders this dict; a missing label would show blank rows."""
    assert "cross-encoder/ms-marco-MiniLM-L-6-v2" in KNOWN_RERANKERS
    assert "BAAI/bge-reranker-v2-m3" in KNOWN_RERANKERS
    for model_id, spec in KNOWN_RERANKERS.items():
        assert spec.get("label"), f"{model_id} has no label"
        assert isinstance(spec.get("max_length"), int)
        assert isinstance(spec.get("context_length"), int)
        assert 0 < spec["max_length"] <= spec["context_length"]


def test_bge_base_rejects_length_above_its_context():
    valid = Reranker(model_name="BAAI/bge-reranker-base", max_length=512)
    assert valid.max_length == 512

    with pytest.raises(ValueError, match=(
        r"cross_encoder_max_length=1024 exceeds "
        r"'BAAI/bge-reranker-base'.*512-token context limit"
    )):
        Reranker(model_name="BAAI/bge-reranker-base", max_length=1024)


def test_bge_v2_m3_allows_its_longer_context():
    valid = Reranker(model_name="BAAI/bge-reranker-v2-m3", max_length=8192)
    assert valid.max_length == 8192

    with pytest.raises(ValueError, match="8192-token context limit"):
        Reranker(model_name="BAAI/bge-reranker-v2-m3", max_length=8193)


def test_bad_mode_is_rejected():
    with pytest.raises(ValueError, match="rerank mode"):
        Reranker(model_name="x", mode="turbo")


@pytest.mark.parametrize("typo", ["cross-encoder", "crossencoder", "turbo"])
def test_a_mistyped_configured_mode_is_refused_not_switched_off(typo):
    with pytest.raises(ValueError, match="retrieval.rerank_mode.*" + typo):
        Reranker.from_config(cfg_of({"retrieval": {"rerank_mode": typo}}))


# False and None are how YAML reads an unquoted `off` and `null`.
@pytest.mark.parametrize("off", ["none", "off", False, None])
def test_the_spellings_of_off_still_mean_none(off):
    assert Reranker.from_config(cfg_of({"retrieval": {"rerank_mode": off}})).mode == "none"


def test_lexical_and_none_modes_need_no_model():
    """Swapping in a 2.2 GB model must not make these paths load anything."""
    d = docs("gradient clipping rescales the gradient norm",
             "a completely unrelated sentence about harpsichords",
             "clipping the gradient prevents exploding gradients")
    r = Reranker(model_name="BAAI/bge-reranker-v2-m3", mode="lexical", top_k=2)
    out = r.rerank("gradient clipping", d)
    assert len(out) == 2
    assert "clipping" in out[0].text
    assert r._model is None                      # nothing was loaded

    r2 = Reranker(model_name="BAAI/bge-reranker-v2-m3", mode="none", top_k=2)
    assert [x.id for x in r2.rerank("q", d)] == ["d0", "d1"]   # fused order kept
    assert r2._model is None


class FakeResp:
    def __init__(self, payload, status=200):
        self._p, self.status_code = payload, status

    def json(self):
        return self._p

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_http_mode_scores_from_the_endpoint(monkeypatch):
    """The GPU lane: a reranker served out-of-process via /v1/rerank."""
    import httpx
    sent = {}

    def fake_post(url, json=None, timeout=None):
        sent["url"], sent["json"] = url, json
        # deliberately out of order + not index-sorted, like llama.cpp
        return FakeResp({"results": [
            {"index": 2, "relevance_score": 0.9},
            {"index": 0, "relevance_score": 0.1},
            {"index": 1, "relevance_score": 0.5},
        ]})

    monkeypatch.setattr(httpx, "post", fake_post)
    r = Reranker(model_name="bge-reranker-v2-m3", mode="http", top_k=2,
                 http_url="http://127.0.0.1:8101/v1", http_model="bge")
    out = r.rerank("q", docs("alpha", "beta", "gamma"))
    assert sent["url"] == "http://127.0.0.1:8101/v1/rerank"
    assert sent["json"]["model"] == "bge"
    assert sent["json"]["documents"] == ["alpha", "beta", "gamma"]
    assert [d.text for d in out] == ["gamma", "beta"]      # 0.9, 0.5
    assert out[0].rerank_score == 0.9
    assert r._model is None                                # nothing local loaded


def test_http_mode_without_a_url_fails_loudly():
    r = Reranker(model_name="x", mode="http")
    with pytest.raises(ValueError, match="rerank_http.base_url"):
        r.rerank("q", docs("a", "b"))


def test_http_mode_rejects_a_partial_scoring(monkeypatch):
    """A reranker that scores only some documents must not silently pass.

    llama.cpp has had rerank bugs (ggml-org/llama.cpp#16407); half-scored
    results would otherwise reorder on garbage while the log said 'reranked'.
    """
    import httpx
    monkeypatch.setattr(httpx, "post", lambda *a, **k: FakeResp(
        {"results": [{"index": 0, "relevance_score": 0.7}]}))
    r = Reranker(model_name="x", mode="http", http_url="http://h/v1")
    with pytest.raises(
        RerankerExecutionError, match="did not score every document"
    ):
        r.rerank("q", docs("a", "b", "c"))


def test_http_mode_rejects_a_malformed_response(monkeypatch):
    import httpx
    monkeypatch.setattr(httpx, "post", lambda *a, **k: FakeResp({"data": []}))
    r = Reranker(model_name="x", mode="http", http_url="http://h/v1")
    with pytest.raises(
        RerankerExecutionError, match="unexpected /rerank response"
    ):
        r.rerank("q", docs("a"))


def test_http_config_resolves():
    r = Reranker.from_config(cfg_of({"retrieval": {
        "rerank_mode": "http",
        "rerank_http": {"base_url": "http://127.0.0.1:8101/v1/",
                        "model": "bge-reranker-v2-m3", "timeout": 90},
    }}))
    assert r.mode == "http"
    assert r.http_url == "http://127.0.0.1:8101/v1"      # trailing / stripped
    assert r.http_model == "bge-reranker-v2-m3"
    assert r.http_timeout == 90


def test_per_call_mode_override_still_works():
    d = docs("alpha beta", "beta gamma")
    r = Reranker(model_name="BAAI/bge-reranker-v2-m3", mode="cross_encoder")
    r.rerank("beta", d, mode="lexical")          # must not load the big model
    assert r._model is None


def test_cross_encoder_predict_failure_has_a_clear_typed_error():
    class BrokenModel:
        def predict(self, pairs):
            assert len(pairs) == 2
            raise RuntimeError("index 514 is out of bounds")

    r = Reranker(model_name="BAAI/bge-reranker-base", max_length=512)
    r._model = BrokenModel()

    with pytest.raises(RerankerExecutionError, match=(
        r"BAAI/bge-reranker-base.*2 candidate\(s\).*max_length=512.*"
        r"index 514 is out of bounds"
    )) as exc:
        r.rerank("docker detached mode", docs("first", "second"))

    assert isinstance(exc.value.__cause__, RuntimeError)


def test_cross_encoder_load_failure_has_the_same_typed_error(monkeypatch):
    reranker = Reranker(
        model_name="BAAI/bge-reranker-base",
        max_length=512,
    )

    def fail_to_load():
        raise OSError("model cache is unavailable")

    monkeypatch.setattr(reranker, "_get_model", fail_to_load)

    with pytest.raises(
        RerankerExecutionError,
        match=r"failed while loading or scoring.*model cache is unavailable",
    ) as exc:
        reranker.rerank("question", docs("candidate"))

    assert isinstance(exc.value.__cause__, OSError)


class _SpyLock:
    """A real Lock that sets `second` when a second caller arrives at it, before it waits.
    (A copy of tests/test_lane_selection.py's: private test helpers are not imported
    across files.)"""

    def __init__(self, second):
        self._lock, self._arrivals, self._second = threading.Lock(), 0, second

    def __enter__(self):
        self._arrivals += 1
        if self._arrivals == 2:
            self._second.set()
        return self._lock.__enter__()

    def __exit__(self, *exc):
        return self._lock.__exit__(*exc)


def test_two_first_requests_load_the_cross_encoder_once(monkeypatch):
    """:8051 runs requests on a thread pool: the second first request queues behind
    the load instead of loading the model again. Deterministic: the first load blocks
    until the second request has either started a load of its own (the race) or
    queued at the lock."""
    first, second, release = threading.Event(), threading.Event(), threading.Event()
    built = []

    class SlowCrossEncoder:
        def __init__(self, name, **kwargs):
            built.append(name)
            (first if len(built) == 1 else second).set()
            release.wait(30)

    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = SlowCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    r = Reranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    r._model_lock = _SpyLock(second)
    got = []
    a = threading.Thread(target=lambda: got.append(r._get_model()), daemon=True)
    a.start()
    assert first.wait(30), "the first load never started"
    b = threading.Thread(target=lambda: got.append(r._get_model()), daemon=True)
    b.start()
    assert second.wait(30), "the second request neither loaded nor queued at the lock"
    release.set()
    a.join(30)
    b.join(30)
    assert len(built) == 1 and len(got) == 2 and got[0] is got[1]


@pytest.mark.parametrize("bad", [0, -1])
def test_an_explicit_top_k_below_one_is_refused_not_read_as_the_default(bad):
    """REGRESSION: `top_k or self.top_k` turned an explicit 0 into the default 7 (and -1
    sliced off the last doc). HTTP refuses both (ge=1); a CLI, MCP or Python caller
    reaches this."""
    r = Reranker(model_name="x", mode="none", top_k=7)
    with pytest.raises(ValueError, match=f"top_k must be >= 1, got {bad}"):
        r.rerank("q", docs("a", "b"), top_k=bad)
    assert [d.id for d in r.rerank("q", docs("a", "b"))] == ["d0", "d1"]   # None: the default


def test_management_settings_reject_known_model_context_overflow(
        management_module):
    management = management_module

    response = management.settings_update(management.SettingsIn(changes={
        "retrieval.cross_encoder_model": "BAAI/bge-reranker-base",
        "retrieval.cross_encoder_max_length": "1024",
    }))

    assert response.status_code == 400
    assert b"512-token context limit" in response.body


# ---------------------------------------------------- preflight (/api/rerank/check)

def test_cache_probe_finds_a_model_in_the_sentence_transformers_root(
        tmp_path, monkeypatch, management_module):
    """The probe must look where the model is ACTUALLY loaded from.

    sentence-transformers honours SENTENCE_TRANSFORMERS_HOME over HF_HOME, and
    HF_HUB_CACHE can be set machine-wide to a third place. Probing only the
    hub's idea of the cache reported a present model as missing — which told the
    operator to expect a long download that was not going to happen.
    """
    st_root = tmp_path / "st"
    snap = st_root / "models--cross-encoder--tiny" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(b"weights")

    monkeypatch.setenv("SENTENCE_TRANSFORMERS_HOME", str(st_root))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty-hub"))

    cached, where = management_module._model_is_cached("cross-encoder/tiny")
    assert cached is True
    assert str(snap) == where


def test_cache_probe_rejects_a_metadata_only_directory(
        tmp_path, monkeypatch, management_module):
    """A snapshot with no weights file is a failed download, not a cached model."""
    st_root = tmp_path / "st"
    snap = st_root / "models--cross-encoder--tiny" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setenv("SENTENCE_TRANSFORMERS_HOME", str(st_root))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty-hub"))

    cached, _ = management_module._model_is_cached("cross-encoder/tiny")
    assert cached is False


def test_preflight_reports_a_cached_model_as_usable_offline(
        tmp_path, monkeypatch, management_module):
    """Cached beats unreachable: a model already on disk needs no hub at all."""
    st_root = tmp_path / "st"
    snap = st_root / "models--cross-encoder--ms-marco-MiniLM-L-6-v2" / "snapshots" / "s1"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(b"weights")
    monkeypatch.setenv("SENTENCE_TRANSFORMERS_HOME", str(st_root))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty-hub"))

    # Simulate no network: model_info raises for every id.
    import huggingface_hub
    def boom(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(huggingface_hub, "model_info", boom)

    out = management_module.rerank_check(management_module.RerankCheckIn(
        model="cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512))
    assert out["cached"] is True
    assert out["reachable"] is False
    assert out["usable"] is True          # it is on disk; the hub is irrelevant
    assert not any("would fail to build" in w for w in out["warnings"])


def test_preflight_still_flags_an_over_long_max_length(
        tmp_path, monkeypatch, management_module):
    """The context-limit guard is the one check that needs no network or disk."""
    monkeypatch.setenv("SENTENCE_TRANSFORMERS_HOME", str(tmp_path / "nope"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "nope-hub"))
    out = management_module.rerank_check(management_module.RerankCheckIn(
        model="BAAI/bge-reranker-base", max_length=8192))
    assert any("512-token limit" in w for w in out["warnings"])


# ------------------------------------------------ rerank instruction routing

from src.retrieval.reranker import INSTRUCTION_FORMATS, Reranker


def _rr(**kw):
    return Reranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", **kw)


def test_instruction_is_joined_for_the_modes_that_can_use_it():
    rr = _rr(instruction="prefer worked procedures")
    for mode in ("cross_encoder", "http"):
        out = rr.scoring_query("how do I rotate keys", mode)
        assert out == "prefer worked procedures\nhow do I rotate keys"


def test_instruction_is_ignored_by_lexical_and_none():
    """Lexical scoring is query-term coverage. Folding a sentence of
    instruction into the term set would dilute every real query term, so the
    instruction must not reach it — and the caller must be able to see that."""
    rr = _rr(instruction="prefer worked procedures")
    for mode in ("lexical", "none"):
        assert rr.scoring_query("how do I rotate keys", mode) == "how do I rotate keys"


def test_lexical_ignore_is_warned_once_not_silent(caplog):
    rr = _rr(instruction="prefer primary sources")
    with caplog.at_level("WARNING"):
        rr.scoring_query("q", "lexical")
        rr.scoring_query("q", "lexical")
    assert sum("rerank instruction ignored" in r.message for r in caplog.records) == 1


def test_instruct_format_uses_the_labelled_template():
    rr = _rr(instruction="rank by recency", instruction_format="instruct")
    assert rr.scoring_query("q", "cross_encoder") == "<Instruct>: rank by recency\n<Query>: q"


def test_per_call_instruction_overrides_the_configured_one():
    rr = _rr(instruction="configured criterion")
    assert rr.scoring_query("q", "cross_encoder", "call criterion") == "call criterion\nq"


def test_empty_string_disables_a_configured_instruction_for_one_call():
    """"" is a real value, not "unset" — it is how a caller opts out per call."""
    rr = _rr(instruction="configured criterion")
    assert rr.scoring_query("q", "cross_encoder", "") == "q"


def test_no_instruction_leaves_the_query_untouched():
    rr = _rr()
    assert rr.scoring_query("q", "cross_encoder") == "q"


def test_unknown_instruction_format_is_refused_at_construction():
    with pytest.raises(ValueError, match="rerank_instruction_format"):
        _rr(instruction_format="freestyle")


def test_every_declared_format_renders_both_placeholders():
    for name, tmpl in INSTRUCTION_FORMATS.items():
        out = tmpl.format(instruction="I", query="Q")
        assert "I" in out and "Q" in out, name


def test_instruction_reaches_the_scored_pairs_not_the_retrieval(monkeypatch):
    """The criterion must change what the RERANKER sees and nothing else."""
    from src.retrieval.retriever import RetrievedDoc
    rr = _rr(instruction="prefer runnable examples")
    docs = [RetrievedDoc(id="a", text="alpha", metadata={}, score=1.0),
            RetrievedDoc(id="b", text="beta", metadata={}, score=0.5)]
    seen = {}

    class _Model:
        @staticmethod
        def predict(pairs):
            seen["pairs"] = pairs
            return [0.1, 0.9]

    monkeypatch.setattr(rr, "_get_model", lambda: _Model())
    out = rr.rerank("how do I parse dates", docs, top_k=2)
    assert [q for q, _ in seen["pairs"]] == ["prefer runnable examples\nhow do I parse dates"] * 2
    assert [d.text for d, in [(d,) for d in out]] == ["beta", "alpha"]
