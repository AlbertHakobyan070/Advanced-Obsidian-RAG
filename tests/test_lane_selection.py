"""Per-call lane selection (`lanes`) and the metadata-boost override.

Fully offline: the retriever's lane searches are stubbed, so no index, model or
Chroma client is built.

`lanes` has to RESTRICT and never force. A lane outside the list must not run
at all (an ablation that merely down-weighted it would still be measuring it),
and a conditional lane (code, scope, omnisearch, hype) still needs its own
trigger. An unknown name is an ERROR: a typo that silently ran every lane would
make an ablation measure the full pipeline and call it a baseline.
"""
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

import src.retrieval.retriever as R
from src.embeddings.embedder import BM25Index, _tokenize
from src.embeddings.sidecar import EmbeddingMismatchError
from src.pipeline import RAGPipeline
from src.retrieval.retriever import LANES, HybridRetriever, RetrievedDoc
from src.retrieval.route import RoutePointers
from src.utils.provenance import ProvenanceRule
from src.utils.timing import StageTrace


# (copies of tests/test_lane_weights.py's helper: private test helpers are not
# imported across files)
def _retriever():
    r = HybridRetriever.__new__(HybridRetriever)
    r.embedder = None
    r.rrf_k = 60
    r.dense_top_k = r.sparse_top_k = 20
    r.metadata_boost = False
    r.code_file_types = ["py"]
    r.omnisearch = None
    r.hype_enabled = False
    r.hype_top_k = 15
    r.lane_weights = {}
    return r


def _stub_counting(r, monkeypatch, dense, sparse):
    calls = {"dense": 0, "sparse": 0, "embed": 0}
    rows = lambda ids: [(i, f"text {i}", {"file_type": "note"}) for i in ids]

    def dense_search(qvec, k, where=None):
        calls["dense"] += 1
        return rows(dense)

    def sparse_search(q, k, predicate=None):
        calls["sparse"] += 1
        return rows(sparse)

    def embed(t):
        calls["embed"] += 1
        return [0.0]

    monkeypatch.setattr(r, "_dense_search", dense_search)
    monkeypatch.setattr(r, "_sparse_search", sparse_search)
    monkeypatch.setattr(r, "embedder", type("E", (), {"embed_query": staticmethod(embed)})())
    return calls


# ---- the retriever ----

def test_sparse_only_runs_no_dense_and_no_embedding(monkeypatch):
    r = _retriever()
    calls = _stub_counting(r, monkeypatch, dense=["a"], sparse=["c", "b"])
    out = r.retrieve("q", lanes=["sparse"])
    assert [d.id for d in out] == ["c", "b"]
    assert calls == {"dense": 0, "sparse": 1, "embed": 0}


def test_none_keeps_both_always_on_lanes(monkeypatch):
    r = _retriever()
    calls = _stub_counting(r, monkeypatch, dense=["a"], sparse=["b"])
    r.retrieve("q")
    assert calls["dense"] == 1 and calls["sparse"] == 1


def test_lanes_never_force_a_conditional_lane(monkeypatch):
    r = _retriever()
    calls = _stub_counting(r, monkeypatch, dense=["a"], sparse=["b"])
    out = r.retrieve("q", lanes=["dense_code"])        # no boost_code
    assert out == [] and calls == {"dense": 0, "sparse": 0, "embed": 0}


class _RecordingStore:
    """Chroma's query in row order, recording each where. Every row matches: under off
    and drop no router where may be sent at all."""

    def __init__(self, rows):
        self.rows, self.wheres = rows, []

    def query(self, query_embeddings, n_results, include, where=None, ids=None):
        self.wheres.append(where)
        hit = [r for r in self.rows if ids is None or r[0] in ids][:n_results]
        return {"ids": [[i for i, _, _ in hit]], "documents": [[t for _, t, _ in hit]],
                "metadatas": [[m for _, _, m in hit]]}

    def get(self, ids, include):          # a span's stored vectors (route only)
        return {"ids": list(ids), "embeddings": [[1.0, 0.0] for _ in ids]}


def _routable():
    """A real retriever that could route: a route block and a sidecar in which the
    generated map g1 cites b.pdf, the page only routing brings in."""
    rows = [("g1", "prompt caching map", {"source_file": "Maps/m.canvas", "file_type": "canvas",
                                          "provenance": "generated"}),
            ("n1", "prompt caching notes", {"source_file": "notes/n.md", "file_type": "note",
                                            "provenance": "authored"}),
            ("b-p60", "the prefix is reused", {"source_file": "Books/b.pdf", "file_type": "pdf",
                                               "provenance": "source", "page_start": 60, "page_end": 60})]
    r = HybridRetriever(
        embedder=SimpleNamespace(embed_query=lambda t: [1.0, 0.0]), chroma_dir=Path("unused"),
        bm25_index=Path("unused"), collection_name="unused", dense_top_k=1, sparse_top_k=1,
        metadata_boost=False, provenance_rule=ProvenanceRule(generated_paths=("maps",)),
        route={"router_k": 5, "per_target": 3, "max_targets": 8, "max_new": 10},
        route_pointers=RoutePointers({"pointers": {"g1": [
            {"source_file": "Books/b.pdf", "page_start": 59, "page_end": 63}]}}))
    r._bm25_payload = {"bm25": BM25Index([_tokenize(t) for _, t, _ in rows]),
                       "ids": [i for i, _, _ in rows], "documents": [t for _, t, _ in rows],
                       "metadatas": [m for _, _, m in rows]}
    r._collection = _RecordingStore(rows)
    return r


def _seen(docs):
    return [(d.id, d.score, d.debug) for d in docs]


@pytest.mark.parametrize("mode", ["off", "drop"])
def test_naming_routed_under_off_or_drop_runs_nothing(mode):
    """routed's trigger is generated_mode route: naming it under off or drop routes nothing."""
    r = _routable()
    assert "b-p60" in [d.id for d in r.retrieve("q", generated_mode="route", lanes=["routed"])]
    r._collection.wheres.clear()
    assert r.retrieve("q", generated_mode=mode, lanes=["routed"]) == []
    assert {"provenance": "generated"} not in r._collection.wheres        # no router search
    if mode == "drop":
        assert (_seen(r.retrieve("q", generated_mode="drop", lanes=["dense", "routed"]))
                == _seen(r.retrieve("q", generated_mode="drop", lanes=["dense"])))
    assert {"provenance": "generated"} not in r._collection.wheres


@pytest.mark.parametrize("bad", [[], ["bogus"], ["dense", "nope"]])
def test_bad_lane_sets_raise(monkeypatch, bad):
    r = _retriever()
    _stub_counting(r, monkeypatch, dense=["a"], sparse=["b"])
    with pytest.raises(ValueError):
        r.retrieve("q", lanes=bad)


def test_the_error_names_the_offending_lane_and_the_real_ones(monkeypatch):
    r = _retriever()
    _stub_counting(r, monkeypatch, dense=["a"], sparse=["b"])
    with pytest.raises(ValueError) as exc_info:
        r.retrieve("q", lanes=["dense", "bogus"])
    message = str(exc_info.value)
    assert "bogus" in message and "sparse" in message


def test_metadata_boost_override_both_ways(monkeypatch):
    r = _retriever()
    _stub_counting(r, monkeypatch, dense=["a", "b"], sparse=["a", "b"])
    monkeypatch.setattr(r, "_dense_search", lambda qvec, k, where=None: [
        ("a", "t", {"domain": "stats"}), ("b", "t", {"domain": "time series"})])
    monkeypatch.setattr(r, "_sparse_search", lambda q, k, predicate=None: [
        ("a", "t", {"domain": "stats"}), ("b", "t", {"domain": "time series"})])
    r.metadata_boost = False
    forced = r.retrieve("arima in time series", metadata_boost=True)
    assert forced[0].id == "b" and forced[0].debug.get("metadata_boost") == "time series"
    r.metadata_boost = True
    off = r.retrieve("arima in time series", metadata_boost=False)
    assert all("metadata_boost" not in d.debug for d in off)


@pytest.mark.parametrize("tag, query, named", [
    ("art", "particle physics", False),            # REGRESSION: a substring match boosted this
    ("art", "modern art history", True),
    ("c++", "templates in c++ please", True),      # \b never matches beside a trailing symbol
    ("արվեստ", "արվեստի պատմություն", True),        # Armenian: a case ending on the stem still counts
    ("արվեստ", "ժամանակակից արվեստ", True),
    ("վեստ", "արվեստի պատմություն", False),         # Armenian: inside a word, not at its start
    ("тик", "задачи по статистике", False),        # Cyrillic: inside a longer word
    ("статистика", "основы: статистика", True),
])
def test_the_boost_matches_a_tag_only_where_a_word_starts(tag, query, named):
    r = _retriever()
    doc = RetrievedDoc(id="d", text="t", metadata={"tags": [tag]})
    r._apply_metadata_boost(query, [doc], metadata_boost=True)
    assert doc.debug.get("metadata_boost") == (tag if named else None)


def _all_lanes_eligible(r, monkeypatch):
    """Stub every lane and return the kwargs that make each conditional one
    eligible to run, so a test can tell 'not selected' from 'not triggered'.
    routed needs generated_mode route, so the lane stubs take the drop_generated=
    and scores= that route passes them."""
    rows = lambda tag: [(f"{tag}1", "t", {"file_type": "py"})]
    monkeypatch.setattr(r, "_dense_search", lambda qvec, k, **kw: rows("d"))
    monkeypatch.setattr(r, "_sparse_search", lambda q, k, **kw: rows("s"))
    monkeypatch.setattr(r, "_dense_scope_search", lambda qvec, k, scope, **kw: rows("ds"))
    monkeypatch.setattr(r, "_hype_search", lambda qvec, k: rows("h"))
    monkeypatch.setattr(r, "_bm25_scores", lambda q: [])
    monkeypatch.setattr(r, "_routed_lane", lambda qvec, scores, hype_generated, taken: (rows("r"), {}, {}))
    monkeypatch.setattr(r, "embedder", type("E", (), {
        "embed_query": staticmethod(lambda t: [0.0])})())
    r.omnisearch = SimpleNamespace(enabled=False, lane=lambda q: rows("o"))
    r.provenance_rule = ProvenanceRule()
    r.route = {"router_k": 1, "per_target": 1, "max_targets": 1, "max_new": 1}
    return dict(boost_code=True, scope=SimpleNamespace(matches=lambda m: True),
                omnisearch=True, hype=True, generated_mode="route")


def test_without_lanes_every_eligible_lane_runs(monkeypatch):
    r = _retriever()
    eligible = _all_lanes_eligible(r, monkeypatch)
    tr = StageTrace()
    r.retrieve("q", trace=tr, **eligible)
    assert set(tr.lanes) == set(LANES)


@pytest.mark.parametrize("lane", LANES)
def test_each_lane_can_be_selected_alone(monkeypatch, lane):
    """Also the drift guard: a lane added to LANES (or to retrieve()) without
    its `lanes` gate would run alongside the one that was asked for."""
    r = _retriever()
    eligible = _all_lanes_eligible(r, monkeypatch)
    tr = StageTrace()
    r.retrieve("q", lanes=[lane], trace=tr, **eligible)
    assert set(tr.lanes) == {lane}
    # the query embedding is only paid for when a lane that uses it is left
    assert ("embed" in tr.ms) == (lane in {"dense", "dense_code", "dense_scope", "hype", "routed"})


# ---- the HyPE lane: absent, failed, or ran ----

class _HypeCol:
    """The HyPE question collection: its one question maps to parent chunk h1."""

    def __init__(self, fail=None):
        self.fail = fail

    def query(self, query_embeddings, n_results, include):
        if self.fail is not None:
            raise self.fail
        return {"metadatas": [[{"doc_id": "h1"}]]}


class _Chunks:
    """The chunk collection, serving HyPE's parents by id."""

    @staticmethod
    def get(ids, include):
        return {"ids": list(ids), "documents": ["hype parent"] * len(ids),
                "metadatas": [{"file_type": "note"}] * len(ids)}


class _Client:
    """persistent_client's stand-in: each get_collection takes the next answer (the
    last one repeats), raising it when it is an exception."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def get_collection(self, name):
        self.calls += 1
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


def _hype_retriever(monkeypatch, client):
    """A real retriever with HyPE on: dense finds d1, sparse nothing, and the HyPE store is
    `client`, its sidecar stamped (check_collection passes)."""
    r = HybridRetriever(embedder=SimpleNamespace(embed_query=lambda t: [1.0]), chroma_dir=Path("unused"),
                        bm25_index=Path("unused"), collection_name="unused", hype_enabled=True,
                        metadata_boost=False)
    monkeypatch.setattr(R, "persistent_client", lambda path: client)
    monkeypatch.setattr(R, "check_collection", lambda *a, **k: {})
    monkeypatch.setattr(r, "_dense_search", lambda qvec, k, **kw: [("d1", "dense hit", {"file_type": "note"})])
    monkeypatch.setattr(r, "_sparse_search", lambda q, k, **kw: [])
    r._collection = _Chunks()
    return r


def test_a_hype_collection_that_was_never_built_is_skipped_not_run(monkeypatch):
    from chromadb.errors import NotFoundError      # what chromadb 1.5.9 raises for a missing name
    client = _Client(NotFoundError("Collection [hype_questions] does not exist"))
    r = _hype_retriever(monkeypatch, client)
    for _ in range(2):
        tr = StageTrace()
        assert [d.id for d in r.retrieve("q", trace=tr)] == ["d1"]
        assert "hype" not in tr.lanes and getattr(tr, "lanes_failed", []) == []
    assert client.calls == 1                       # absent is remembered: Chroma is not asked again


def test_a_transient_chroma_error_fails_the_hype_lane_for_that_call_only(monkeypatch):
    """REGRESSION: any error opening the collection used to read as "not built" for the
    life of the process, so one locked file switched HyPE off until a restart."""
    client = _Client(RuntimeError("database is locked"), _HypeCol())
    r = _hype_retriever(monkeypatch, client)
    tr = StageTrace()
    assert [d.id for d in r.retrieve("q", trace=tr)] == ["d1"]       # the search went on without it
    # A failed lane is named in lanes_failed and is NOT among the lanes that ran.
    assert tr.lanes_failed == ["hype"] and "hype" not in tr.lanes
    tr = StageTrace()
    assert {d.id for d in r.retrieve("q", trace=tr)} == {"d1", "h1"}  # nothing cached: retried
    assert getattr(tr, "lanes_failed", []) == [] and client.calls == 2


def test_a_failing_hype_query_is_reported_not_silently_empty(monkeypatch):
    r = _hype_retriever(monkeypatch, _Client(_HypeCol(fail=RuntimeError("Error executing plan"))))
    tr = StageTrace()
    assert [d.id for d in r.retrieve("q", trace=tr)] == ["d1"]
    assert tr.lanes_failed == ["hype"]


@pytest.mark.parametrize("error", [EmbeddingMismatchError("embedded by another model"),
                                   ValueError("the sidecar is not readable JSON")])
def test_a_bad_hype_sidecar_still_raises_through_retrieve(monkeypatch, error):
    """Only Chroma failing to open or query the collection is a failed lane: the stamp
    check's refusals (another embedder, an unreadable sidecar) raise, as before."""
    r = _hype_retriever(monkeypatch, _Client(_HypeCol()))

    def refuse(*args, **kwargs):
        raise error

    monkeypatch.setattr(R, "check_collection", refuse)
    with pytest.raises(type(error)):
        r.retrieve("q")


class _SpyLock:
    """A real Lock that sets `second` when a second caller arrives at it, before it waits:
    proof that a concurrent first request queued behind the load instead of running it."""

    def __init__(self, second):
        self._lock, self._arrivals, self._second = threading.Lock(), 0, second

    def __enter__(self):
        self._arrivals += 1
        if self._arrivals == 2:
            self._second.set()
        return self._lock.__enter__()

    def __exit__(self, *exc):
        return self._lock.__exit__(*exc)


def _race(load, first, second, release):
    """Two threads call load(): the second starts once the first is inside the slow part
    (`first`), and the first is released once the second has either started a load of
    its own or queued at the lock (`second`). Returns both results."""
    got = []
    a = threading.Thread(target=lambda: got.append(load()), daemon=True)
    a.start()
    assert first.wait(30), "the first load never started"
    b = threading.Thread(target=lambda: got.append(load()), daemon=True)
    b.start()
    assert second.wait(30), "the second request neither loaded nor queued at the lock"
    release.set()
    a.join(30)
    b.join(30)
    return got


def test_two_first_requests_open_the_hype_collection_once(monkeypatch):
    first, second, release = threading.Event(), threading.Event(), threading.Event()
    col = _HypeCol()

    class _SlowClient(_Client):
        def get_collection(self, name):
            self.calls += 1
            (first if self.calls == 1 else second).set()
            release.wait(30)
            return col

    client = _SlowClient(None)
    r = _hype_retriever(monkeypatch, client)
    r._hype_lock = _SpyLock(second)
    assert _race(r._get_hype_collection, first, second, release) == [col, col]
    assert client.calls == 1


def test_two_first_requests_unpickle_the_bm25_index_once(monkeypatch, tmp_path):
    first, second, release = threading.Event(), threading.Event(), threading.Event()
    payload, loads = {"ids": []}, []

    def slow_load(f):
        loads.append(f)
        (first if len(loads) == 1 else second).set()
        release.wait(30)
        return payload

    (tmp_path / "bm25.pkl").write_bytes(b"")
    r = HybridRetriever(embedder=None, chroma_dir=tmp_path, bm25_index=tmp_path / "bm25.pkl",
                        collection_name="unused")
    monkeypatch.setattr(R.pickle, "load", slow_load)
    r._bm25_lock = _SpyLock(second)
    assert _race(r._get_bm25, first, second, release) == [payload, payload]
    assert len(loads) == 1


# ---- the pipeline: forwarded and echoed ----

class _Reranker:
    mode = "none"
    model_name = "test/reranker"
    max_length = 512
    instruction = None

    @staticmethod
    def rerank(question, docs, top_k=None, mode=None, instruction=None):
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


class _RecordingRetriever:
    dense_top_k = sparse_top_k = 20
    omnisearch = None
    hype_enabled = False
    lane_weights: dict = {}
    metadata_boost = True            # the configured default, as on HybridRetriever

    def __init__(self):
        self.kwargs = None

    def retrieve(self, query, **kwargs):
        self.kwargs = kwargs
        return []


def _pipeline(retriever, generator=None):
    return RAGPipeline(retriever=retriever, reranker=_Reranker(), hyde=_Hyde(),
                       generator=generator, rerank_top_k=3)


def test_pipeline_forwards_both_controls_and_echoes_them():
    retr = _RecordingRetriever()
    _, info = _pipeline(retr).search("q", lanes=["sparse", "dense"], metadata_boost=False)
    assert retr.kwargs["lanes"] == ["sparse", "dense"]
    assert retr.kwargs["metadata_boost"] is False
    assert info["lanes_requested"] == ["dense", "sparse"]    # sorted: a selection, not an order
    assert info["metadata_boost"] is False


def test_unset_controls_echo_the_configured_behaviour():
    retr = _RecordingRetriever()
    _, info = _pipeline(retr).search("q")
    assert retr.kwargs["lanes"] is None and retr.kwargs["metadata_boost"] is None
    assert info["lanes_requested"] is None
    assert info["metadata_boost"] is True                    # the retriever's configured value


def test_the_echo_reports_the_hype_lane_that_ran_not_the_switch(monkeypatch):
    """REGRESSION: `hype` echoed the config, so a failed or deselected lane read as on."""
    client = _Client(RuntimeError("database is locked"), _HypeCol())
    rag = _pipeline(_hype_retriever(monkeypatch, client))
    _, info = rag.search("q")
    assert info["hype"] is False and info["lanes_failed"] == ["hype"]
    _, info = rag.search("q")
    assert info["hype"] is True and info["lanes_failed"] == []
    _, info = rag.search("q", lanes=["dense"])              # configured on, but not selected
    assert info["hype"] is False and info["lanes_failed"] == []


class _CountingHyde:
    """Counts the drafts asked for: each one is an LLM call in the real HyDE."""

    def __init__(self):
        self.drafts = 0

    def expand_with_info(self, question, enabled=None):
        self.drafts += 1
        return question, "off"

    @staticmethod
    def code_intent_signal(question):
        return None


@pytest.mark.parametrize("bad", [[], ["bogus"], ["dense", "nope"]])
def test_a_bad_lane_set_is_refused_before_hyde_spends_an_llm_call(monkeypatch, bad):
    r = _retriever()
    calls = _stub_counting(r, monkeypatch, dense=["a"], sparse=["b"])
    hyde = _CountingHyde()
    rag = RAGPipeline(retriever=r, reranker=_Reranker(), hyde=hyde, generator=None,
                      rerank_top_k=3)
    with pytest.raises(ValueError):
        rag.search("q", lanes=bad)
    assert hyde.drafts == 0 and calls == {"dense": 0, "sparse": 0, "embed": 0}
    rag.search("q", lanes=["sparse"])                     # a good set still drafts, once
    assert hyde.drafts == 1


def test_query_forwards_both_controls_to_search():
    retr = _RecordingRetriever()
    generator = SimpleNamespace(
        generate=lambda q, docs, max_tokens=None: SimpleNamespace(retrieval=None))
    _pipeline(retr, generator).query("q", lanes=["sparse"], metadata_boost=True)
    assert retr.kwargs["lanes"] == ["sparse"] and retr.kwargs["metadata_boost"] is True


# ---- the API ----

def test_search_and_retrieve_only_query_forward_lanes_and_metadata_boost(monkeypatch):
    import serve_api as S
    seen = []

    def record(q, **kwargs):
        seen.append(kwargs)
        return [], {"rerank_mode": "none"}

    monkeypatch.setitem(S._STATE, "rag", SimpleNamespace(search=record))
    S.search(S.SearchIn(q="x", lanes=["sparse"], metadata_boost=False))
    S.query(S.QueryIn(q="x", retrieve_only=True, lanes=["sparse"], metadata_boost=False))
    assert len(seen) == 2
    for kwargs in seen:
        assert kwargs["lanes"] == ["sparse"] and kwargs["metadata_boost"] is False


def test_compare_branches_differing_only_by_lanes_do_not_share_evidence():
    import serve_api as S
    a = S.CompareBranchIn(id="a", lanes=["sparse"])
    assert S._retrieval_kwargs(a)["lanes"] == ["sparse"]
    assert S._retrieval_cache_key(a) != S._retrieval_cache_key(
        S.CompareBranchIn(id="b", lanes=["dense"]))
    assert S._retrieval_cache_key(a) == S._retrieval_cache_key(
        S.CompareBranchIn(id="c", lanes=["sparse"]))


def test_a_bad_lane_set_is_reported_the_way_a_bad_lane_weight_is(monkeypatch):
    """Both reach the retriever, raise ValueError and come back as the API's
    ordinary error payload (HTTP 200 carrying `error`) — one convention, not a
    special case for lanes."""
    import serve_api as S
    r = _retriever()
    _stub_counting(r, monkeypatch, dense=["a"], sparse=["b"])
    monkeypatch.setitem(S._STATE, "rag", _pipeline(r))

    bad_lanes = S.search(S.SearchIn(q="x", lanes=["bogus"]))
    bad_weight = S.search(S.SearchIn(q="x", lane_weights={"bogus": 1.0}))
    assert "bogus" in bad_lanes["error"] and "bogus" in bad_weight["error"]
    assert bad_lanes["results"] == [] and set(bad_lanes) == set(bad_weight)

    answer = S.query(S.QueryIn(q="x", retrieve_only=True, lanes=["bogus"]))
    assert answer.confidence == "ERROR" and "bogus" in answer.answer


def test_the_schema_describes_a_bad_lane_weight_the_way_it_is_answered(monkeypatch):
    """/schema once said a bad lane weight "is a 400". Over HTTP an unknown lane or
    a negative weight is a 200 carrying `error` (the API's one convention for a bad
    per-call knob), and a non-number never reaches the pipeline: request validation
    answers 422."""
    from collections import deque
    from fastapi.testclient import TestClient
    import serve_api as S
    r = _retriever()
    _stub_counting(r, monkeypatch, dense=["a"], sparse=["b"])
    monkeypatch.setitem(S._STATE, "rag", _pipeline(r))
    monkeypatch.setattr(S, "_HISTORY", deque(maxlen=50))
    client = TestClient(S.app, base_url="http://127.0.0.1")   # never entered: the lifespan would build the real pipeline

    negative = client.post("/search", json={"q": "x", "lane_weights": {"dense": -1}})
    assert negative.status_code == 200 and "error" in negative.json()
    heavy = client.post("/search", json={"q": "x", "lane_weights": {"dense": "heavy"}})
    assert heavy.status_code == 422

    said = client.get("/schema").json()["endpoints"]["POST /search"]["body"]["lane_weights"]["errors"]
    assert "400" not in said and "200" in said and "422" in said


def test_schema_documents_both_fields_wherever_it_describes_retrieval(monkeypatch):
    import serve_api as S
    monkeypatch.setitem(S._STATE, "rag", SimpleNamespace(presets={}))
    endpoints = S.schema()["endpoints"]
    bodies = (endpoints["POST /search"]["body"], endpoints["POST /query"]["body"],
              endpoints["POST /compare"]["body"]["branch"])
    for body in bodies:
        assert "lanes" in body and "metadata_boost" in body
    assert set(endpoints["POST /search"]["body"]["lanes"]["lanes"]) == set(LANES)
