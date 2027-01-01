"""A request field the search routes do not know (a misspelled option, or one that belongs to
another route) is still ignored, and the answer now says so in `warnings`.

Over HTTP on purpose: /query and /answer have a response_model, which drops any key it does not
declare, so a direct handler call would pass where a real client sees nothing. Offline: a
stand-in pipeline, no index, no model.
"""
import json
from collections import deque
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import serve_api as S
from src.retrieval.retriever import RetrievedDoc
from src.utils.config_loader import Config

VALUE = "sent-value-7f3a"        # what the unknown field holds: no answer may repeat it
DOC = RetrievedDoc(id="a", text="Alpha is a letter.", metadata={"filename": "a.md"})
TREE = {"q": "x", "branches": [{"id": "a"}, {"id": "b"}]}
BODIES = {"/search": {"q": "x"}, "/query": {"q": "x"}, "/query/stream": {"q": "x"},
          "/answer": {"q": "x", "docs": ["a"]}, "/evidence_pack": {"q": "x"},
          "/compare": TREE, "/compare/stream": TREE, "/graph/expand": {"seeds": ["a"]}}
# An option of each route's own. On /compare a profile belongs to a branch; /graph/expand has none.
KNOWN = {**dict.fromkeys(BODIES, {"profile": "p"}), "/compare": {"max_sources": 1},
         "/compare/stream": {"max_sources": 1}, "/graph/expand": {"depth": 1}}


class _Generator:
    llm = SimpleNamespace(provider="openai", model="fake", backend="fake")

    def generate(self, q, docs, **kw):
        return SimpleNamespace(text="ok", confidence="HIGH", citations=[], sources=docs, usage=None,
                               verification=None, audit=None, timings={}, streamed=False)

    def generate_stream(self, q, docs, **kw):
        yield "ok"
        return self.generate(q, docs)


@pytest.fixture
def post(monkeypatch, tmp_path):
    """post(route, **fields) -> the JSON answer; for the stream, its `done` event's object."""
    def search(q, **kw):
        if kw["preset"]:
            raise KeyError("Unknown preset")
        return [DOC], {"rerank_mode": "lexical"}

    def graph_search(q, graph=None, **kw):
        docs, info = search(q, **kw)
        return docs, {**info, "timings": {}, "graph": {"walk": False, "stats": None, "paths": [],
                                                       "added_ids": [], "provenance": ["authored"]}}

    def no_index(*a, **kw):
        raise RuntimeError("no index")
    graph = SimpleNamespace(enabled=True, file_type="canvas", seed_from_query=no_index,
                            seed_from_ids=lambda ids: ([], []), walk_maps=lambda *a, **kw: None)
    rows = {"ids": ["a"], "documents": [DOC.text], "metadatas": [DOC.metadata]}
    monkeypatch.setattr(S, "_HISTORY", deque(maxlen=50))
    monkeypatch.setattr(S.app.state, "guard_settings", None)     # read again, from this test's environment
    monkeypatch.setitem(S._STATE, "cfg", Config({}, tmp_path))
    monkeypatch.setitem(S._STATE, "profiles", {"p": {"rerank": "none"}})
    monkeypatch.setitem(S._STATE, "rag", SimpleNamespace(
        generator=_Generator(), search=search, graph_search=graph_search, graph=graph, generated_mode="drop",
        provenance_map={}, presets={},
        retriever=SimpleNamespace(_get_collection=lambda: SimpleNamespace(get=lambda **kw: rows))))
    client = TestClient(S.app, base_url="http://127.0.0.1:8051")

    def send(route, **fields):
        r = client.post(route, content=json.dumps({**BODIES[route], **fields}),
                        headers={"Content-Type": "application/json"})
        assert r.status_code == 200, r.text
        assert VALUE not in r.text
        if not route.endswith("/stream"):
            return r.json()
        event, data = r.text.replace("\r\n", "\n").strip().split("\n\n")[-1].split("\n")
        assert event == "event: done", r.text
        return json.loads(data.removeprefix("data: "))
    return send


@pytest.mark.parametrize("route", BODIES)
def test_an_unknown_field_is_named_and_the_answer_still_comes(post, route):
    out = post(route, rerank_instructon=VALUE, topk=3)
    [warning] = out["warnings"]
    assert "'rerank_instructon', 'topk'" in warning and f"POST {route} " in warning
    assert out.get("confidence", "HIGH") == "HIGH" and not out.get("error")


@pytest.mark.parametrize("route", BODIES)
def test_known_fields_give_no_warning(post, route):
    out = post(route, **KNOWN[route])
    assert not out.get("warnings")
    if route not in ("/query", "/query/stream", "/answer"):      # these answer without the key, as before
        assert "warnings" not in out


@pytest.mark.parametrize("route", [r for r in BODIES if "profile" in KNOWN[r]])
def test_the_warning_survives_a_profile(post, route):
    """_apply_profile answers from a copy of the body."""
    assert "'topk'" in post(route, topk=3, profile="p")["warnings"][0]


def test_a_field_of_another_route_is_unknown_here(post):
    assert "'max_tokens'" in post("/search", max_tokens=100)["warnings"][0]
    assert not post("/query", max_tokens=100)["warnings"]


@pytest.mark.parametrize("route", ["/search", "/query"])
def test_a_200_that_carries_an_error_names_the_field_too(post, route):
    out = post(route, preset="nope", topk=3)
    assert "Unknown preset" in (out.get("error") or out["answer"])
    assert "'topk'" in out["warnings"][0]


def test_a_walk_that_fails_names_the_field_too(post):
    out = post("/graph/expand", seeds=None, q="x", topk=3)
    assert "Seeding failed" in out["error"] and "'topk'" in out["warnings"][0]


@pytest.mark.parametrize("mode", ["search", "query"])
@pytest.mark.parametrize("route", ["/compare", "/compare/stream"])
def test_a_branch_names_its_own_unknown_fields(post, route, mode):
    out = post(route, topk=1, mode=mode, branches=[
        {"id": "a", "profile": "p", "topk": 3, "rerank_instructon": VALUE},
        {"id": "b", "top_k": 3},
        {"id": "c", "preset": "nope", "effort": "high"}])        # a branch that fails is named too
    assert "Unknown preset" in out["branches"][2]["error"]
    assert out["branches"][1]["answer"] == ("ok" if mode == "query" else "")
    assert [w.partition(" does not take ")[2].partition(": ")[0] for w in out["warnings"]] == [
        "'topk'", "'rerank_instructon', 'topk' in branch 'a'", "'effort' in branch 'c'"]
    assert len(S._HISTORY) == 1 and VALUE not in json.dumps(list(S._HISTORY))


def test_a_branch_from_compare_options_posts_as_it_is(post, monkeypatch, tmp_path):
    """GET /compare/options promises that, and gives some branches notes for the reader."""
    monkeypatch.setitem(S._STATE, "cfg", Config({"providers": {"x": {
        "base_url": "http://x.test/v1", "model": "m", "models": ["m"]}}}, tmp_path))
    monkeypatch.setattr(S._STATE["rag"], "presets", {"quick": {"rerank_top_k": 3}})
    offered = [b for d in S.compare_options()["dimensions"].values() for b in d["branches"]]
    assert any("available" in b for b in offered) and any("preset" in b for b in offered)
    for branch in offered:
        assert "warnings" not in post("/compare", branches=[branch, {"id": "other"}]), branch


def test_retrieve_only_warns_on_both_query_routes(post):
    for route in ("/query", "/query/stream"):
        out = post(route, retrieve_only=True, topk=3)
        assert out["confidence"] == "RETRIEVE_ONLY" and "'topk'" in out["warnings"][0]


def test_an_unknown_field_takes_no_effect_and_is_not_recorded(post, monkeypatch):
    """/answer has no hyde field: serve_only, which refuses HyDE, must not see it."""
    monkeypatch.setattr(S, "_serve_only", lambda: True)
    assert "'hyde'" in post("/answer", hyde=True, note=VALUE)["warnings"][0]
    assert len(S._HISTORY) == 1 and VALUE not in json.dumps(list(S._HISTORY))
    assert not {"hyde", "note"} & set(S._HISTORY[0]["knobs"])


def test_a_name_that_is_not_valid_text_does_not_break_the_answer(post):
    assert "\\ud800" in post("/search", **{"\ud800": 1})["warnings"][0]


@pytest.mark.parametrize("route", BODIES)
def test_the_schema_announces_the_coming_refusal(post, route):
    said = S.schema()["endpoints"][f"POST {route}"]
    if route.endswith("/stream"):
        assert f"complete POST {route.removesuffix('/stream')} " in said["events"]["done"]
    else:
        assert "warnings" in said["response"] and "422" in said["response"]
