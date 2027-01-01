"""security.serve_only on the real services: :8051 answers reads only, HyDE and decomposition
stay off, and the console does not start. The guard's own rules are in tests/test_http_guard.py,
the MCP server's tool list in tests/test_mcp_bridge.py.
"""
import re
import subprocess
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient

import serve_api as S
from src.retrieval.hyde import HyDE
from src.retrieval.retriever import RetrievedDoc
from src.utils.config_loader import Config, expand_env

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def serve(monkeypatch):
    """serve(routes, serve_only) -> a client on this machine for the real :8051 app, with no
    pipeline built; the guard reads its settings from that config on the first request."""
    monkeypatch.delitem(S._STATE, "rag", raising=False)

    def start(routes=(), serve_only=True):
        tree = {"security": {"serve_only": serve_only, "serve_only_routes": list(routes)}}
        monkeypatch.setitem(S._STATE, "cfg", Config(expand_env(tree), ROOT, raw=tree))
        monkeypatch.setitem(S.app.state._state, "guard_settings", None)
        return TestClient(S.app, base_url="http://127.0.0.1:8051", client=("127.0.0.1", 50000))
    return start


# ---- the routes ----

def _routes() -> dict[str, tuple[str, str]]:
    """'METHOD /path' -> (method, a URL it matches) for every route the app declares, its
    built-in pages included."""
    return {f"{method} {route.path}": (method, re.sub(r"\{[^}]*\}", "x", route.path))
            for route in S.app.routes for method in route.methods - {"HEAD"}}


def _refused(client) -> set[str]:
    """The routes the guard turns away under serve_only. One that runs answers 422 or 503 here."""
    out = set()
    for key, (method, url) in _routes().items():
        r = client.request(method, url, json=None if method == "GET" else {})
        if r.status_code == 403:
            assert r.json()["guard"] == "serve_only", key
            out.add(key)
    return out


def test_serve_only_refuses_every_route_that_is_not_a_read_and_no_other(serve):
    """Walks the app, so a route added later is covered too, in both directions: the guard lets
    every GET through, and one that is declared a write fails here."""
    writes = {key for key, tier in S.ROUTE_PERMISSIONS.items() if tier != "read"}
    assert writes and _refused(serve()) == writes
    assert _refused(serve(serve_only=False)) == set()


def test_a_refused_write_changes_nothing(serve, monkeypatch):
    client = serve()
    rag = SimpleNamespace(rerank_top_k=5)
    monkeypatch.setitem(S._STATE, "rag", rag)
    assert client.post("/config", json={"rerank_top_k": 9}).status_code == 403
    assert rag.rerank_top_k == 5


def test_serve_only_routes_leaves_the_listed_reads_and_the_three_the_bridge_needs(serve):
    listed = ["POST /search", "GET /outline/{source}"]            # as GET /schema's endpoints write them
    assert set(_routes()) - _refused(serve(listed)) == {
        "POST /search", "GET /outline/{source:path}", "GET /health", "GET /schema", "GET /openapi.json"}


@pytest.mark.parametrize("entry", ["POST /serach", "POST /config", "/search"])
def test_an_entry_that_is_no_read_route_is_an_error_that_names_it(serve, entry):
    """A typo would otherwise close a route nobody meant to close, and say nothing."""
    r = serve(["POST /search", entry]).get("/stats")
    assert (r.status_code, r.json()["guard"]) == (500, "config")
    assert "security.serve_only_routes" in r.json()["error"] and repr(entry) in r.json()["error"]
    assert serve([entry], serve_only=False).get("/health").status_code == 200      # unused while it is off


def test_an_entry_may_be_a_variable_and_a_wrong_one_is_named_as_the_file_has_it(serve, monkeypatch):
    """This error too goes to callers who sent no token, and a ${VAR} may stand for a secret."""
    monkeypatch.setenv("ROUTE", "GET /stats")
    assert serve(["${ROUTE}"]).post("/search", json={}).json()["guard"] == "serve_only"
    monkeypatch.setenv("ROUTE", "s3cret")
    error = serve(["POST /search", "${ROUTE}"]).get("/stats").json()["error"]
    assert "lists '${ROUTE}'," in error and "s3cret" not in error


def test_a_wrong_entry_is_also_logged_when_the_service_starts(monkeypatch, caplog):
    """That error reaches only whoever sends a request; in a container the log is where one looks.
    No pipeline is built either: every request would be refused."""
    built = []
    monkeypatch.setattr(S, "load_config", lambda: Config(
        {"security": {"serve_only": True, "serve_only_routes": ["GET /chunk/{id}"]}}, ROOT))
    monkeypatch.setattr(S, "RAGPipeline", SimpleNamespace(from_config=built.append))
    with TestClient(S.app):
        pass
    assert "security.serve_only_routes" in caplog.text and "'GET /chunk/{id}'" in caplog.text
    assert built == []


def test_health_says_whether_serve_only_is_on_and_needs_no_token(serve, monkeypatch):
    monkeypatch.setenv("RAG_API_TOKEN", "s3cret")
    assert serve().get("/health").json()["serve_only"] is True
    assert serve(serve_only=False).get("/health").json()["serve_only"] is False


# ---- HyDE and decomposition: a model call per search, and HyDE's cache is a file ----

@pytest.fixture
def searches(monkeypatch):
    """searches() -> puts in a warm-pipeline stand-in with a profile that turns both on, and
    returns the keywords of every search it gets."""
    seen = []
    docs = [RetrievedDoc(id="a", text="Alpha is the first letter.", metadata={"filename": "a.md"})]
    rows = {"ids": ["a"], "documents": [docs[0].text], "metadatas": [docs[0].metadata]}
    answer = SimpleNamespace(text="ok", confidence="HIGH", citations=[], sources=docs, usage=None,
                             verification=None, audit=None, timings={}, streamed=True)

    def search(q, graph=None, **kw):                # graph: /evidence_pack searches through graph_search
        seen.append(kw)
        return docs, {"rerank_mode": "lexical",
                      "graph": {"provenance": ["authored"], "added_ids": [], "paths": [], "stats": None}}

    def generate_stream(q, docs, **kw):
        yield "ok"
        return answer

    def install():
        monkeypatch.setattr(S, "_HISTORY", deque(maxlen=50))
        monkeypatch.setitem(S._STATE, "profiles", {"deep": {"hyde": True, "decompose": True, "rerank": "lexical"}})
        monkeypatch.setitem(S._STATE, "rag", SimpleNamespace(
            search=search, graph_search=search, presets={}, generated_mode="drop", provenance_map={},
            retriever=SimpleNamespace(_get_collection=lambda: SimpleNamespace(get=lambda **kw: rows)),
            generator=SimpleNamespace(llm=SimpleNamespace(provider="openai", model="fake", backend="fake"),
                                      generate=lambda q, docs, **kw: answer, generate_stream=generate_stream)))
        return seen
    return install


BRANCHES = ("/compare", "/compare/stream")
SEARCH_ROUTES = [("/search", {}), ("/query", {}), ("/query", {"retrieve_only": True}), ("/query/stream", {}),
                 ("/evidence_pack", {}), ("/compare", {}), ("/compare/stream", {})]


def _ask(client, path, body, **knobs):
    """POST `path` with these knobs, on the body or, where a comparison takes them, on each branch."""
    if path in BRANCHES:
        return client.post(path, json={"q": "x", **body, "branches": [{"id": "a", **knobs}, {"id": "b", **knobs}]})
    return client.post(path, json={"q": "x", **body, **knobs})


@pytest.mark.parametrize("path, body", SEARCH_ROUTES)
def test_no_profile_turns_hyde_or_decomposition_on(serve, searches, path, body):
    client, seen = serve(), searches()
    r = _ask(client, path, body, profile="deep")
    assert r.status_code == 200 and seen
    for kw in seen:
        # False, not unset: unset follows the preset's switch and then the configured one
        assert (kw["hyde"], kw["decompose"], kw["rerank"]) == (False, False, "lexical")
    assert '"applied":{"rerank":"lexical"}' in r.text.replace(" ", "")           # and the echo does not claim it


@pytest.mark.parametrize("knob", ["hyde", "decompose"])
@pytest.mark.parametrize("path, body", SEARCH_ROUTES)
def test_a_caller_that_asks_for_one_is_told_why_not(serve, searches, path, body, knob):
    client, seen = serve(), searches()
    r = _ask(client, path, body, **{knob: True})
    assert r.status_code == (400 if path == "/evidence_pack" else 200)           # each route's own refusal
    assert f"{knob} is off" in r.text and "security.serve_only" in r.text
    assert seen == []
    assert _ask(client, path, body, **{knob: False}).status_code == 200 and seen  # asking for off is fine


def test_a_route_that_takes_a_profile_but_neither_switch_still_works(serve, searches):
    client = serve()
    searches()
    assert client.post("/answer", json={"q": "x", "docs": ["a"], "profile": "deep"}).status_code == 200


def test_without_serve_only_both_still_work(serve, searches):
    client, seen = serve(serve_only=False), searches()
    assert "error" not in client.post("/search", json={"q": "x", "hyde": True}).json()
    client.post("/search", json={"q": "x", "profile": "deep"})
    client.post("/search", json={"q": "x"})
    assert [(kw["hyde"], kw["decompose"]) for kw in seen] == [(True, None), (True, True), (None, None)]


def test_the_config_route_does_not_claim_hyde(serve, monkeypatch):
    rag = SimpleNamespace(
        rerank_top_k=5, presets={}, hyde=SimpleNamespace(enabled=True),
        retriever=SimpleNamespace(omnisearch=None, dense_top_k=20, sparse_top_k=20),
        reranker=SimpleNamespace(mode="lexical", model_name=None, max_length=512, instruction=None,
                                 instruction_format="prefix"),
        generator=SimpleNamespace(llm=SimpleNamespace(provider="openai", model="fake", backend="fake")))
    for on in (True, False):
        client = serve(serve_only=on)
        monkeypatch.setitem(S._STATE, "rag", rag)
        assert client.get("/config").json()["use_hyde"] is (not on)


def test_serve_only_makes_no_hyde_cache_file(tmp_path):
    """The cache's folder and file are made when the pipeline is built, with HyDE on or off: the
    one thing a service that only answers would still have written."""
    settings = {"retrieval": {"hyde_cache": {"enabled": True, "path": "cache/hyde.sqlite"}},
                "security": {"serve_only": True}}
    assert HyDE.from_config(Config(settings, tmp_path), llm=object()).cache is None
    assert list(tmp_path.iterdir()) == []


# ---- the console ----

def test_the_console_does_not_start(tmp_path):
    """Started as its launchers start it. It ends with its own exit code, before it has made a
    folder or opened a port, and says which setting to change."""
    config = yaml.safe_load((ROOT / "config.example.yaml").read_text(encoding="utf-8"))
    config["security"]["serve_only"] = True
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (tmp_path / ".env").write_text("", encoding="utf-8")          # else load_config() searches upward for one
    done = subprocess.run([sys.executable, "-m", "uvicorn", "--app-dir", str(ROOT), "manage_api:app", "--port", "0"],
                          cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 78, done.stderr
    assert "security.serve_only" in done.stderr and "Traceback" not in done.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == [".env", "config.yaml"]
