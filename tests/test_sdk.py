"""The typed client SDK (src/sdk/noetrix.py): stdlib only, read tier only.

The first tests drive it through an injected transport. The rest send the real HTTP
requests its urllib transport builds to both apps in-process: urlopen is answered by
Starlette's TestClient, picked by port, and any real socket connection fails the test.
"""
import email
import inspect
import io
import json
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit
from urllib.response import addinfourl

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from src.mcp_bridge.catalog import norm_key
from src.sdk.noetrix import Noetrix, NoetrixError

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "src" / "sdk" / "noetrix.py"
# The brief's interface: every parameter's name and kind (annotations and defaults left out).
BRIEF_SIGNATURES = {
    "__init__": "(self, base_url, console_url, token, timeout, transport)",
    "health": "(self)", "schema": "(self)", "stats": "(self)",
    "search": "(self, q, *, profile, preset, top_k, include_text, max_sources, **knobs)",
    "query": "(self, q, *, profile, audit_mode, max_tokens, **knobs)",
    "evidence_pack": "(self, q, sub_questions, **knobs)",
    "graph_expand": "(self, *, q, seeds, **knobs)",
    "get_chunk": "(self, chunk_id, include_text)",
    "outline": "(self, **filters)",
    "outline_source": "(self, source)",
    "documents": "(self, **filters)",
    "vault_search": "(self, q, limit)",
    "call": "(self, op, **params)",
}


def _shape(fn) -> str:
    """A signature's parameter names and kinds, without annotations or defaults."""
    sig = inspect.signature(fn)
    return str(sig.replace(parameters=[p.replace(annotation=p.empty, default=p.empty)
                                       for p in sig.parameters.values()], return_annotation=sig.empty))


@pytest.fixture(autouse=True)
def _no_real_connections(monkeypatch):
    """Every test in this file: a connection made through socket.socket.connect (urllib,
    http.client) fails the test, so none can reach a live service. pytest.fail raises a
    BaseException, which neither an app's `except Exception` nor urllib's OSError handling
    can swallow."""
    real_connect = socket.socket.connect

    def refuse(sock, address):
        # Every TestClient request runs a new event loop, and on Windows its self-pipe comes
        # from socket.socketpair()'s pure-Python fallback: a connect to a listener it just made.
        if sys._getframe(1).f_code is socket.socketpair.__code__:
            return real_connect(sock, address)
        pytest.fail(f"a real connection to {address} was attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def _recorder(body=None):
    """A transport that records each (op, params) and answers 200 with `body`."""
    sent = []

    def transport(op, params):
        sent.append((op, params))
        return 200, {} if body is None else body
    return sent, transport


def test_module_imports_with_stdlib_only():
    """The base interpreter, not the venv's, with no site-packages (-S) and no cwd or
    PYTHON* variables (-I): the module loads by path, as the codemode child loads it, and
    a call through an injected transport leaves urllib.request unimported."""
    code = ("import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('noetrix', {str(SDK)!r})\n"
            "m = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(m)\n"
            "m.Noetrix(transport=lambda op, params: (200, {})).health()\n"
            "print('ok', 'urllib.request' in sys.modules)\n")
    out = subprocess.run([sys._base_executable, "-I", "-S", "-c", code],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["ok", "False"]


def test_search_sends_post_search_and_drops_none_knobs():
    sent, transport = _recorder({"results": []})
    sdk = Noetrix(transport=transport)
    assert sdk.search("x", profile="deep", top_k=5, include_text=None, rerank_pool=7, lanes=None) == {"results": []}
    sdk.query("y", audit_mode="strict", max_tokens=None)
    assert sent == [("POST /search", {"q": "x", "profile": "deep", "top_k": 5, "rerank_pool": 7}),
                    ("POST /query", {"q": "y", "audit_mode": "strict"})]


def test_get_chunk_puts_the_id_in_the_path_op():
    sent, transport = _recorder()
    Noetrix(transport=transport).get_chunk("c/1", include_text=40)
    assert sent == [("GET /chunks/{chunk_id}", {"chunk_id": "c/1", "include_text": 40})]


def test_every_public_method_sends_its_exact_op_and_params():
    """Each named parameter given a value, plus one extra knob where the method takes **."""
    surface = [  # (method, args, kwargs, the op and params the transport must receive)
        ("health", (), {}, "GET /health", {}),
        ("schema", (), {}, "GET /schema", {}),
        ("stats", (), {}, "GET /stats", {}),
        ("search", ("q1",), {"profile": "p", "preset": "code", "top_k": 3, "include_text": 50, "max_sources": 2,
                             "rerank_pool": 9},
         "POST /search", {"q": "q1", "profile": "p", "preset": "code", "top_k": 3, "include_text": 50,
                          "max_sources": 2, "rerank_pool": 9}),
        ("query", ("q2",), {"profile": "p", "audit_mode": "strict", "max_tokens": 256, "rerank": "none"},
         "POST /query", {"q": "q2", "profile": "p", "audit_mode": "strict", "max_tokens": 256, "rerank": "none"}),
        ("evidence_pack", ("q3",), {"sub_questions": ["a", "b"], "graph": True},
         "POST /evidence_pack", {"q": "q3", "sub_questions": ["a", "b"], "graph": True}),
        ("graph_expand", (), {"q": "q4", "seeds": ["c1"], "depth": 2},
         "POST /graph/expand", {"q": "q4", "seeds": ["c1"], "depth": 2}),
        ("get_chunk", ("c1",), {"include_text": 40},
         "GET /chunks/{chunk_id}", {"chunk_id": "c1", "include_text": 40}),
        ("outline", (), {"domain": "ml"}, "GET /outline", {"domain": "ml"}),
        ("outline_source", ("Books/b.pdf",), {}, "GET /outline/{source:path}", {"source": "Books/b.pdf"}),
        ("documents", (), {"tag": "exam"}, "GET /api/documents", {"tag": "exam"}),
        ("vault_search", ("ab",), {"limit": 5}, "GET /api/vault/search", {"q": "ab", "limit": 5}),
    ]
    public = {n for n in vars(Noetrix) if not n.startswith("_")}
    assert public == set(BRIEF_SIGNATURES) - {"__init__"} == {row[0] for row in surface} | {"call"}
    assert {n: _shape(getattr(Noetrix, n)) for n in BRIEF_SIGNATURES} == BRIEF_SIGNATURES
    sent, transport = _recorder()
    sdk = Noetrix(transport=transport)
    for name, args, kwargs, _, _ in surface:
        method = getattr(sdk, name)
        named = [p.name for p in inspect.signature(method).parameters.values() if p.kind is not p.VAR_KEYWORD]
        assert set(named) <= set(named[:len(args)]) | set(kwargs), name     # every named parameter set
        method(*args, **kwargs)
    assert sent == [(op, params) for *_, op, params in surface]


def test_a_path_slot_with_no_value_raises_before_the_transport():
    sent, transport = _recorder()
    sdk = Noetrix(transport=transport)
    with pytest.raises(ValueError) as caught:
        sdk.call("GET /chunks/{chunk_id}")
    assert str(caught.value) == ("GET /chunks/{chunk_id}: the path placeholder {chunk_id} has no value "
                                 "(missing); pass chunk_id=... (given: nothing)")
    with pytest.raises(ValueError, match=r"\{chunk_id\} has no value \(passed as None\); pass chunk_id=\.\.\. "
                                         r"\(given: chunk_id, include_text\)$"):
        sdk.get_chunk(None, include_text=5)                    # 5 must not land in the path
    assert sent == []


def test_no_other_param_moves_into_the_path():
    """A placeholder takes only the param of its own bare name. The console map writes {id}
    where the route says {jid}: whoever writes {id} passes id=, and jid= is an error."""
    sent, transport = _recorder()
    sdk = Noetrix(transport=transport)
    with pytest.raises(ValueError, match=r"\{chunk_id\} has no value \(missing\); .* \(given: include_text\)$"):
        sdk.call("GET /chunks/{chunk_id}", include_text=5)
    with pytest.raises(ValueError, match=r"\{id\} has no value \(missing\); pass id=\.\.\. \(given: jid, tail\)$"):
        sdk.call("GET /api/jobs/{id}/log", jid="j1", tail=5)
    assert sent == []


def _urlopen(monkeypatch, status=200, body=b"{}", content_type="application/json"):
    """urllib.request.urlopen answering every request with one canned response; returns the
    requests it was sent."""
    sent = []

    def urlopen(req, timeout):
        sent.append(req)
        headers = email.message_from_string(f"Content-Type: {content_type}\n\n")
        if status < 300:
            return addinfourl(io.BytesIO(body), headers, req.full_url, status)
        raise urllib.error.HTTPError(req.full_url, status, "error", headers, io.BytesIO(body))
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return sent


def test_path_slots_fill_by_name(monkeypatch):
    sent = _urlopen(monkeypatch)
    sdk = Noetrix()
    sdk.call("GET /outline/{source}", extra=1, source="a b/c")     # by name, in any order
    sdk.call("GET /api/jobs/{id}/log", tail=5, id="j1")            # the op's own spelling, not the route's {jid}
    assert [r.full_url for r in sent] == ["http://127.0.0.1:8051/outline/a%20b%2Fc?extra=1",
                                          "http://127.0.0.1:8052/api/jobs/j1/log?tail=5"]


def test_a_schema_hint_in_the_op_is_dropped_from_the_url(monkeypatch):
    sent = _urlopen(monkeypatch)
    # the op as GET /schema's endpoints map writes the key
    Noetrix().call("GET /chunks/{chunk_id}?include_text=", chunk_id="c1", include_text=40)
    assert sent[0].full_url == "http://127.0.0.1:8051/chunks/c1?include_text=40"


def test_an_op_without_a_path_raises_before_urlopen(monkeypatch):
    sent = _urlopen(monkeypatch)
    with pytest.raises(ValueError, match="must read 'METHOD /path'"):
        Noetrix().call("GET health")
    assert sent == []


def test_a_non_json_error_body_is_kept_as_text(monkeypatch):
    _urlopen(monkeypatch, 500, b"Internal Server Error", "text/plain; charset=utf-8")
    with pytest.raises(NoetrixError) as caught:
        Noetrix().stats()
    assert (caught.value.status, caught.value.detail) == (500, "Internal Server Error")


def _declared(app) -> set[str]:
    return {norm_key(f"{m} {r.path}") for r in app.routes if isinstance(r, APIRoute) for m in r.methods}


def test_every_method_maps_to_a_read_tier_route_that_exists(management_module):
    import serve_api
    agent = _declared(serve_api.app) & {
        norm_key(k) for k, tier in serve_api.ROUTE_PERMISSIONS.items() if tier == "read"}
    console = _declared(management_module.app) & {
        norm_key(k) for k, e in management_module.api_schema()["endpoints"].items() if e["permission"] == "read"}
    sent, transport = _recorder()
    sdk = Noetrix(transport=transport)
    names = [n for n in vars(Noetrix) if not n.startswith("_") and n != "call"]
    for name in names:
        method = getattr(sdk, name)
        required = [p.name for p in inspect.signature(method).parameters.values()
                    if p.kind is p.POSITIONAL_OR_KEYWORD and p.default is p.empty]
        method(*["ab"] * len(required))
        assert sent[-1][1] == dict.fromkeys(required, "ab"), name      # every optional defaults to None
    assert names and len(sent) == len(names)
    for op, _ in sent:          # the transport's rule: /api/... goes to the console, the rest to :8051
        assert norm_key(op) in (console if op.split(" ", 1)[1].startswith("/api/") else agent), op


# ---- the real apps in-process

def _warm():
    """A warm-pipeline stand-in, as test_mcp_bridge's `live` installs one: search finds one
    chunk, the chunk store holds none, the outline is empty."""
    doc = SimpleNamespace(id="chunk-1", text="retrieved evidence", metadata={}, debug={},
                          rerank_score=1.0, score=0.0, source_label="")
    llm = SimpleNamespace(backend="minimax", provider="anthropic", model="M")
    store = SimpleNamespace(get=lambda ids, include: {"ids": [], "documents": [], "metadatas": []})
    return SimpleNamespace(
        presets={}, search=lambda q, **kw: ([doc], {"rerank_mode": "lexical"}),
        generator=SimpleNamespace(llm=llm, generate=None), provenance_map=None,
        retriever=SimpleNamespace(_get_collection=lambda: store, _get_bm25=lambda: {}, route_pointers=None),
        outline={"groups": [], "maps": []})


@pytest.fixture
def apps(monkeypatch, management_module):
    """urllib.request.urlopen answered by the real apps in-process, picked by port, over a
    warm-pipeline stand-in (a real socket connection fails the test: _no_real_connections).
    management_module puts a config.yaml in the cwd, and both guards read their settings
    again on the next request."""
    import serve_api
    clients = {8051: TestClient(serve_api.app), 8052: TestClient(management_module.app)}
    for module in (serve_api, management_module):
        monkeypatch.setitem(module.app.state._state, "guard_settings", None)
    rag = _warm()
    monkeypatch.setitem(serve_api._STATE, "rag", rag)
    sent = []

    def urlopen(req, timeout):
        req.timeout = timeout                     # as urllib's OpenerDirector.open records it
        sent.append(req)
        r = clients[urlsplit(req.full_url).port].request(
            req.get_method(), req.full_url, content=req.data, headers=dict(req.header_items()))
        if r.is_success:
            return addinfourl(io.BytesIO(r.content), r.headers, req.full_url, r.status_code)
        raise urllib.error.HTTPError(req.full_url, r.status_code, r.reason_phrase, r.headers,
                                     io.BytesIO(r.content))

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return SimpleNamespace(query=serve_api, rag=rag, sent=sent)


def _echo_outline(monkeypatch, serve_api):
    """GET /outline/{source:path} answers with the source it received."""
    monkeypatch.setattr(serve_api, "source_outline",
                        lambda payload, source, rule, pointers: {"source_file": source})


def test_a_real_connection_fails_the_test():
    """Through the SDK's own urllib path. Under a broken guard this reaches only the test's
    throwaway listener, never a live service."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(pytest.fail.Exception, match="a real connection to"):
            Noetrix(base_url=f"http://127.0.0.1:{port}", timeout=1).health()


def test_search_returns_sources(apps):
    body = Noetrix().search("x", top_k=3)
    assert [(r["id"], r["text"]) for r in body["results"]] == [("chunk-1", "retrieved evidence")]
    req = apps.sent[-1]
    assert (req.get_method(), req.full_url, json.loads(req.data)) == (
        "POST", "http://127.0.0.1:8051/search", {"q": "x", "top_k": 3})
    assert req.get_header("Content-type") == "application/json"


def test_error_confidence_raises_noetrixerror(apps):
    def generate(*a, **kw):
        raise RuntimeError("rate limit reached")
    apps.rag.generator.generate = generate
    with pytest.raises(NoetrixError) as caught:
        Noetrix().query("x", include_text=100)
    e = caught.value
    assert (e.status, e.op, e.detail["confidence"]) == (200, "POST /query", "ERROR")
    assert e.detail["sources"][0]["id"] == "chunk-1"          # the evidence is kept on the error
    assert "rate limit reached" in str(e)


def test_unknown_chunk_raises_with_status_404(apps):
    with pytest.raises(NoetrixError) as caught:
        Noetrix().get_chunk("no-such-id")
    e = caught.value
    assert (e.status, e.op) == (404, "GET /chunks/{chunk_id}")
    assert e.detail == {"detail": "Unknown chunk id 'no-such-id'"}


def test_outline_source_reaches_the_path_route(apps, monkeypatch):
    _echo_outline(monkeypatch, apps.query)
    source = "Books/Deep Learning ü.pdf"
    assert Noetrix().outline_source(source) == {"source_file": source}


def test_http_transport_quotes_path_and_sends_bearer(apps, monkeypatch):
    _echo_outline(monkeypatch, apps.query)
    monkeypatch.setenv("RAG_API_TOKEN", "test-token")          # both guards now demand it
    sdk = Noetrix(token="test-token")
    sdk.outline_source("Books/b ü.pdf")
    sdk.outline(domain="ml", limit=1)
    sdk.call("GET /api/schema")
    assert [r.full_url for r in apps.sent] == ["http://127.0.0.1:8051/outline/Books%2Fb%20%C3%BC.pdf",
                                               "http://127.0.0.1:8051/outline?domain=ml&limit=1",
                                               "http://127.0.0.1:8052/api/schema"]
    assert {r.get_header("Authorization") for r in apps.sent} == {"Bearer test-token"}
    assert apps.sent[0].timeout == 180.0
    with pytest.raises(NoetrixError) as caught:
        Noetrix().stats()                                       # no token: the guard refuses
    assert caught.value.status == 401


def test_injected_transport_gets_the_same_error_mapping():
    """The MCP bridge's mapping (src/mcp_bridge/client.py): a 2xx fails only with confidence
    ERROR or a non-empty `error` string."""
    for status, body in [(404, {"detail": "Unknown chunk id 'x'"}),
                         (503, {"detail": {"error": "query API is not ready"}}),
                         (200, {"confidence": "ERROR", "answer": "Generation backend failed"}),
                         (200, {"error": "unknown preset 'nope'", "results": []})]:
        with pytest.raises(NoetrixError) as caught:
            Noetrix(transport=lambda op, params: (status, body)).search("x")
        assert (caught.value.status, caught.value.detail, caught.value.op) == (status, body, "POST /search")
    assert str(caught.value) == "POST /search: HTTP 200: unknown preset 'nope'"     # the last case
    low = {"answer": "Nothing relevant was found.", "confidence": "LOW", "citations": []}
    for body in ({"error": None, "results": []}, {"error": ""}, {"error": {"x": 1}}, low):
        assert Noetrix(transport=lambda op, params: (200, body)).query("x") == body


def test_no_answer_raises_with_status_none(monkeypatch):
    def refused(req, timeout):
        raise urllib.error.URLError(ConnectionRefusedError(10061, "refused"))
    monkeypatch.setattr(urllib.request, "urlopen", refused)
    with pytest.raises(NoetrixError) as caught:
        Noetrix(base_url="http://127.0.0.1:9").health()
    assert caught.value.status is None and "http://127.0.0.1:9 did not answer" in str(caught.value)
