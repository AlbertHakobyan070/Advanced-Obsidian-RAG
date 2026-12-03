"""POST /compare/stream (plan contract 2.5, the stretch): /compare's model tree as
Server-Sent Events.

What must hold: branch_retrieval for every branch in request order, as its retrieval
finishes; then the query-mode branches' branch_delta text, interleaved across branches
because they stream at the same time, and a branch_done row per branch; then `done`,
the response POST /compare returns for the same request. A branch's own failure stays
in its row; `error` is for the whole request (a route 409). A client that hangs up
stops every branch, and each branch closes its own LLM stream.

Offline: a stand-in pipeline, real Generators over scripted streaming backends, no
network and no :8051.
"""
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest
from fastapi.testclient import TestClient

import serve_api as S
from src.generation.generator import Generator
from src.llm.llm_client import LLMResponse
from src.mcp_bridge.catalog import NOT_EXPOSED
from src.retrieval.retriever import RetrievedDoc
from src.utils.config_loader import Config
from src.utils.provenance import RouteUnavailableError

DOCS = [RetrievedDoc(id="a", text="Alpha is the first letter of the Greek alphabet.",
                     metadata={"filename": "a.md"}),
        RetrievedDoc(id="b", text="Beta follows alpha.", metadata={"filename": "b.md"})]
USAGE = {"input_tokens": 30, "output_tokens": 12}
MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")


class _Streamer:
    """A backend whose stream() writes `<model> says alpha [1].` plus a CONFIDENCE line
    in three pieces. Options: meet the other branches at `barrier` after the first
    piece, fail with `fail` after it, or keep writing slowly (`slow`)."""

    def __init__(self, model, barrier=None, fail=None, slow=False, closed=None):
        self.provider, self.model, self.backend = "anthropic", model, "claude"
        self.text = f"{model} says alpha [1].\n\nCONFIDENCE: HIGH"
        self.barrier, self.fail, self.slow, self.closed = barrier, fail, slow, closed

    def complete(self, system, user, temperature=None, max_tokens=None, **kw):
        return LLMResponse(text=self.text, model=self.model, provider=self.provider, usage=USAGE)

    def stream(self, system, user, temperature=None, max_tokens=None):
        pieces = [self.text[:10], self.text[10:25], self.text[25:]]
        try:
            yield pieces[0]
            if self.barrier is not None:
                self.barrier.wait(timeout=5)
            if self.fail is not None:
                raise self.fail
            if self.slow:
                for _ in range(200):          # far longer than any test waits
                    time.sleep(0.05)
                    yield ""
            yield from pieces[1:]
        finally:
            if self.closed is not None:
                self.closed.append(self.model)
        return LLMResponse(text=self.text, model=self.model, provider=self.provider, usage=USAGE)


def _serve(monkeypatch, llms: dict, search=None):
    """A warm-pipeline stand-in over DOCS; each model id maps to a real Generator."""
    gens = {model: Generator(llm, audit_mode="deterministic") for model, llm in llms.items()}
    monkeypatch.setattr(S, "_HISTORY", deque(maxlen=50))
    monkeypatch.setitem(S._STATE, "cfg", Config({"providers": {}}, ROOT))
    monkeypatch.setitem(S._STATE, "rag", SimpleNamespace(
        presets={}, generator=next(iter(gens.values())),
        search=search or (lambda q, **kw: (list(DOCS), {"rerank_mode": "lexical"}))))
    monkeypatch.setattr(S, "_generator_for", lambda provider, model: gens[model])


def _tree(mode="query"):
    return S.CompareIn(q="What is alpha?", mode=mode, branches=[
        S.CompareBranchIn(id=f"model_claude_{m}", provider="claude", model=m) for m in MODELS])


def _decode(event) -> tuple[str, dict]:
    raw = event.encode().decode("utf-8")
    name = next(line[7:] for line in raw.splitlines() if line.startswith("event: "))
    return name, json.loads("\n".join(line[6:] for line in raw.splitlines() if line.startswith("data: ")))


def _events(body) -> list[tuple[str, dict]]:
    """Every event one /compare/stream call sends (the idle ticks are never sent)."""
    return [_decode(e) for e in S._compare_events(S._rag(), body) if e is not S._IDLE]


def _without_ms(compare: dict) -> dict:
    """A /compare response without its wall-clock numbers."""
    out = json.loads(json.dumps(compare))
    out.pop("ms")
    for row in out["branches"]:
        row["generation"].pop("ms", None)
    return out


def test_branch_retrieval_then_deltas_and_branch_done_then_done_equal_to_compare(monkeypatch):
    _serve(monkeypatch, {m: _Streamer(m) for m in MODELS})
    events = _events(_tree())
    names = [name for name, _ in events]
    ids = [f"model_claude_{m}" for m in MODELS]
    # every retrieval first, in request order; done last, once
    assert [d["branch"] for _, d in events[:3]] == ids and names[:3] == ["branch_retrieval"] * 3
    assert names[-1] == "done" and names.count("done") == 1 and "error" not in names
    done = events[-1][1]
    for bid, model in zip(ids, MODELS):
        mine = [(name, d) for name, d in events if d.get("branch") == bid]
        texts = [d["text"] for name, d in mine if name == "branch_delta"]
        assert "".join(texts) == f"{model} says alpha [1]."      # display text: no CONFIDENCE
        assert [name for name, _ in mine][-1] == "branch_done"       # after its last delta
        row = mine[-1][1]["row"]
        assert row == next(r for r in done["branches"] if r["id"] == bid)
        assert (row["answer"], row["confidence"]) == (f"{model} says alpha [1].", "HIGH")
        assert row["generation"]["usage"] == USAGE and isinstance(row["generation"]["ms"], int)
        # the retrieval event showed the same evidence, none of it cited yet
        retrieval = mine[0][1]
        assert [s["id"] for s in retrieval["sources"]] == [s["id"] for s in row["sources"]]
        assert not any(s["cited"] for s in retrieval["sources"])
    assert _without_ms(done) == _without_ms(S.compare(_tree()))


def test_the_branches_stream_at_the_same_time(monkeypatch):
    # Every stream waits after its first piece until all three have started.
    barrier = threading.Barrier(len(MODELS))
    _serve(monkeypatch, {m: _Streamer(m, barrier=barrier) for m in MODELS})
    events = _events(_tree())
    assert [name for name, _ in events].count("branch_done") == 3
    assert all(d["row"]["error"] is None for name, d in events if name == "branch_done")


def test_a_branch_failure_stays_in_its_row_and_a_route_409_is_the_error(monkeypatch):
    llms = {m: _Streamer(m) for m in MODELS}
    llms["claude-sonnet-5-5"] = _Streamer("claude-sonnet-5-5", fail=RuntimeError("upstream 529"))
    _serve(monkeypatch, llms)
    events = _events(_tree())
    rows = {d["branch"]: d["row"] for name, d in events if name == "branch_done"}
    assert rows["model_claude_claude-sonnet-5-5"]["error"] == "Generation failed (RuntimeError: upstream 529)"
    assert rows["model_claude_claude-haiku-5-5"]["error"] is None
    assert events[-1][0] == "done"

    def unroutable(q, **kw):
        raise RouteUnavailableError("no route sidecar")
    _serve(monkeypatch, {m: _Streamer(m) for m in MODELS}, search=unroutable)
    assert _events(_tree()) == [("error", {"error": "no route sidecar", "status": 409})]


def test_search_mode_has_no_deltas_and_done_is_compare(monkeypatch):
    _serve(monkeypatch, {m: _Streamer(m) for m in MODELS})
    events = _events(_tree("search"))
    assert [name for name, _ in events] == ["branch_retrieval", "branch_done"] * 3 + ["done"]
    assert _without_ms(events[-1][1]) == _without_ms(S.compare(_tree("search")))


def test_a_client_hang_up_stops_every_branch_and_each_closes_its_stream(monkeypatch):
    closed = []
    _serve(monkeypatch, {m: _Streamer(m, slow=True, closed=closed) for m in MODELS})
    stream = S._compare_events(S._rag(), _tree())
    first_delta = next(e for e in stream if e is not S._IDLE and _decode(e)[0] == "branch_delta")
    assert _decode(first_delta)[1]["branch"].startswith("model_claude_")
    stream.close()                    # what _in_threadpool does when the client hangs up
    deadline = time.monotonic() + 5
    while len(closed) < len(MODELS) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert sorted(closed) == sorted(MODELS)


def test_the_idle_tick_is_never_sent():
    def events():
        yield from (S._IDLE, "a", S._IDLE, "b")

    async def collect():
        return [item async for item in S._in_threadpool(events())]
    import anyio
    assert anyio.run(collect) == ["a", "b"]


def test_the_route_streams_behind_the_same_guard_and_stays_off_mcp(monkeypatch):
    _serve(monkeypatch, {m: _Streamer(m) for m in MODELS})
    monkeypatch.delenv("RAG_API_TOKEN", raising=False)
    monkeypatch.setitem(S.app.state._state, "guard_settings", None)
    client = TestClient(S.app, base_url="http://127.0.0.1:8051")
    r = client.post("/compare/stream", json=_tree().model_dump(exclude_none=True))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert "event: done" in r.text and "event: error" not in r.text
    # the same 400 as /compare, before any stream opens
    twice = _tree().model_dump(exclude_none=True)
    twice["branches"][1]["id"] = twice["branches"][0]["id"]
    assert client.post("/compare/stream", json=twice).status_code == 400
    assert S.ROUTE_PERMISSIONS["POST /compare/stream"] == "read"
    # an event stream is not one JSON answer: neither stream route is an MCP tool
    assert {"POST /query/stream", "POST /compare/stream"} <= set(NOT_EXPOSED)
