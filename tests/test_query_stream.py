"""POST /query/stream (0.34 plan, contract 2.1) and Generator.generate_stream.

What must hold: the streamed answer is the one generate() builds from the same text
(one post-processing path); the events are retrieval, delta..., done, or a terminal
error in place of done; done is the object POST /query returns, plus
generation.streamed; retrieve_only is retrieval then done; a backend that cannot
stream sends its whole text as one delta with generation.streamed false.

Offline: a stand-in pipeline and scripted backends; no model, index, network or :8051.
"""
import json
import sys
import threading
from collections import deque
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anthropic
import anyio
import httpx
import pytest
from fastapi.testclient import TestClient

import serve_api as S
from src.generation.generator import Generator
from src.llm.llm_client import LLMClient, LLMResponse, RefusalError
from src.retrieval.retriever import RetrievedDoc

DOCS = [RetrievedDoc(id="a", text="Alpha is the first letter of the Greek alphabet.",
                     metadata={"filename": "a.md"}),
        RetrievedDoc(id="b", text="Beta follows alpha.", metadata={"filename": "b.md"})]
# A <think> block and the CONFIDENCE line: the shared post-processing removes both.
RAW = ("<think>which source?</think>Alpha is the first letter of the Greek alphabet [1]. "
       "Beta follows it [2].\n\nCONFIDENCE: HIGH")
CHUNKS = [RAW[:20], RAW[20:61], RAW[61:]]
# What the deltas show (contract 2.1, 00:05): neither the <think> block (all of the
# first chunk) nor the CONFIDENCE line.
DISPLAY = "Alpha is the first letter of the Greek alphabet [1]. Beta follows it [2]."
USAGE = {"input_tokens": 30, "output_tokens": 12}


class _LLM:
    """complete() answers RAW; stream() yields it in CHUNKS, or raises `fail` after
    the first `after` of them."""
    provider, model, backend = "anthropic", "claude-opus-5-5", "claude"

    def __init__(self, fail=None, after=1):
        self.fail, self.after, self.calls = fail, after, []

    def complete(self, system, user, temperature=None, max_tokens=None, **kw):
        self.calls.append("complete")
        return LLMResponse(text=RAW, model=self.model, provider=self.provider, usage=USAGE)

    def stream(self, system, user, temperature=None, max_tokens=None):
        self.calls.append("stream")
        for i, piece in enumerate(CHUNKS):
            if self.fail and i == self.after:
                raise self.fail
            yield piece
        return LLMResponse(text=RAW, model=self.model, provider=self.provider, usage=USAGE)


class _CompleteOnly:
    """A backend with no stream() at all (a replay client, an older stand-in)."""
    provider, model, backend = "openai", "fake", "fake"

    def complete(self, system, user, temperature=None, max_tokens=None, **kw):
        return LLMResponse(text=RAW, model=self.model, provider=self.provider, usage=USAGE)


def _drain(gen):
    items = []
    while True:
        try:
            items.append(next(gen))
        except StopIteration as stop:
            return items, stop.value


def _comparable(answer) -> dict:
    """An Answer's fields without the wall-clock timings and the streamed flag."""
    fields = dict(vars(answer))
    del fields["timings"], fields["streamed"]
    return fields


def _events(text: str) -> list[tuple[str, dict]]:
    """(event, data) pairs from SSE text; comment lines (pings) are skipped."""
    out = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        lines = [line for line in block.split("\n") if line and not line.startswith(":")]
        if lines:
            name = next(line[7:] for line in lines if line.startswith("event: "))
            out.append((name, json.loads("\n".join(line[6:] for line in lines
                                                   if line.startswith("data: ")))))
    return out


def _shape(events: list[tuple[str, dict]]) -> list[str]:
    """The event names, with each run of deltas written once as "delta*"."""
    out: list[str] = []
    for name, _ in events:
        name = "delta*" if name == "delta" else name
        if not (name == "delta*" and out and out[-1] == name):
            out.append(name)
    return out


def _shown(events: list[tuple[str, dict]]) -> str:
    return "".join(data["text"] for name, data in events if name == "delta")


def _run(body: S.QueryIn) -> list[tuple[str, dict]]:
    """The events one /query/stream call sends, encoded as they go on the wire."""
    return _events(b"".join(e.encode() for e in S._query_events(S._rag(), body)).decode("utf-8"))


@pytest.fixture
def served(monkeypatch):
    """Install a warm-pipeline stand-in over DOCS whose generator is a real Generator on `llm`."""
    monkeypatch.setattr(S, "_HISTORY", deque(maxlen=50))

    def serve(llm, search=None, **gen_kw):
        gen = Generator(llm, audit_mode="deterministic", **gen_kw)
        rag = SimpleNamespace(generator=gen, search=search or (
            lambda q, **kw: (list(DOCS), {"rerank_mode": "lexical", "timings": {"search": 1.0}})))
        monkeypatch.setitem(S._STATE, "rag", rag)
        monkeypatch.setattr(S, "_generator_for", lambda provider, model: gen)
        return gen
    return serve


# ------------------------------------------------------------------ generator

@pytest.mark.parametrize("mode", ["off", "deterministic", "full"])
def test_the_streamed_answer_is_the_answer_generate_builds_from_the_same_text(mode):
    llm = _LLM()
    gen = Generator(llm, audit_mode=mode)
    whole = gen.generate("What is alpha?", DOCS)
    before = len(llm.calls)
    deltas, streamed = _drain(gen.generate_stream("What is alpha?", DOCS))
    # The stream makes generate()'s calls with stream() in place of the first complete():
    # one sample, never a second answer built behind the deltas the user watched.
    assert llm.calls[before:] == ["stream"] + llm.calls[1:before]
    assert "".join(deltas) == RAW and len(deltas) == len(CHUNKS)
    assert _comparable(streamed) == _comparable(whole)
    assert streamed.text.startswith("Alpha is the first") and streamed.confidence == "HIGH"
    assert [c.number for c in streamed.citations] == [1, 2]
    assert (streamed.streamed, whole.streamed) == (True, None)
    assert set(streamed.timings) == set(whole.timings)


def test_a_backend_that_cannot_stream_answers_in_one_piece():
    # No stream() at all, or a provider marked `stream: false`: complete() runs and its
    # whole text is the one delta.
    marked = _LLM()
    marked.streams = False
    for llm in (_CompleteOnly(), marked):
        deltas, answer = _drain(Generator(llm).generate_stream("What is alpha?", DOCS))
        assert deltas == [RAW] and answer.streamed is False and answer.confidence == "HIGH"
    assert marked.calls == ["complete"]


def test_no_sources_means_no_llm_call_and_no_delta():
    llm = _LLM()
    deltas, answer = _drain(Generator(llm).generate_stream("q", []))
    assert deltas == [] and answer.streamed is False and llm.calls == []
    assert answer.text == Generator(llm).generate("q", []).text


# ---------------------------------------------------------------- the stream

def test_events_are_retrieval_then_deltas_then_done_and_done_is_what_query_returns(served):
    llm = _LLM()
    served(llm)
    body = S.QueryIn(q="What is alpha?", include_text=50, audit_mode="deterministic")
    events = _run(body)
    assert llm.calls == ["stream"]
    assert _shape(events) == ["retrieval", "delta*", "done"]
    assert _shown(events) == DISPLAY                  # display text: no <think>, no CONFIDENCE
    retrieval, done = events[0][1], events[-1][1]
    query = S.query(body).model_dump(mode="json")
    assert done["generation"].pop("streamed") is True
    for out in (done, query):
        del out["generation"]["timings"]                  # wall clock, per call
    assert done == query
    assert done["confidence"] == "HIGH" and done["audit"]["mode"] == "deterministic"
    # retrieval came first: the same sources and echo, none marked cited yet
    assert [s["id"] for s in retrieval["sources"]] == [s["id"] for s in done["sources"]]
    assert not any(s["cited"] for s in retrieval["sources"]) and all(s["cited"] for s in done["sources"])
    assert retrieval["retrieval"] == done["retrieval"]


def test_done_and_query_say_who_answered_and_that_a_cut_off_answer_is_cut_off(served):
    # The refusal fallback answered, and its answer stopped at max_tokens mid-sentence.
    cut = RAW[:60]                                          # no CONFIDENCE line: never written
    switched = {"from": "claude-opus-5-5", "to": "claude-opus-4-8"}
    reply = LLMResponse(text=cut, model="claude-opus-4-8", provider="anthropic", usage=USAGE,
                        stop_reason="max_tokens", fallback=switched)

    class _CutOff(_LLM):
        def complete(self, system, user, temperature=None, max_tokens=None, **kw):
            return reply

        def stream(self, system, user, temperature=None, max_tokens=None):
            yield cut
            return reply
    served(_CutOff())
    body = S.QueryIn(q="What is alpha?")
    for out in (_run(body)[-1][1], S.query(body).model_dump(mode="json")):
        generation = out["generation"]
        assert (generation["model"], generation["served_model"], generation["fallback"]) == (
            "claude-opus-5-5", "claude-opus-4-8", switched)
        assert (generation["stop_reason"], generation["truncated"]) == ("max_tokens", True)
        assert out["confidence"] == "UNKNOWN"
    # A finished answer says so too.
    served(_LLM())
    generation = S.query(body).model_dump(mode="json")["generation"]
    assert (generation["served_model"], generation["fallback"], generation["truncated"]) == (
        "claude-opus-5-5", None, False)
    # No source reached the generator: no model was called, so none is named.
    llm = _LLM()
    served(llm, search=lambda q, **kw: ([], {"rerank_mode": "lexical", "timings": {}}))
    for out in (_run(body)[-1][1], S.query(body).model_dump(mode="json")):
        assert (out["generation"]["served_model"], out["generation"]["usage"]) == (None, None)
    assert llm.calls == []


def test_the_answer_counts_the_sources_the_context_cap_cut(served):
    # generation.max_context_chars cuts the lowest-ranked sources to fit; the generator
    # counts them (Answer.sources_dropped), and the caller must see that count, or an
    # answer built from fewer sources than were retrieved reads as built from all of
    # them. Off (the default) counts nothing, so null; on, a number, 0 included.
    body = S.QueryIn(q="What is alpha?")
    served(_LLM())
    for out in (_run(body)[-1][1], S.query(body).model_dump(mode="json")):
        assert out["generation"]["sources_dropped"] is None
    served(_LLM(), max_context_chars=1)                     # room for the first source only
    for out in (_run(body)[-1][1], S.query(body).model_dump(mode="json")):
        assert out["generation"]["sources_dropped"] == 1
    served(_LLM(), max_context_chars=100_000)               # room for both
    assert S.query(body).model_dump(mode="json")["generation"]["sources_dropped"] == 0


def test_a_failure_mid_answer_ends_with_error_and_no_done(served):
    # after two chunks: the first is all <think>, so it alone would show nothing
    served(_LLM(fail=RefusalError("claude-opus-5-5 declined to answer (refusal, category cyber)"),
                after=2))
    events = _run(S.QueryIn(q="What is alpha?"))
    assert [name for name, _ in events] == ["retrieval", "delta", "error"]
    assert events[-1][1]["status"] is None
    assert events[-1][1]["error"].startswith(
        "Generation backend 'claude' (model 'claude-opus-5-5') failed — RefusalError: "
        "claude-opus-5-5 declined")


class _Says:
    """A backend whose every reply is `text`, streamed in two pieces."""
    provider, model, backend = "openai", "m", "proxy"

    def __init__(self, text, stop_reason="end_turn"):
        self.reply = LLMResponse(text=text, model="served-m", provider="openai", usage=USAGE,
                                 stop_reason=stop_reason)
        self.calls = 0

    def complete(self, system, user, temperature=None, max_tokens=None, **kw):
        self.calls += 1
        return self.reply

    def stream(self, system, user, temperature=None, max_tokens=None):
        self.calls += 1
        yield self.reply.text[:9]
        yield self.reply.text[9:]
        return self.reply


@pytest.mark.parametrize("raw", ["<think>which source?</think>", "<think>cut off while thinking",
                                 "which source?</think>", "CONFIDENCE: HIGH",
                                 "<think>which source?</think>\n\n**CONFIDENCE:** HIGH"])
def test_a_reply_without_answer_text_is_an_error_that_keeps_the_sources(served, raw):
    llm = _Says(raw)
    gen = served(llm)
    store = SimpleNamespace(get=lambda ids, include: {
        "ids": [d.id for d in DOCS], "documents": [d.text for d in DOCS],
        "metadatas": [d.metadata for d in DOCS]})
    S._STATE["rag"].retriever = SimpleNamespace(_get_collection=lambda: store)
    S._STATE["rag"].provenance_map, S._STATE["rag"].generated_mode = {}, "off"
    S._STATE["rag"].presets = {}
    ids = [d.id for d in DOCS]
    full = {"q": "What is alpha?", "audit_mode": "full"}            # nothing to audit: no second call
    for out in (S.query(S.QueryIn(**full)), S.answer(S.AnswerIn(docs=ids, **full))):
        assert out.confidence == "ERROR" and "no answer text" in out.answer
        assert "served-m" in out.generation["error"]
        assert [s.id for s in out.sources] == ids
    assert llm.calls == 2

    events = _run(S.QueryIn(q="What is alpha?"))
    assert (events[0][0], events[-1][0]) == ("retrieval", "error")
    assert "done" not in [name for name, _ in events]
    assert [s["id"] for s in events[0][1]["sources"]] == ids
    assert "EmptyReplyError" in events[-1][1]["error"]

    tree = S.CompareIn(q="What is alpha?", mode="query", branches=[
        S.CompareBranchIn(id=name, provider="proxy", model=name) for name in ("x", "y")])
    streamed = [json.loads(e.data) if isinstance(e.data, str) else e.data
                for e in S._compare_events(S._rag(), tree) if e is not S._IDLE and e.event == "done"]
    for rows in (S.compare(tree)["branches"], streamed[0]["branches"]):
        for row in rows:
            assert row["confidence"] == "ERROR" and "no answer text" in row["error"]
            assert [s["id"] for s in row["sources"]] == ids
    assert gen.llm is llm


def test_a_reply_cut_off_before_any_answer_text_names_the_token_limit(served):
    served(_Says("<think>still weighing the sources", stop_reason="max_tokens"))
    assert "raise max_tokens" in S.query(S.QueryIn(q="What is alpha?")).answer


@pytest.mark.parametrize("raw, confidence", [
    ("Your notes don't cover this directly.\n\nCONFIDENCE: LOW", "LOW"),
    ("Alpha is the first letter [1].", "UNKNOWN")])
def test_an_abstention_and_an_answer_without_a_confidence_line_stay_answers(served, raw, confidence):
    served(_Says(raw))
    for out in (S.query(S.QueryIn(q="q")).model_dump(mode="json"), _run(S.QueryIn(q="q"))[-1][1]):
        assert out["answer"] == raw.split("\n")[0] and out["confidence"] == confidence


def test_the_providers_own_status_reaches_the_error_event(served):
    class Unauthorized(Exception):
        status_code = 401
    served(_LLM(fail=Unauthorized("invalid x-api-key")))
    assert _run(S.QueryIn(q="q"))[-1] == ("error", {
        "error": "Generation backend 'claude' (model 'claude-opus-5-5') failed — Unauthorized: "
                 "invalid x-api-key. Tip: POST /search (or retrieve_only=true) still works without it.",
        "status": 401})


def test_an_error_inside_an_open_provider_stream_has_no_http_status(served):
    # Anthropic reports a failure after the stream opened as `event: error`; the SDK
    # raises it carrying the stream's own HTTP 200, which is no failure status.
    sse = [{"type": "message_start", "message": {
               "id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
               "content": [], "stop_reason": None, "stop_sequence": None,
               "usage": {"input_tokens": 3, "output_tokens": 1}}},
           {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
           {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Alpha is"}},
           {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}]
    wire = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in sse).encode()
    llm = LLMClient(provider="anthropic", model="claude-opus-5-5", api_key="test-key",
                    base_url="http://anthropic.test", backend="claude")
    llm._client = anthropic.Anthropic(
        api_key="test-key", base_url="http://anthropic.test", max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=wire))))
    served(llm)
    events = _run(S.QueryIn(q="What is alpha?"))
    assert [name for name, _ in events] == ["retrieval", "delta", "error"]
    assert events[-1][1]["status"] is None and "overloaded_error" in events[-1][1]["error"]
    # A real failure status still comes through; anything else is null.
    for status, reported in ((401, 401), (529, 529), (200, None), ("429", None), (None, None)):
        assert S._provider_status(SimpleNamespace(status_code=status)) == reported


def test_an_unexpected_failure_after_the_deltas_still_ends_with_error_500(served, monkeypatch):
    served(_LLM())

    def broken(*args, **kwargs):
        raise RuntimeError("boom")
    monkeypatch.setattr(S, "_answer_out", broken)
    events = _run(S.QueryIn(q="What is alpha?"))
    assert _shape(events) == ["retrieval", "delta*", "error"] and _shown(events) == DISPLAY
    assert events[-1][1] == {"error": "RuntimeError: boom", "status": 500}


def test_a_bad_request_is_a_400_error_and_nothing_else(served):
    def unknown_preset(q, **kw):
        raise ValueError("Unknown preset 'nope'")
    served(_LLM(), search=unknown_preset)
    assert _run(S.QueryIn(q="q", preset="nope")) == [
        ("error", {"error": "Bad request: Unknown preset 'nope'", "status": 400})]
    assert _run(S.QueryIn(q="q", profile="nope"))[0][1]["status"] == 400      # unknown profile


def test_retrieve_only_is_retrieval_then_done(served):
    llm = _LLM()
    served(llm)
    body = S.QueryIn(q="What is alpha?", retrieve_only=True)
    events = _run(body)
    assert [name for name, _ in events] == ["retrieval", "done"] and llm.calls == []
    done = events[1][1]
    query = S.query(body).model_dump(mode="json")
    assert (done.pop("generation"), query.pop("generation")) == ({"streamed": False}, {})
    assert done == query and done["confidence"] == "RETRIEVE_ONLY"
    assert events[0][1] == {"sources": done["sources"], "retrieval": done["retrieval"]}


def test_a_provider_that_cannot_stream_sends_one_delta_and_streamed_false(served):
    served(_CompleteOnly())
    events = _run(S.QueryIn(q="What is alpha?"))
    assert [name for name, _ in events] == ["retrieval", "delta", "done"]
    assert events[1][1] == {"text": DISPLAY} and events[2][1]["generation"]["streamed"] is False


def test_a_client_that_hangs_up_closes_the_upstream_stream():
    """_in_threadpool closes the event generator however the iteration ends: cancelled
    while a worker thread waits for the next token, or left suspended and closed once
    the response is over (what _StreamResponse does). Closing it closes the LLM stream.
    A worker already blocked on the provider is not abandoned: the close lands when
    its next() returns, at the next upstream event, not at once."""
    closed, held = [], []

    def upstream(name, gate=None, waiting=None):
        try:
            yield 1
            if gate:
                waiting.set()
                gate.wait(5)                    # the next token is slow
            yield 2
        finally:
            closed.append(name)

    def started(*args):
        # Held here, so neither refcounting nor the garbage collector can close it:
        # only _in_threadpool's own close() can.
        held.append(upstream(*args))
        return held[-1]

    async def suspended_then_closed():
        agen = S._in_threadpool(started("suspended"))
        assert await agen.__anext__() == 1
        await agen.aclose()

    async def cancelled_while_the_worker_waits():
        gate, waiting, first = threading.Event(), threading.Event(), anyio.Event()
        agen = S._in_threadpool(started("cancelled", gate, waiting))
        hang_up = anyio.CancelScope()

        async def read():
            with hang_up:
                async for _ in agen:
                    first.set()
        async with anyio.create_task_group() as tg:
            tg.start_soon(read)
            await first.wait()                  # one item read
            with anyio.fail_after(5):           # the worker is inside next(), on the gate
                while not waiting.is_set():
                    await anyio.sleep(0.01)
            hang_up.cancel()
            await anyio.sleep(0.2)
            assert closed == ["suspended"]      # still open while that next() waits
            gate.set()                          # the next upstream event...
        assert closed == ["suspended", "cancelled"]     # ...and the close lands with it

    anyio.run(suspended_then_closed)
    anyio.run(cancelled_while_the_worker_waits)
    assert closed == ["suspended", "cancelled"]


def test_the_route_streams_text_event_stream_behind_the_same_guard(served, monkeypatch):
    served(_LLM())
    monkeypatch.delenv("RAG_API_TOKEN", raising=False)
    monkeypatch.setitem(S.app.state._state, "guard_settings", None)
    r = TestClient(S.app, base_url="http://127.0.0.1:8051").post("/query/stream",
                                                                  json={"q": "What is alpha?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert _shape(_events(r.text)) == ["retrieval", "delta*", "done"]
    refused = TestClient(S.app, base_url="http://rebound.example:8051").post(
        "/query/stream", json={"q": "x"})
    assert refused.status_code == 400 and refused.json()["guard"] == "host"


# ------------------------------------------------------------------ 0.35: stage events, effort

def test_progress_adds_a_checking_stage_before_done_and_only_when_asked(served):
    served(_LLM())
    asked = _run(S.QueryIn(q="What is alpha?", audit_mode="deterministic", progress=True))
    assert _shape(asked) == ["retrieval", "delta*", "stage", "done"]
    assert asked[-2][1] == {"stage": "checking"}
    assert _shown(asked) == DISPLAY
    served(_LLM())
    assert _shape(_run(S.QueryIn(q="What is alpha?", audit_mode="deterministic"))) \
        == ["retrieval", "delta*", "done"]                     # 2.1 clients see 2.1
    served(_LLM())
    assert _shape(_run(S.QueryIn(q="What is alpha?", audit_mode="off", progress=True))) \
        == ["retrieval", "delta*", "done"]                     # no audit, no checking step


def test_an_effort_reaches_the_generator_and_an_unknown_one_is_refused(served, monkeypatch):
    gen = served(_LLM())
    seen = []
    monkeypatch.setattr(S, "_generator_for", lambda provider, model, effort=None: seen.append(effort) or gen)
    _run(S.QueryIn(q="What is alpha?", effort="high"))
    _run(S.QueryIn(q="What is alpha?"))
    assert seen == ["high", None]
    with pytest.raises(ValueError):
        S.QueryIn(q="x", effort="turbo")


def test_an_effort_alone_keeps_the_running_backend_and_model(monkeypatch):
    calls = []
    default = SimpleNamespace(llm=SimpleNamespace(backend="claude", provider="anthropic", model="claude-opus-5-5"))
    monkeypatch.setitem(S._STATE, "rag", SimpleNamespace(generator=default))
    monkeypatch.setitem(S._STATE, "generators", {})
    monkeypatch.setitem(S._STATE, "cfg", object())
    monkeypatch.setattr(S, "_provider_catalog", lambda: [])
    monkeypatch.setattr(S.LLMClient, "from_provider_override",
                        lambda cfg, backend, model=None, role="generation", effort=None:
                        calls.append((backend, model, effort)) or SimpleNamespace())
    monkeypatch.setattr(S.Generator, "from_config", lambda cfg, llm: "gen")
    assert S._generator_for(None, None, "max") == "gen"
    assert calls == [("claude", "claude-opus-5-5", "max")]
    assert S._generator_for(None, None) is default
