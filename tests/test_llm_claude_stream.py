"""Claude generation on current models, and streaming, in src/llm/llm_client.py (0.34).

What must hold: a current Claude model never gets a sampling parameter (Claude
Opus/Sonnet 5.5 answer one with a 400) while older ones and MiniMax keep their
temperature; generation.effort reaches a Claude model as output_config.effort when it
takes that level; a provider's thinking_headroom is added to every call's max_tokens,
and a budget the SDK refuses as a plain request goes as a stream; a refusal is an
error, never an empty answer; a reply cut off at max_tokens says so in stop_reason; a
refusal-fallback answer names the model that wrote it and counts every attempt's
tokens; the server-side refusal fallback is on for the models the claude-api skill
names and off for Haiku; stream() yields the text and returns the same LLMResponse.

The real anthropic / openai SDKs run over an httpx.MockTransport, so a wrong SDK
keyword fails here. No network: every request is answered in-process.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anthropic
import httpx
import openai
import pytest

from src.llm.llm_client import FALLBACK_BETA, EmptyReplyError, LLMClient, LLMResponse, RefusalError
from src.utils.config_loader import Config

ROOT = Path(__file__).resolve().parents[1]
SAMPLING = ("temperature", "top_p", "top_k")


def _message(content, stop_reason="end_turn", model="claude-opus-5-5", **extra):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": model,
            "content": content, "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 11, "output_tokens": 7}, **extra}


def _sse(events) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def _anthropic(model, reply, **settings):
    """An LLMClient whose real Anthropic SDK client answers every request with `reply`
    (a JSON message, or a list of stream events); returns (client, requests seen)."""
    seen = []

    def handler(request):
        seen.append({"path": request.url.path, "beta": request.headers.get("anthropic-beta"),
                     "body": json.loads(request.content)})
        if isinstance(reply, list):
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=_sse(reply))
        return httpx.Response(200, json=reply)
    llm = LLMClient(provider="anthropic", model=model, api_key="test-key",
                    base_url="http://anthropic.test", backend=settings.pop("backend", "claude"),
                    **settings)
    llm._client = anthropic.Anthropic(api_key="test-key", base_url="http://anthropic.test",
                                      max_retries=0,
                                      http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return llm, seen


def _drain(gen):
    """Every item a generator yields, and its return value."""
    items = []
    while True:
        try:
            items.append(next(gen))
        except StopIteration as stop:
            return items, stop.value


def _stream_events(*texts, stop="end_turn", stop_details=None, between=None):
    """A Messages stream: one text block per text (a `between` block may sit after the first)."""
    events = [{"type": "message_start",
               "message": _message([], stop_reason=None) | {"usage": {"input_tokens": 11, "output_tokens": 1}}}]
    blocks = [{"type": "text", "text": t} for t in texts]
    if between:
        blocks.insert(1, between)
    for i, block in enumerate(blocks):
        if block["type"] == "text":
            events += [{"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}},
                       {"type": "content_block_delta", "index": i,
                        "delta": {"type": "text_delta", "text": block["text"]}}]
        else:
            events.append({"type": "content_block_start", "index": i, "content_block": block})
        events.append({"type": "content_block_stop", "index": i})
    delta = {"stop_reason": stop, "stop_sequence": None}
    if stop_details:
        delta["stop_details"] = stop_details
    return events + [{"type": "message_delta", "delta": delta, "usage": {"output_tokens": 9}},
                     {"type": "message_stop"}]


# ------------------------------------------------------------- request shape

def test_claude_gets_no_sampling_parameter_and_minimax_keeps_its_temperature():
    for model in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2"):
        llm, seen = _anthropic(model, _message([{"type": "text", "text": "ok"}], model=model))
        assert llm.complete("sys", "usr", temperature=0.3, max_tokens=50).text == "ok"
        assert not set(SAMPLING) & set(seen[0]["body"]), model
    # MiniMax speaks the same protocol: its request is exactly what it always was.
    llm, seen = _anthropic("MiniMax-M3", _message([{"type": "text", "text": "ok"}], model="MiniMax-M3"),
                           effort="high")
    llm.complete("sys", "usr", max_tokens=50)
    assert seen[0]["path"] == "/v1/messages" and seen[0]["beta"] is None
    assert seen[0]["body"] == {"model": "MiniMax-M3", "system": "sys", "max_tokens": 50,
                               "temperature": 0.1, "messages": [{"role": "user", "content": "usr"}]}


def test_effort_reaches_claude_as_output_config_and_null_sends_none():
    llm, seen = _anthropic("claude-opus-5-5", _message([{"type": "text", "text": "ok"}]), effort="low")
    llm.complete("sys", "usr")
    assert seen[0]["body"]["output_config"] == {"effort": "low"}
    llm, seen = _anthropic("claude-opus-5-5", _message([{"type": "text", "text": "ok"}]))
    llm.complete("sys", "usr")
    assert "output_config" not in seen[0]["body"]


@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"])
def test_the_refusal_fallback_is_on_by_default_where_the_skill_puts_it(model):
    llm, seen = _anthropic(model, _message([{"type": "text", "text": "ok"}], model=model))
    llm.complete("sys", "usr")
    assert seen[0]["beta"] == FALLBACK_BETA and seen[0]["body"]["fallbacks"] == "default"


def test_haiku_and_a_switched_off_fallback_send_no_fallback():
    for model, settings in (("claude-haiku-5-5", {}), ("claude-opus-5-5", {"refusal_fallback": False})):
        llm, seen = _anthropic(model, _message([{"type": "text", "text": "ok"}], model=model), **settings)
        llm.complete("sys", "usr")
        assert seen[0]["beta"] is None and "fallbacks" not in seen[0]["body"], model


def test_the_claude_settings_come_from_config_and_a_typo_fails_at_startup(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    entry = {"kind": "anthropic", "base_url": "http://anthropic.test", "model": "claude-opus-5-5",
             "api_key_env": "ANTHROPIC_API_KEY"}

    def build(generation, spec=entry):
        return LLMClient.from_config(Config({"providers": {"claude": spec},
                                             "generation": {"provider": "claude", **generation}}, ROOT))
    llm = build({"effort": "xhigh", "refusal_fallback": False})
    assert (llm.effort, llm.refusal_fallback, llm.streams) == ("xhigh", False, True)
    assert (build({}).effort, build({}).refusal_fallback) == (None, True)          # absent = defaults
    assert build({}, {**entry, "stream": False}).streams is False
    with pytest.raises(ValueError, match=r"generation\.effort = 'hihg'"):
        build({"effort": "hihg"})
    with pytest.raises(ValueError, match=r"generation\.refusal_fallback = 'yes'"):
        build({"refusal_fallback": "yes"})
    with pytest.raises(ValueError, match=r"providers\.claude\.stream = 'no'"):
        build({}, {**entry, "stream": "no"})
    # The reserved legacy name reads the same keys.
    legacy = LLMClient.from_provider_override(
        Config({"generation": {"effort": "medium"}}, ROOT), "anthropic", model="claude-sonnet-5-5")
    assert (legacy.effort, legacy.model) == ("medium", "claude-sonnet-5-5")


def test_temperature_and_effort_go_only_to_the_claude_models_that_take_them():
    # model: (temperature sent?, the effort sent for "xhigh", for "high", for "max")
    cases = {"claude-opus-5-5": (False, "xhigh", "high", "max"),
             "claude-opus-4-7": (False, "xhigh", "high", "max"),
             "claude-sonnet-4-6": (True, None, "high", "max"),   # no xhigh before Opus 4.7
             "claude-opus-4-6": (True, None, "high", "max"),
             "claude-opus-4-5": (True, None, None, None),        # its effort needed a beta header
             "claude-haiku-4-5": (True, None, None, None)}       # no effort parameter at all
    for model, (temperature, xhigh, high, max_) in cases.items():
        for effort, expected in (("xhigh", xhigh), ("high", high), ("max", max_)):
            llm, seen = _anthropic(model, _message([{"type": "text", "text": "ok"}], model=model),
                                   effort=effort)
            llm.complete("sys", "usr", temperature=0.3)
            body = seen[0]["body"]
            assert body.get("temperature") == (0.3 if temperature else None), model
            assert body.get("output_config", {}).get("effort") == expected, (model, effort)


def test_thinking_headroom_is_added_to_every_calls_budget(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    entry = {"kind": "anthropic", "base_url": "http://anthropic.test", "model": "claude-opus-5-5",
             "api_key_env": "ANTHROPIC_API_KEY", "thinking_headroom": 8000}

    def build(spec, model=None):
        generation = {"provider": "claude", "max_tokens": 2500, **({"model": model} if model else {})}
        return LLMClient.from_config(Config({"providers": {"claude": spec}, "generation": generation}, ROOT))
    sent = []

    def handler(request):
        body = json.loads(request.content)
        sent.append(body["max_tokens"])
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=_sse(_stream_events("ok")))
        return httpx.Response(200, json=_message([{"type": "text", "text": "ok"}]))

    def on_mock(llm):
        llm._client = anthropic.Anthropic(
            api_key="test-key", base_url="http://anthropic.test", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        return llm
    llm = on_mock(build(entry))
    llm.complete("sys", "usr")                      # the answer: generation.max_tokens
    llm.complete("sys", "usr", max_tokens=500)      # the audit's verdicts
    _drain(llm.stream("sys", "usr", max_tokens=200))
    assert sent == [10_500, 8_500, 8_200]
    # A Claude model that thinks only when asked gets none: Haiku 4.5's output limit is 64K.
    for older in ("claude-haiku-4-5", "claude-opus-4-8"):
        sent.clear()
        on_mock(build(entry, older)).complete("sys", "usr")
        assert sent == [2_500], older
    assert build({**entry, "thinking_headroom": None}).thinking_headroom == 0     # null = none
    for bad in ("lots", -1, True, 2.5):
        with pytest.raises(ValueError, match=r"providers\.claude\.thinking_headroom = "):
            build({**entry, "thinking_headroom": bad})


def test_a_budget_above_the_sdks_plain_request_limit_goes_as_a_stream():
    # The SDK refuses a plain request above about 21,333 max_tokens (10 minutes):
    # complete() streams it instead and returns the same LLMResponse.
    llm, seen = _anthropic("claude-opus-5-5", _stream_events("Alpha [1]."))
    resp = llm.complete("sys", "usr", max_tokens=32_000)
    assert (seen[0]["body"]["stream"], seen[0]["body"]["max_tokens"]) == (True, 32_000)
    assert (resp.text, resp.stop_reason) == ("Alpha [1].", "end_turn")
    llm, seen = _anthropic("claude-opus-5-5", _message([{"type": "text", "text": "ok"}]))
    llm.complete("sys", "usr", max_tokens=21_333)   # the SDK still takes this one plain
    # A call with its own timeout (the audit's) stays plain, as the SDK allows: on a
    # stream, the timeout would bound each read and no longer the whole wait.
    assert llm.complete("sys", "usr", max_tokens=32_000, timeout=45).text == "ok"
    assert [("stream" in s["body"], s["body"]["max_tokens"]) for s in seen] == [
        (False, 21_333), (False, 32_000)]


def _either(timeout=None, **settings):
    """A Claude LLMClient whose real SDK client carries `timeout` (else the client's own
    timeout_s, as _build_client sets it) and answers a plain request with a message and a
    stream with events; returns (client, [(streamed?, max_tokens), ...])."""
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append((bool(body.get("stream")), body["max_tokens"]))
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=_sse(_stream_events("ok")))
        return httpx.Response(200, json=_message([{"type": "text", "text": "ok"}]))
    llm = LLMClient(provider="anthropic", model="claude-opus-5-5", api_key="test-key",
                    base_url="http://anthropic.test", backend="claude", **settings)
    llm._client = anthropic.Anthropic(api_key="test-key", base_url="http://anthropic.test", max_retries=0,
                                      timeout=llm.timeout_s if timeout is None else timeout,
                                      http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return llm, seen


def test_a_reply_the_sdk_expects_to_outlast_the_clients_timeout_goes_as_a_stream():
    # A plain request's timeout bounds the whole reply. The SDK expects 3600 s per 128,000
    # max_tokens, so at the default 300 s anything above 10,666 would time out and be
    # retried at full cost (N5): it streams, and the timeout then bounds each read.
    llm, seen = _either()
    for n in (10_666, 10_667):
        assert llm.complete("sys", "usr", max_tokens=n).text == "ok"
    # A call with its own timeout (the audit's) stays plain, so that timeout bounds the wait.
    assert llm.complete("sys", "usr", max_tokens=14_000, timeout=45).text == "ok"
    assert seen == [(False, 10_666), (True, 10_667), (False, 14_000)]
    # A knowledge-map role: 6,000 max_tokens plus 8,000 of thinking_headroom, about 394 s.
    llm, seen = _either(thinking_headroom=8000)
    llm.complete("sys", "usr", max_tokens=6000)
    assert seen == [(True, 14_000)]
    # Its client carries knowledge_map.request_timeout_s (llm_step.py), not timeout_s:
    # that is the client's timeout too, and the limit follows it.
    llm, seen = _either(timeout=240.0)
    for n in (8_533, 8_534):
        llm.complete("sys", "usr", max_tokens=n)
    assert seen == [(False, 8_533), (True, 8_534)]
    # Never above the SDK's own 10-minute limit, whatever the timeout.
    llm, seen = _either(timeout=1200.0)
    for n in (21_333, 21_334):
        llm.complete("sys", "usr", max_tokens=n)
    assert seen == [(False, 21_333), (True, 21_334)]


# ------------------------------------------------------------------ refusals

def test_a_refusal_is_an_error_never_an_empty_answer():
    llm, _ = _anthropic("claude-haiku-5-5", _message(
        [], stop_reason="refusal", model="claude-haiku-5-5",
        stop_details={"type": "refusal", "category": "cyber", "explanation": "policy"}))
    with pytest.raises(RefusalError, match=r"claude-haiku-5-5 declined .*category cyber.*: policy"):
        llm.complete("sys", "usr")


def test_a_refusal_mid_stream_raises_after_the_partial_text():
    llm, _ = _anthropic("claude-haiku-5-5", _stream_events(
        "Partial", stop="refusal", stop_details={"type": "refusal", "category": "bio"}))
    gen = llm.stream("sys", "usr")
    assert next(gen) == "Partial"
    with pytest.raises(RefusalError, match="category bio"):
        next(gen)


def test_a_reply_that_spent_max_tokens_thinking_is_an_error():
    llm, _ = _anthropic("claude-opus-5-5", _message(
        [{"type": "thinking", "thinking": "", "signature": "s"}], stop_reason="max_tokens"))
    with pytest.raises(RuntimeError, match=r"spent all 64 max_tokens before writing any answer "
                                           r"text: a Claude model's thinking counts against it: "
                                           r"raise max_tokens or providers\.claude\.thinking_headroom, "
                                           r"or lower the effort") as raised:
        llm.complete("sys", "usr", max_tokens=64)
    # The same class as the OpenAI-compatible path's: a reply with no text, not a failed request.
    assert type(raised.value).__name__ == "EmptyReplyError"
    # The reserved legacy provider has no providers: entry, so no thinking_headroom to name.
    llm, _ = _anthropic("claude-opus-5-5", _message(
        [{"type": "thinking", "thinking": "", "signature": "s"}], stop_reason="max_tokens"),
        backend="anthropic")
    with pytest.raises(RuntimeError, match=r"counts against it: raise max_tokens, or lower the effort$"):
        llm.complete("sys", "usr", max_tokens=64)


@pytest.mark.parametrize("content", [[], [{"type": "thinking", "thinking": "", "signature": "s"}],
                                     [{"type": "text", "text": " \n"}]])
def test_a_finished_claude_reply_without_text_is_an_error(content):
    # stop_reason end_turn, but nothing was written: complete() and stream() both say so.
    llm, _ = _anthropic("claude-opus-5-5", _message(content))
    with pytest.raises(EmptyReplyError, match=r"claude-opus-5-5 returned an empty reply .*end_turn"):
        llm.complete("sys", "usr")
    llm, _ = _anthropic("claude-opus-5-5", _stream_events())
    with pytest.raises(EmptyReplyError, match="empty reply"):
        _drain(llm.stream("sys", "usr"))


def test_a_model_that_is_not_claude_gets_no_claude_advice():
    # MiniMax on the same protocol: thinking and effort are not its knobs.
    llm, _ = _anthropic("MiniMax-M3", _message(
        [{"type": "thinking", "thinking": "", "signature": "s"}], stop_reason="max_tokens",
        model="MiniMax-M3"), backend="minimax")
    with pytest.raises(RuntimeError) as failed:
        llm.complete("sys", "usr", max_tokens=64)
    assert str(failed.value) == ("MiniMax-M3 spent all 64 max_tokens before writing any "
                                 "answer text: raise max_tokens or providers.minimax.thinking_headroom")


def test_a_reply_cut_off_at_max_tokens_says_so_in_stop_reason():
    # Text, then max_tokens: not an error, and never a finished answer either.
    llm, _ = _anthropic("claude-opus-5-5", _message([{"type": "text", "text": "Alpha is the fir"}],
                                                    stop_reason="max_tokens"))
    assert (llm.complete("sys", "usr").stop_reason, llm.complete("sys", "usr").text) == (
        "max_tokens", "Alpha is the fir")
    llm, _ = _anthropic("claude-opus-5-5", _stream_events("Alpha is the fir", stop="max_tokens"))
    assert _drain(llm.stream("sys", "usr"))[1].stop_reason == "max_tokens"
    assert _anthropic("claude-opus-5-5", _message([{"type": "text", "text": "ok"}]))[0].complete(
        "sys", "usr").stop_reason == "end_turn"
    # OpenAI-compatible: "length" reads max_tokens, "stop" reads end_turn, streamed or not.
    for finish, reads in (("length", "max_tokens"), ("stop", "end_turn")):
        streamed = _openai(_chunks([{"index": 0, "delta": {"content": "Alpha"}, "finish_reason": finish}]))
        assert _drain(streamed.stream("sys", "usr"))[1].stop_reason == reads
        whole = json.dumps({"id": "c", "object": "chat.completion", "created": 1, "model": "m",
                            "choices": [{"index": 0, "finish_reason": finish,
                                         "message": {"role": "assistant", "content": "Alpha"}}]})
        assert _openai(whole.encode(), "application/json").complete("sys", "usr").stop_reason == reads


FALLBACK_SWITCH = {"type": "fallback", "from": {"model": "claude-opus-5-5"},
                   "to": {"model": "claude-opus-4-8"}}
# The declined attempt, then the fallback model's: the top-level usage counts only the second.
ATTEMPTS = [{"type": "message", "input_tokens": 11, "output_tokens": 0,
             "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
            {"type": "fallback_message", "input_tokens": 11, "output_tokens": 7,
             "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}]


def test_a_fallback_answer_names_the_model_that_wrote_it_and_counts_every_attempt():
    switched = {"from": "claude-opus-5-5", "to": "claude-opus-4-8"}
    reply = _message([FALLBACK_SWITCH, {"type": "text", "text": "ok"}], model="claude-opus-4-8")
    reply["usage"] = {"input_tokens": 11, "output_tokens": 7, "iterations": ATTEMPTS}
    resp = _anthropic("claude-opus-5-5", reply)[0].complete("sys", "usr")
    assert (resp.text, resp.model, resp.fallback) == ("ok", "claude-opus-4-8", switched)
    assert resp.usage == {"input_tokens": 22, "output_tokens": 7}
    # Sticky routing: the API sends the turn straight to the fallback model, with no
    # fallback block; the fallback_message attempt still says who answered.
    sticky = _message([{"type": "text", "text": "ok"}], model="claude-opus-4-8")
    sticky["usage"] = {"input_tokens": 11, "output_tokens": 7, "iterations": ATTEMPTS[1:]}
    assert _anthropic("claude-opus-5-5", sticky)[0].complete("sys", "usr").fallback == switched
    # A stream: message_start names the model asked for, the switch block the one that answered.
    events = _stream_events("Hello ", "world", between=FALLBACK_SWITCH)
    events[-2]["usage"] = {"output_tokens": 7, "iterations": ATTEMPTS}
    resp = _drain(_anthropic("claude-opus-5-5", events)[0].stream("sys", "usr"))[1]
    assert (resp.model, resp.fallback, resp.usage) == (
        "claude-opus-4-8", switched, {"input_tokens": 22, "output_tokens": 7})
    # No fallback, nothing reported.
    plain = _anthropic("claude-opus-5-5", _message([{"type": "text", "text": "ok"}]))[0]
    assert (plain.complete("sys", "usr").fallback, plain.complete("sys", "usr").model) == (
        None, "claude-opus-5-5")


# ----------------------------------------------------------------- streaming

def test_the_anthropic_stream_yields_text_and_returns_what_complete_would():
    reply = _message([{"type": "text", "text": "Alpha [1]. "}, {"type": "text", "text": "CONFIDENCE: HIGH"}])
    llm, _ = _anthropic("claude-opus-5-5", reply, effort="low")
    whole = llm.complete("sys", "usr")
    llm, seen = _anthropic("claude-opus-5-5", _stream_events("Alpha [1]. ", "CONFIDENCE: HIGH"), effort="low")
    deltas, resp = _drain(llm.stream("sys", "usr"))
    assert deltas == ["Alpha [1]. ", "CONFIDENCE: HIGH"]
    assert isinstance(resp, LLMResponse)
    assert (resp.text, resp.model, resp.provider) == (whole.text, whole.model, whole.provider)
    assert resp.usage == {"input_tokens": 11, "output_tokens": 9}
    body = seen[0]["body"]
    assert body["stream"] is True and body["output_config"] == {"effort": "low"}
    assert not set(SAMPLING) & set(body) and seen[0]["beta"] == FALLBACK_BETA


def test_a_mid_stream_fallback_keeps_one_coherent_text():
    # The fallback model continues from the declined partial; the `fallback` block
    # marking the switch is not answer text.
    switch = {"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": "claude-opus-4-8"}}
    llm, _ = _anthropic("claude-opus-5-5", _stream_events("Hello ", "world", between=switch))
    deltas, resp = _drain(llm.stream("sys", "usr"))
    assert deltas == ["Hello ", "world"] and resp.text == "Hello world"
    # message_start named the model asked for; the switch names the one that answered
    assert resp.model == "claude-opus-4-8"


def test_a_stream_cut_off_before_message_stop_is_an_error():
    # A proxy that closes the body cleanly after its upstream failed: no message_delta
    # and no message_stop. The text so far is not a finished answer.
    llm, _ = _anthropic("claude-opus-5-5", _stream_events("Alpha is")[:-2])
    gen = llm.stream("sys", "usr")
    assert next(gen) == "Alpha is"
    with pytest.raises(RuntimeError, match="ended before the message was finished"):
        next(gen)


def _openai(body: bytes, content_type: str = "text/event-stream") -> LLMClient:
    """An OpenAI-kind LLMClient whose real SDK client is answered with `body`."""
    def handler(request):
        return httpx.Response(200, headers={"content-type": content_type}, content=body)
    llm = LLMClient(provider="openai", model="auto", api_key="x", base_url="http://proxy.test/v1")
    llm._client = openai.OpenAI(api_key="x", base_url="http://proxy.test/v1", max_retries=0,
                                http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return llm


def _chunks(*choices) -> bytes:
    return ("".join(f"data: {json.dumps({'id': 'c', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'm', 'choices': c})}\n\n"
                    for c in choices) + "data: [DONE]\n\n").encode()


def test_an_endpoint_that_does_not_stream_is_an_error_not_an_empty_answer():
    # It ignores stream=true and answers one JSON completion: the stream has no chunk.
    whole = json.dumps({"id": "c", "object": "chat.completion", "created": 1, "model": "m",
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": "Alpha [1]."}}]})
    with pytest.raises(RuntimeError, match="no chunk at all.*set `stream: false`"):
        _drain(_openai(whole.encode(), "application/json").stream("sys", "usr"))
    # A compatible server may leave finish_reason out of its chunks: still an answer.
    deltas, resp = _drain(_openai(_chunks(
        [{"index": 0, "delta": {"content": "Alpha [1]."}, "finish_reason": None}])).stream("sys", "usr"))
    assert deltas == ["Alpha [1]."] and resp.text == "Alpha [1]."


def test_a_streamed_refusal_is_a_refusal():
    # As complete() reports it, also when some text came before it.
    for first in ({"role": "assistant"}, {"content": "Sure, "}):
        gen = _openai(_chunks([{"index": 0, "delta": first, "finish_reason": None}],
                              [{"index": 0, "delta": {"refusal": "I can't help "}, "finish_reason": None}],
                              [{"index": 0, "delta": {"refusal": "with that."}, "finish_reason": None}],
                              [{"index": 0, "delta": {}, "finish_reason": "stop"}])).stream("sys", "usr")
        with pytest.raises(RefusalError, match="declined to answer: I can't help with that"):
            _drain(gen)


def test_an_openai_chunk_without_a_delta_is_skipped():
    llm = _openai(_chunks([{"index": 0, "finish_reason": None}],
                          [{"index": 0, "delta": None, "finish_reason": None}],
                          [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": "stop"}]))
    deltas, resp = _drain(llm.stream("sys", "usr"))
    assert deltas == ["Hi"] and resp.text == "Hi"


def test_the_openai_stream_yields_text_and_reads_usage_off_the_last_chunk():
    chunks = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]},
              {"choices": [{"index": 0, "delta": {"content": "Hi "}, "finish_reason": None}]},
              {"choices": [{"index": 0, "delta": {"content": "there"}, "finish_reason": "stop"}]},
              {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}]
    body = "".join(f"data: {json.dumps({'id': 'c', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'routed/model', **c})}\n\n"
                   for c in chunks) + "data: [DONE]\n\n"
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())
    llm = LLMClient(provider="openai", model="auto", api_key="x", base_url="http://proxy.test/v1")
    llm._client = openai.OpenAI(api_key="x", base_url="http://proxy.test/v1", max_retries=0,
                                http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    deltas, resp = _drain(llm.stream("sys", "usr", max_tokens=20))
    assert deltas == ["Hi ", "there"]
    assert (resp.text, resp.model) == ("Hi there", "routed/model")
    assert resp.usage == {"input_tokens": 5, "output_tokens": 2}
    assert seen[0]["stream"] is True and seen[0]["stream_options"] == {"include_usage": True}
    assert (seen[0]["temperature"], seen[0]["max_tokens"]) == (0.1, 20)
