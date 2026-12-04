"""/compare for the 0.34 demo's model tree (plan contract 2.5 and the orchestrator's
scope addition).

What must hold:
- GET /compare/options has a `model` dimension: one query-mode branch per entry of each
  AVAILABLE provider's `models:` list, postable as it is.
- Query-mode branches that differ only by model share one evidence set, and each
  Claude branch takes the fixed Claude path (no sampling parameters,
  generation.effort sent).
- The generation calls run concurrently, one worker per branch, also on one shared
  generator. The total time is about the slowest branch, not the sum. Rows keep
  request order, and each row reports its own generation.ms.

Offline throughout: stand-in pipelines, scripted generators, and the real anthropic
SDK over an httpx.MockTransport. No network and no :8051.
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

import anthropic
import httpx
import pytest
import yaml

import serve_api as S
from src.retrieval.retriever import RetrievedDoc
from src.utils.config_loader import Config

DOCS = [RetrievedDoc(id="a", text="Alpha is the first letter of the Greek alphabet.",
                     metadata={"filename": "a.md"}),
        RetrievedDoc(id="b", text="Beta follows alpha.", metadata={"filename": "b.md"})]
CLAUDE = {"kind": "anthropic", "base_url": "http://anthropic.test", "model": "claude-opus-5-5",
          "api_key_env": "ANTHROPIC_API_KEY"}
TREE = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")
KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "FREELLMAPI_API_KEY",
        "MINIMAX_API_KEY")


@pytest.fixture
def keys(monkeypatch):
    """Only a dummy Anthropic key: whatever a .env put in the process is masked."""
    for name in KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")


def _serve(monkeypatch, cfg: dict, generator=None, search=None):
    """A warm-pipeline stand-in over DOCS with `cfg` as the loaded config."""
    monkeypatch.setattr(S, "_HISTORY", deque(maxlen=50))
    monkeypatch.setitem(S._STATE, "cfg", Config(cfg, ROOT))
    monkeypatch.setitem(S._STATE, "generators", {})
    monkeypatch.setitem(S._STATE, "rag", SimpleNamespace(
        presets={},
        generator=generator or SimpleNamespace(
            llm=SimpleNamespace(backend="default", provider="openai", model="default-model")),
        search=search or (lambda q, **kw: (list(DOCS), {"rerank_mode": "lexical"}))))


# ----------------------------------------------------------- /compare/options

def test_the_model_dimension_lists_every_providers_models_marked_like_the_provider(monkeypatch, keys):
    _serve(monkeypatch, {"providers": {
        "claude": {**CLAUDE, "models": [
            {"id": "claude-haiku-5-5", "label": "Claude Haiku 5.5", "note": "$0.10 / $0.50"},
            {"id": "claude-sonnet-5-5", "label": "Claude Sonnet 5.5"},
            "claude-opus-5-5"]},
        # no key: its models are listed, marked unavailable with the reason
        "gemini_api": {"kind": "openai", "base_url": "http://gemini.test/v1", "model": "g",
                       "api_key_env": "GEMINI_API_KEY", "models": ["gemini-3.5-flash-lite"]},
        # no models: list at all
        "freellmapi": {"kind": "openai", "base_url": "http://localhost:3001/v1", "model": "auto"},
        # needs no key; a slash and a colon are not branch-id characters; three bad items
        "router": {"kind": "openai", "base_url": "http://router.test/v1", "model": "r",
                   "models": ["meta/llama-4:free", 7, {"id": "x", "label": 3}, "meta/llama-4:free"]},
    }})
    options = S.compare_options()
    model = options["dimensions"]["model"]
    assert model["mode"] == "query"
    up = {"available": True, "unavailable_reason": None}
    claude_efforts = {"efforts": ["low", "medium", "high", "xhigh", "max"]}   # 0.35: what effort each takes
    assert model["branches"] == [
        {"id": "model_claude_claude-haiku-5-5", "label": "Claude Haiku 5.5", "note": "$0.10 / $0.50",
         "provider": "claude", "model": "claude-haiku-5-5", **up, **claude_efforts},
        {"id": "model_claude_claude-sonnet-5-5", "label": "Claude Sonnet 5.5", "note": None,
         "provider": "claude", "model": "claude-sonnet-5-5", **up, **claude_efforts},
        {"id": "model_claude_claude-opus-5-5", "label": "claude-opus-5-5", "note": None,
         "provider": "claude", "model": "claude-opus-5-5", **up, **claude_efforts},
        {"id": "model_gemini_api_gemini-3.5-flash-lite", "label": "gemini-3.5-flash-lite",
         "note": None, "provider": "gemini_api", "model": "gemini-3.5-flash-lite",
         "available": False,
         "unavailable_reason": "GEMINI_API_KEY is not set or is the wrong credential type", "efforts": []},
        {"id": "model_router_meta-llama-4-free", "label": "meta/llama-4:free", "note": None,
         "provider": "router", "model": "meta/llama-4:free", **up, "efforts": []},
    ]
    # an unavailable model says so the way its provider branch does
    gemini = next(b for b in options["dimensions"]["provider"]["branches"]
                  if b["provider"] == "gemini_api")
    assert model["branches"][3]["unavailable_reason"] == gemini["unavailable_reason"]
    assert model["problems"] == [
        "providers.router.models[1]: expected a model id, or a mapping with a non-empty id",
        "providers.router.models[2] (x): label and note must be strings",
        "providers.router.models[3]: meta/llama-4:free is listed twice",
    ]
    # Every branch posts as it is (the extra keys are ignored); the demo's three make
    # one query tree.
    branches = [S.CompareBranchIn(**b) for b in model["branches"]]
    S.CompareIn(q="q", mode="query", branches=branches[:3])
    assert [(b.provider, b.model) for b in branches[:3]] == [("claude", m) for m in (
        "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")]
    # The provider dimension is what it was: every provider, unavailable ones marked.
    assert [(b["provider"], b["available"]) for b in options["dimensions"]["provider"]["branches"]] == [
        ("claude", True), ("gemini_api", False), ("freellmapi", True), ("router", True)]
    assert set(options["dimensions"]["provider"]["branches"][0]) == {
        "id", "label", "provider", "available", "unavailable_reason"}


def test_the_shipped_claude_entry_lists_haiku_sonnet_opus_fable(monkeypatch, keys):
    example = yaml.safe_load((ROOT / "config.example.yaml").read_text(encoding="utf-8"))
    assert example["generation"]["effort"] == "low"
    claude = example["providers"]["claude"]
    assert claude["model"] == "claude-opus-5-5"
    assert "most capable" in claude["models"][-1]["note"]
    _serve(monkeypatch, example)
    claude_branches = [b for b in S.compare_options()["dimensions"]["model"]["branches"]
                       if b["provider"] == "claude"]
    assert [b["model"] for b in claude_branches] == [
        "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"]


# ------------------------------------------- shared evidence, the Claude path

def test_model_branches_share_one_evidence_set_and_each_takes_the_claude_path(monkeypatch, keys):
    """The real _generator_for -> LLMClient -> anthropic SDK path, over a mock transport
    that records what each branch sent."""
    searched, sent = [], []

    def search(q, **kw):
        searched.append(kw)
        return list(DOCS), {"rerank_mode": "lexical"}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append({"model": body["model"], "body": body,
                     "beta": request.headers.get("anthropic-beta", "")})
        return httpx.Response(200, json={
            "id": "msg", "type": "message", "role": "assistant", "model": body["model"],
            "content": [{"type": "text",
                         "text": "Alpha is the first letter [1].\n\nCONFIDENCE: HIGH"}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 120, "output_tokens": 30}})

    _serve(monkeypatch, {"providers": {"claude": {**CLAUDE, "models": list(TREE)}},
                         "generation": {"provider": "claude", "model": "claude-opus-5-5",
                                        "temperature": 0.1, "effort": "low"}},
           search=search)
    for model in TREE:       # the cached generators the tree will use, on the mock transport
        S._generator_for("claude", model).llm._client = anthropic.Anthropic(
            api_key="test-key-not-real", base_url="http://anthropic.test", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    out = S.compare(S.CompareIn(q="What is alpha?", mode="query", branches=[
        S.CompareBranchIn(id=f"model_claude_{m}", provider="claude", model=m) for m in TREE]))

    assert len(searched) == 1                         # one retrieval for the whole tree
    assert sorted(s["model"] for s in sent) == sorted(TREE)
    prompts = {json.dumps(s["body"]["messages"]) for s in sent}
    assert len(prompts) == 1                          # the same evidence in every prompt
    for s in sent:
        body = s["body"]
        assert not {"temperature", "top_p", "top_k"} & set(body), s["model"]
        assert body["output_config"] == {"effort": "low"}, s["model"]
        # The refusal fallback rides on Opus and Sonnet; Haiku has none.
        fallback = s["model"] != "claude-haiku-5-5"
        assert (body.get("fallbacks") == "default") is fallback, s["model"]
        assert ("server-side-fallback" in s["beta"]) is fallback, s["model"]
    assert [row["id"] for row in out["branches"]] == [f"model_claude_{m}" for m in TREE]
    for row, model in zip(out["branches"], TREE):
        assert (row["error"], row["confidence"]) == (None, "HIGH"), row
        assert (row["generation"]["backend"], row["generation"]["model"]) == ("claude", model)
        assert row["generation"]["usage"] == {"input_tokens": 120, "output_tokens": 30}
        assert isinstance(row["generation"]["ms"], int) and row["generation"]["ms"] >= 0
        assert row["sources"] == out["branches"][0]["sources"]
    assert out["comparison"]["successful_branches"] == [f"model_claude_{m}" for m in TREE]


def test_a_branch_the_refusal_fallback_answered_names_the_model_that_wrote_it(monkeypatch, keys):
    """The demo's tree, where Sonnet 5.5's classifier declines and Claude Sonnet 5
    answers: that row keeps the model asked for, names the one that answered, and
    counts the declined attempt's tokens too. The real SDK path, over a mock transport."""
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        content = [{"type": "text", "text": "Alpha is the first letter [1].\n\nCONFIDENCE: HIGH"}]
        usage, served = {"input_tokens": 120, "output_tokens": 30}, body["model"]
        if body["model"] == "claude-sonnet-5-5":
            served = "claude-sonnet-5"
            content.insert(0, {"type": "fallback", "from": {"model": "claude-sonnet-5-5"},
                               "to": {"model": served}})
            usage["iterations"] = [
                {"type": type_, "input_tokens": 120, "output_tokens": out,
                 "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
                for type_, out in (("message", 0), ("fallback_message", 30))]
        return httpx.Response(200, json={
            "id": "msg", "type": "message", "role": "assistant", "model": served,
            "content": content, "stop_reason": "end_turn", "stop_sequence": None, "usage": usage})

    _serve(monkeypatch, {"providers": {"claude": {**CLAUDE, "models": list(TREE)}},
                         "generation": {"provider": "claude", "model": "claude-opus-5-5"}})
    for model in TREE:
        S._generator_for("claude", model).llm._client = anthropic.Anthropic(
            api_key="test-key-not-real", base_url="http://anthropic.test", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    out = S.compare(S.CompareIn(q="What is alpha?", mode="query", branches=[
        S.CompareBranchIn(id=f"model_claude_{m}", provider="claude", model=m) for m in TREE]))

    rows = {row["id"]: row["generation"] for row in out["branches"]}
    sonnet = rows["model_claude_claude-sonnet-5-5"]
    assert (sonnet["model"], sonnet["served_model"]) == ("claude-sonnet-5-5", "claude-sonnet-5")
    assert sonnet["fallback"] == {"from": "claude-sonnet-5-5", "to": "claude-sonnet-5"}
    assert sonnet["usage"] == {"input_tokens": 240, "output_tokens": 30}
    for model in ("claude-haiku-5-5", "claude-opus-5-5"):
        row = rows[f"model_claude_{model}"]
        assert (row["served_model"], row["fallback"], row["truncated"]) == (model, None, False)


# ------------------------------------------------------------------ concurrency

class _Sleeper:
    """A generator stand-in: meets the other branches at a barrier (so the test fails
    unless the calls overlap), then takes `seconds` to answer."""

    def __init__(self, model, seconds, barrier, log, fail=None):
        self.llm = SimpleNamespace(backend="claude", provider="anthropic", model=model)
        self.seconds, self.barrier, self.log, self.fail = seconds, barrier, log, fail

    def generate(self, q, docs, **kw):
        start = time.perf_counter()
        if self.barrier is not None:
            self.barrier.wait(timeout=5)
        time.sleep(self.seconds)
        self.log.append((self.llm.model, start, time.perf_counter(), [d.id for d in docs]))
        if self.fail:
            raise self.fail
        return SimpleNamespace(text=f"{self.llm.model} says alpha [1].", confidence="HIGH",
                               citations=[], verification=None, audit=None,
                               usage={"input_tokens": 1, "output_tokens": 2}, timings={})


def _tree(monkeypatch, generators: dict):
    _serve(monkeypatch, {"providers": {}})
    monkeypatch.setattr(S, "_generator_for", lambda provider, model: generators[model])


def test_branches_answer_concurrently_in_about_the_slowest_ones_time(monkeypatch):
    seconds = {"slow": 0.6, "fast": 0.2, "middle": 0.4}
    barrier, log = threading.Barrier(len(seconds)), []
    _tree(monkeypatch, {m: _Sleeper(m, s, barrier, log) for m, s in seconds.items()})
    t0 = time.perf_counter()
    out = S.compare(S.CompareIn(q="q", mode="query", branches=[
        S.CompareBranchIn(id=m, provider="claude", model=m) for m in seconds]))
    elapsed = time.perf_counter() - t0
    assert max(seconds.values()) <= elapsed < sum(seconds.values()) - 0.15, elapsed
    # They finished fast, middle, slow; the rows keep the request's order.
    assert [entry[0] for entry in log] == ["fast", "middle", "slow"]
    assert [row["id"] for row in out["branches"]] == list(seconds)
    for row in out["branches"]:
        assert row["error"] is None and row["answer"] == f"{row['id']} says alpha [1]."
        own = seconds[row["id"]] * 1000
        assert own - 20 <= row["generation"]["ms"] < own + 400, row["generation"]
        assert row["generation"]["usage"] == {"input_tokens": 1, "output_tokens": 2}
    assert all(entry[3] == ["a", "b"] for entry in log)


def test_branches_on_one_generator_answer_together_and_a_failure_stays_on_its_row(monkeypatch):
    # Two branches without provider/model share the warm generator (a preset or profile
    # comparison on one model). They answer at the same time as each other and as the
    # third branch: all three must meet at the barrier.
    log, barrier = [], threading.Barrier(3)
    shared = _Sleeper("shared", 0.2, barrier, log)
    failing = _Sleeper("failing", 0.1, barrier, log, fail=RuntimeError("upstream 529"))
    _serve(monkeypatch, {"providers": {}}, generator=shared)
    real = S._generator_for
    monkeypatch.setattr(S, "_generator_for",
                        lambda provider, model: failing if model == "failing" else real(provider, model))
    out = S.compare(S.CompareIn(q="q", mode="query", branches=[
        S.CompareBranchIn(id="first", top_k=3), S.CompareBranchIn(id="second", top_k=4),
        S.CompareBranchIn(id="other", provider="claude", model="failing")]))
    assert sorted(name for name, *_ in log) == ["failing", "shared", "shared"]
    first, second, other = out["branches"]
    assert first["error"] is None and second["error"] is None
    assert other["confidence"] == "ERROR"
    assert other["error"] == "Generation failed (RuntimeError: upstream 529)"
    assert (other["generation"]["stage"], other["generation"]["model"]) == ("request", "failing")
    assert other["generation"]["ms"] >= 80
