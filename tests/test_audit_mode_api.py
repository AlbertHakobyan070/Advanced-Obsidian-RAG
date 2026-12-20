"""audit_mode per call (0.33 T6): /query, /answer and /compare take the citation
audit's mode for one call, `main.py query --audit-mode` takes it on the CLI, and
RAGPipeline.query forwards it. The keyword reaches generate() only when set, so a
stand-in with the pre-0.33 signature generate(q, docs, max_tokens=None) keeps working.

Fully offline: fake pipelines and a scripted fake LLM; no model, index or backend.
The MCP check runs over tests/test_mcp_bridge.py's `live` fixture, imported with the
`apps` and `services` fixtures it requests; that file's private helpers are copied,
not imported.
"""
import json
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anyio
import pytest
from fastapi.testclient import TestClient
from mcp import Client

import serve_api as S
from src.generation.citation_audit import AUDIT_MODES
from src.generation.generator import Generator
from src.pipeline import RAGPipeline
from src.retrieval.retriever import RetrievedDoc
from src.utils.config_loader import Config
from test_mcp_bridge import apps, live, services  # noqa: F401  (fixtures; live requests the other two)

DOCS = [RetrievedDoc(id="a", text="Alpha is the first letter of the Greek alphabet.", metadata={"filename": "a.md"}),
        RetrievedDoc(id="b", text="Beta follows alpha.", metadata={"filename": "b.md"})]
# [1] restates its source, [2] shares no content word with its own, and [9] is past
# the two sources: the free checks flag [2] and [9].
ANSWER = ("Alpha is the first letter of the Greek alphabet [1]. Gamma rays are dangerous [2]. "
          "See also [9].\n\nCONFIDENCE: HIGH")
# The model's own overall says PASS although it judges [2] unsupported: audit.overall
# is computed from the verdicts (FLAG), never copied from that claim.
VERDICTS = json.dumps({"overall": "PASS", "verdicts": [
    {"citation": 1, "supported": True, "note": ""},
    {"citation": 2, "supported": False, "note": "not in the source"}]})
LLM = SimpleNamespace(provider="openai", model="fake", backend="fake")
BRANCHES = [S.CompareBranchIn(id="x"), S.CompareBranchIn(id="y")]


class _LLM:
    """Replies in order: an answer, then its verdicts when the LLM pass runs."""
    provider, model, backend = "openai", "fake", "fake"

    def __init__(self, *replies):
        self.replies = list(replies)

    def complete(self, **kw):
        return SimpleNamespace(text=self.replies.pop(0), usage=None)


class _Recorder:
    """A generator stand-in that records the keywords each call got."""
    llm = LLM

    def __init__(self):
        self.kwargs = []

    def generate(self, q, docs, **kw):
        self.kwargs.append(kw)
        return SimpleNamespace(text="ok", confidence="HIGH", citations=[], sources=docs, usage=None,
                               verification=None, audit=None, timings={})


def _install(monkeypatch, generator, search=None):
    """A warm-pipeline stand-in serving /query, /answer and /compare from DOCS."""
    rows = {"ids": [d.id for d in DOCS], "documents": [d.text for d in DOCS],
            "metadatas": [d.metadata for d in DOCS]}
    monkeypatch.setattr(S, "_HISTORY", deque(maxlen=50))
    monkeypatch.setitem(S._STATE, "rag", SimpleNamespace(
        generator=generator,
        search=search or (lambda q, **kw: (DOCS, {"rerank_mode": "lexical"})),
        retriever=SimpleNamespace(_get_collection=lambda: SimpleNamespace(get=lambda **kw: rows)),
        generated_mode="drop", provenance_map={}))


def _tools(server) -> dict:
    """tools/list over an in-process client (tests/test_mcp_bridge.py's _list)."""
    async def go():
        async with Client(server) as c:
            return {t.name: t for t in (await c.list_tools()).tools}
    return anyio.run(go)


@pytest.mark.parametrize("mode", AUDIT_MODES)
def test_audit_mode_reaches_generate_on_query_answer_and_compare(monkeypatch, mode):
    gen = _Recorder()
    _install(monkeypatch, gen)
    S.query(S.QueryIn(q="q", audit_mode=mode))
    S.answer(S.AnswerIn(q="q", docs=["a"], audit_mode=mode))
    S.compare(S.CompareIn(q="q", mode="query", audit_mode=mode, branches=BRANCHES))
    # one /query, one /answer, one per /compare branch; "off" is sent too: it beats a configured mode
    assert gen.kwargs == [{"max_tokens": None, "audit_mode": mode}] * 4


def test_unset_audit_mode_passes_no_keyword(monkeypatch):
    """The stand-ins written before 0.33 (nine of them) take generate(q, docs,
    max_tokens=None): an unset audit_mode reaching them as a keyword would turn
    every call into a TypeError, reported as confidence ERROR."""
    ans = SimpleNamespace(text="ok", confidence="HIGH", citations=[], sources=DOCS[:1], usage=None,
                          verification=None, timings={})          # no audit: a pre-0.33 answer
    calls = []

    def generate(q, docs, max_tokens=None):
        calls.append(max_tokens)
        return ans
    _install(monkeypatch, SimpleNamespace(llm=LLM, generate=generate))
    query = S.query(S.QueryIn(q="q"))
    answer = S.answer(S.AnswerIn(q="q", docs=["a"]))
    compare = S.compare(S.CompareIn(q="q", mode="query", branches=BRANCHES))
    assert query.confidence == answer.confidence == "HIGH"
    assert [row["confidence"] for row in compare["branches"]] == ["HIGH", "HIGH"]
    assert len(calls) == 4
    assert query.audit is None and answer.audit is None
    assert [row["audit"] for row in compare["branches"]] == [None, None]


def test_invalid_audit_mode_is_a_422(monkeypatch):
    monkeypatch.setitem(S.app.state._state, "guard_settings", None)
    client = TestClient(S.app, base_url="http://127.0.0.1")    # the request guard refuses Host: testserver
    bodies = (("/query", {"q": "x"}), ("/answer", {"q": "x", "docs": ["a"]}),
              ("/compare", {"q": "x", "mode": "query", "branches": [{"id": "a"}, {"id": "b"}]}))
    for bad in ("bogus", "Full", False):          # False: what YAML makes of an unquoted off
        for path, body in bodies:
            r = client.post(path, json={**body, "audit_mode": bad})
            assert r.status_code == 422, (path, bad)
            assert r.json()["detail"][0]["loc"][:2] == ["body", "audit_mode"], (path, bad)


def test_audit_mode_is_not_a_retrieval_field(monkeypatch):
    assert "audit_mode" not in S._RETRIEVAL_FIELDS
    for model in (S.QueryIn, S.AnswerIn, S.CompareIn):
        assert "audit_mode" in model.model_fields, model.__name__
    assert "audit_mode" not in S.CompareBranchIn.model_fields     # tree-level, like max_tokens
    searched = []

    def search(q, **kw):
        searched.append(kw)
        return DOCS, {"rerank_mode": "lexical"}
    _install(monkeypatch, _Recorder(), search=search)
    S.query(S.QueryIn(q="q", audit_mode="gated"))
    S.compare(S.CompareIn(q="q", mode="query", audit_mode="gated", branches=BRANCHES))
    assert len(searched) == 2 and all(set(kw) == set(S._RETRIEVAL_FIELDS) for kw in searched)


@pytest.mark.parametrize("call", [
    lambda: S.query(S.QueryIn(q="q", audit_mode="deterministic")),
    lambda: S.answer(S.AnswerIn(q="q", docs=["a", "b"], audit_mode="deterministic"))],
    ids=["query", "answer"])
def test_query_returns_audit_and_keeps_verification_null_under_deterministic(monkeypatch, call):
    llm = _LLM(ANSWER)
    _install(monkeypatch, Generator(llm))         # configured mode: off
    out = call()
    audit = out.audit
    assert audit["mode"] == "deterministic" and audit["flagged"] is True
    assert [c["n"] for c in audit["checks"] if c["flag"]] == [2]
    assert audit["dropped_markers"] == [9]
    # flagged, yet no LLM pass: deterministic never escalates
    assert (audit["escalated"], audit["overall"], audit["error"]) == (False, None, None)
    assert out.verification is None
    assert [c.supported for c in out.citations] == [None, None]
    assert llm.replies == []


class _ByPrompt:
    """Answers the answer prompt with ANSWER and the audit's verify prompt with VERDICTS,
    whatever order the branches call in: /compare runs their generation concurrently."""
    provider, model, backend = "openai", "fake", "fake"

    def __init__(self):
        self.calls = []

    def complete(self, **kw):
        verify = "Gamma rays" in kw["user"]          # only the answer under audit says it
        self.calls.append("verify" if verify else "answer")
        return SimpleNamespace(text=VERDICTS if verify else ANSWER, usage=None)


def test_compare_rows_keep_verification_and_audit(monkeypatch):
    llm = _ByPrompt()
    _install(monkeypatch, Generator(llm))
    out = S.compare(S.CompareIn(q="q", mode="query", audit_mode="full", branches=BRANCHES))
    for row in out["branches"]:
        assert [c["supported"] for c in row["citations"]] == [True, False], row["id"]
        assert row["verification"] == json.loads(VERDICTS)        # the model's reply, overall PASS
        assert (row["audit"]["mode"], row["audit"]["escalated"], row["audit"]["overall"]) == ("full", True, "FLAG")
    assert sorted(llm.calls) == ["answer", "answer", "verify", "verify"]
    # mode search generates nothing (a stray attempt would read ERROR), so audit_mode
    # is ignored and both keys stay null
    out = S.compare(S.CompareIn(q="q", audit_mode="full", branches=BRANCHES))
    for row in out["branches"]:
        assert (row["confidence"], row["error"]) == ("RETRIEVE_ONLY", None), row["id"]
        assert (row["verification"], row["audit"]) == (None, None), row["id"]


def test_retrieve_only_ignores_audit_mode(monkeypatch):
    def generate(*a, **kw):
        raise AssertionError("retrieve_only must not generate")
    searched = []

    def search(q, **kw):
        searched.append(kw)
        return DOCS, {"rerank_mode": "lexical"}
    _install(monkeypatch, SimpleNamespace(llm=LLM, generate=generate), search=search)
    out = S.query(S.QueryIn(q="q", retrieve_only=True, audit_mode="full"))
    assert out.confidence == "RETRIEVE_ONLY"
    assert out.audit is None and out.verification is None
    assert set(searched[0]) == set(S._RETRIEVAL_FIELDS)


def test_noetrix_query_schema_lists_the_four_audit_modes(live):
    tool = _tools(live.server)["noetrix_query"]
    prop = tool.input_schema["properties"]["audit_mode"]
    assert [s["enum"] for s in prop["anyOf"] if "enum" in s] == [list(AUDIT_MODES)]
    assert prop["description"] == (
        "Citation audit for this call: off | deterministic (free checks, no LLM) | gated (LLM audit "
        "only when a check flags) | full (LLM audit on every cited answer). Unset = the server's "
        "generation.audit_mode.")
    assert ("audit_mode chooses the citation audit for this answer (deterministic is free; gated "
            "and full may spend one more model call).") in tool.description


def test_query_parser_accepts_audit_mode():
    import main                  # imported here, as test_bench_cli does: it configures logging
    parser = main.build_parser()
    for mode in AUDIT_MODES:
        assert parser.parse_args(["query", "q", "--audit-mode", mode]).audit_mode == mode
    assert parser.parse_args(["query", "q"]).audit_mode is None
    with pytest.raises(SystemExit):
        parser.parse_args(["query", "q", "--audit-mode", "bogus"])


def test_pipeline_query_forwards_audit_mode_only_when_set():
    seen = []

    def generate(q, docs, **kw):
        seen.append(kw)
        return SimpleNamespace()
    rag = RAGPipeline.__new__(RAGPipeline)        # no indexes or models: query() needs only these two
    rag.search = lambda question, **kw: (DOCS, {})
    rag.generator = SimpleNamespace(generate=generate)
    rag.query("q")
    rag.query("q", audit_mode="off")
    rag.query("q", audit_mode="gated")
    assert seen == [{"max_tokens": None},
                    {"max_tokens": None, "audit_mode": "off"},
                    {"max_tokens": None, "audit_mode": "gated"}]
    # Set means not None: a falsy mode reaches the generator, which refuses it before
    # any LLM call, instead of being dropped for the configured one.
    rag.generator = Generator(_LLM())
    with pytest.raises(ValueError, match="quote the mode"):
        rag.query("q", audit_mode=False)
    with pytest.raises(ValueError, match="must be null or one of"):
        rag.query("q", audit_mode="")


def test_schema_lists_the_four_audit_modes_on_query_answer_and_compare(monkeypatch):
    monkeypatch.setitem(S._STATE, "rag", SimpleNamespace(presets={}))
    endpoints = S.schema()["endpoints"]
    for key in ("POST /query", "POST /answer", "POST /compare"):
        assert endpoints[key]["body"]["audit_mode"].startswith("|".join(AUDIT_MODES) + "?"), key


def test_cli_rendering_prints_the_audit(capsys):
    import main                  # imported here, as test_bench_cli does: it configures logging
    audit = {"mode": "gated", "flagged": True, "reasons": ["out_of_range", "low_coverage"],
             "checks": [{"n": 1, "coverage": 1.0, "flag": False}, {"n": 2, "coverage": 0.25, "flag": True}],
             "dropped_markers": [9], "uncited": False, "escalated": True, "overall": "UNKNOWN",
             "error": "ValueError: no parseable JSON object in the verdict reply"}
    main._render_answer(SimpleNamespace(text="t", confidence="HIGH", citations=[], usage=None,
                                        verification={"overall": "UNKNOWN", "verdicts": []}, audit=audit))
    lines = capsys.readouterr().out.splitlines()
    # the model's own `overall` can contradict its verdicts: only the computed one is printed
    assert not any(line.startswith("Citation audit:") for line in lines)
    assert "Audit mode: gated · flagged: out_of_range, low_coverage" in lines
    assert "  [2] coverage 0.25" in lines
    assert not any(line.startswith("  [1]") for line in lines)  # only flagged citations are listed
    assert "  dropped markers: [9]" in lines
    # the failed LLM pass prints its overall with the error, on one line
    assert "  LLM audit: UNKNOWN (ValueError: no parseable JSON object in the verdict reply)" in lines


def test_cli_rendering_says_that_an_answer_is_cut_off(capsys):
    import main                  # imported here, as test_bench_cli does: it configures logging

    def page(stop_reason):
        main._render_answer(SimpleNamespace(text="The three steps are: first,", confidence="UNKNOWN",
                                            citations=[], usage=None, verification=None, audit=None,
                                            stop_reason=stop_reason))
        return capsys.readouterr().out
    assert "cut off" in page("max_tokens") and "cut off" not in page("end_turn")


def test_cli_keeps_the_sources_when_the_model_writes_no_answer(monkeypatch, capsys):
    import main                  # imported here, as test_bench_cli does: it configures logging
    from src.llm.llm_client import LLMResponse
    rag = RAGPipeline.__new__(RAGPipeline)        # no indexes or models: query() needs only these two
    rag.search = lambda question, **kw: (DOCS, {})
    rag.generator = Generator(SimpleNamespace(
        model="m", complete=lambda **kw: LLMResponse(text="CONFIDENCE: HIGH", model="m", provider="openai")))
    monkeypatch.setattr(main, "load_config", lambda *a, **k: Config({}, Path(".")))
    monkeypatch.setattr(main, "_bootstrap_logging", lambda cfg: None)
    monkeypatch.setattr(RAGPipeline, "from_config", lambda cfg: rag)
    label = Generator._source_label(DOCS[0].metadata, DOCS[0].source_label)

    with pytest.raises(SystemExit) as stopped:
        main.cmd_query(main.build_parser().parse_args(["query", "q"]))
    out = capsys.readouterr().out
    assert stopped.value.code == 1 and "no answer text" in out and f"[1] {label}" in out

    # chat reports it and takes the next question
    asked = iter(["q1", "q2", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(asked))
    main.cmd_chat(main.build_parser().parse_args(["chat"]))
    assert capsys.readouterr().out.count("no answer text") == 2
