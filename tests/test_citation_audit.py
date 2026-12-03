"""The citation audit ladder (generation.audit_mode): off / deterministic / gated / full.

The deterministic checks (src/generation/citation_audit.py) cost no LLM call; the
LLM pass (Generator._verify) runs under full on every cited answer and under gated
only when a check flags. No test here calls an LLM: the fakes count the calls.
"""
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import yaml

from src.generation.citation_audit import AUDIT_MODES, check, resolve_mode
from src.generation.generator import Generator
from src.llm.llm_client import LLMClient
from src.prompts.loader import load_prompt
from src.retrieval.retriever import RetrievedDoc
from src.utils.config_loader import Config

DOCS = [RetrievedDoc(id="a", text="The bias-variance tradeoff balances underfitting against overfitting.",
                     metadata={"filename": "a.md"}),
        RetrievedDoc(id="b", text="ARIMA models combine autoregression, differencing and moving averages.",
                     metadata={"filename": "b.md"})]
COPIED = "ARIMA models combine autoregression, differencing and moving averages [2]."
UNRELATED = COPIED + " Gradient boosting fits trees to residuals [1]."


# ---- resolve_mode ----

def test_resolve_mode_follows_the_legacy_switch():
    assert resolve_mode(None, False) == "off"
    assert resolve_mode(None, True) == "full"
    assert resolve_mode("full", True) == "full"
    assert [resolve_mode(m, False) for m in AUDIT_MODES] == ["off", "deterministic", "gated", "full"]


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match=r"generation\.audit_mode"):
        resolve_mode("strict", False)


def test_boolean_mode_says_to_quote_it():
    mode = yaml.safe_load("audit_mode: off")["audit_mode"]
    assert mode is False                                   # the YAML trap itself
    for value in (mode, True):
        with pytest.raises(ValueError, match=r"generation\.audit_mode.*quote"):
            resolve_mode(value, False)


def test_contradiction_with_verify_citations_raises():
    for mode in ("off", "deterministic", "gated"):
        with pytest.raises(ValueError, match=r"generation\.audit_mode.*generation\.verify_citations"):
            resolve_mode(mode, True)


# ---- check: the deterministic checks ----

def test_out_of_range_marker_is_reported_not_silently_dropped():
    out = check(COPIED + " Also [0] and [7].", DOCS, 0.3)
    assert out["dropped_markers"] == [0, 7]
    assert out["reasons"] == ["out_of_range"] and out["flagged"] is True
    assert [c["n"] for c in out["checks"]] == [2]          # only in-range citations are measured


def test_uncited_answer_is_flagged():
    out = check("ARIMA models combine autoregression and moving averages.", DOCS, 0.3)
    assert out == {"flagged": True, "reasons": ["uncited"], "checks": [],
                   "dropped_markers": [], "uncited": True}
    # an out-of-range marker is not a citation either
    assert check("ARIMA is a model [9].", DOCS, 0.3)["reasons"] == ["out_of_range", "uncited"]


def test_abstention_is_not_flagged_uncited():
    # Both sentences read from where they live: the generation prompt's rule 1,
    # and the answer the generator gives when retrieval found nothing.
    prompt_says = re.search(r'say so plainly: "([^"]+)"', load_prompt("generation")["system"]).group(1)
    no_docs = Generator(_LLM()).generate("q", []).text
    for text in (prompt_says, f"{prompt_says} The sources only discuss ARIMA.", no_docs):
        out = check(text, DOCS, 0.3)
        assert (out["uncited"], out["flagged"]) == (False, False), text


def test_copied_sentence_scores_high_and_unrelated_scores_low():
    out = check(UNRELATED, DOCS, 0.3)
    assert out["checks"] == [{"n": 1, "coverage": 0.0, "flag": True},
                             {"n": 2, "coverage": 1.0, "flag": False}]
    assert out["reasons"] == ["low_coverage"] and out["flagged"] is True
    assert check(COPIED, DOCS, 0.3)["flagged"] is False


def test_marker_after_full_stop_joins_previous_sentence():
    # "[2]" alone after the full stop cites the sentence before it, not the next one.
    text = ("ARIMA models combine autoregression, differencing and moving averages. [2]\n"
            "Gradient boosting fits trees to residuals [1].")
    assert check(text, DOCS, 0.3)["checks"] == [{"n": 1, "coverage": 0.0, "flag": True},
                                                {"n": 2, "coverage": 1.0, "flag": False}]


def test_fractional_coverage_matches_the_probe():
    # Expected value computed with the probe's own functions: the two citing
    # sentences score 2/3 and 3/5 against source 2, and the best one wins.
    text = ("Gradient boosting fits trees. ARIMA is a forecasting model [2]. "
            "The ARIMA model needs differencing for a trend [2].")
    assert check(text, DOCS, 0.5)["checks"] == [{"n": 2, "coverage": 2 / 3, "flag": False}]
    assert check(text, DOCS, 0.7)["checks"][0]["flag"] is True
    # Reversed, the weaker sentence (3/5) comes first: the best one still wins, not the first.
    reversed_text = "The ARIMA model needs differencing for a trend [2]. ARIMA is a forecasting model [2]."
    assert check(reversed_text, DOCS, 0.5)["checks"] == [{"n": 2, "coverage": 2 / 3, "flag": False}]


class _LLM:
    """Replies in order and counts the calls; an Exception reply is raised instead."""
    provider, model, backend = "openai", "fake", "fake"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def complete(self, **kw):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(text=reply, usage=None)


def _answer(text, level="HIGH"):
    return f"{text}\n\nCONFIDENCE: {level}"


def _verdicts(overall, supported):
    return json.dumps({"overall": overall, "verdicts": [
        {"citation": n, "supported": s, "note": ""} for n, s in supported.items()]})


# ---- the ladder inside Generator.generate ----

def test_off_leaves_audit_and_verification_none_and_makes_one_llm_call():
    llm = _LLM(_answer(UNRELATED))
    ans = Generator(llm, audit_mode="off").generate("q", DOCS)
    assert (ans.audit, ans.verification, llm.calls) == (None, None, 1)
    assert [c.supported for c in ans.citations] == [None, None]


def test_deterministic_makes_no_second_llm_call():
    llm = _LLM(_answer(UNRELATED))
    ans = Generator(llm, audit_mode="deterministic").generate("q", DOCS)
    assert (ans.verification, llm.calls) == (None, 1)
    assert ans.audit == {"mode": "deterministic", "flagged": True, "reasons": ["low_coverage"],
                         "checks": [{"n": 1, "coverage": 0.0, "flag": True},
                                    {"n": 2, "coverage": 1.0, "flag": False}],
                         "dropped_markers": [], "uncited": False,
                         "escalated": False, "overall": None, "error": None}


def test_gated_skips_the_llm_when_nothing_flags():
    llm = _LLM(_answer(COPIED))
    ans = Generator(llm, audit_mode="gated").generate("q", DOCS)
    assert (ans.verification, llm.calls) == (None, 1)
    assert (ans.audit["flagged"], ans.audit["escalated"], ans.audit["overall"]) == (False, False, None)
    # min_coverage is the gate: at 0 no citation is below it, so nothing escalates
    llm = _LLM(_answer(UNRELATED))
    Generator(llm, audit_mode="gated", audit_min_coverage=0.0).generate("q", DOCS)
    assert llm.calls == 1


def test_gated_escalates_when_a_citation_is_below_min_coverage():
    llm = _LLM(_answer(UNRELATED), _verdicts("FLAG", {1: False, 2: True}))
    ans = Generator(llm, audit_mode="gated").generate("q", DOCS)
    assert llm.calls == 2
    assert (ans.audit["escalated"], ans.audit["overall"]) == (True, "FLAG")
    assert ans.verification["overall"] == "FLAG"
    assert [c.supported for c in ans.citations] == [False, True]


def test_gated_never_escalates_an_answer_without_an_in_range_citation():
    # flagged (uncited, or cited out of range only), but no citation for the LLM pass to judge
    for text in ("ARIMA is a model.", "ARIMA is a model [9]."):
        llm = _LLM(_answer(text))
        ans = Generator(llm, audit_mode="gated").generate("q", DOCS)
        assert (llm.calls, ans.verification) == (1, None), text
        assert (ans.audit["flagged"], ans.audit["escalated"], ans.audit["overall"]) == (True, False, None), text


def test_gated_escalates_on_an_out_of_range_marker_alone():
    llm = _LLM(_answer(COPIED + " Also [9]."), _verdicts("PASS", {2: True}))
    ans = Generator(llm, audit_mode="gated").generate("q", DOCS)
    assert llm.calls == 2
    assert (ans.audit["reasons"], ans.audit["escalated"], ans.audit["overall"]) == (["out_of_range"], True, "PASS")


def test_no_docs_answer_has_no_audit_and_makes_no_llm_call():
    llm = _LLM()
    ans = Generator(llm, audit_mode="full").generate("q", [])
    assert (ans.audit, ans.verification, llm.calls) == (None, None, 0)


def test_full_runs_the_llm_pass_and_keeps_the_0_32_verification_shape():
    reply = _verdicts("PASS", {2: True})
    llm = _LLM(_answer(COPIED), reply)
    ans = Generator(llm, verify_citations=True).generate("q", DOCS)    # the legacy switch means full
    assert llm.calls == 2                                   # although no check flagged
    assert ans.verification == json.loads(reply)            # exactly what the model wrote
    assert [c.supported for c in ans.citations] == [True]
    assert (ans.audit["mode"], ans.audit["flagged"], ans.audit["escalated"], ans.audit["overall"]) == (
        "full", False, True, "PASS")


def test_per_call_mode_beats_config():
    llm = _LLM(_answer(UNRELATED))
    ans = Generator(llm, audit_mode="full").generate("q", DOCS, audit_mode="off")
    assert (ans.audit, ans.verification, llm.calls) == (None, None, 1)
    # the server's legacy switch does not refuse a caller's lighter mode
    llm = _LLM(_answer(UNRELATED))
    ans = Generator(llm, verify_citations=True).generate("q", DOCS, audit_mode="deterministic")
    assert (ans.audit["mode"], ans.verification, llm.calls) == ("deterministic", None, 1)
    with pytest.raises(ValueError, match=r"generation\.audit_mode"):
        Generator(_LLM()).generate("q", DOCS, audit_mode="strict")


def test_overall_is_computed_from_verdicts_not_copied():
    def audited(reply):
        return Generator(_LLM(_answer(UNRELATED), reply), audit_mode="full").generate("q", DOCS)
    ans = audited(_verdicts("PASS", {1: False, 2: True}))
    assert (ans.verification["overall"], ans.audit["overall"]) == ("PASS", "FLAG")
    assert audited(_verdicts("FLAG", {1: True, 2: True})).audit["overall"] == "PASS"
    assert audited(_verdicts("PASS", {2: True})).audit["overall"] == "UNKNOWN"   # [1] has no verdict
    assert audited(_verdicts("PASS", {})).audit["overall"] == "UNKNOWN"
    # An off-format model that quotes its booleans: "false" is a refusal, an unreadable string no verdict.
    ans = audited(_verdicts("PASS", {1: "false", 2: True}))
    assert ([c.supported for c in ans.citations], ans.audit["overall"]) == ([False, True], "FLAG")
    assert ans.verification["verdicts"][0]["supported"] == "false"           # kept as the model wrote it
    assert audited(_verdicts("PASS", {1: " TRUE ", 2: True})).audit["overall"] == "PASS"
    ans = audited(_verdicts("PASS", {1: "yes", 2: True}))
    assert ([c.supported for c in ans.citations], ans.audit["overall"]) == ([None, True], "UNKNOWN")
    # Non-string values fold as they always have: null and a missing key read False, 1 reads True.
    ans = audited(_verdicts("PASS", {1: None, 2: 1}))
    assert ([c.supported for c in ans.citations], ans.audit["overall"]) == ([False, True], "FLAG")
    no_key = json.dumps({"overall": "PASS", "verdicts": [{"citation": 1, "note": ""},
                                                         {"citation": 2, "supported": True, "note": ""}]})
    assert [c.supported for c in audited(no_key).citations] == [False, True]


def test_failed_audit_keeps_the_answer_and_reports_the_error():
    llm = _LLM(_answer(UNRELATED, "MEDIUM"), RuntimeError("proxy down"))
    ans = Generator(llm, audit_mode="full").generate("q", DOCS)
    assert (ans.text, ans.confidence) == (UNRELATED, "MEDIUM")
    assert ans.verification == {"overall": "UNKNOWN", "verdicts": []}
    assert (ans.audit["escalated"], ans.audit["overall"], ans.audit["error"]) == (
        True, "UNKNOWN", "RuntimeError: proxy down")
    # a reply with no JSON object in it is a failed pass too, and says so
    ans = Generator(_LLM(_answer(UNRELATED), "I cannot audit this."), audit_mode="full").generate("q", DOCS)
    assert (ans.audit["error"], ans.audit["overall"]) == (
        "ValueError: no parseable JSON object in the verdict reply", "UNKNOWN")


def test_a_verdict_reply_cut_off_at_max_tokens_names_that_cause():
    # A thinking model that spent the verdicts' budget mid-JSON: the error says which
    # budget ran out, not only that the JSON did not parse.
    class _CutOff(_LLM):
        def complete(self, **kw):
            resp = super().complete(**kw)
            if self.calls == 2:
                resp.stop_reason = "max_tokens"
            return resp

    cut = '{"overall": "PASS", "verdicts": [{"citation": 1, "supp'
    ans = Generator(_CutOff(_answer(UNRELATED), cut), audit_mode="full").generate("q", DOCS)
    assert ans.audit["overall"] == "UNKNOWN" and ans.audit["error"] == (
        "ValueError: the verdict reply was cut off at max_tokens (500 for the verdicts): "
        "raise providers.fake.thinking_headroom")
    # The advice names only what the backend has: thinking_headroom on a providers:
    # entry, effort on a Claude model.
    for model, backend, headroom, says in (
            ("claude-opus-5-5", "claude", 8000, "(500 for the verdicts plus 8000 of "
             "thinking_headroom): raise providers.claude.thinking_headroom or lower the effort"),
            ("claude-opus-5-5", "anthropic", 0, "(500 for the verdicts): lower the effort"),
            ("gpt-4o-mini", "openai", 0, "(500 for the verdicts): only a providers: entry's "
             "thinking_headroom adds room")):
        llm = _CutOff(_answer(UNRELATED), cut)
        llm.model, llm.backend, llm.thinking_headroom = model, backend, headroom
        audit = Generator(llm, audit_mode="full").generate("q", DOCS).audit
        assert audit["error"] == "ValueError: the verdict reply was cut off at max_tokens " + says
    # A whole verdict is kept even when the reply ran on past it.
    whole = Generator(_CutOff(_answer(UNRELATED), _verdicts("PASS", {1: True, 2: True})),
                      audit_mode="full").generate("q", DOCS)
    assert (whole.audit["error"], whole.audit["overall"]) == (None, "PASS")


def test_think_block_does_not_break_the_verdict_parse():
    # Unstripped, the brace inside <think> would start the JSON slice.
    reply = "<think>Check {1} against its source.</think>\n" + _verdicts("PASS", {1: True, 2: True})
    ans = Generator(_LLM(_answer(UNRELATED), reply), audit_mode="full").generate("q", DOCS)
    assert (ans.audit["error"], ans.audit["overall"]) == (None, "PASS")
    assert [c.supported for c in ans.citations] == [True, True]


def test_generator_built_without_arguments_does_not_verify():
    llm = _LLM(_answer(UNRELATED))
    ans = Generator(llm).generate("q", DOCS)
    assert (ans.verification, ans.audit, llm.calls) == (None, None, 1)


def test_a_config_without_the_key_does_not_verify(tmp_path):
    llm = _LLM(_answer(UNRELATED))
    ans = Generator.from_config(Config({}, tmp_path), llm).generate("q", DOCS)
    assert (ans.verification, ans.audit, llm.calls) == (None, None, 1)


def test_bad_config_is_a_startup_error(tmp_path):
    for generation in ({"audit_mode": "strict"}, {"audit_mode": False},
                       {"audit_mode": "gated", "verify_citations": True},
                       {"audit": {"min_coverage": None}}, {"audit": {"min_coverage": 1.5}}):
        with pytest.raises(ValueError, match=r"generation\.audit"):
            Generator.from_config(Config({"generation": generation}, tmp_path), _LLM())


def test_audit_call_is_given_the_configured_timeout(tmp_path):
    seen = []

    class _Recording(_LLM):
        def complete(self, **kw):
            seen.append(kw)
            return super().complete(**kw)

    cfg = Config({"generation": {"audit_mode": "full", "audit": {"timeout_s": 7}}}, tmp_path)
    llm = _Recording(_answer(COPIED), _verdicts("PASS", {2: True}))
    ans = Generator.from_config(cfg, llm).generate("q", DOCS)
    assert ans.audit["overall"] == "PASS"
    assert "timeout" not in seen[0]                 # the answer's own call is unchanged
    assert seen[1].get("timeout") == 7              # only the audit's call is bounded


@pytest.mark.parametrize("bad", [True, "45", None, 0, -1, float("inf"), float("nan")])
def test_a_bad_audit_timeout_is_a_startup_error(tmp_path, bad):
    with pytest.raises(ValueError, match=r"generation\.audit\.timeout_s"):
        Generator.from_config(Config({"generation": {"audit": {"timeout_s": bad}}}, tmp_path), _LLM())


def test_a_client_without_with_options_fails_the_audit_visibly():
    """The timeout goes through the SDK client's with_options. A client without one fails
    the audit's call, which is fail-soft: the answer stays and audit["error"] says why."""
    def create(**kw):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=_answer(UNRELATED, "MEDIUM")))], usage=None, model="m")
    llm = LLMClient(provider="openai", model="m", api_key="x", base_url="http://127.0.0.1:9/v1")
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    ans = Generator(llm, audit_mode="full").generate("q", DOCS)
    assert (ans.text, ans.confidence, ans.audit["overall"]) == (UNRELATED, "MEDIUM", "UNKNOWN")
    assert ans.audit["error"].startswith("NotImplementedError: ") and "openai" in ans.audit["error"]
