"""Answer language: the generation prompt asks for the QUESTION's language.

Hermetic: no network, no LLM. A fake LLM replies with canned text. These pin the
contracts that must survive a non-English answer, each by what the prompt must
say rather than by its wording: rule 6 (the QUESTION's language, [n] markers
untranslated), rule 7 (a non-English refusal still carries the English
abstention sentence the audit matches), the CONFIDENCE line in English, and the
user turn's closing line. Two limits are pinned on purpose, so they stay
visible: a translated CONFIDENCE level reads UNKNOWN, and the deterministic
coverage check measures nothing in Armenian.
"""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from src.generation.citation_audit import ABSTENTIONS, check
from src.generation.generator import Generator
from src.prompts.loader import load_prompt
from src.retrieval.retriever import RetrievedDoc

DOCS = [RetrievedDoc(id="a", text="Ռիսկի կառավարումը բանկային գործունեության հիմքն է։",
                     metadata={"filename": "a.md"})]
ARMENIAN = "Ռիսկի կառավարումը բանկային գործունեության հիմքն է [1]։"
REFUSAL_LINE = "Ձեր նշումները դա ուղղակիորեն չեն պարունակում։"


class _LLM:
    provider, model, backend = "openai", "fake", "fake"

    def __init__(self, reply):
        self.reply = reply

    def complete(self, **kw):
        return SimpleNamespace(text=self.reply, usage=None)


def _system():
    return load_prompt("generation")["system"]


def _said():
    """Rule 1's abstention sentence, read as tests/test_citation_audit.py reads it."""
    m = re.search(r'say so plainly: "([^"]+)"', _system())
    assert m, "rule 1 abstention sentence not found in the generation prompt"
    return m.group(1)


def _rule(n):
    """STRICT RULE n, whitespace flattened: from "n." up to the next rule or blank line."""
    m = re.search(rf"^\s*{n}\.\s(.*?)(?=^\s*{n + 1}\.\s|^\s*$)", _system(), re.M | re.S)
    assert m, f"rule {n} not found in the generation prompt"
    return " ".join(m.group(1).split())


# ---- the prompt, pinned by what each part must say ----

def test_rule_6_asks_for_the_questions_language():
    rule = _rule(6)
    assert "question" in rule.lower() and "language" in rule.lower(), rule
    assert "[n]" in rule, rule                          # the markers it keeps untranslated


def test_rule_7_quotes_the_abstention_sentence_the_audit_matches():
    said = _said()
    assert said in ABSTENTIONS
    assert f'"{said}"' in _rule(7)


def test_the_confidence_line_is_tied_to_english():
    flat = " ".join(_system().split())
    holding = [s for s in re.split(r'(?<=[.!?])"?\s+', flat) if "CONFIDENCE" in s]
    assert any("English" in s for s in holding), holding


def test_the_user_turn_closes_by_asking_for_the_questions_language():
    # The last thing the model reads before answering: after the question and every source.
    closing = " ".join(load_prompt("generation")["user"].strip().split("\n\n")[-1].split())
    assert "language" in closing.lower() and "CONFIDENCE" in closing, closing


def test_abstention_sentence_is_still_extractable_and_matches_the_audit():
    assert _said() in ABSTENTIONS


# ---- an Armenian answer through the generator ----

def test_armenian_answer_parses_through_the_generator():
    ans = Generator(_LLM(f"{ARMENIAN}\n\nCONFIDENCE: HIGH"), audit_mode="off").generate("Ի՞նչ է ռիսկը", DOCS)
    assert ans.confidence == "HIGH"
    assert [c.number for c in ans.citations] == [1]
    assert "CONFIDENCE" not in ans.text
    assert ans.text.strip() == ARMENIAN


def test_a_translated_confidence_level_reads_unknown_and_stays_in_the_text():
    # Degraded mode, on purpose: only the English level words parse. A model that
    # translates the level gets UNKNOWN, and the unparsed line stays in the answer.
    reply = f"{ARMENIAN}\n\nCONFIDENCE: ԲԱՐՁՐ"
    ans = Generator(_LLM(reply), audit_mode="off").generate("Ի՞նչ է ռիսկը", DOCS)
    assert (ans.confidence, ans.text) == ("UNKNOWN", reply)


def test_an_armenian_sentence_ending_in_confidence_is_not_a_confidence_line():
    # "։" is the Armenian full stop, not a colon. Read as a CONFIDENCE separator it
    # made "confidence։ Low-rank" a LOW line and deleted "confidence։ Low" from the text.
    prose = "Մոդելը վերադարձնում է կանխատեսում և confidence։ Low-rank մոտարկումը …"
    reply = f"{prose}\n\nCONFIDENCE: MEDIUM"
    ans = Generator(_LLM(reply), audit_mode="off").generate("Ի՞նչ է ռիսկը", DOCS)
    assert (ans.confidence, ans.text) == ("MEDIUM", prose)


def test_the_deterministic_audit_cannot_measure_an_armenian_citation():
    # Today's behaviour, pinned so it stays visible: the coverage check keeps only
    # [a-z0-9] tokens, so it cannot measure non-Latin text. The Armenian citing
    # sentence has no tokens and is skipped: [1] is unmeasured, not checked.
    # Use the full (LLM) audit for non-English answers.
    ans = Generator(_LLM(f"{ARMENIAN}\n\nCONFIDENCE: HIGH"),
                    audit_mode="deterministic").generate("Ի՞նչ է ռիսկը", DOCS)
    assert (ans.audit["checks"], ans.audit["flagged"]) == ([], False)


# ---- an Armenian refusal (rule 7) through the audit ----

def test_armenian_refusal_with_the_english_sentence_is_not_flagged():
    out = check(f"{REFUSAL_LINE}\n{_said()}", DOCS, 0.3)
    assert (out["uncited"], out["flagged"]) == (False, False)


@pytest.mark.parametrize("old, new", [
    ("'", "’"),            # a curly apostrophe: don’t
    (".", "։"),            # the Armenian full stop for the final period
])
def test_a_refusal_with_switched_punctuation_still_counts_as_the_abstention(old, new):
    english = _said().replace(old, new)
    assert english != _said()
    out = check(f"{REFUSAL_LINE}\n{english}", DOCS, 0.3)
    assert (out["uncited"], out["flagged"]) == (False, False), english


def test_the_abstention_stem_followed_by_more_text_is_still_uncited():
    # Only the whole sentence abstains: "...directly, but VaR is ..." is an answer
    # with no citation, flagged uncited as on master.
    text = _said().removesuffix(".") + ", but VaR is the 99% quantile of the loss distribution."
    out = check(text, DOCS, 0.3)
    assert (out["uncited"], out["flagged"]) == (True, True), text


# ---- the abstention counts only as a sentence or line of its own ----

@pytest.mark.parametrize("text", [
    "VaR is the 99% quantile, but your notes don't cover this directly.",   # ends on its words
    "Your notes don't cover this directly, but VaR is the 99% quantile.",   # starts with them
])
def test_an_answer_around_the_abstention_words_is_uncited(text):
    # Each is an uncited answer that merely contains the sentence's words, flagged as on master.
    out = check(text, DOCS, 0.3)
    assert (out["uncited"], out["flagged"]) == (True, True), text


@pytest.mark.parametrize("text", [
    "Your notes don't cover this directly.",
    "Your notes don't cover this directly. The sources only discuss ARIMA.",
    f"{REFUSAL_LINE}\nYour notes don't cover this directly.",
    "Your notes don't cover this directly։",              # the Armenian full stop
    "Your notes don’t cover this directly.",              # a curly apostrophe
    "*Your notes don't cover this directly.*",            # markdown italics
    "Your notes don't contain anything relevant to this question.",
])
def test_the_abstention_as_a_sentence_or_line_of_its_own_is_not_uncited(text):
    out = check(text, DOCS, 0.3)
    assert (out["uncited"], out["flagged"]) == (False, False), text
