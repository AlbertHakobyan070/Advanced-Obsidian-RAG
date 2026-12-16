"""Display text for streamed answers (plan contract 2.1, 00:05):
src/generation/stream_display.py.

What must hold: however the model's text is cut into pieces, the deltas show
exactly the text done's answer keeps by the generator's own rules (_THINK_RE, then
CONFIDENCE_RE removed wherever it matches), and nothing else is dropped. A reasoning
block that never closes is withheld. Held-back text is released as soon as it can
no longer become a tag or the label. Pure string tests: no model, no network.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from src.generation.generator import _THINK_RE
from src.generation.stream_display import DisplayText
from src.utils.citations import CONFIDENCE_RE


def _shown(pieces: list[str]) -> str:
    view = DisplayText()
    return "".join(view.feed(p) for p in pieces) + view.flush()


def _splits(text: str):
    """The text whole, one character at a time, cut once at every point, and in random pieces."""
    yield [text]
    yield list(text)
    for i in range(1, len(text)):
        yield [text[:i], text[i:]]
    rng = random.Random(7)
    for _ in range(50):
        cuts = sorted(rng.sample(range(1, len(text)), k=min(4, len(text) - 1)))
        yield [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)])]


TEXTS = [
    "<think>which source?</think>Alpha [1].\n\nCONFIDENCE: HIGH",
    "Alpha [1]. Beta [2].\n\n**CONFIDENCE:** MEDIUM",
    "Alpha [1].\nCONFIDENCE: LOW\nSee [2].",                  # a label line with text after it
    "Plain answer with no label at all.",
    "Confidence intervals are covered in [1].\nCONFIDENCE: HIGH",  # prose that says confidence
    "a < b, and <th is not a tag; nor is <thinker>.",
    "Before <THINK>shouted reasoning</THINK>after [1].",
    "Alpha is the first letter [1].\n\n**CONFIDENCE：** MEDIUM",    # a fullwidth colon
    # mid-sentence prose is not a label, wherever a piece starts
    "Its confidence: low values mean doubt [1].\nCONFIDENCE: HIGH",
    "<think>x</think>Its confidence: low is fine [1].\n\nCONFIDENCE: LOW",
]
# A label on the answer's own line, after a bullet, or after a dash (critic's probe, S2):
# the generator reads and cuts each one, so a delta must never show it either.
SAME_LINE = [
    "The answer [1]. CONFIDENCE: MEDIUM",
    "Պատասխան [1]։ CONFIDENCE: HIGH",
    "答案［1］ CONFIDENCE: HIGH",
    "答案【1】！ CONFIDENCE: HIGH",
    "Answer [1].\n\n- CONFIDENCE: HIGH",
    "Answer [1].\n\n> CONFIDENCE: MEDIUM",
    "Answer [1] — Confidence: High",
    "One. Two [1]. **Confidence:** Low",
]
TEXTS += SAME_LINE + [
    "Stats [1]. Confidence intervals widen as n shrinks [2].\nCONFIDENCE: HIGH",
    "- Alpha [1].\n- Beta [2].\n\nCONFIDENCE: LOW",
]


@pytest.mark.parametrize("text", TEXTS)
def test_every_chunking_shows_what_done_keeps_and_drops_nothing_else(text):
    # done's answer is this, stripped at both ends; inside, every character must match
    expected = CONFIDENCE_RE.sub("", _THINK_RE.sub("", text))
    for pieces in _splits(text):
        assert _shown(pieces).strip() == expected.strip(), pieces


@pytest.mark.parametrize("text", SAME_LINE)
def test_a_label_after_a_sentence_end_a_bullet_or_a_dash_never_shows(text):
    for pieces in _splits(text):
        assert "onfidence" not in _shown(pieces).lower(), pieces


def test_a_sentence_that_starts_with_confidence_is_released_once_it_is_not_a_label():
    view = DisplayText()
    assert view.feed("Stats [1]. Confid") == "Stats [1]."      # may become a same-line label
    assert view.feed("ence int") == " Confidence int"          # "Confidence i...": it cannot


def test_an_unclosed_reasoning_block_is_withheld():
    view = DisplayText()
    assert (view.feed("<think>still"), view.feed(" thinking"), view.flush()) == ("", "", "")
    # text before the block shows; the block, cut off mid-tag, does not
    assert _shown(["Lead-in. <think>never", " closed </thi"]) == "Lead-in. "


def test_held_back_text_is_released_as_soon_as_it_is_ordinary_text():
    view = DisplayText()
    assert view.feed("x <th") == "x"                   # "<th" may become <think>, and the
    assert view.feed("e end") == " <the end"           # space waits with it; it did not
    view = DisplayText()
    assert view.feed("Alpha.\nConf") == "Alpha."       # may become the label line
    assert view.feed("id") == ""                       # still may: "confid..."
    assert view.feed("ently yes.") == "\nConfidently yes."   # it did not
    view = DisplayText()
    assert view.feed("Alpha [1].\n\nCONFIDENCE: HI") == "Alpha [1]."
    assert (view.feed("GH"), view.flush()) == ("", "")
