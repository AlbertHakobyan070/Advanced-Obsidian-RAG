"""
reasoning.py — remove a model's inline reasoning from its reply.

Some fallback and local models write their thinking into the reply itself, as
<think>...</think>. Every reader of a reply strips it the same way: the generator
(answer and citation verdicts), HyDE (whose draft is embedded and cached) and the
decomposer (whose JSON array a `[` inside the reasoning would otherwise start).

    closed blocks           removed wherever they are
    an unclosed <think>     at the start of the reply (after whitespace): it was cut
                            off while thinking, nothing after it is an answer, and the
                            reply is empty
    a </think> with no      a chat template opened the block for the model, so the
    opener                  reply starts inside it: everything through that first
                            </think> is reasoning and is dropped

Anything else is the answer's text. Notes on AI engineering quote these tags, and a
lone <think> anywhere used to cut off everything after it, a lone </think> everything
before it. A tag quoted in an inline `code span` (an odd number of backticks before it
on its line) is text too, so "between `<think>` and `</think>`" keeps its words; a bare
closed block is still reasoning wherever it is (the stream display withholds it too).
"""
from __future__ import annotations

import re

THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_OPEN = "<think>"
_CLOSE = "</think>"


def _quoted(text: str, at: int) -> bool:
    """Whether the tag at `at` sits inside an inline `code span` on its line."""
    return text.count("`", text.rfind("\n", 0, at) + 1, at) % 2 == 1


def strip_reasoning(text: str) -> str:
    text = (text or "").strip()
    low = text.lower()
    opened, end = low.find(_OPEN), low.find(_CLOSE)
    while end >= 0 and not 0 <= opened < end:       # no opener before it: a template's
        if not _quoted(text, end):
            text = text[end + len(_CLOSE):]
            break
        end = low.find(_CLOSE, end + len(_CLOSE))
    text = THINK_RE.sub(lambda m: m.group(0) if _quoted(m.string, m.start()) else "", text).strip()
    return "" if text.lower().startswith(_OPEN) else text
