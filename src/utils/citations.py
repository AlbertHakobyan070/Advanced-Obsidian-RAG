"""
citations.py — the ONE definition of how an answer's citation markers and its
confidence line are written, and therefore how they are read back.

WHY THIS MODULE EXISTS
  These patterns lived in two places: `src/generation/generator.py`, which
  parses a fresh answer, and the metrics module of the old eval harness (since
  removed), which scored a stored one. The same regex, copy-pasted. On
  2026-09-17 a model started emitting fullwidth CJK citation brackets and a
  bolded confidence label, and both copies broke — but a fix applied to one of
  them would have left the scorer quietly scoring correctly-cited answers as
  uncited, which is worse than both being broken. One definition, two
  importers: the generator, and the bench's judge (`eval/bench/judge.py`),
  which reads the markers of a stored answer.

  It lives in `src/utils/` and imports nothing, so a scorer can take a pattern
  without dragging in the LLM client, the prompt loader or the retriever just
  to recognise a bracket.

WHAT MODELS ACTUALLY EMIT
  The generation prompt asks for `[1]` and a bare `CONFIDENCE: HIGH` line, and
  now says so more forcefully. Models still improvise. Observed live from the
  freellmapi proxy:

      **CONFIDENCE:** HIGH      -> confidence read as UNKNOWN
      【1】【2】【3】            -> zero citations; every source `cited: false`

  Both failures were silent: a correct, fully grounded answer scored UNKNOWN
  with no citations. So the parsers tolerate the decoration — but only around
  an otherwise exact label or number. Prose that merely contains the word
  "confidence" must never be mistaken for a confidence line, and the tests
  pin that limit as hard as they pin the tolerance.
"""
from __future__ import annotations

import re

# Markdown decoration a model may wrap a label in: **bold**, _italic_,
# `code`, ### heading.
_MARK = r"[*_`#]{0,4}"

# The CONFIDENCE line the generation prompt asks for, tolerant of that
# decoration and of a fullwidth colon (a model that switches scripts for its
# brackets tends to switch for its punctuation too).
#
# The trailing \b is load-bearing: without it "My confidence: lower bounds are
# covered in lecture 4" parses as LOW.
#
# The label must also START somewhere a label can: at the start of a line, or
# after a sentence's end on the same line ("... [2]. CONFIDENCE: HIGH", a model
# that dropped the line break). Mid-sentence prose such as "the classifier's
# confidence: low values mean ..." is not a label: matched anywhere, it set the
# answer's level and was cut out of the answer text. The whitespace before a
# label (the blank line the prompt asks for) goes with it, as it always did.
#
# "A sentence's end" is every script the vaults write in, not only ASCII: the
# Armenian full stop ։ (the Armenian demo vault ends every sentence with it),
# fullwidth ！？． and closing brackets (a model that writes 【1】 or ［1］ ends its
# sentences that way too), closing quotes, an ellipsis, and an en or em dash
# ("... [1] — Confidence: High"; the dash stays in the text, the label starts
# after it). Each of these, and a line that is a Markdown bullet or blockquote
# ("- CONFIDENCE: HIGH", "> CONFIDENCE: MEDIUM"), was read as UNKNOWN and left the
# label standing in the answer. Not a hyphen: it joins words, and "self-confidence:
# low after the exam" is prose. The cost of each addition is prose that puts
# "confidence: <level>" right after one ("... fine — confidence: low values are
# rare"): it reads as a label, as prose after a full stop always could.
#
# LABEL_START is that start on its own, for src/generation/stream_display.py,
# which must hold back whatever may still turn into a label.
_LABEL_AFTER = r".!?。։！？．)）\]］】〕»”…–—"
LABEL_START = re.compile(rf"^[ \t]*(?:[-*+>•][ \t]*)?|(?<=[{_LABEL_AFTER}])", re.MULTILINE)
CONFIDENCE_RE = re.compile(
    rf"\s*(?:{LABEL_START.pattern})[ \t]*{_MARK}[ \t]*CONFIDENCE[ \t]*{_MARK}[ \t]*[:：][ \t]*{_MARK}[ \t]*"
    rf"(HIGH|MEDIUM|LOW)\b{_MARK}",
    re.IGNORECASE | re.MULTILINE,
)

# Citation bracket pairs: ASCII, fullwidth, CJK lenticular, tortoise-shell.
# Openers and closers are separate character classes on purpose — a model that
# switches scripts mid-answer sometimes closes an ASCII bracket with a
# fullwidth one.
#
# Deliberately NOT matched: grouped markers like `[1, 2]`. Supporting them
# would also match numpy-style indexing `a[1, 2]`, which is ordinary content
# in this corpus, and the prompt asks for `[1], [2]` anyway. Nor is a number
# in double brackets (`df[[2]]`, R's list indexing, an Obsidian-style [[2]]):
# the lookbehind refuses an ASCII `[` right before the marker, which is all
# [[2]] needs. A `]` right after it is allowed: a marker that ends a bracketed
# aside ("[as lecture 3 says [2]]") is still a citation.
CITATION_RE = re.compile(r"(?<!\[)[\[［【〔](\d{1,3})[\]］】〕]")

# Code the answer quotes: a fenced block, or an inline `span`. The prompt asks
# the model to copy code exactly, and `scores[0]` or `x[2]` in it is indexing,
# not a citation. Readers of markers go through citation_numbers() or
# without_code_markers(), which leave the code's words in place.
#
# A fence opens at the start of a line (``` or ~~~, three or more) and is code
# only once a line starting with the same fence closes it. An unclosed fence, a
# ``` mentioned mid-sentence or a ~~~ divider is not code: read to the end of
# the text, each one took every marker after it, and the audit then called a
# cited answer uncited.
_CODE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})[^\n]*\n.*?^[ \t]*\1|`[^`\n]+`",
                      re.DOTALL | re.MULTILINE)


def without_code_markers(text: str) -> str:
    """`text` with every marker-shaped `[n]` inside code blanked out; the rest as it was."""
    return _CODE_RE.sub(lambda m: CITATION_RE.sub(" ", m.group(0)), text or "")


def citation_numbers(text: str) -> list[int]:
    """Every citation marker's number in `text`, in order, code excluded."""
    return [int(n) for n in CITATION_RE.findall(without_code_markers(text))]
