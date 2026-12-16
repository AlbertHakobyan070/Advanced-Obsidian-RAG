"""Display text for a streamed answer (plan contract 2.1, 00:05).

A `delta` is what a client shows while the model writes. The server withholds what
`done`'s answer never shows: reasoning blocks (<think>...</think>, also split across
chunks or still open) and the CONFIDENCE label line. It drops no other text. Only
what may still turn into one of those is held back: a partial tag at the end, or the
rest of an unfinished line from where the label may still begin in it (its start, or
just after a sentence's end or a dash: CONFIDENCE_RE's LABEL_START). It is released as
soon as the next piece shows it is ordinary text, or at the end of the stream. `done`
stays authoritative:
its answer is built from the full text by Generator._answer, whose rules this
mirrors (_THINK_RE, then CONFIDENCE_RE removed wherever it matches), with two
exceptions where the stream and `done` differ, and `done`'s text is the one to keep:
  * a <think> inside an inline code span: the stream pauses at the backtick until
    `done`, which then settles it by Generator's rules;
  * a reasoning block opened by the chat template (the model's output starts inside
    it, so only a lone </think> appears): the stream shows that reasoning and the raw
    </think>, which `done` drops.
"""
from __future__ import annotations

from src.utils.citations import CONFIDENCE_RE, LABEL_START

_OPEN, _CLOSE = "<think>", "</think>"
_MARKS = "*_`#"            # the Markdown decoration CONFIDENCE_RE tolerates
_LABEL = "confidence"


def _partial_tag(text: str, tag: str) -> int:
    """How many trailing characters of `text` may still become `tag` (a proper
    prefix of it, ignoring case)."""
    low = text.lower()
    for n in range(min(len(tag) - 1, len(low)), 0, -1):
        if tag.startswith(low[-n:]):
            return n
    return 0


def _may_be_label(line: str) -> bool:
    """An unfinished line that may still be the CONFIDENCE label line: after its
    leading space and Markdown marks, a prefix of "confidence", or a line that
    starts with it (held whole until it ends, then judged by CONFIDENCE_RE) unless
    what follows the word already rules a label out: only spaces and marks may
    come before its colon, so "Confidence intervals ..." shows at once."""
    rest = line.lstrip().lstrip(_MARKS).lstrip().lower()
    if rest.startswith(_LABEL):
        after = rest[len(_LABEL):].lstrip(" \t" + _MARKS)
        return not after or after[0] in ":："
    return _LABEL.startswith(rest)


def _label_start(line: str) -> int:
    """Where in an unfinished line the label may still begin: the first place one
    may start (LABEL_START: the line's start, past a bullet, or just after a
    sentence's end or a dash) whose rest may still become it; len(line) if none."""
    for m in LABEL_START.finditer(line):
        if _may_be_label(line[m.end():]):
            return m.start()
    return len(line)


class DisplayText:
    """One stream's filter: feed() each raw piece and show what it returns; at
    the end show flush(). Either may return "" when nothing new can be shown."""

    def __init__(self) -> None:
        self._pending = ""          # raw text not yet shown, nor withheld
        self._thinking = False      # inside a reasoning block not yet closed
        self._prev = ""             # the last raw character shown ("" = none yet)

    def _drop_labels(self, text: str) -> str:
        """CONFIDENCE_RE removed from `text` as it is from the whole answer. A label
        counts only at a line start or after a sentence's end, so whether one starts at
        `text`'s first character depends on the character an earlier piece showed: it
        is put in front (after a NUL, which no match can start at or take), and only
        what a label covers inside `text` is dropped. Reasoning blocks never set it, as
        they are gone from done's text."""
        if not text:
            return ""
        lead = "\x00" + self._prev if self._prev else ""
        s, at, out = lead + text, len(lead), []
        for m in CONFIDENCE_RE.finditer(s):
            if m.end() <= at:
                continue
            out.append(s[at:max(m.start(), at)])
            at = m.end()
        out.append(s[at:])
        self._prev = text[-1]
        return "".join(out)

    def feed(self, text: str) -> str:
        self._pending += text
        return self._release(final=False)

    def flush(self) -> str:
        """What is still held back and may be shown: everything but an unclosed
        reasoning block and the CONFIDENCE label."""
        return self._release(final=True)

    def _release(self, final: bool) -> str:
        shown: list[str] = []
        while True:
            low = self._pending.lower()
            if self._thinking:
                end = low.find(_CLOSE)
                if end < 0:                 # withheld; keep what may become </think>
                    keep = 0 if final else _partial_tag(self._pending, _CLOSE)
                    self._pending = self._pending[len(self._pending) - keep:] if keep else ""
                    break
                self._pending = self._pending[end + len(_CLOSE):]
                self._thinking = False
                continue
            start = low.find(_OPEN)
            if start >= 0:
                shown.append(self._drop_labels(self._pending[:start]))
                self._pending = self._pending[start + len(_OPEN):]
                self._thinking = True
                continue
            text = self._pending
            hold = 0 if final else _partial_tag(text, _OPEN)
            body, tail = text[:len(text) - hold], text[len(text) - hold:]
            cut = len(body)
            if not final:
                cut = body.rfind("\n") + 1  # finished lines are settled, and so is the
                cut += _label_start(body[cut:])   # unfinished one up to where a label may begin...
            settled, line = body[:cut], body[cut:]
            if not final:
                # ...except the whitespace that ends them: CONFIDENCE_RE takes the
                # spaces before a label with it, so they wait for what follows.
                space = len(settled) - len(settled.rstrip())
                if space:
                    settled, line = settled[:-space], settled[-space:] + line
            shown.append(self._drop_labels(settled))
            self._pending = line + tail
            break
        return "".join(shown)
