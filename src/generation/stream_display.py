"""Display text for a streamed answer (plan contract 2.1, 00:05).

A `delta` is what a client shows while the model writes. The server withholds what
`done`'s answer never shows: reasoning blocks (<think>...</think>, also split across
chunks or still open) and the CONFIDENCE label line. It drops no other text. Only
what may still turn into one of those is held back: a partial tag at the end, or an
unfinished line that may become the label. It is released as soon as the next piece
shows it is ordinary text, or at the end of the stream. `done` stays authoritative:
its answer is built from the full text by Generator._answer, whose rules this
mirrors (_THINK_RE, then CONFIDENCE_RE removed wherever it matches).
"""
from __future__ import annotations

from src.utils.citations import CONFIDENCE_RE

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
    starts with it (held whole until it ends, then judged by CONFIDENCE_RE)."""
    rest = line.lstrip().lstrip(_MARKS).lstrip().lower()
    return _LABEL.startswith(rest) or rest.startswith(_LABEL)


class DisplayText:
    """One stream's filter: feed() each raw piece and show what it returns; at
    the end show flush(). Either may return "" when nothing new can be shown."""

    def __init__(self) -> None:
        self._pending = ""          # raw text not yet shown, nor withheld
        self._thinking = False      # inside a reasoning block not yet closed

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
                shown.append(CONFIDENCE_RE.sub("", self._pending[:start]))
                self._pending = self._pending[start + len(_OPEN):]
                self._thinking = True
                continue
            text = self._pending
            hold = 0 if final else _partial_tag(text, _OPEN)
            body, tail = text[:len(text) - hold], text[len(text) - hold:]
            cut = body.rfind("\n") + 1      # finished lines are settled...
            settled, line = body[:cut], body[cut:]
            if final or not _may_be_label(line):
                settled, line = body, ""
            if not final:
                # ...except the whitespace that ends them: CONFIDENCE_RE takes the
                # whitespace before a label with it, so it waits for what follows.
                space = len(settled) - len(settled.rstrip())
                if space:
                    settled, line = settled[:-space], settled[-space:] + line
            shown.append(CONFIDENCE_RE.sub("", settled))
            self._pending = line + tail
            break
        return "".join(shown)
