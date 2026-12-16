"""
citation_audit.py — the deterministic rungs of the citation audit ladder.

generation.audit_mode picks how much of an answer's citing is checked:

  off            nothing
  deterministic  the free checks below; no LLM call
  gated          the free checks, and the LLM pass (Generator._verify) only
                 when one of them flags an answer that has a citation in range
  full           the free checks, and the LLM pass on every cited answer

The free checks, all on the answer text and the sources it was given:

  out_of_range   a marker outside 1..len(docs) (the generator drops it from
                 `citations`; here it is reported)
  uncited        no marker in range, and no sentence or line of the text is one
                 of the two fixed abstention sentences (compared in norm() form,
                 so a curly apostrophe counts; emphasis or quote marks around it
                 and its final period or Armenian full stop are ignored)
  low_coverage   a citation whose best citing sentence shares less than
                 `min_coverage` of its content words with the cited chunk

THE COVERAGE METHOD IS A PORT, NOT A DESIGN
  `tokens`, `units`, `STOP`, the plural fold and the marker-only-unit merge are
  copied from the v0.33 citation-overlap probe (a planning tool outside this
  repo) without change: generation.audit.min_coverage was measured with exactly
  this method, so changing any of it changes what the threshold means.
  Deliberately not checked: an uncited factual paragraph (on the judged run it
  flags many answers the judge found fully cited).
"""
from __future__ import annotations

import re

from src.knowledge_map.locate import norm
from src.utils.citations import CITATION_RE, without_code_markers

AUDIT_MODES = ("off", "deterministic", "gated", "full")

# An answer with no citation in range is flagged uncited unless it contains one
# of these two fixed abstention sentences: the generation prompt's
# (src/prompts/generation.yaml, rule 1) and the generator's no-docs answer.
# The tests read both back from those sources.
ABSTENTIONS = (
    "Your notes don't cover this directly.",
    "Your notes don't contain anything relevant to this question.",
)
_ABSTENTION_STEMS = {norm(s).removesuffix(".") for s in ABSTENTIONS}


def _is_abstention(text: str) -> bool:
    """True when a sentence or line of `text` (split on newlines and after . ! ? ։)
    is a whole abstention sentence in norm() form, with markdown emphasis, a
    blockquote or quote marks around it and its final period or ։ ignored."""
    for part in re.split(r"\n|(?<=[.!?։])\s+", text):
        p = norm(part).strip(" *_>\"'")
        if p.endswith((".", "։")):
            p = p[:-1]
        if p in _ABSTENTION_STEMS:
            return True
    return False

STOP = set("""
a an the and or but if then else of to in on at by for with from as is are was were be been being
this that these those it its it's they them their there here which who whom whose what when where why how
not no nor so too very can could should would may might must will shall do does did done doing have has had
having into onto over under than also such each any all both either neither some more most less least
other another same just only own via per about above below between through during before after again
further once i you he she we me my your our his her us one two using used use within without upon while
""".split())


def resolve_mode(audit_mode: str | None, verify_citations: bool) -> str:
    """The mode that runs. Unset (None) keeps the legacy switch's meaning:
    verify_citations true is "full", false is "off"."""
    if audit_mode is None:
        return "full" if verify_citations else "off"
    if isinstance(audit_mode, bool):
        raise ValueError(
            f"generation.audit_mode is the boolean {audit_mode}: YAML reads an unquoted "
            f'off / on as a boolean, so quote the mode, e.g. audit_mode: "off"')
    if audit_mode not in AUDIT_MODES:
        raise ValueError(
            f"generation.audit_mode must be null or one of {', '.join(AUDIT_MODES)}, "
            f"got {audit_mode!r}")
    if verify_citations and audit_mode != "full":
        raise ValueError(
            f"generation.audit_mode {audit_mode!r} contradicts generation.verify_citations: "
            f"true (the legacy switch for full): set verify_citations: false, or audit_mode: full")
    return audit_mode


def tokens(text: str) -> set[str]:
    text = CITATION_RE.sub(" ", text)
    toks = re.findall(r"[a-z0-9]+", norm(text))
    out = set()
    for t in toks:
        if t in STOP or (len(t) < 2 and not t.isdigit()):
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]                      # crude plural fold, both sides alike
        out.add(t)
    return out


def units(answer: str) -> list[str]:
    """Sentences / list lines: split on blank-or-single newlines, then after . ! ?"""
    parts = []
    for line in answer.split("\n"):
        line = line.strip()
        if not line:
            continue
        parts.extend(p for p in re.split(r"(?<=[.!?])\s+", line) if p.strip())
    return parts


def check(text: str, docs: list, min_coverage: float) -> dict:
    """The free checks of one answer against the sources it was given (each
    doc's `.text`, numbered from 1). `checks` holds one entry per in-range
    citation the method can measure; a citation whose citing units have no
    content words at all (an answer that is only "[1]") has no sentence to
    measure, and the probe skipped it too."""
    # `x[0]` inside quoted code is indexing, not a citation (src/utils/citations.py)
    text = without_code_markers(text)
    found = {int(n) for n in CITATION_RE.findall(text)}
    in_range = {n for n in found if 1 <= n <= len(docs)}
    dropped = sorted(found - in_range)
    # A model that switches script mid-answer writes "don’t" or ends on "։": both still abstain.
    # Only a sentence or line of its own abstains: "VaR is ..., but your notes don't cover this
    # directly." and "...directly, but VaR is ..." are answers, not the abstention.
    uncited = not in_range and not _is_abstention(text)

    # (content tokens, cited numbers) per unit; a unit that is ONLY markers
    # ("... claim. [2]") cites the unit before it, so its numbers move there.
    merged: list[list] = []
    for u in units(text):
        nums = {int(n) for n in CITATION_RE.findall(u)}
        st = tokens(u)
        if nums and not st and merged:
            merged[-1][1] |= nums
            continue
        merged.append([st, nums])
    best: dict[int, float] = {}
    chunk: dict[int, set[str]] = {}         # a cited chunk's tokens, computed once
    for st, nums in merged:
        if not st:
            continue
        for n in sorted(nums):
            if not 1 <= n <= len(docs):
                continue
            if n not in chunk:
                chunk[n] = tokens(docs[n - 1].text)
            best[n] = max(best.get(n, 0.0), len(st & chunk[n]) / len(st))   # best citing sentence wins

    checks = [{"n": n, "coverage": cov, "flag": cov < min_coverage} for n, cov in sorted(best.items())]
    reasons = [name for name, hit in (("out_of_range", dropped),
                                      ("low_coverage", any(c["flag"] for c in checks)),
                                      ("uncited", uncited)) if hit]
    return {"flagged": bool(reasons), "reasons": reasons, "checks": checks,
            "dropped_markers": dropped, "uncited": uncited}
