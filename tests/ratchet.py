"""What the ratchets share (test_lint_ratchet.py, test_type_ratchet.py), and the rewrite they
have in common with the snapshot in test_mcp_surface.py.

A baseline counts, per file and rule, the findings that existed when its ratchet came in.
A count may fall, never rise. Counting has two limits:
  - Rewrite the baseline in the commit that fixes a finding. Until then the old count leaves
    room for a new finding of the same rule in the same file.
  - One finding fixed and another of the same rule added to the same file, in one change,
    leave the count as it was. A reader of the diff sees that, a ratchet does not.
"""
import json
import os
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import pytest


def tally(findings: Iterable[tuple[str, str]]) -> dict[str, dict[str, int]]:
    """(path, rule) pairs as a baseline stores them: {path: {rule: count}}."""
    out: dict[str, dict[str, int]] = {}
    for (path, rule), n in sorted(Counter(findings).items()):
        out.setdefault(path, {})[rule] = n
    return out


def growth(baseline: dict, now: dict) -> list[str]:
    """Every (path, rule) whose count is above the baseline's, as 'path rule: old -> new'."""
    return [f"{path} {rule}: {baseline.get(path, {}).get(rule, 0)} -> {n}"
            for path, rules in sorted(now.items()) for rule, n in sorted(rules.items())
            if n > baseline.get(path, {}).get(rule, 0)]


def rewrite_if_asked(file: Path, text: str, var: str) -> None:
    """With the environment variable `var` set to 1, write `text` to `file` and FAIL. A run
    that writes what it checks against proves nothing, and a variable set in PowerShell stays
    set for the whole window: a pass would switch the check off for every later run, unnoticed."""
    if os.environ.get(var) == "1":
        file.write_text(text, encoding="utf-8")
        pytest.fail(f"{file.name} is rewritten. Check its diff, clear {var} and run again.", pytrace=False)


def check(baseline: Path, now: dict, var: str, what: str) -> None:
    """Fail when a count in `now` is above the baseline's, naming each one after `what`."""
    rewrite_if_asked(baseline, json.dumps(now, indent=1, sort_keys=True) + "\n", var)
    if not baseline.is_file():
        pytest.fail(f"{baseline.name} is missing: run once with {var}=1 to write it", pytrace=False)
    grew = growth(json.loads(baseline.read_text(encoding="utf-8")), now)
    if grew:
        pytest.fail(f"{what}:\n  " + "\n  ".join(grew) + "\nFix them; the test file's docstring says when to "
                    f"rewrite {baseline.name} instead.", pytrace=False)
