"""A type ratchet: no file of the agent surface (src/mcp_bridge, src/sdk) may gain a mypy error.

mypy.ini runs mypy on those two packages only: its defaults, not --strict, plus the bodies of functions without
annotations. The errors that existed when the ratchet came in are counted per file and error code in
tests/mypy_baseline.json; this test fails only when a count grows or a new (file, code) pair appears. Fixing old
errors is welcome and never fails it.

When it fails: fix the new error. If the count moved for a reason that is not a new problem (a file renamed, an
error moved between files, a mypy or dependency upgrade), run it once with NOETRIX_UPDATE_MYPY_BASELINE=1 to rewrite
the baseline, and say why in the commit. Do the same in the commit that fixes old errors: tests/ratchet.py says why,
and why the run that rewrites always fails.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import ratchet

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("mypy_baseline.json")
CONFIG = ROOT / "mypy.ini"


def _mypy(paths: list[str], cwd: Path) -> list[dict]:
    """mypy's errors and notes as dicts; no paths means the files mypy.ini names."""
    out = subprocess.run([sys.executable, "-m", "mypy", "--config-file", str(CONFIG), "--output", "json",
                          "--no-incremental", "--cache-dir", os.devnull, *paths],
                         cwd=cwd, capture_output=True, text=True, encoding="utf-8")
    broke = RuntimeError(f"mypy could not run (exit {out.returncode}): {(out.stderr or out.stdout).strip()}")
    if out.returncode not in (0, 1):      # 1 means type errors were found; anything else is a run that broke
        raise broke
    messages = [json.loads(line) for line in out.stdout.splitlines() if line.strip()]
    if (out.returncode == 1) != any(m["severity"] == "error" for m in messages):
        raise broke                       # a missing mypy also exits 1, with no error lines: never read that as clean
    return messages


def counts(messages: list[dict], cwd: Path) -> dict[str, dict[str, int]]:
    """{posix path relative to cwd: {error code: count}}, as the baseline stores them; notes are not counted."""
    return ratchet.tally(((cwd / m["file"]).resolve().relative_to(cwd.resolve()).as_posix(), str(m["code"]))
                         for m in messages if m["severity"] == "error")


def test_no_agent_surface_file_gains_a_type_error():
    ratchet.check(BASELINE, counts(_mypy([], ROOT), ROOT), "NOETRIX_UPDATE_MYPY_BASELINE",
                  "new type errors (python -m mypy from the repo root shows them)")


def test_the_ratchet_catches_a_new_type_error(tmp_path):
    """A wrong return type is reported, and so is a wrong call inside a function without annotations, which mypy
    skips by default. A missing third-party module is not."""
    (tmp_path / "planted.py").write_text(
        'import not_a_real_module_xyz\n\n\ndef f() -> int:\n    return "x"\n\n\n'
        'def g(x):\n    return "x".no_such_method(x)\n', encoding="utf-8")
    assert counts(_mypy(["planted.py"], tmp_path), tmp_path) == {"planted.py": {"attr-defined": 1, "return-value": 1}}


def test_a_missing_mypy_is_never_read_as_clean(monkeypatch):
    """`python -m mypy` without mypy exits 1 and prints nothing to stdout: the code that also means "errors found"."""
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "No module named mypy"))
    with pytest.raises(RuntimeError, match="No module named mypy"):
        _mypy([], ROOT)
