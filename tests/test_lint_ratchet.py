"""A lint ratchet: no Python file of the repo may gain a ruff finding.

ruff.toml selects rules that catch bugs, not style (syntax errors, undefined and
unused names, bugbear, broad, bare or silent excepts, pylint errors). The findings
that existed when the ratchet came in are counted per file and rule in
tests/ruff_baseline.json; this test fails only when a count grows or a new
(file, rule) pair appears. Fixing old findings is welcome and never fails it.

When it fails: fix the new finding. If the count moved for a reason that is not a
new problem (a file renamed, a finding moved between files), run it once with
NOETRIX_UPDATE_RUFF_BASELINE=1 to rewrite the baseline, and say why in the commit.
Do the same in the commit that fixes old findings: tests/ratchet.py says why, and
why the run that rewrites always fails.

It counts what `python -m ruff check .` reports, without the notebooks. ruff picks the
files, so a new one counts before its first `git add`. Files git ignores, installed
packages and the other worktrees under .claude/ never do.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import ratchet

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("ruff_baseline.json")
CONFIG = ROOT / "ruff.toml"


def _ruff(root: Path) -> list[dict]:
    out = subprocess.run([sys.executable, "-m", "ruff", "check", "--config", str(CONFIG), "--output-format", "json",
                          "--exit-zero", "--no-cache", "--extend-exclude", "*.ipynb", "."],
                         cwd=root, capture_output=True, text=True, encoding="utf-8")
    # --exit-zero: findings never fail the run, only a broken one does. Finding no files is just a warning to ruff.
    if out.returncode != 0 or "No Python files" in out.stderr:
        raise RuntimeError(f"ruff could not check {root} (exit {out.returncode}): {out.stderr.strip()}")
    return json.loads(out.stdout)


def counts(findings: list[dict], root: Path) -> dict[str, dict[str, int]]:
    """{posix path relative to root: {rule: count}}, as the baseline stores them."""
    return ratchet.tally((Path(f["filename"]).resolve().relative_to(root.resolve()).as_posix(), f["code"])
                         for f in findings)


def test_no_python_file_gains_a_lint_finding():
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout (e.g. an unpacked archive)")
    ratchet.check(BASELINE, counts(_ruff(ROOT), ROOT), "NOETRIX_UPDATE_RUFF_BASELINE",
                  "new lint findings (python -m ruff check <file> shows them)")


def test_the_ratchet_is_skipped_without_a_git_checkout(tmp_path, monkeypatch):
    """Only in a checkout does ruff leave out what .gitignore names. In an unpacked archive any local file would count."""
    (tmp_path / "local.py").write_text("import os\n", encoding="utf-8")
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    with pytest.raises(pytest.skip.Exception):
        test_no_python_file_gains_a_lint_finding()


def test_the_ratchet_sees_every_kind_of_finding(tmp_path):
    """One planted finding for each rule or family ruff.toml selects, so none can be dropped unnoticed. E9 is
    there for E902, a file ruff cannot read; it reports syntax errors whatever is selected."""
    (tmp_path / "planted.py").write_text(
        "import os\n\n__all__ = [1]\n\n\ndef f(a=[]):\n"
        "    try:\n        return a\n    except Exception:\n        pass\n"
        "    try:\n        return a\n    except:\n        return None\n", encoding="utf-8")
    (tmp_path / "unreadable.py").write_bytes(b'x = "\xff"\n')          # not UTF-8
    assert counts(_ruff(tmp_path), tmp_path) == {
        "planted.py": {"B006": 1, "BLE001": 1, "E722": 1, "F401": 1, "PLE0604": 1, "S110": 1}, "unreadable.py": {"E902": 1}}


def test_a_new_file_is_linted_before_git_add_and_a_deleted_one_is_not(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    for name in ("tracked.py", "deleted.py", "new.py", "ignored.py", ".claude/worktree.py",
                 "env/Lib/site-packages/lib.py", "notebook.ipynb"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("import os\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "tracked.py", "deleted.py"], cwd=tmp_path, check=True)
    (tmp_path / "deleted.py").unlink()
    assert counts(_ruff(tmp_path), tmp_path) == {"new.py": {"F401": 1}, "tracked.py": {"F401": 1}}


def test_a_run_that_saw_no_file_is_never_read_as_clean(tmp_path):
    with pytest.raises(RuntimeError, match="No Python files"):
        _ruff(tmp_path)


def test_a_run_started_by_a_git_hook_leaves_the_repo_being_committed_alone(tmp_path):
    """git starts a hook with variables that name the repo being committed. Unless tests/conftest.py drops them,
    the `git add` in the test above stages its files into the user's commit."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    index = tmp_path / ".git" / "index"
    hook = {**os.environ, "GIT_DIR": str(index.parent), "GIT_INDEX_FILE": str(index)}
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={tmp_path / 'inner'}",
                          f"{__file__}::test_a_new_file_is_linted_before_git_add_and_a_deleted_one_is_not"],
                         cwd=ROOT, env=hook, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert not index.exists()
