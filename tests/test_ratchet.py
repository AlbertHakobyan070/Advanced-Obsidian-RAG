"""tests/ratchet.py, which both ratchets stand on: a count may fall, never rise, and a rewriting run never passes."""
import json

import pytest

import ratchet

VAR = "NOETRIX_UPDATE_A_BASELINE"


@pytest.fixture
def baseline(tmp_path, monkeypatch):
    monkeypatch.delenv(VAR, raising=False)
    file = tmp_path / "baseline.json"
    file.write_text(json.dumps({"a.py": {"F401": 2}, "gone.py": {"B006": 1}}), encoding="utf-8")
    return file


def test_a_rising_count_fails_and_a_falling_one_does_not(baseline):
    ratchet.check(baseline, {"a.py": {"F401": 2}}, VAR, "new findings")
    ratchet.check(baseline, {"a.py": {"F401": 1}}, VAR, "new findings")
    with pytest.raises(pytest.fail.Exception) as failed:
        ratchet.check(baseline, {"a.py": {"F401": 3}, "b.py": {"E722": 1}}, VAR, "new findings")
    assert "a.py F401: 2 -> 3" in str(failed.value) and "b.py E722: 0 -> 1" in str(failed.value)


def test_a_rewriting_run_writes_the_file_and_fails(baseline, monkeypatch):
    """A variable set in PowerShell stays set for the whole window: a pass here would switch the check off unnoticed."""
    now = {"a.py": {"F401": 3}}
    monkeypatch.setenv(VAR, "1")
    with pytest.raises(pytest.fail.Exception, match=VAR):
        ratchet.check(baseline, now, VAR, "new findings")
    assert json.loads(baseline.read_text(encoding="utf-8")) == now
    monkeypatch.delenv(VAR)
    ratchet.check(baseline, now, VAR, "new findings")


def test_a_missing_baseline_fails_and_names_the_variable_that_writes_it(baseline):
    baseline.unlink()
    with pytest.raises(pytest.fail.Exception, match=f"{VAR}=1"):
        ratchet.check(baseline, {}, VAR, "new findings")
