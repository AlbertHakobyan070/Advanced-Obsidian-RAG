"""Cancelling a console job (manage_api.py: jobs_cancel, _worker, _terminate_tree).

- Only a queued or running job can be cancelled. Relabelling a finished job "cancelled"
  let /retry run a finished index job again, and hid the change it made.
- A running job's whole process tree ends, not only main.py.
- A queued job's cancel is written to its record at once.
"""
import os
import sys
import time

import pytest


def _job(m, tmp_path, status, argv=None):
    job = m.Job(id=f"t{time.time_ns() % 10**9}", kind="test_sleep",
                argv=argv or [sys.executable, "-c", "pass"], params={})
    job.status = status
    job.log_file = str(tmp_path / f"{job.id}.log")
    return job


@pytest.fixture
def m(management_module, monkeypatch):
    written = []
    monkeypatch.setattr(management_module, "_write_job_record", lambda job: written.append(job.status))
    management_module._test_written = written
    return management_module


@pytest.mark.parametrize("status", ["done", "failed", "cancelled", "skipped", "interrupted"])
def test_a_job_that_already_ended_cannot_be_cancelled(m, tmp_path, monkeypatch, status):
    job = _job(m, tmp_path, status)
    monkeypatch.setitem(m._JOBS, job.id, job)
    r = m.jobs_cancel(job.id)
    assert r.status_code == 409 and job.status == status
    if status == "done":                       # and so cannot be re-run through retry
        assert m.jobs_retry(job.id).status_code == 409


def test_a_queued_job_is_cancelled_and_recorded_at_once(m, tmp_path, monkeypatch):
    job = _job(m, tmp_path, "queued")
    monkeypatch.setitem(m._JOBS, job.id, job)
    out = m.jobs_cancel(job.id)
    assert out["ok"] and job.status == "cancelled" and job.ended is not None
    assert m._test_written == ["cancelled"]


def _wait(cond, seconds=20.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_cancelling_a_running_job_ends_it(m, tmp_path, monkeypatch):
    job = _job(m, tmp_path, "queued", [sys.executable, "-c", "import time; time.sleep(60)"])
    monkeypatch.setitem(m._JOBS, job.id, job)
    m._QUEUE.put(job.id)
    assert _wait(lambda: job.id in m._PROCS), "the worker never started the job"
    proc = m._PROCS[job.id]
    assert m.jobs_cancel(job.id)["ok"]
    assert _wait(lambda: job.ended is not None)
    assert job.status == "cancelled" and proc.poll() is not None


def _run_with_cancel_in_the_gap(m, tmp_path, monkeypatch, rc, poll_sees_exit):
    """Run one job through the real worker with a stand-in Popen whose wait() ends the "process",
    sends the cancel, and only then returns rc: the cancel lands between the process exit and the
    worker recording the status, on every run (review 0.36.x, item 6). poll_sees_exit=False is
    POSIX while wait() holds Popen's waitpid lock: poll() answers None though the child is gone."""
    job = _job(m, tmp_path, "queued")
    replies = []

    class Exited:
        def __init__(self, *a, **k):
            self.pid, self.rc = 424242, None          # not a multiple of 4: never a real Windows pid

        def poll(self):
            return self.rc if poll_sees_exit else None

        def wait(self):
            self.rc = rc                              # the process has ended, on its own
            replies.append(m.jobs_cancel(job.id))     # and the cancel lands now
            return rc

    monkeypatch.setattr(m.subprocess, "Popen", Exited)
    monkeypatch.setattr(m, "_terminate_tree", lambda proc: None)
    monkeypatch.setitem(m._JOBS, job.id, job)
    m._QUEUE.put(job.id)
    assert _wait(lambda: m._test_written), "the worker never finished the job"
    return job, replies[0]


@pytest.mark.parametrize("rc, status", [(0, "done"), (1, "failed")])
def test_a_cancel_after_the_process_ended_is_refused_and_the_job_keeps_its_status(
        m, tmp_path, monkeypatch, rc, status):
    """The worker read and set the status outside _jobs_lock, so a cancel landing between the
    process exit and that write marked a FINISHED job "cancelled": no auto-restart, and /retry would
    run it again. The cancel is a 409 once the process has ended; the job ends as it really did."""
    job, reply = _run_with_cancel_in_the_gap(m, tmp_path, monkeypatch, rc, poll_sees_exit=True)
    assert job.status == status, f"a job whose process exited {rc} ended {job.status!r}"
    assert getattr(reply, "status_code", 200) == 409 and m._test_written == [status]


def test_a_cancel_poll_cannot_see_still_leaves_an_exit_0_done(m, tmp_path, monkeypatch):
    """POSIX: poll() cannot see an exit wait() has not reaped yet, so the cancel goes through; a
    process that exited 0 ran to its end all the same (a cancel's kill exits 1 or -15), so done."""
    job, reply = _run_with_cancel_in_the_gap(m, tmp_path, monkeypatch, 0, poll_sees_exit=False)
    assert job.status == "done", f"a job whose process exited 0 ended {job.status!r}"
    assert m._test_written == ["done"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups; Windows uses taskkill /T")
def test_terminate_tree_ends_the_grandchildren_too(m, tmp_path):
    import subprocess
    pidfile = tmp_path / "grandchild.pid"
    code = ("import subprocess, sys, time\n"
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"open({str(pidfile)!r}, 'w').write(str(p.pid))\n"
            "time.sleep(60)\n")
    proc = subprocess.Popen([sys.executable, "-c", code], **m._JOB_GROUP)
    assert _wait(lambda: pidfile.exists() and pidfile.read_text().strip())
    grandchild = int(pidfile.read_text())
    m._terminate_tree(proc)
    proc.wait(timeout=20)

    def gone():
        try:
            os.kill(grandchild, 0)
        except ProcessLookupError:
            return True
        # a zombie whose parent is gone is reaped by init; treat "not running" as gone
        try:
            import psutil  # optional
            return psutil.Process(grandchild).status() == psutil.STATUS_ZOMBIE
        except Exception:
            return False
    assert _wait(gone, 10), "the job's own child outlived the cancel"


@pytest.mark.skipif(os.name != "nt", reason="the Windows lane: taskkill /T")
@pytest.mark.parametrize("rc, warned", [(0, False), (128, False), (1, True), (255, True)])
def test_a_taskkill_that_fails_is_logged(m, monkeypatch, rc, warned):
    """taskkill's return code was ignored, so a process tree that would not die was silent. 0 is
    done, 128 is "no such process" (it ended between poll() and the kill); any other is logged
    with what taskkill said (review 0.36, item 11)."""
    import subprocess
    from types import SimpleNamespace
    calls, logged = [], []
    monkeypatch.setattr(m.subprocess, "run", lambda argv, **kw: calls.append(argv) or subprocess.CompletedProcess(
        argv, rc, b"", b"ERROR: The process with PID 4242 could not be terminated. Access is denied."))
    monkeypatch.setattr(m, "log", SimpleNamespace(warning=lambda *a, **k: logged.append(a[0] % a[1:])))

    m._terminate_tree(SimpleNamespace(pid=4242, poll=lambda: None, terminate=lambda: None))

    assert calls and calls[0][:3] == ["taskkill", "/PID", "4242"]
    assert bool(logged) is warned, logged
    if warned:
        assert f"rc {rc}" in logged[0] and "Access is denied" in logged[0]
