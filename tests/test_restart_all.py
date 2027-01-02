"""Restarting both services from the console: POST /api/service/restart-all.

The console cannot relaunch itself, so it restarts :8051, then exits with
CONSOLE_RESTART_EXIT and its launcher starts it again — `rag.bat console` (a loop
in the same window) or docker-entrypoint.sh (supervise_console). These tests pin
the endpoint's refusals, that the exit waits for in-flight writes, and that both
launchers really relaunch on that code and on no other.
"""
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.utils.http_guard import TOKEN_ENV

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "deploy" / "docker" / "docker-entrypoint.sh"
RAG_BAT = ROOT / "rag.bat"
CONSOLE = "http://127.0.0.1:8052"
SUPERVISOR_ENV = "NOETRIX_CONSOLE_SUPERVISOR"     # pinned against manage_api below


@pytest.fixture(autouse=True)
def _fresh_restart_state(management_module, monkeypatch):
    """manage_api is imported once per session, so other test files leave jobs in
    _JOBS (some still queued) — and a queued job rightly calls the exit off. Every
    test here starts from an idle console with no restart under way."""
    m = management_module
    monkeypatch.setattr(m, "_JOBS", {})
    monkeypatch.setattr(m, "_console_exiting", False)
    monkeypatch.setattr(m, "_restart_aborted", None)


@pytest.fixture
def console(management_module, monkeypatch):
    """manage_api with the two side effects recorded instead of run: the :8051
    relaunch and the console's own exit."""
    m = management_module
    calls = []
    monkeypatch.setattr(m, "_restart_rag_api", lambda: calls.append("rag") or
                        {"port": 8051, "killed_pid": 1, "new_pid": 2})
    monkeypatch.setattr(m, "_schedule_console_exit", lambda: calls.append("exit"))
    monkeypatch.setenv(m.CONSOLE_SUPERVISOR_ENV, "rag.bat")
    monkeypatch.setitem(m.app.state._state, "guard_settings", None)
    Path(".env").touch()          # restart-all reads config.yaml again: without one here, the real .env above it loads
    return m, TestClient(m.app, base_url=CONSOLE), calls


def _security_on_disk(key: str, value: str) -> None:
    """Edit config.yaml while this console runs, as an operator does."""
    text = Path("config.yaml").read_text(encoding="utf-8")
    new = re.sub(rf"(?m)^  {key}: .*$", lambda _: f"  {key}: {value}", text, count=1)
    assert new != text
    Path("config.yaml").write_text(new, encoding="utf-8")


def test_restarts_the_query_api_then_schedules_the_console_exit(console):
    m, client, calls = console
    r = client.post("/api/service/restart-all")
    assert r.status_code == 200, r.text
    body = r.json()
    assert calls == ["rag", "exit"]
    assert body["port"] == 8051 and body["new_pid"] == 2
    # the boot id the page waits to see change is this process's own
    assert body["console"] == {"restarting": True, "boot_id": m._BOOT["boot_id"],
                               "supervisor": "rag.bat"}
    assert client.get("/api/service/console").json()["boot_id"] == m._BOOT["boot_id"]


def test_with_serve_only_switched_on_no_new_console_is_promised(console):
    """The next console will refuse to start, so nobody may wait for a new boot_id."""
    _, client, calls = console
    _security_on_disk("serve_only", "true")
    body = client.post("/api/service/restart-all").json()
    assert calls == ["rag", "exit"] and body["console"]["restarting"] is False
    assert "security.serve_only" in body["note"] and "MCP server" in body["note"]
    assert "boot_id" not in body["note"]


@pytest.mark.parametrize("key, wrong, right, named", [
    ("serve_only", "'yes'", "false", "security.serve_only"),
    ("allowed_hosts", "nas.local", "[]", "security.allowed_hosts"),     # both would answer nothing but this error
    ("serve_only", "[unclosed", "false", "line"),
])
def test_a_config_with_an_error_restarts_nothing(console, key, wrong, right, named):
    """The new processes would meet it; this console still runs and can say what is wrong."""
    _, client, calls = console
    _security_on_disk(key, wrong)
    r = client.post("/api/service/restart-all")
    assert r.status_code == 400 and calls == []
    assert "nothing was restarted" in r.json()["error"] and named in r.json()["error"]
    _security_on_disk(key, right)
    assert client.post("/api/service/restart-all").json()["console"]["restarting"] is True


def test_a_mistyped_route_name_restarts_nothing(console):
    """The next :8051 would refuse every request over it, and no console would be left to say why."""
    import serve_api

    m, client, calls = console
    assert m._query_api_routes() == serve_api.ROUTE_PERMISSIONS
    _security_on_disk("serve_only", "true")
    _security_on_disk("serve_only_routes", '["POST /search", "GET /chunk/{id}"]')
    r = client.post("/api/service/restart-all")
    assert r.status_code == 400 and calls == []
    assert "lists 'GET /chunk/{id}'," in r.json()["error"] and "GET /chunks/{chunk_id}" in r.json()["error"]
    _security_on_disk("serve_only_routes", '["POST /search", "GET /chunks/{id}"]')
    assert client.post("/api/service/restart-all").json()["console"]["restarting"] is False


def test_a_second_request_while_one_is_under_way_restarts_nothing(console):
    _, client, calls = console
    assert client.post("/api/service/restart-all").status_code == 200
    again = client.post("/api/service/restart-all")
    assert again.status_code == 409 and "already under way" in again.json()["error"]
    assert calls == ["rag", "exit"]


def test_without_a_launcher_that_relaunches_it_nothing_is_restarted(console, monkeypatch):
    """A bare `uvicorn manage_api:app` (or an older bundle's entrypoint) would just
    stop: refuse before touching :8051, so a half-restart never looks like success."""
    m, client, calls = console
    monkeypatch.setenv(m.CONSOLE_SUPERVISOR_ENV, "  ")
    r = client.post("/api/service/restart-all")
    assert r.status_code == 400
    assert m.CONSOLE_SUPERVISOR_ENV in r.json()["error"] and "Nothing was restarted" in r.json()["error"]
    assert calls == []
    assert client.get("/api/service/console").json()["supervisor"] is None


@pytest.mark.parametrize("status", ["queued", "running"])
def test_a_queued_or_running_job_blocks_the_restart(console, status):
    m, client, calls = console
    job = m.Job(id="j1", kind="index_append", argv=["x"], params={})
    job.status = status
    m._JOBS["j1"] = job
    r = client.post("/api/service/restart-all")
    assert r.status_code == 409
    assert r.json()["jobs"] == [{"id": "j1", "kind": "index_append", "status": status}]
    assert calls == []
    job.status = "done"                                  # a finished job does not block
    assert client.post("/api/service/restart-all").status_code == 200


def test_a_running_delete_or_retag_blocks_the_restart(console):
    """Otherwise :8051 restarts at once and the console's own exit waits for the delete, unannounced."""
    m, client, calls = console
    with m._store_claim:
        r = client.post("/api/service/restart-all")
    assert r.status_code == 409 and "delete or retag is running" in r.json()["error"]
    assert calls == []
    assert client.post("/api/service/restart-all").status_code == 200 and not m._store_claim.locked()


def test_a_failed_query_api_restart_leaves_the_console_running(console, monkeypatch):
    m, client, calls = console

    def broken():
        raise RuntimeError("no serve_api pid file")
    monkeypatch.setattr(m, "_restart_rag_api", broken)
    r = client.post("/api/service/restart-all")
    assert r.status_code == 400
    assert r.json()["console"] == "not restarted" and "pid file" in r.json()["error"]
    assert calls == []
    # the in-flight flag was released, so a retry once it is fixed goes through
    monkeypatch.setattr(m, "_restart_rag_api", lambda: calls.append("rag") or {"port": 8051})
    assert client.post("/api/service/restart-all").status_code == 200
    assert calls == ["rag", "exit"]


@pytest.mark.parametrize("origin", ["https://evil.example", "http://localhost:8888"])
def test_a_foreign_page_cannot_restart_both(console, origin):
    _, client, calls = console
    r = client.post("/api/service/restart-all", headers={"Origin": origin})
    assert (r.status_code, r.json()["guard"]) == (403, "origin")
    assert calls == []


def test_with_a_token_set_restart_all_needs_it(console, monkeypatch):
    _, client, calls = console
    monkeypatch.setenv(TOKEN_ENV, "s3cret")
    assert client.post("/api/service/restart-all").status_code == 401
    assert client.get("/api/service/console").status_code == 401
    assert calls == []
    ok = client.post("/api/service/restart-all", headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200 and calls == ["rag", "exit"]


def test_the_exit_uses_the_relaunch_code(management_module):
    m = management_module
    codes = []
    m._exit_for_relaunch(delay=0, _exit=codes.append)
    assert codes == [m.CONSOLE_RESTART_EXIT] == [75]


@pytest.mark.parametrize("lock_name", ["_store_claim", "_CONFIG_WRITE_LOCK", "_vault_lock", "_eval_lock",
                                       "_manifest_lock", "_jobs_lock"])
def test_the_exit_waits_for_an_in_flight_write(management_module, lock_name):
    """os._exit between a write's open and its replace would tear config.yaml, the
    vault registry or an eval set: the exit takes every write lock first."""
    m = management_module
    lock = getattr(m, lock_name)
    codes = []
    lock.acquire()
    try:
        t = threading.Thread(target=m._exit_for_relaunch,
                             kwargs={"delay": 0, "_exit": codes.append}, daemon=True)
        t.start()
        time.sleep(0.3)
        assert codes == [], f"exited while {lock_name} was held"
    finally:
        lock.release()
    t.join(5)
    assert codes == [75]


@pytest.mark.parametrize("status", ["queued", "running"])
def test_a_job_queued_during_the_restart_calls_the_exit_off(console, monkeypatch, status):
    """restart-all looks at the jobs before its :8051 restart, which takes seconds;
    a job posted meanwhile would be orphaned by the exit. The exit looks again
    under _jobs_lock and stays put, saying why, and a later restart-all works."""
    m, client, calls = console
    assert client.post("/api/service/restart-all").status_code == 200
    job = m.Job(id="j2", kind="ingest_md", argv=["x"], params={})
    job.status = status
    m._JOBS["j2"] = job
    codes = []
    m._exit_for_relaunch(delay=0, _exit=codes.append)
    assert codes == []
    state = client.get("/api/service/console").json()
    assert "ingest_md j2" in state["restart_aborted"] and "not restarted" in state["restart_aborted"]
    job.status = "done"
    assert client.post("/api/service/restart-all").status_code == 200      # the flag was released
    assert client.get("/api/service/console").json()["restart_aborted"] is None
    m._exit_for_relaunch(delay=0, _exit=codes.append)
    assert codes == [75]


def test_the_exit_cannot_deadlock_against_a_vault_switch_in_flight(management_module):
    """A vault switch holds _vault_lock and then takes _CONFIG_WRITE_LOCK to write
    config.yaml. The exit takes the locks in that same order, so a switch already
    under way finishes and the exit follows it, instead of each holding the lock
    the other waits for."""
    m = management_module
    codes, holding, switched = [], threading.Event(), threading.Event()

    def vault_switch():
        with m._vault_lock:
            holding.set()
            time.sleep(0.3)                    # the exit thread is waiting by now
            with m._CONFIG_WRITE_LOCK:
                switched.set()

    sw = threading.Thread(target=vault_switch, daemon=True)
    sw.start()
    assert holding.wait(5)
    ex = threading.Thread(target=m._exit_for_relaunch,
                          kwargs={"delay": 0, "_exit": codes.append}, daemon=True)
    ex.start()
    sw.join(5)
    ex.join(5)
    assert switched.is_set() and codes == [75], "deadlock: the switch and the exit wait on each other"


def test_the_schema_lists_both_new_routes(management_module):
    endpoints = management_module.api_schema()["endpoints"]
    assert endpoints["POST /api/service/restart-all"]["permission"] == "mutating"
    assert endpoints["GET /api/service/console"]["permission"] == "read"


# ---- the launchers ----

def test_both_launchers_agree_with_the_console_on_the_code_and_the_variable(management_module):
    m = management_module
    assert m.CONSOLE_SUPERVISOR_ENV == SUPERVISOR_ENV
    bat = RAG_BAT.read_text(encoding="ascii")
    entry = ENTRYPOINT.read_text(encoding="utf-8")
    assert f'if "%ERRORLEVEL%"=="{m.CONSOLE_RESTART_EXIT}"' in bat
    assert f'set "{SUPERVISOR_ENV}=rag.bat"' in bat
    assert f"CONSOLE_RESTART_EXIT={m.CONSOLE_RESTART_EXIT}" in entry.splitlines()
    assert f"CONSOLE_OFF_EXIT={m.CONSOLE_OFF_EXIT}" in entry.splitlines()
    assert f"{SUPERVISOR_ENV}=docker-entrypoint" in entry
    # the console no longer replaces the shell: the supervisor is the last thing it runs
    assert "exec python -m uvicorn manage_api:app" not in entry
    assert entry.rstrip().splitlines()[-1] == "supervise_console"
    assert "trap stop_console TERM INT" in entry


def _sh():
    found = shutil.which("sh")
    if found:
        return found
    git = shutil.which("git")                                        # Git for Windows ships its own
    cand = Path(git).resolve().parents[1] / "bin" / "sh.exe" if git else None
    return str(cand) if cand and cand.is_file() else None


@pytest.mark.skipif(_sh() is None, reason="no POSIX shell")
@pytest.mark.parametrize("second_exit", [0, 3])
def test_the_entrypoint_relaunches_the_console_on_75_only(tmp_path, second_exit):
    """supervise_console, run as the entrypoint defines it, against a stand-in
    python: the first console asks for a restart, the second exits otherwise, and
    the container's status is the second console's own."""
    entry = ENTRYPOINT.read_text(encoding="utf-8")
    funcs = re.search(r"(?ms)^CONSOLE_RESTART_EXIT=.*?^supervise_console\(\) \{.*?^\}\n", entry)
    assert funcs, "the console supervisor block moved: update this test"
    (tmp_path / "harness.sh").write_text(
        "set -e\nCONSOLE_PORT=8052\n" + funcs.group(0) + "supervise_console\n",
        encoding="utf-8", newline="\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python").write_text(
        '#!/bin/sh\n'
        'echo "$NOETRIX_CONSOLE_SUPERVISOR $*" >> "$FAKE_LOG"\n'
        'n=$(wc -l < "$FAKE_LOG")\n'
        '[ "$n" -eq 1 ] && exit 75\n'
        'exit "$SECOND_EXIT"\n', encoding="utf-8", newline="\n")
    (bin_dir / "python").chmod(0o755)
    log = tmp_path / "launches.log"
    env = {k: v for k, v in os.environ.items() if k != SUPERVISOR_ENV}
    env.update(FAKE_LOG=log.as_posix(), SECOND_EXIT=str(second_exit))
    # The stand-in goes first INSIDE the shell: Git for Windows' sh puts its own
    # /usr/bin ahead of the PATH it inherits.
    done = subprocess.run([_sh(), "-c", 'PATH="$PWD/bin:$PATH"; export PATH; exec sh harness.sh'],
                          cwd=tmp_path, capture_output=True, text=True, env=env, timeout=60)
    launches = log.read_text(encoding="utf-8").splitlines()
    assert launches == ["docker-entrypoint -m uvicorn manage_api:app --host 0.0.0.0 --port 8052"] * 2
    assert done.returncode == second_exit, done.stderr
    assert done.stdout.count("asked to be restarted") == 1


@pytest.mark.skipif(_sh() is None, reason="no POSIX shell")
def test_a_stop_signal_reaches_the_console_and_keeps_its_exit_status(tmp_path):
    """The entrypoint shell is the container's main process now, not the console:
    `docker stop` signals the shell, and the trap must pass SIGTERM on (or the stop
    waits out its grace period and ends in SIGKILL). The stand-in console exits 0 on
    SIGTERM, as uvicorn does, and that stays the exit status."""
    entry = ENTRYPOINT.read_text(encoding="utf-8")
    funcs = re.search(r"(?ms)^CONSOLE_RESTART_EXIT=.*?^supervise_console\(\) \{.*?^\}\n", entry)
    assert funcs
    (tmp_path / "harness.sh").write_text(
        "set -e\nCONSOLE_PORT=8052\n" + funcs.group(0) + "supervise_console\n",
        encoding="utf-8", newline="\n")
    (tmp_path / "outer.sh").write_text(
        'sh harness.sh & sup=$!\n'
        'i=0; while [ ! -f started ] && [ $i -lt 100 ]; do sleep 0.1; i=$((i+1)); done\n'
        'kill -TERM "$sup"\n'
        'if wait "$sup"; then echo "exit=0"; else echo "exit=$?"; fi\n',
        encoding="utf-8", newline="\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python").write_text(
        "#!/bin/sh\n"
        # kill its own sleep on the way out: an orphaned one would hold the
        # captured stdout open, and the run would wait the 30 s out regardless
        # ("started" only once $s is set, and the sleep off the captured pipe:
        # a signal landing before $s existed left the sleep holding stdout)
        "trap 'kill $s; echo got-term >> stopped; exit 0' TERM\n"
        "sleep 30 >/dev/null 2>&1 & s=$!\n"
        "touch started\n"
        "wait $s\n"
        "exit 9\n", encoding="utf-8", newline="\n")
    (bin_dir / "python").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k != SUPERVISOR_ENV}
    t0 = time.time()
    done = subprocess.run([_sh(), "-c", 'PATH="$PWD/bin:$PATH"; export PATH; exec sh outer.sh'],
                          cwd=tmp_path, capture_output=True, text=True, env=env, timeout=60)
    assert "exit=0" in done.stdout, done.stdout + done.stderr
    assert (tmp_path / "stopped").read_text().split() == ["got-term"]
    assert time.time() - t0 < 25, "the console was not signalled: the stand-in slept out its 30 s"


@pytest.mark.skipif(_sh() is None, reason="no POSIX shell")
def test_the_entrypoint_goes_on_without_a_console_that_is_off_on_purpose(tmp_path):
    """Under security.serve_only the console exits with CONSOLE_OFF_EXIT before it listens. The
    container stays up for the query API, a background job of this shell: it does not end, does
    not launch the console again, and still ends as soon as it is told to stop."""
    entry = ENTRYPOINT.read_text(encoding="utf-8")
    funcs = re.search(r"(?ms)^CONSOLE_RESTART_EXIT=.*?^supervise_console\(\) \{.*?^\}\n", entry)
    assert funcs
    (tmp_path / "harness.sh").write_text(
        "set -e\nCONSOLE_PORT=8052\nsleep 30 >/dev/null 2>&1 & echo $! > query-api\n"
        + funcs.group(0) + "supervise_console\n", encoding="utf-8", newline="\n")
    (tmp_path / "outer.sh").write_text(
        'sh harness.sh & sup=$!\n'
        'i=0; while [ ! -f launches ] && [ $i -lt 100 ]; do sleep 0.1; i=$((i+1)); done\n'
        'sleep 1\n'                                     # long enough to end, or to launch it again
        'if kill -0 "$sup" 2>/dev/null; then echo "still up"; fi\n'
        'kill -TERM "$sup"\n'
        'if wait "$sup"; then echo "exit=0"; else echo "exit=$?"; fi\n'
        'kill "$(cat query-api)"\n', encoding="utf-8", newline="\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python").write_text("#!/bin/sh\necho launched >> launches\nexit 78\n", encoding="utf-8", newline="\n")
    (bin_dir / "python").chmod(0o755)
    t0 = time.time()
    done = subprocess.run([_sh(), "-c", 'PATH="$PWD/bin:$PATH"; export PATH; exec sh outer.sh'],
                          cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert "still up" in done.stdout and "exit=143" in done.stdout, done.stdout + done.stderr
    assert (tmp_path / "launches").read_text().split() == ["launched"]
    assert time.time() - t0 < 25, "the stop waited for the query API's 30 s"


@pytest.mark.skipif(os.name != "nt", reason="rag.bat runs under cmd.exe")
def test_rag_bat_relaunches_the_console_in_the_same_window_on_75_only(tmp_path):
    """The real rag.bat under cmd.exe, with two lines repointed: the venv check
    at an empty stand-in venv, and the interpreter at this one. `-m uvicorn` then
    finds a stand-in uvicorn.py in the batch file's folder (rag.bat cd's there),
    which records each launch and asks for one restart."""
    # Bytes, not read_text(): that turns CRLF into LF, and cmd.exe can miss a goto
    # label in an LF-only batch file, depending on where the label falls in it.
    bat = RAG_BAT.read_bytes().decode("ascii")
    venv = tmp_path / "venv"
    (venv / "Scripts").mkdir(parents=True)
    (venv / "Scripts" / "activate.bat").write_text("", encoding="ascii")
    # The VENV line by its shape: the public template points it somewhere else.
    venv_line = re.compile(r'^set "VENV=[^"\r\n]*"(?=\r?$)', re.M)
    assert len(venv_line.findall(bat)) == 1, 'rag.bat no longer has one set "VENV=..." line: update this test'
    bat = venv_line.sub(lambda _: f'set "VENV={venv}"', bat)
    old = r'set "PYEXE=%VENV%\Scripts\python.exe"'
    assert bat.count(old) == 1, f"rag.bat no longer has {old!r}: update this test"
    bat = bat.replace(old, f'set "PYEXE={sys.executable}"')
    (tmp_path / "rag.bat").write_bytes(bat.encode("ascii"))       # keeps rag.bat's CRLF
    (tmp_path / "uvicorn.py").write_text(
        "import os, sys\n"
        "from pathlib import Path\n"
        "log = Path(__file__).with_name('launches.log')\n"
        "n = len(log.read_text().splitlines()) if log.exists() else 0\n"
        "with log.open('a') as f:\n"
        "    f.write(os.environ.get('NOETRIX_CONSOLE_SUPERVISOR', '') + ' '"
        " + ' '.join(sys.argv[1:]) + '\\n')\n"
        "sys.exit(75 if n == 0 else 3)\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != SUPERVISOR_ENV}
    done = subprocess.run(["cmd", "/d", "/c", str(tmp_path / "rag.bat"), "console"],
                          cwd=tmp_path, capture_output=True, text=True, env=env, timeout=120)
    launches = (tmp_path / "launches.log").read_text().splitlines()
    assert launches == ["rag.bat manage_api:app --host 127.0.0.1 --port 8052"] * 2, \
        done.stdout + done.stderr
    assert done.stdout.count("asked to be restarted") == 1
