"""noetrix_codemode, the parent side: one agent-written Python script, run in a child
process with `nx` (the client SDK, src/sdk/noetrix.py) bound to an allowlist of read routes.

Off by default (mcp.codemode.enabled) and Windows only in 0.33. The child
(codemode_child.py) holds no token and opens no socket: every `nx` call is one JSON line
up a pipe to this process, which checks it against mcp.codemode.allow, the route's tier
and its schema, makes the HTTP call itself and answers down the pipe. The child runs in
a Job Object (memory, one process, killed with the job) under a default-deny audit hook;
this process adds up the files under its scratch directory while it runs
(mcp.codemode.disk_mb).

That contains a buggy script. It is not a boundary against a hostile one: docs/mcp.md
"Codemode" lists what it does not protect against.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import requests

from src.mcp_bridge.catalog import norm_key
from src.mcp_bridge.client import LABEL, Catalog, Services, ToolOutcome, call_route, timeout_for
from src.mcp_bridge.tools import _find, validate
from src.utils.http_guard import TOKEN_ENV, read_token

log = logging.getLogger(__name__)

TOOL = "noetrix_codemode"
SUMMARY = "codemode contains a buggy script; it is not a boundary against a hostile one."
# The fallback for every mcp.codemode.* key: what both config files ship
# (tests/test_codemode.py holds the two equal).
DEFAULTS = {
    "enabled": False,
    "timeout_s": 45,
    "memory_mb": 256,
    "disk_mb": 64,
    "max_output_chars": 20000,
    "max_script_chars": 20000,
    "max_calls": 40,
    "allow": ("POST /search", "POST /evidence_pack", "POST /graph/expand", "GET /chunks/{chunk_id}",
              "GET /outline", "GET /outline/{source}", "GET /stats", "GET /health",
              "GET /api/documents", "GET /api/vault/search"),
}
MAX_LINE = 1_000_000                     # characters in one line from the child (see _Run.max_line)
_OP_CHARS = 200                          # of an op, in the call record and in messages
_DISK_CHECK_S = 0.25                     # the pause between two passes over the scratch directory
_KILL_WAIT_S = 30                        # for a killed child to exit, twice (see _kill)
_LONG = "\\\\?\\"                       # the Win32 prefix that takes a name exactly as given
_GENERATING = ("hyde", "decompose")      # request fields that reach the generation model
_CHILD = Path(__file__).with_name("codemode_child.py")
_SDK = Path(__file__).resolve().parents[1] / "sdk" / "noetrix.py"


def limits_from(cfg) -> dict:
    """mcp.codemode.*, each key falling back to its shipped default, so a config from
    before the block existed starts normally with the tool off. A value of the wrong
    type raises, naming the key."""
    out = {key: cfg.get(f"mcp.codemode.{key}", default) for key, default in DEFAULTS.items()}
    if not isinstance(out["enabled"], bool):
        raise ValueError(f"mcp.codemode.enabled in config.yaml must be true or false, got {out['enabled']!r}")
    for key in ("timeout_s", "memory_mb", "disk_mb", "max_output_chars", "max_script_chars", "max_calls"):
        if isinstance(out[key], bool) or not isinstance(out[key], int) or out[key] <= 0:
            raise ValueError(f"mcp.codemode.{key} in config.yaml must be a positive whole number, "
                             f"got {out[key]!r}")
    allow = out["allow"]
    if not isinstance(allow, (list, tuple)) or not all(isinstance(a, str) for a in allow):
        raise ValueError(f"mcp.codemode.allow in config.yaml must be a list of route keys "
                         f'such as "POST /search", got {allow!r}')
    out["allow"] = tuple(allow)
    return out


def unavailable(limits: dict, catalog: Catalog, services: Services) -> str | None:
    """Why the tool cannot be listed although mcp.codemode.enabled is true, or None."""
    if sys.platform != "win32":
        return "this version implements codemode's process limits for Windows only"
    try:
        import win32job  # noqa: F401
    except ImportError as e:
        return f"codemode needs pywin32 for its Job Object, and win32job did not import ({e})"
    if read_token() is None:
        return (f"{TOKEN_ENV} is not set for the MCP server: codemode loads only when both "
                f"services demand the token; set it in .env and restart them and this server")
    if catalog.missing:
        return "a service is not loaded: " + "; ".join(catalog.missing.values())
    for service in ("query", "console"):
        url = services.url(service) + "/stats"
        try:                                 # no token on purpose: the answer must be a 401
            status = requests.request("GET", url, timeout=float(services.timeouts["default"])).status_code
        except requests.RequestException as e:
            return f"{LABEL[service]} did not answer GET {url} ({type(e).__name__})"
        if status != 401:
            return (f"{LABEL[service]} answered GET {url} without a token with HTTP {status}, not 401: "
                    f"it runs without {TOKEN_ENV}; restart it with the token set")
    for entry in limits["allow"]:
        route = _find(catalog, entry)
        if route is None:
            return f"mcp.codemode.allow entry {entry!r} is not a loaded route"
        if route.tier != "read":
            return (f"mcp.codemode.allow entry {entry!r} is {route.tier}, not read: "
                    f"a script may reach read routes only")
    return None


def describe(limits: dict) -> str:
    return (
        "Run one Python script against the vault and get back only what it distils. `nx` is "
        "already bound: the Noetrix client (nx.search, nx.evidence_pack, nx.graph_expand, "
        "nx.get_chunk, nx.outline, nx.outline_source, nx.stats, nx.health, nx.documents, "
        "nx.vault_search, or nx.call(op, **params)). Assign `result` (JSON-serialisable) and/or "
        "print. Every refused or failed call raises NoetrixError; its message starts "
        '"<op>: no answer:" and then gives the reason, and its status is None.\n\n'
        "The script reaches these routes and no others, with hyde and decompose forced off:\n"
        + "\n".join(limits["allow"]) + "\n\n"
        f"Limits: {limits['timeout_s']} s for the whole script (its calls included), "
        f"{limits['memory_mb']} MB of memory, {limits['max_calls']} calls (a further call is "
        f"refused, and the script can catch that and return what it has), "
        f"{limits['max_output_chars']} characters of result + printed output, counted before JSON "
        f"escaping, so non-ASCII output is larger on the wire (more is cut, the "
        f"result first, and marked truncated; a result over the limit on its own comes back as "
        f"a string holding the start of its JSON text), a script of at most "
        f"{limits['max_script_chars']} characters; an nx call whose arguments exceed the pipe's "
        f"line limit ends the run; no sockets, no new processes; writes only in "
        f"the scratch directory (the working directory, removed afterwards), capped at "
        f"{limits['disk_mb']} MB: every file under it is added up, and again a quarter second "
        f"after each pass, so many files are measured less often and a burst between two passes "
        f"can overshoot. One write far past end-of-file cannot be stopped until the disk has "
        f"filled the gap: the server waits up to about a minute after the kill before it answers, "
        f"and the directory is removed when the child exits, unless the MCP server exits first. "
        f"File names may not "
        f"contain ':'. `result` may not hold NaN or Infinity. Importing a module that is not already loaded is refused "
        "unless it is one of json, re, math, itertools, collections, functools, datetime, "
        "statistics, string, textwrap; modules the interpreter has already loaded (os, sys, "
        "time, ...) do import, and whatever they do that raises an audit event is refused. "
        "Some harmless calls are refused too (collections.namedtuple, os.mkdir, os.remove).\n\n"
        "A client that honours the requires-user-interaction flag asks the user before each "
        "script runs and shows the script; one approval covers everything the script does.\n\n"
        + SUMMARY)


# ---------------------------------------------------------------- the child process

def _new_job(memory_mb: int):
    import win32job

    job = win32job.CreateJobObject(None, "")
    info = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
    info["BasicLimitInformation"]["LimitFlags"] = (
        win32job.JOB_OBJECT_LIMIT_PROCESS_MEMORY | win32job.JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        | win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        | win32job.JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION)
    info["BasicLimitInformation"]["ActiveProcessLimit"] = 1
    info["ProcessMemoryLimit"] = memory_mb * 1024 * 1024
    win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, info)
    win32job.SetInformationJobObject(job, win32job.JobObjectBasicUIRestrictions,
                                     {"UIRestrictionsClass": win32job.JOB_OBJECT_UILIMIT_ALL})
    return job


def _spawn(argv: list[str], cwd: str, memory_mb: int):
    """(process, job): `argv` started in `cwd` with an environment of SYSTEMROOT alone,
    and already inside its Job Object when this returns. The caller writes to its stdin
    only afterwards, so whatever waits for that input never runs outside the job."""
    import win32api
    import win32con
    import win32job

    job = _new_job(memory_mb)
    try:
        proc = subprocess.Popen(argv, env={"SYSTEMROOT": os.environ["SYSTEMROOT"]}, cwd=cwd,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW)
    except BaseException:
        job.Close()
        raise
    try:
        handle = win32api.OpenProcess(win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE,
                                      False, proc.pid)
        win32job.AssignProcessToJobObject(job, handle)
        handle.Close()
    except BaseException:
        proc.kill()
        _kill(proc, job)
        raise
    return proc, job


def _kill(proc, job) -> bool:
    """End the job, and so the child. True when the child has exited: Windows cannot end a
    process inside a system call, and one write far past end-of-file stays in that call
    until the disk has filled the gap."""
    import win32job

    try:
        win32job.TerminateJobObject(job, 1)
        for _ in range(2):                   # one more bounded wait, then the caller says what is left
            try:
                proc.wait(_KILL_WAIT_S)
                return True
            except subprocess.TimeoutExpired:
                pass
        return False
    finally:
        job.Close()                          # KILL_ON_JOB_CLOSE: the last handle gone ends the child too


def _send(proc, message: dict) -> None:
    proc.stdin.write(json.dumps(message).encode("ascii") + b"\n")
    proc.stdin.flush()


def _remove(scratch: str) -> None:
    """Remove a scratch directory; OSError when something in it cannot be removed. A file
    the script made read-only is made writable and tried once more (the shutil docs'
    pattern): Windows does not delete a read-only file."""
    def writable(func, path, _):
        os.chmod(path, stat.S_IWRITE)
        func(path)
    shutil.rmtree(_LONG + scratch, onerror=writable)


def _reap(proc, scratch: str) -> None:
    """For a child that outlived the kill: wait for THIS child, however long its write
    takes, then remove THIS run's scratch directory. A daemon thread: when the MCP server
    exits first, the directory stays."""
    proc.wait()
    try:
        _remove(scratch)
    except OSError as e:
        log.warning("codemode: could not remove the scratch directory %s: %s", scratch, e)


def _scratch_bytes(scratch: str, cap: int, deadline: float) -> int:
    """The bytes in the files under the scratch directory, subdirectories included (the
    hook leaves a script no way to make one; this does not rely on it). The scan stops as
    soon as the total is over `cap` or `deadline` has passed, so a directory of very many
    files cannot hold the kill back. A file that is gone by the time it is measured holds
    no bytes; any other OSError is the caller's to report.

    os.stat, not the directory entry: Windows updates an entry's size only when the file
    is closed. Through the long-path prefix: without it Win32 strips a trailing space or
    dot from a name and stats another file."""
    total, todo = 0, [_LONG + scratch]
    while todo:
        try:
            entries = os.scandir(todo.pop())
        except FileNotFoundError:
            continue
        with entries:
            for entry in entries:
                if total > cap or time.monotonic() > deadline:
                    return total
                try:
                    if entry.is_dir(follow_symlinks=False):
                        todo.append(entry.path)
                    else:
                        total += os.stat(entry.path).st_size
                except FileNotFoundError:
                    pass
    return total


class _Run:
    """One script's state, shared by run_script and its RPC thread."""

    def __init__(self, catalog: Catalog, services: Services, limits: dict, deadline: float):
        self.catalog, self.services, self.limits, self.deadline = catalog, services, limits, deadline
        self.allow = frozenset(norm_key(a) for a in limits["allow"])
        # The pipe's JSON is ASCII: a character is at most 12 of them, and a done line holds
        # at most max_output_chars of result + stdout and as many of error.
        self.max_line = max(MAX_LINE, 32 * limits["max_output_chars"])
        self.count = 0                       # every call, refused ones included
        self.calls: list[dict] = []          # at most max_calls entries + one overflow entry
        self.done: dict | None = None        # the child's final line
        self.ended: str | None = None        # or why there is none

    def call(self, op: str, params: dict) -> ToolOutcome:
        """One `nx` call: refused, or made by this process and mapped like any tool call."""
        started = time.monotonic()
        self.count += 1
        over = self.count - self.limits["max_calls"]
        if over > 0:
            # One entry for all of them, updated in place: this list lives in the MCP server,
            # outside the Job Object, and a retry loop would otherwise grow it without bound.
            entry = {"op": f"({over} more calls refused: max_calls)", "status": "refused", "ms": 0}
            self.calls[self.limits["max_calls"]:] = [entry]
            return ToolOutcome(True, f"the script has used its {self.limits['max_calls']} calls "
                                     f"(mcp.codemode.max_calls); {op[:_OP_CHARS]!r} was not sent")
        entry = {"op": op[:_OP_CHARS], "status": "refused", "ms": 0}
        self.calls.append(entry)
        refusal = self._refusal(op, params)
        if isinstance(refusal, str):
            return ToolOutcome(True, refusal)
        route = refusal
        for field in _GENERATING:            # an explicit false beats a profile, a preset and the config
            if field in route.input_schema["properties"]:
                params[field] = False
        err = validate(route.input_schema, params)
        if err:
            return ToolOutcome(True, f"{route.key}: invalid params: {err}")
        left = self.deadline - time.monotonic()
        if left <= 0:
            return ToolOutcome(True, f"{route.key}: the script's deadline has passed "
                                     f"(mcp.codemode.timeout_s); the call was not sent")
        entry["status"] = "error"            # from here on the call is sent
        try:
            outcome = call_route(route, params, self.services,
                                 timeout=min(timeout_for(route, params, self.services.timeouts), left))
        finally:
            entry["ms"] = round((time.monotonic() - started) * 1000)
        if not outcome.is_error:
            entry["status"] = "ok"
        return outcome

    def _refusal(self, op: str, params: dict):
        """Why the call is not made, or the route it goes to."""
        if norm_key(op) not in self.allow:
            return (f"{op[:_OP_CHARS]!r} is not in mcp.codemode.allow, so a script cannot call it; "
                    f"the routes it can: {', '.join(self.limits['allow'])}")
        route = _find(self.catalog, op)
        if route is None:
            return f"{op!r} is not a loaded route; noetrix_health says why"
        if route.tier != "read":
            return f"{route.key} is {route.tier}, not read: a script may reach read routes only"
        for name in route.path_params:
            if str(params.get(name)) in (".", ".."):
                return (f"{route.key}: {name}={params[name]!r} is a dot segment: an HTTP client "
                        f"resolves it away, and the request would go to another route")
        for field in _GENERATING:
            if params.get(field) is True:
                return (f"{route.key}: {field}=true would call the generation model; a script's calls "
                        f"run with hyde and decompose off")
        return route


def _rpc_loop(proc, script: str, run: _Run) -> None:
    """The reader thread: the script down the pipe, then one call at a time until the
    child's `done` line. Every exit sets run.done or run.ended; run_script kills the job."""
    try:
        _send(proc, {"script": script, "max_output_chars": run.limits["max_output_chars"]})
        while True:
            line = proc.stdout.readline(run.max_line + 2)
            if not line:
                run.ended = "the child process exited without a result"
                return
            if len(line) > run.max_line + 1:
                # The child cuts its own output, so this is a call or a line the script wrote itself.
                run.ended = (f"the child wrote a line over {run.max_line:,} characters (an nx call's "
                             f"arguments or a forged line); nothing was returned")
                return
            if not line.endswith(b"\n"):
                run.ended = "the child process exited in the middle of a line"
                return
            try:
                message = json.loads(line)
                if isinstance(message, dict) and "done" in message:
                    run.done = message
                    return
                op, params = message["call"]["op"], message["call"]["params"]
                if not isinstance(op, str) or not isinstance(params, dict):
                    raise TypeError("op must be a string and params an object")
            except (ValueError, TypeError, KeyError, RecursionError) as e:
                run.ended = (f"the child wrote a line that is not a call or a result "
                             f"({type(e).__name__}: {str(e)[:200]})")
                return
            try:
                outcome = run.call(op, params)
            except Exception as e:           # noqa: BLE001 - told to the script, as call_tool tells the agent
                log.exception("codemode: %s failed", op[:_OP_CHARS])
                outcome = ToolOutcome(True, f"{op[:_OP_CHARS]} failed inside the MCP server: "
                                            f"{type(e).__name__}: {e}")
            _send(proc, {"is_error": outcome.is_error, "text": outcome.text})
    except (OSError, ValueError) as e:       # the pipe broke or was closed: the child died or was killed
        run.ended = f"the pipe to the child broke ({type(e).__name__}: {e})"


def run_script(script: str, catalog: Catalog, services: Services, limits: dict) -> ToolOutcome:
    """Run `script` in a contained child and return the tool's JSON result:
    {ok, result, stdout, error, calls: [{op, status, ms}], truncated, elapsed_ms}.
    Every failure comes back in that shape too."""
    started = time.monotonic()
    run = _Run(catalog, services, limits, started + limits["timeout_s"])
    if len(script) > limits["max_script_chars"]:
        return _result(run, started, error=f"the script is {len(script)} characters; the limit is "
                                           f"{limits['max_script_chars']} (mcp.codemode.max_script_chars)")
    try:
        scratch = tempfile.mkdtemp(prefix="noetrix-codemode-")   # the child's cwd, its only writable place
    except OSError as e:
        log.exception("codemode: no scratch directory")
        return _result(run, started, error=f"codemode could not make its scratch directory "
                                           f"({type(e).__name__}: {e})")
    cap = limits["disk_mb"] * 1024 * 1024
    stopped = leftover = None
    reaping = False                          # the child outlived the kill: _reap removes the directory
    try:
        try:
            # The base interpreter, never the venv launcher: that one starts a second process,
            # which a one-process job forbids.
            proc, job = _spawn([sys._base_executable, "-I", "-S", "-B", str(_CHILD), str(_SDK)],
                               scratch, limits["memory_mb"])
        except Exception as e:               # noqa: BLE001 - a result the agent can read, not a protocol error
            log.exception("codemode: the child process did not start")
            stopped = f"codemode could not start the child process ({type(e).__name__}: {e})"
        else:
            worker = threading.Thread(target=_rpc_loop, args=(proc, script, run), daemon=True)
            exited = False
            try:
                worker.start()
                # ponytail: the files are added up again _DISK_CHECK_S after each pass, and a pass
                # stats every file, so a burst between two passes can pass disk_mb before the
                # kill (further with many files), and one write far past end-of-file
                # cannot be stopped until the disk has filled the gap; upgrade: a quota on a
                # dedicated volume or a VHD per run.
                while worker.is_alive():
                    left = run.deadline - time.monotonic()
                    if left <= 0:
                        stopped = (f"the script passed its {limits['timeout_s']} s deadline "
                                   f"(mcp.codemode.timeout_s) and was killed")
                        break
                    worker.join(min(_DISK_CHECK_S, left))
                    try:                     # the scan checks the deadline for every entry it reads
                        used = _scratch_bytes(scratch, cap, run.deadline)
                    except OSError as e:
                        log.exception("codemode: the scratch directory could not be measured")
                        stopped = (f"could not measure the scratch directory ({type(e).__name__}: {e}); "
                                   f"the script was killed")
                        break
                    if used > cap:
                        stopped = (f"the script wrote more than {limits['disk_mb']} MB to its scratch "
                                   f"directory (mcp.codemode.disk_mb) and was killed")
                        break
            finally:
                exited = _kill(proc, job)    # unblocks the worker: its read and write end with the child
            if exited:
                worker.join(max(run.deadline - time.monotonic(), 0) + 5)   # an HTTP call in flight ends by the deadline
                proc.stdout.close()
                try:
                    proc.stdin.close()
                except OSError:              # unsent bytes for a child that is gone: nothing to flush to
                    pass
            else:
                # No join and no close: the worker is reading a pipe the child still holds,
                # so a join could only time out; it ends with the child. Nothing below waits
                # for it: run.done and run.calls are read as they are now.
                reaping = True
                threading.Thread(target=_reap, args=(proc, scratch), daemon=True).start()
                leftover = (f"the child process did not exit within {2 * _KILL_WAIT_S} s of being killed; "
                            f"its scratch directory {scratch} is removed when it exits, or stays until "
                            f"deleted by hand if the MCP server exits first")
    finally:
        if not reaping:
            try:
                _remove(scratch)
            except OSError as e:
                log.warning("codemode: could not remove the scratch directory %s: %s", scratch, e)
                leftover = (f"the scratch directory {scratch} could not be removed "
                            f"({type(e).__name__}: {e}); delete it by hand")
    # `leftover` first: the cut in _result keeps the start of an error.
    if stopped is None and run.done is not None:
        done = run.done
        error = done.get("error")
        try:
            if error is not None and not isinstance(error, str):
                error = json.dumps(error)
            return _result(run, started, result=done.get("result"),
                           stdout=done["stdout"] if isinstance(done.get("stdout"), str) else "",
                           error="; ".join(filter(None, (leftover, error))) or None,
                           truncated=done.get("truncated") is True)
        except (ValueError, RecursionError) as e:    # NaN or nesting the child's own cut would have refused
            stopped = f"the child's result could not be re-encoded ({type(e).__name__}: {e})"
    reason = stopped or f"{run.ended}; the script was stopped"
    return _result(run, started, error="; ".join(filter(None, (leftover, reason))))


def _result(run: _Run, started: float, *, result=None, stdout: str = "", error: str | None = None,
            truncated: bool = False) -> ToolOutcome:
    """The tool's answer. The child has already cut its output; this is the second guard,
    with the same measure: `result` (as JSON text; None counts nothing) + `stdout` within
    max_output_chars, the result first (a cut result is the start of its JSON text, as a
    string), then stdout. `error` is cut to the same limit."""
    budget = run.limits["max_output_chars"]
    if truncated and isinstance(result, str):
        text = result                        # the child's cut: already the start of the JSON text
    else:
        text = "" if result is None else json.dumps(result, ensure_ascii=False, allow_nan=False)
    truncated = truncated or len(text) + len(stdout) > budget
    if len(text) > budget:
        result = text = text[:budget]
    stdout = stdout[:budget - len(text)]
    body = {"ok": error is None, "result": result, "stdout": stdout,
            "error": error[:budget] if error else None, "calls": run.calls,
            "truncated": truncated, "elapsed_ms": round((time.monotonic() - started) * 1000)}
    # ASCII: a lone surrogate from a script cannot be encoded by the MCP SDK's stdio writer.
    return ToolOutcome(error is not None, json.dumps(body))
