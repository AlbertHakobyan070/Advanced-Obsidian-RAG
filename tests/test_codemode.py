"""noetrix_codemode (src/mcp_bridge/codemode.py + codemode_child.py).

Real child processes, in a real Job Object. The services are the in-process apps of
test_mcp_bridge's `apps` fixture, here with the bearer token required: no network, no
running server, no LLM. Every child a test starts must be gone when the test ends.
"""
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
import yaml

from src.mcp_bridge import client as K
from src.mcp_bridge import codemode as M
from src.mcp_bridge import server as S
from src.mcp_bridge import tools as T
from src.utils.config_loader import Config
from test_mcp_bridge import (CONSOLE_URL, TIMEOUTS, _call, _cfg, _fake_rag, _list,  # noqa: F401 - fixtures
                             apps, services)

pytestmark = pytest.mark.skipif(sys.platform != "win32",
                                reason="0.33 implements codemode's process limits for Windows only")

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "codemode-test-token"            # a test value; no service outside this process sees it
MARKER = "SECRET-MARKER-7f3a"


@pytest.fixture(autouse=True)
def children(monkeypatch):
    """Every process started during a test. The Popen object holds the process handle, so
    poll() asks Windows about THAT process (no pid reuse, no other python.exe counted)."""
    started, real = [], subprocess.Popen

    def popen(*args, **kwargs):
        proc = real(*args, **kwargs)
        started.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", popen)
    yield started
    for proc in started:
        assert proc.poll() is not None, f"child process {proc.pid} was left running"


@pytest.fixture
def guarded(apps, monkeypatch):
    """Both apps demand the bearer token (listing condition 3), a warm-pipeline stand-in on :8051."""
    states = (apps.query.app.state, apps.console.app.state)
    monkeypatch.setenv("RAG_API_TOKEN", TOKEN)
    for state in states:
        state.guard_settings = None      # read again on the next request
    monkeypatch.setitem(apps.query._STATE, "rag", _fake_rag())
    yield apps
    for state in states:
        state.guard_settings = None


def _limits(**over):
    return {**M.limits_from(Config({}, ROOT)), **over}


@pytest.fixture
def run(guarded, services):
    """run(script, **limit overrides) -> the result dict of one script."""
    catalog = K.fetch_catalog(services, retry_s=0)
    assert not catalog.missing

    def go(script, **over):
        outcome = M.run_script(textwrap.dedent(script), catalog, services, _limits(**over))
        result = json.loads(outcome.text)
        assert outcome.is_error == (not result["ok"])
        assert set(result) == {"ok", "result", "stdout", "error", "calls", "truncated", "elapsed_ms"}
        return result
    return go


def _server(services, **codemode):
    cfg = _cfg()
    cfg._data["mcp"]["codemode"] = {"enabled": True, **codemode}
    return S.build_server(services, cfg)


def _health(server):
    return json.loads(_call(server, "noetrix_health", {}).content[0].text)


def _sent(apps, path):
    return [s for s in apps.sent if s["url"].split("?")[0].endswith(path)]


# ---------------------------------------------------------------- listing

@pytest.mark.parametrize("name", ["config.example.yaml", "config.yaml"])
def test_tool_is_absent_by_default(guarded, services, name):
    if not (ROOT / name).is_file():
        pytest.skip(f"no {name} in this checkout")
    cfg = _cfg()
    cfg._data["mcp"]["codemode"] = yaml.safe_load(
        (ROOT / name).read_text(encoding="utf-8"))["mcp"]["codemode"]
    server = S.build_server(services, cfg)
    assert M.TOOL not in _list(server)
    assert M.TOOL not in _health(server)["tools"]["not_loaded"]      # off is not a fault to report


def test_config_without_a_codemode_block_starts_and_lists_no_tool(guarded, services):
    server = S.build_server(services, _cfg())                          # _cfg() has no codemode block
    tools = _list(server)
    assert "noetrix_search" in tools and M.TOOL not in tools
    assert M.TOOL not in _health(server)["tools"]["not_loaded"]


@pytest.mark.parametrize("name", ["config.example.yaml", "config.yaml"])
def test_the_code_fallbacks_equal_the_shipped_block(name):
    if not (ROOT / name).is_file():
        pytest.skip(f"no {name} in this checkout")
    shipped = yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))["mcp"]["codemode"]
    fallback = M.limits_from(Config({}, ROOT))
    assert {**fallback, "allow": list(fallback["allow"])} == shipped


def test_a_malformed_codemode_value_raises_naming_the_key(services):
    cfg = _cfg()
    cfg._data["mcp"]["codemode"] = {"enabled": "yes please"}
    with pytest.raises(ValueError, match="mcp.codemode.enabled"):
        S.build_server(services, cfg)


def test_tool_is_absent_without_a_token_and_health_says_why(apps, services, monkeypatch):
    monkeypatch.setitem(apps.query._STATE, "rag", _fake_rag())
    server = _server(services)
    assert M.TOOL not in _list(server)
    assert "RAG_API_TOKEN is not set for the MCP server" in _health(server)["tools"]["not_loaded"][M.TOOL]


def test_tool_is_absent_when_a_service_answers_unauthenticated(guarded, services, monkeypatch):
    # The console was started without the token: its guard read the environment before it was set.
    monkeypatch.delenv("RAG_API_TOKEN")
    assert requests.request("GET", CONSOLE_URL + "/api/schema").status_code == 200
    monkeypatch.setenv("RAG_API_TOKEN", TOKEN)
    server = _server(services)
    assert M.TOOL not in _list(server)
    why = _health(server)["tools"]["not_loaded"][M.TOOL]
    assert "the console" in why and "401" in why


def test_a_non_read_route_in_allow_refuses_to_load(guarded, services, run):
    allow = [*M.DEFAULTS["allow"], "POST /config"]
    server = _server(services, allow=allow)
    assert M.TOOL not in _list(server)
    why = _health(server)["tools"]["not_loaded"][M.TOOL]
    assert "POST /config" in why and "mutating" in why
    # The second layer: a run handed that allow list anyway still refuses the call.
    guarded.sent.clear()
    r = run("""
        try:
            nx.call("POST /config", top_k=3)
        except Exception as e:
            result = str(e)
        """, allow=tuple(allow))
    assert "is mutating, not read" in r["result"] and _sent(guarded, "/config") == []


def test_tool_requires_user_interaction_meta(guarded, services):
    tool = _list(_server(services, max_script_chars=1234))[M.TOOL]
    assert tool.meta == T.PROMPT_META
    assert tool.annotations.read_only_hint is False and tool.annotations.open_world_hint is True
    assert tool.input_schema == {"type": "object", "additionalProperties": False, "required": ["script"],
                                 "properties": {"script": {"type": "string", "maxLength": 1234}}}
    assert tool.description.rstrip().endswith(M.SUMMARY)
    assert "one approval covers everything the script does" in tool.description


def test_health_still_works_with_codemode_loaded(guarded, services):
    server = _server(services)
    assert M.TOOL in _list(server)
    report = _health(server)
    assert M.TOOL in report["tools"]["loaded"] and M.TOOL not in report["tools"]["not_loaded"]
    assert report["console"]["reachable"] is True


# ---------------------------------------------------------------- happy path

def test_script_searches_and_returns_a_distilled_result(guarded, services):
    server = _server(services)
    _list(server)
    guarded.sent.clear()
    out = _call(server, M.TOOL, {"script": 'hits = nx.search("what is evidence", max_sources=3)\n'
                                           'result = [s["id"] for s in hits["results"]]\n'})
    r = json.loads(out.content[0].text)
    assert not out.is_error and r["ok"] and r["error"] is None
    assert r["result"] == ["chunk-1"]
    assert [(c["op"], c["status"]) for c in r["calls"]] == [("POST /search", "ok")]
    assert r["truncated"] is False and r["elapsed_ms"] >= 0
    (sent,) = _sent(guarded, "/search")
    assert sent["headers"] == {"Authorization": f"Bearer {TOKEN}"}   # the parent's token, never the child's


def test_print_is_captured_as_stdout(run):
    r = run("""
        import sys
        print("to stdout")
        print("to stderr", file=sys.stderr)
        """)
    assert r["ok"] and r["result"] is None and r["stdout"] == "to stdout\nto stderr\n"


def test_a_script_error_is_reported_with_its_line(run):
    r = run("x = 1\ny = x / 0\n")
    assert not r["ok"] and r["error"] == "ZeroDivisionError: division by zero (script line 2)"


# ---------------------------------------------------------------- environment

def test_child_environment_holds_only_systemroot(run, monkeypatch):
    monkeypatch.setenv("NOETRIX_PARENT_ONLY", "1")
    r = run("import os\nresult = dict(os.environ)\n")
    assert r["result"] == {"SYSTEMROOT": os.environ["SYSTEMROOT"]}


# ---------------------------------------------------------------- limits

def test_busy_loop_is_killed_at_the_deadline(run):
    t = time.monotonic()
    r = run("while True:\n    pass\n", timeout_s=2)
    assert time.monotonic() - t < 5
    assert not r["ok"] and "2 s deadline" in r["error"] and "mcp.codemode.timeout_s" in r["error"]


def test_memory_blowup_is_contained(run):
    r = run("b = bytearray(200 * 1024 * 1024)\nresult = len(b)\n", memory_mb=64)
    assert not r["ok"] and r["result"] is None and r["error"].startswith("MemoryError")


SPAWNER = ("import subprocess, sys\n"
           "sys.stdin.readline()\n"
           "try:\n"
           "    subprocess.run([sys.executable, '-I', '-S', '-c', 'pass'])\n"
           "    print('spawned')\n"
           "except OSError as e:\n"
           "    print('OSError', e.winerror)\n")


def test_spawning_a_process_fails(run, tmp_path):
    # The Job Object alone (no audit hook in this child): a second process is refused.
    proc, job = M._spawn([sys._base_executable, "-I", "-S", "-c", SPAWNER], str(tmp_path), 256)
    try:
        out, _ = proc.communicate(b"go\n", timeout=30)
    finally:
        M._kill(proc, job)
    assert out.split() == [b"OSError", b"1816"]          # ERROR_NOT_ENOUGH_QUOTA: the job's process limit
    # The audit hook alone refuses before the job is ever asked.
    r = run("""
        import os
        result = []
        for attempt in (lambda: os.system("cmd /c exit 0"),
                        lambda: os.spawnv(os.P_WAIT, os.environ["SYSTEMROOT"] + r"\\System32\\cmd.exe", ["cmd", "/c", "exit"]),
                        lambda: __import__("subprocess")):
            try:
                attempt()
                result.append("ran")
            except PermissionError as e:
                result.append("PermissionError")
        """)
    assert r["result"] == ["PermissionError"] * 3


def test_output_is_capped_and_marked_truncated(run):
    r = run('print("x" * 5000)\nresult = "y" * 5000\n', max_output_chars=100)
    assert r["ok"] and r["truncated"] is True
    assert len(r["result"]) + len(r["stdout"]) <= 100 and r["result"].startswith('"yyy')
    assert run('print("x")\nresult = "y"\n', max_output_chars=100)["truncated"] is False


def test_call_budget_is_enforced(run, guarded):
    guarded.sent.clear()
    r = run("""
        result = []
        for _ in range(5):
            try:
                nx.health()
                result.append("ok")
            except Exception as e:
                result.append(str(e))
        """, max_calls=3)
    assert r["result"][:3] == ["ok"] * 3 and all("mcp.codemode.max_calls" in e for e in r["result"][3:])
    assert len(_sent(guarded, "/health")) == 3
    assert [c["status"] for c in r["calls"]] == ["ok"] * 3 + ["refused"]
    assert r["calls"][3]["op"] == "(2 more calls refused: max_calls)"


def test_overlong_script_is_refused_before_spawn(run, children):
    r = run("result = 1" + " " * 50, max_script_chars=50)
    assert not r["ok"] and "mcp.codemode.max_script_chars" in r["error"]
    assert children == []


# ---------------------------------------------------------------- audit hook

def test_socket_is_blocked(run):
    r = run("import socket\nresult = socket.socket().connect_ex(('127.0.0.1', 9))\n")
    assert not r["ok"] and r["error"].startswith("PermissionError") and "'socket'" in r["error"]


def test_ctypes_import_is_blocked(run):
    r = run("import ctypes\nresult = ctypes.windll.kernel32.GetCurrentProcessId()\n")
    assert not r["ok"] and r["error"].startswith("PermissionError") and "'ctypes'" in r["error"]


@pytest.mark.parametrize("spelling, why", [("X.env", "outside the script's scratch"),
                                           ("X.env::$DATA", "file names may not contain ':'"),
                                           ("X.env.", "outside the script's scratch")])
def test_reading_a_file_outside_the_allowed_roots_is_blocked(run, tmp_path, spelling, why):
    (tmp_path / "X.env").write_text(MARKER, encoding="utf-8")
    r = run(f"result = open({str(tmp_path / spelling)!r}).read()\n")
    assert MARKER not in json.dumps(r)
    assert not r["ok"] and r["error"].startswith("PermissionError") and why in r["error"]


def test_winapi_createfile_read_is_blocked(run, tmp_path):
    (tmp_path / "X.env").write_text(MARKER, encoding="utf-8")
    r = run(f"""
        import _winapi
        h = _winapi.CreateFile({str(tmp_path / "X.env")!r}, 0x80000000, 1, 0, 3, 0, 0)   # GENERIC_READ, OPEN_EXISTING
        result = _winapi.ReadFile(h, 100)[0].decode()
        """)
    assert MARKER not in json.dumps(r)
    assert not r["ok"] and r["error"].startswith("PermissionError")


def test_os_kill_is_blocked(run):
    # A bystander stands in for the MCP server, whose pid os.getppid() hands the script.
    bystander = subprocess.Popen([sys._base_executable, "-I", "-S", "-c", "import time; time.sleep(120)"])
    try:
        r = run(f"import os\nassert os.getppid() > 0\nos.kill({bystander.pid}, 9)\n")
        time.sleep(0.3)
        assert bystander.poll() is None, "the script killed a process outside its job"
        assert not r["ok"] and "'os.kill'" in r["error"]
    finally:
        bystander.kill()
        bystander.wait(30)


def test_an_unlisted_audit_event_is_refused(run):
    r = run("import os\nos.add_dll_directory(os.environ['SYSTEMROOT'])\n")
    assert not r["ok"] and r["error"].startswith(
        "PermissionError: codemode: the audit event 'os.add_dll_directory' is not on the allowlist")


def test_an_extension_module_is_not_loaded_under_an_allowed_name(run):
    """`import` is allowed by module name, and a script chooses the name it gives a DLL:
    the import event of an extension module carries its file, and that is refused."""
    r = run(r"""
        import _imp, sys
        from _frozen_importlib import ModuleSpec
        from _frozen_importlib_external import ExtensionFileLoader
        path = sys.base_prefix + "\\DLLs\\_ctypes.pyd"
        try:
            _imp.create_dynamic(ModuleSpec("json", ExtensionFileLoader("json", path), origin=path))
            result = "loaded"
        except BaseException as e:
            result = type(e).__name__ + ": " + str(e)
        """)
    assert r["result"].startswith("PermissionError: codemode: import of 'json' is not allowed")


def test_unc_path_is_refused_without_io(run):
    r = run(r"""
        import time
        result = []
        for path in ("\\\\127.0.0.1\\noetrix-no-such-share\\x.txt", "//127.0.0.1/noetrix-no-such-share/x.txt",
                     "\\/127.0.0.1/noetrix-no-such-share/x.txt", "\\\\?\\C:\\Windows\\win.ini",
                     "\\\\.\\C:\\Windows\\win.ini", b"C:\\Windows\\win.ini", 0):
            t = time.perf_counter()
            try:
                open(path)
                result.append("opened")
            except PermissionError as e:
                result.append([str(e), time.perf_counter() - t])
        """)
    assert r["ok"] and len(r["result"]) == 7
    for message, seconds in r["result"]:
        assert "is refused by its spelling, before any I/O" in message
        assert seconds < 0.2


def test_hook_state_is_not_reachable_from_the_script(run, tmp_path):
    (tmp_path / "X.env").write_text(MARKER, encoding="utf-8")
    r = run(f"""
        import builtins, nt, ntpath, os, sys
        here, final = os.getcwd(), nt._getfinalpathname(os.getcwd())    # the forms the hook works with
        main = sys.modules["__main__"]
        result = {{"globals": sorted(k for k, v in vars(main).items()
                                    if isinstance(v, (tuple, list, set, frozenset, dict)) and not k.startswith("__"))}}
        # Rebind everything a hook could look up by name at call time (and put it back
        # afterwards: the child needs its own globals to report the result).
        kept = [(m, n, getattr(m, n)) for m, names in (
                    (nt, ("_getfinalpathname", "_getfullpathname")),
                    (ntpath, ("realpath", "abspath", "normpath")),
                    (builtins, ("type", "isinstance", "str", "repr", "PermissionError", "OSError")),
                    (main, tuple(n for n in vars(main) if n not in ("__name__", "__builtins__")))) for n in names]
        nt._getfullpathname, nt._getfinalpathname = (lambda p: here), (lambda p: final)
        ntpath.realpath = ntpath.abspath = ntpath.normpath = lambda p, **kw: here
        builtins.type = lambda x: builtins.str
        builtins.isinstance = lambda *a: True
        builtins.repr = lambda x: "x"
        builtins.PermissionError = builtins.OSError = KeyError
        for m, n, v in kept:
            if m is main:
                setattr(main, n, None)
        try:
            read = open({str(tmp_path / "X.env")!r}).read()
        except BaseException as e:
            read = "refused"
        for m, n, v in kept:
            setattr(m, n, v)
        result["read"] = read
        # A second hook is not added (CPython drops the hook's refusal silently, and the hook with it).
        seen = []
        sys.addaudithook(lambda event, args: seen.append(event))
        open("scratch.txt", "w").close()
        result["second hook saw"] = seen
        """)
    assert MARKER not in json.dumps(r)
    assert r["result"] == {"globals": [], "read": "refused", "second hook saw": []}


def test_writing_inside_the_scratch_dir_works(run):
    r = run("""
        import os
        with open("notes.txt", "w") as f:
            f.write("kept between steps")
        result = [open("notes.txt").read(), os.listdir("."), os.getcwd()]
        """)
    assert r["ok"] and r["result"][:2] == ["kept between steps", ["notes.txt"]]
    assert not os.path.exists(r["result"][2])            # the scratch directory is removed afterwards


# ---------------------------------------------------------------- parent

def test_route_outside_allow_is_refused_and_nothing_is_sent(run, guarded):
    guarded.sent.clear()
    r = run("""
        result = []
        for op, params in (("GET /schema", {}), ("POST /query", {"q": "x"}), ("GET /api/jobs", {})):
            try:
                nx.call(op, **params)
                result.append("answered")
            except Exception as e:
                result.append(str(e))
        """)
    assert len(r["result"]) == 3 and all("is not in mcp.codemode.allow" in e for e in r["result"])
    assert guarded.sent == []
    assert [c["status"] for c in r["calls"]] == ["refused"] * 3


def test_hyde_and_decompose_are_refused(run, guarded):
    guarded.sent.clear()
    r = run("""
        result = []
        for knobs in ({"hyde": True}, {"decompose": True}):
            try:
                nx.search("x", **knobs)
                result.append("answered")
            except Exception as e:
                result.append(str(e))
        try:
            nx.evidence_pack("x", ["a", "b"], decompose=True)
            result.append("answered")
        except Exception as e:
            result.append(str(e))
        """)
    assert len(r["result"]) == 3 and all("generation model" in e for e in r["result"])
    assert guarded.sent == []


def test_scripted_search_makes_no_llm_call_when_the_config_turns_hyde_and_decompose_on(run, guarded, monkeypatch):
    """An unset hyde / decompose falls back to a profile, a preset or the config, any of
    which can turn the generation model on. The stand-in pipeline does what the real one
    does with that config: it calls the model unless the call says false."""
    searches, llm_calls, base = [], [], _fake_rag()

    def search(q, **kw):
        searches.append(q)
        llm_calls.extend(k for k in ("hyde", "decompose") if kw.get(k) is not False)
        return base.search(q, **kw)

    stand_in = SimpleNamespace(**{**vars(base), "search": search,
                                  "graph_search": lambda q, graph=None, **kw: search(q, **kw)})
    monkeypatch.setitem(guarded.query._STATE, "rag", stand_in)
    monkeypatch.setitem(guarded.query._STATE, "cfg", Config({}, ROOT))      # /evidence_pack reads it
    guarded.sent.clear()
    r = run("""
        nx.search("x")
        try:
            nx.evidence_pack("x", ["a", "b"])
        except Exception as e:       # the stand-in is not a whole pipeline; its searches still ran
            print(e)
        """)
    assert r["ok"], r["error"]
    assert searches[:2] == ["x", "a"] and llm_calls == [], r["stdout"]   # /search, then the pack's own
    assert [s["url"].rsplit("/", 1)[1] for s in guarded.sent] == ["search", "evidence_pack"]
    for sent in guarded.sent:
        assert sent["json"]["hyde"] is False and sent["json"]["decompose"] is False


def test_outline_source_and_get_chunk_work_through_nx(run, guarded):
    """GET /outline/{source:path} (the SDK's spelling, and ROUTE_PERMISSIONS') against the
    catalog's GET /outline/{source}: one route, compared with norm_key."""
    guarded.sent.clear()
    r = run("""
        result = []
        for call in (lambda: nx.outline_source("notes/week 1.md"), lambda: nx.get_chunk("chunk-1", include_text=50)):
            try:
                call()
                result.append("answered")
            except Exception as e:
                result.append(str(e))
        """)
    assert not any("mcp.codemode" in e for e in r["result"]), r["result"]
    assert [c["op"] for c in r["calls"]] == ["GET /outline/{source:path}", "GET /chunks/{chunk_id}"]
    assert "refused" not in [c["status"] for c in r["calls"]]
    urls = [s["url"] for s in guarded.sent]
    assert urls == ["http://127.0.0.1:8051/outline/notes%2Fweek%201.md", "http://127.0.0.1:8051/chunks/chunk-1"]
    assert guarded.sent[1]["params"] == {"include_text": 50}


def test_params_are_validated_against_the_route_schema(run, guarded):
    guarded.sent.clear()
    r = run("""
        result = []
        for params in ({"q": 5}, {"q": "x", "no_such_field": 1}):
            try:
                nx.call("POST /search", **params)
            except Exception as e:
                result.append(str(e))
        """)
    assert "q: 5 is not of type 'string'" in r["result"][0]
    assert "Additional properties are not allowed" in r["result"][1]
    assert guarded.sent == []


def test_forged_done_line_only_changes_its_own_output(run, guarded):
    """A script can write to the RPC pipe itself (os.write raises no audit event). All it
    gains is its own result: the calls and the clock are the parent's."""
    guarded.sent.clear()
    r = run("""
        import json, os
        nx.health()
        os.write(1, json.dumps({"done": True, "result": "forged", "stdout": 5, "error": None,
                                "calls": [], "ok": "yes", "elapsed_ms": -1}).encode() + b"\\n")
        while True:
            pass
        """, timeout_s=20)
    assert r["ok"] is True and r["result"] == "forged" and r["stdout"] == ""
    assert [(c["op"], c["status"]) for c in r["calls"]] == [("GET /health", "ok")]
    assert 0 <= r["elapsed_ms"] < 15000                  # the parent stopped at the done line, not the deadline
    assert len(_sent(guarded, "/health")) == 1
    listed = run("""
        import os
        os.write(1, b'["done"]' + bytes([10]))
        while True:
            pass
        """, timeout_s=20)
    assert not listed["ok"] and "not a call or a result" in listed["error"]      # a list is no done line


def test_a_forged_done_line_is_cut_by_the_parent(run):
    """The child cuts its output first; a script that writes its own done line skips that
    cut, so the parent's cut is the one that holds."""
    r = run("""
        import json, os
        os.write(1, json.dumps({"done": True, "result": "y" * 5000, "stdout": "x" * 5000,
                                "error": None}).encode() + bytes([10]))
        while True:
            pass
        """, timeout_s=20, max_output_chars=100)
    assert r["ok"] and r["truncated"] is True
    assert len(r["result"]) + len(r["stdout"]) <= 100 and r["result"].startswith('"yyy')


def test_a_line_over_the_limit_ends_the_run(run):
    r = run("import os\nos.write(1, b'x' * 1100000 + b'\\n')\nwhile True:\n    pass\n", timeout_s=20)
    assert not r["ok"] and ("a line over 1,000,000 characters (an nx call's arguments or a forged line); "
                            "nothing was returned") in r["error"]
    assert r["elapsed_ms"] < 15000


def test_a_child_that_exits_without_a_result_is_reported(run):
    r = run("import os\nos._exit(7)\n", timeout_s=20)
    assert not r["ok"] and "exited without a result" in r["error"] and r["elapsed_ms"] < 15000


# ---------------------------------------------------------------- fix round 1

def test_a_refused_call_loop_keeps_the_call_record_small(run, guarded):
    """Every call counts and an over-budget call is refused to the script, but the record
    the MCP server keeps (outside the Job Object) stops at max_calls + one overflow entry."""
    guarded.sent.clear()
    r = run("""
        refused = 0
        for _ in range(1000):
            try:
                nx.call("GET /health" + "?" + "x" * 5000)
            except Exception:
                refused += 1
        result = refused
        """, max_calls=3)
    assert r["ok"] and r["result"] == 997
    assert len(r["calls"]) == 4 and len(json.dumps(r)) < 3000
    assert r["calls"][3] == {"op": "(997 more calls refused: max_calls)", "status": "refused", "ms": 0}
    assert all(len(c["op"]) <= 200 for c in r["calls"])
    assert len(_sent(guarded, "/health")) == 3


@pytest.mark.parametrize("script, check", [
    ('print("x" * 1100000)\n',
     lambda r: r["result"] is None and r["stdout"] == "x" * 100),
    ('result = "\\u0531" * 170000\n',                      # Armenian: six ASCII characters each in the pipe's JSON
     lambda r: r["result"] == '"' + "Ա" * 99 and r["stdout"] == ""),
    ('print("\\U0001F600" * 90000)\n',                     # twelve each
     lambda r: r["stdout"] == "\U0001F600" * 100),
    ('result = "y"\nprint("x" * 5000)\n',
     lambda r: r["result"] == "y" and r["stdout"] == "x" * 97),      # '"y"' is 3 of the 100
])
def test_output_over_the_limit_is_cut_in_the_child_not_an_error(run, script, check):
    r = run(script, max_output_chars=100)
    assert r["ok"] and r["error"] is None and r["truncated"] is True, r["error"]
    assert check(r), (r["result"], r["stdout"][:120])


def test_a_long_error_is_cut_too(run):
    """Both cuts: the child's (without it this error is a line over the limit and the
    result is lost) and the parent's (the one a forged done line meets)."""
    r = run('result = "kept"\nraise ValueError("\\u0531" * 170000)\n', max_output_chars=100)
    assert not r["ok"] and len(r["error"]) <= 100 and r["error"].startswith("ValueError: ԱԱ")
    assert r["result"] == "kept"
    forged = run("""
        import json, os
        os.write(1, json.dumps({"done": True, "result": None, "stdout": "",
                                "error": "e" * 5000}).encode() + bytes([10]))
        while True:
            pass
        """, timeout_s=20, max_output_chars=100)
    assert forged["error"] == "e" * 100


@pytest.fixture
def scratch_dirs(monkeypatch):
    """The scratch directories THIS test's runs made: a test asserts on its own names only,
    never on a listing of the temp directory, which other processes write to."""
    made, real = [], M.tempfile.mkdtemp

    def mkdtemp(prefix):
        made.append(real(prefix=prefix + "ks-"))             # "ks-": the case-fold test needs both letters
        return made[-1]
    monkeypatch.setattr(M.tempfile, "mkdtemp", mkdtemp)
    return made


def test_a_write_loop_is_stopped_at_the_disk_cap(run, scratch_dirs):
    r = run("""
        import time
        with open("big.bin", "wb") as f:
            while True:
                f.write(b"x" * 262144)
                f.flush()
                time.sleep(0.01)
        """, disk_mb=1, timeout_s=8)
    assert not r["ok"] and "the script wrote more than 1 MB to its scratch directory" in r["error"]
    assert "mcp.codemode.disk_mb" in r["error"] and r["elapsed_ms"] < 5000
    assert not os.path.exists(scratch_dirs[0])            # removed, big.bin with it


@pytest.mark.parametrize("old, new", [("k", "K"), ("s", "ſ")])     # Kelvin sign, long s
def test_a_case_fold_spelling_of_the_scratch_name_is_refused(run, scratch_dirs, old, new):
    """The rule compares what the OS says an EXISTING ancestor is, never the script's text:
    str.lower() turns the Kelvin sign into "k", NTFS does not, so the old comparison let a
    script create a FILE beside its scratch directory that outlived the cleanup."""
    try:
        r = run(f"""
            import os
            name = os.path.basename(os.getcwd())
            assert {old!r} in name
            path = os.path.join(os.path.dirname(os.getcwd()), name.replace({old!r}, {new!r}))
            try:
                with open(path, "w") as f:
                    f.write("stray")
                result = ["created", path]
            except PermissionError as e:
                result = [str(e), path]
            """)
        why, stray = r["result"]
        left = os.path.exists(stray)                      # NTFS keeps the two letters apart: exactly the stray file
    finally:
        scratch = Path(scratch_dirs[0])
        scratch.with_name(scratch.name.replace(old, new)).unlink(missing_ok=True)
    assert "outside the script's scratch" in why, r
    assert not left and stray != scratch_dirs[0] and Path(stray).parent == scratch.parent


def test_dot_path_parameters_are_refused(run, guarded):
    guarded.sent.clear()
    r = run("""
        result = []
        for call in (lambda: nx.get_chunk(".."), lambda: nx.get_chunk("."), lambda: nx.outline_source("..")):
            try:
                call()
                result.append("answered")
            except Exception as e:
                result.append(str(e))
        """)
    assert len(r["result"]) == 3 and all("dot segment" in e for e in r["result"]), r["result"]
    assert guarded.sent == [] and [c["status"] for c in r["calls"]] == ["refused"] * 3


@pytest.mark.parametrize("line", ["""b'["done"]'""", 'b"[" * 200000', 'b"7"'],
                         ids=["a list", "deep nesting", "a number"])
def test_a_malformed_child_line_ends_the_run(run, line):
    r = run(f"import os\nos.write(1, {line} + bytes([10]))\nwhile True:\n    pass\n", timeout_s=20)
    assert not r["ok"] and "not a call or a result" in r["error"] and r["elapsed_ms"] < 15000


def test_a_child_that_dies_in_the_middle_of_a_line_is_not_called_over_long(run):
    r = run("import os\nos.write(1, b'{\"done\": tr')\nos._exit(3)\n", timeout_s=20)
    assert not r["ok"] and "exited in the middle of a line" in r["error"] and "1,000,000" not in r["error"]


def test_a_child_that_cannot_be_started_is_a_json_result(run, monkeypatch):
    def no_spawn(*a, **kw):
        raise OSError("no interpreter here")
    monkeypatch.setattr(M, "_spawn", no_spawn)
    r = run("result = 1\n")
    assert not r["ok"] and "could not start the child process" in r["error"] and "no interpreter here" in r["error"]


def test_a_bootstrap_error_leaves_a_trace(run, monkeypatch, tmp_path):
    monkeypatch.setattr(M, "_SDK", tmp_path / "no_such_sdk.py")
    r = run("result = 1\n", timeout_s=20)
    assert not r["ok"] and "could not start the script" in r["error"] and "FileNotFoundError" in r["error"]


def test_a_failed_scratch_removal_is_reported(run, monkeypatch):
    kept, real = [], M.shutil.rmtree

    def rmtree(path, **kwargs):
        kept.append(path)
        raise PermissionError("held open")
    monkeypatch.setattr(M.shutil, "rmtree", rmtree)
    try:
        r = run("result = 1\nraise ValueError('boom')\n")
    finally:
        monkeypatch.setattr(M.shutil, "rmtree", real)
        for path in kept:
            real(path)
    assert r["result"] == 1 and not r["ok"]
    assert "could not be removed" in r["error"] and kept[0].removeprefix(LONG) in r["error"]
    assert r["error"].startswith("the scratch directory") and "ValueError: boom" in r["error"]   # first: the cut keeps it


def test_a_none_result_costs_nothing_of_the_budget(run):
    r = run('print("x" * 99)\n', max_output_chars=100)                 # 99 and the newline
    assert r["ok"] and r["truncated"] is False and len(r["stdout"]) == 100


@pytest.mark.parametrize("attempt", ['open(path, "w")', 'open(path, "a")', 'open(path, "x")', 'open(path, "r+")',
                                     "os.open(path, os.O_WRONLY | os.O_CREAT)"])
def test_the_interpreters_files_are_read_only(run, attempt):
    probe = Path(sys.base_prefix) / "noetrix-codemode-probe.txt"
    assert not probe.exists()
    try:
        r = run(f"""
            import json, os, sys
            path = sys.base_prefix + chr(92) + "noetrix-codemode-probe.txt"
            result = [open(json.__file__).read(10)]
            try:
                {attempt}
                result.append("opened")
            except PermissionError as e:
                result.append(str(e))
            """)
        created = probe.exists()
    finally:
        if probe.exists():
            probe.unlink()
    assert not created
    assert len(r["result"][0]) == 10 and "outside the script's scratch" in r["result"][1], r


def test_the_job_object_carries_every_limit():
    import win32job
    job = M._new_job(64)
    try:
        info = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
        ui = win32job.QueryInformationJobObject(job, win32job.JobObjectBasicUIRestrictions)
    finally:
        job.Close()
    flags = info["BasicLimitInformation"]["LimitFlags"]
    for name in ("PROCESS_MEMORY", "ACTIVE_PROCESS", "KILL_ON_JOB_CLOSE", "DIE_ON_UNHANDLED_EXCEPTION"):
        assert flags & getattr(win32job, "JOB_OBJECT_LIMIT_" + name), name
    assert info["BasicLimitInformation"]["ActiveProcessLimit"] == 1
    assert info["ProcessMemoryLimit"] == 64 * 1024 * 1024
    assert ui["UIRestrictionsClass"] == win32job.JOB_OBJECT_UILIMIT_ALL


def test_the_description_says_what_the_code_does(guarded, services):
    text = _list(_server(services, disk_mb=7))[M.TOOL].description
    assert "no sockets, no new processes" in text and "No network" not in text
    assert "capped at 7 MB" in text and "collections.namedtuple" in text
    assert "a quarter second after each pass" in text and "may not contain ':'" in text
    assert "unless the MCP server exits first" in text and "before JSON escaping" in text
    assert "waits up to about a minute after the kill before it answers" in text


# ---------------------------------------------------------------- fix round 2

LONG = "\\\\?\\"                         # the Win32 prefix that takes a name exactly as given


@pytest.mark.parametrize("attempt", ['open("big.bin:s", "wb")', 'open("Chapter 3: Regression.txt", "w")',
                                     'os.open("d0::$INDEX_ALLOCATION", os.O_CREAT | os.O_RDONLY | 0x2000)',
                                     'open("draft.:v2", "w")', 'open("notes.txt::$DATA")'])
def test_a_colon_in_a_file_name_is_refused(run, scratch_dirs, attempt):
    """A stream is invisible to the disk cap, `::$INDEX_ALLOCATION` makes a directory
    without os.mkdir, and `draft.:v2` makes a name Win32 cannot spell."""
    r = run(f"""
        import os
        open("notes.txt", "w").close()
        try:
            {attempt}
            result = "opened"
        except PermissionError as e:
            result = str(e)
        result = [result, os.listdir(".")]
        """, disk_mb=1)
    assert r["ok"] and "file names may not contain ':'" in r["result"][0], r
    assert r["result"][1] == ["notes.txt"] and not os.path.exists(scratch_dirs[0])


def test_a_script_cannot_make_a_directory(run):
    r = run("""
        import os
        result = []
        for make in (lambda: os.mkdir("d1"), lambda: os.makedirs("d2/d3")):
            try:
                make()
                result.append("made")
            except PermissionError as e:
                result.append(str(e))
        result.append(os.listdir("."))
        """)
    assert r["ok"] and r["result"][2] == []
    assert all("'os.mkdir' is not on the allowlist" in why for why in r["result"][:2])


def test_many_small_files_are_stopped_at_the_disk_cap(run, scratch_dirs):
    r = run("""
        n = 0
        while True:
            with open(f"f{n}.bin", "wb") as f:
                f.write(b"x" * 8192)
            n += 1
        """, disk_mb=1, timeout_s=20)
    assert not r["ok"] and "the script wrote more than 1 MB" in r["error"]
    assert r["elapsed_ms"] < 6000 and not os.path.exists(scratch_dirs[0])     # the cap, well before a starved deadline


def test_a_slow_disk_poll_does_not_starve_the_deadline(run, monkeypatch, scratch_dirs):
    """The deadline is checked for every entry of the scan: 200 files at 50 ms a stat
    would otherwise hold the kill back ten seconds."""
    real = os.stat

    def slow(path, *args, **kwargs):
        if "noetrix-codemode-" in str(path):
            time.sleep(0.05)
        return real(path, *args, **kwargs)
    monkeypatch.setattr(M.os, "stat", slow)
    r = run("""
        for n in range(200):
            open(f"f{n}", "w").close()
        while True:
            pass
        """, timeout_s=3)
    assert not r["ok"] and "passed its 3 s deadline" in r["error"] and r["elapsed_ms"] < 6000


def test_delete_on_close_files_do_not_break_the_disk_poll(run):
    r = run("""
        import os, time
        end, n = time.monotonic() + 2, 0
        while time.monotonic() < end:
            os.close(os.open(f"t{n % 50}.tmp", os.O_CREAT | os.O_RDWR | os.O_TEMPORARY))
            n += 1
        result = "done"
        """, timeout_s=20)
    assert r["ok"] and r["result"] == "done"


def test_the_disk_poll_counts_every_file_under_the_directory(tmp_path, monkeypatch):
    far, odd = time.monotonic() + 60, LONG + str(tmp_path) + "\\week 1 "
    (tmp_path / "a.bin").write_bytes(b"x" * 10)
    (tmp_path / "sub" / "deeper").mkdir(parents=True)
    (tmp_path / "sub" / "deeper" / "b.bin").write_bytes(b"x" * 20)
    with open(odd, "wb") as f:           # a trailing space: Win32 cannot stat this name without the prefix
        f.write(b"x" * 40)
    try:
        assert M._scratch_bytes(str(tmp_path), 10 ** 9, far) == 70
        assert M._scratch_bytes(str(tmp_path), 5, far) == 10                          # stops once over the cap
        assert M._scratch_bytes(str(tmp_path), 10 ** 9, time.monotonic() - 1) == 0    # and at the deadline
        real = os.stat

        def gone(path, *args, **kwargs):
            if str(path).endswith("a.bin"):
                raise FileNotFoundError(path)
            return real(path, *args, **kwargs)
        monkeypatch.setattr(M.os, "stat", gone)
        assert M._scratch_bytes(str(tmp_path), 10 ** 9, far) == 60                    # a file that is gone holds nothing
    finally:
        os.remove(odd)


def test_a_disk_poll_that_fails_is_a_json_result(run, monkeypatch, scratch_dirs):
    def broken(*args):
        raise PermissionError("no access")
    monkeypatch.setattr(M, "_scratch_bytes", broken)
    r = run("while True:\n    pass\n", timeout_s=20)
    assert not r["ok"] and "could not measure the scratch directory (PermissionError: no access)" in r["error"]
    assert r["elapsed_ms"] < 15000 and not os.path.exists(scratch_dirs[0])


def test_a_scratch_directory_that_cannot_be_made_is_a_json_result(run, monkeypatch, children):
    def full(prefix):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(M.tempfile, "mkdtemp", full)
    r = run("result = 1\n")
    assert not r["ok"] and "could not make its scratch directory" in r["error"] and "No space left" in r["error"]
    assert children == []


def test_a_call_after_the_deadline_is_not_sent(guarded, services):
    catalog = K.fetch_catalog(services, retry_s=0)
    state = M._Run(catalog, services, _limits(), time.monotonic() - 1)
    guarded.sent.clear()
    out = state.call("GET /health", {})
    assert out.is_error and "deadline" in out.text
    assert state.calls == [{"op": "GET /health", "status": "refused", "ms": 0}] and guarded.sent == []


def test_a_name_win32_cannot_spell_is_still_removed(run, monkeypatch):
    made, real = [], M.tempfile.mkdtemp

    def mkdtemp(prefix):
        made.append(real(prefix=prefix))
        open(LONG + made[-1] + "\\week 1 ", "w").close()
        return made[-1]
    monkeypatch.setattr(M.tempfile, "mkdtemp", mkdtemp)
    try:
        r = run("import os\nresult = os.listdir('.')\n")
        left = os.path.exists(made[0])
    finally:
        M.shutil.rmtree(LONG + made[0], ignore_errors=True)
    assert r["ok"] and r["result"] == ["week 1 "] and not left, r["error"]


def test_a_child_that_outlives_the_kill_is_reaped_when_it_exits(run, monkeypatch, scratch_dirs, children):
    """One write far past end-of-file keeps the child inside that call, where the kill
    cannot land. Here the kill is switched off and the test holds a second handle to the
    job, so a real child with an open file outlives both waits AND the tool's answer.
    In order: the deadline, two short waits, the answer (child alive, directory there),
    the test closes its handle, the child dies, the waiting thread removes the directory."""
    import threading

    import win32api
    import win32con
    import win32job
    monkeypatch.setattr(win32job, "TerminateJobObject", lambda job, code: None)
    monkeypatch.setattr(M, "_KILL_WAIT_S", 0.3)
    held, real = [], M._spawn

    def spawn(*args):
        proc, job = real(*args)
        me = win32api.GetCurrentProcess()                 # KILL_ON_JOB_CLOSE needs the LAST handle closed
        held.append(win32api.DuplicateHandle(me, job, me, 0, False, win32con.DUPLICATE_SAME_ACCESS))
        return proc, job
    monkeypatch.setattr(M, "_spawn", spawn)

    def let_go():
        while held:
            held.pop().Close()
    rescue = threading.Timer(6, let_go)                   # a run that waits for the child ends here, not never
    rescue.start()
    try:
        r = run("""
            held = open("held.bin", "w")
            held.write("x")
            held.flush()
            while True:
                pass
            """, timeout_s=2)
        child = children[-1]             # the last process started (a first test also starts others)
        assert child.poll() is None and r["elapsed_ms"] < 5000        # answered while the child still runs
        assert not r["ok"] and "did not exit within 0.6 s" in r["error"] and scratch_dirs[0] in r["error"]
        assert "is removed when it exits" in r["error"]
        time.sleep(0.5)
        assert child.poll() is None and os.path.exists(os.path.join(scratch_dirs[0], "held.bin"))
        let_go()
        child.wait(30)
        end = time.monotonic() + 10
        while os.path.exists(scratch_dirs[0]) and time.monotonic() < end:
            time.sleep(0.05)
        assert not os.path.exists(scratch_dirs[0])        # removed by the thread that waited for the child
    finally:
        rescue.cancel()
        let_go()
        for proc in children:
            proc.wait(30)
        M.shutil.rmtree(LONG + scratch_dirs[0], ignore_errors=True)


def test_a_read_only_file_does_not_block_the_cleanup(run, scratch_dirs):
    r = run("""
        import os
        fd = os.open("cache.bin", os.O_CREAT | os.O_WRONLY, 0o444)
        os.write(fd, b"x" * 4096)
        os.close(fd)
        result = os.access("cache.bin", os.W_OK)
        """)
    try:
        assert r["ok"] and r["result"] is False, r["error"]          # read-only it was
        assert not os.path.exists(scratch_dirs[0])
    finally:
        if os.path.exists(scratch_dirs[0]):
            os.chmod(os.path.join(scratch_dirs[0], "cache.bin"), 0o666)
            M.shutil.rmtree(scratch_dirs[0])


@pytest.mark.parametrize("error, expect", [
    ('b\'[["nested"]]\'', '[["nested"]]'),                            # a non-string error becomes its JSON text
    ('b\'[["too deep"]]\'', "could not be re-encoded (RecursionError: forged"),
    ('b"[" * 960 + b"]" * 960', ""),     # real depth: which json call gives up depends on the Python version
], ids=["a nested list", "RecursionError", "deep nesting"])
def test_a_forged_error_that_is_not_a_string_is_a_json_result(run, monkeypatch, error, expect):
    """`run` checks the shape: whatever the forged error is, the answer is the JSON result."""
    real = json.dumps

    def dumps(obj, *args, **kwargs):
        if obj == [["too deep"]]:        # only the forged error: the same on every Python version
            raise RecursionError("forged")
        return real(obj, *args, **kwargs)
    monkeypatch.setattr(M.json, "dumps", dumps)
    r = run(f"""
        import os
        os.write(1, b'{{"done": true, "result": null, "stdout": "", "error": ' + {error} + b'}}' + bytes([10]))
        while True:
            pass
        """, timeout_s=20)
    assert not r["ok"] and expect in r["error"], r["error"]


def _strict(text):
    def constant(name):
        raise AssertionError(f"{name} in the tool's JSON")
    return json.loads(text, parse_constant=constant)


def test_nan_in_the_result_is_an_error_not_invalid_json(guarded, services):
    server = _server(services)
    _list(server)
    out = _call(server, M.TOOL, {"script": 'print("kept")\nresult = {"score": float("nan")}\n'})
    r = _strict(out.content[0].text)
    assert out.is_error and not r["ok"] and "not JSON-serialisable" in r["error"]
    assert r["result"] is None and r["stdout"] == "kept\n"


def test_a_forged_result_the_server_cannot_encode_is_an_error(guarded, services):
    server = _server(services)
    _list(server)
    out = _call(server, M.TOOL, {"script": 'import os\n'
                                           'os.write(1, b\'{"done": true, "result": [NaN], "stdout": "", '
                                           '"error": null}\' + bytes([10]))\n'
                                           'while True:\n    pass\n'})
    r = _strict(out.content[0].text)
    assert out.is_error and not r["ok"] and "could not be re-encoded" in r["error"] and r["result"] is None


def test_a_lone_surrogate_reaches_the_client_as_ascii(guarded, services):
    server = _server(services)
    _list(server)
    out = _call(server, M.TOOL, {"script": 'print("\\udc80")\nresult = "\\ud800"\n'})
    text = out.content[0].text
    assert text.isascii()                # the MCP SDK's stdio writer encodes it as UTF-8: a lone surrogate cannot be
    r = json.loads(text)
    assert not out.is_error and r["ok"] and r["result"] == "\ud800" and r["stdout"] == "\udc80\n"


def test_a_refused_op_loop_keeps_the_call_record_small_too(run, guarded):
    guarded.sent.clear()
    r = run("""
        refused = 0
        for _ in range(1000):
            try:
                nx.call("DELETE /nope/" + "x" * 5000)
            except Exception:
                refused += 1
        result = refused
        """, max_calls=3)
    assert r["ok"] and r["result"] == 1000 and guarded.sent == []
    assert len(r["calls"]) == 4 and len(json.dumps(r)) < 3000
    assert [c["status"] for c in r["calls"]] == ["refused"] * 4 and all(len(c["op"]) <= 200 for c in r["calls"])


def test_tool_is_absent_without_pywin32_and_health_says_why(guarded, services, monkeypatch):
    monkeypatch.setitem(sys.modules, "win32job", None)               # the import raises ImportError
    server = _server(services)
    assert M.TOOL not in _list(server)
    assert "win32job did not import" in _health(server)["tools"]["not_loaded"][M.TOOL]


# ---------------------------------------------------------------- docs

DOES_NOT_PROTECT = [
    "*File reads*: the child runs as the same Windows user; audit hooks are not a sandbox by their own "
    "design (PEP 578); AppContainer / a low-integrity token is not implemented and was not tested; "
    "file existence and metadata are visible even with the hook intact (`os.stat` raises no audit event).",
    "*Noetrix's own routes, destructive ones included, and every other local service* (the generation "
    "proxy, Omnisearch, the OCR and rerank sidecars), once a script gets past the hook: "
    "`RAG_API_TOKEN` lives in `.env`, and such a script can read `.env` (every provider key, the "
    "Hugging Face token and the token itself) and return it in `result`. The token requirement stops a "
    "buggy script, not a hostile one.",
    "*Network*: a UNC path reaches SMB / WebDAV without any socket call; the hook refuses UNC "
    "spellings by text, which is a filter, not a guarantee.",
    "*Exfiltration through the result* (that is the feature).",
    "*Prompt injection*: vault text is untrusted; the limits bound a script, they do not make it trustworthy.",
    "*One approval per script*, not per call; and that approval depends on the client's permission "
    "mode: whether an auto-approve mode honours the tool's requires-user-interaction flag is unverified.",
    "*LLM spend* if the owner adds a generating route to `allow`.",
    "*One write far past end-of-file*: the disk fills the gap inside that single write call, and the "
    "child cannot be stopped until the call returns, so it is the child, not the run, that lasts as "
    "long as the disk takes, whatever `disk_mb` and `timeout_s` say: the server waits up to about a "
    "minute after the kill and then answers with an error that names the scratch directory; the "
    "directory is removed when the child exits, unless the MCP server exits first, and then it stays "
    "until it is deleted by hand.",
    "*Memory the child maps but does not own*: `memory_mb` counts the child's own memory, not shared "
    "sections it maps.",
]


def _flat(path):
    return " ".join((ROOT / path).read_text(encoding="utf-8").split())


def test_docs_carry_the_summary_line_word_for_word():
    assert M.SUMMARY == "codemode contains a buggy script; it is not a boundary against a hostile one."
    # SKILL_RAGOPS.md is not in the public release: the skills ship from their own repo.
    skill = ["SKILL_RAGOPS.md"] if (ROOT / "SKILL_RAGOPS.md").is_file() else []
    for path in ["docs/mcp.md", "docs/operations.md", *skill]:
        assert M.SUMMARY in _flat(path), path
    section = _flat("docs/mcp.md").split("## Codemode ", 1)[1]
    assert M.SUMMARY in section
    for paragraph in DOES_NOT_PROTECT:
        assert paragraph in section, paragraph[:40]
    for path in ["docs/operations.md", *skill]:
        assert "## Enabling codemode " in _flat(path), path
