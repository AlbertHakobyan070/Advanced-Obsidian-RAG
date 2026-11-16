"""The child of noetrix_codemode: runs one agent-written script. Standard library only.

Started by src/mcp_bridge/codemode.py as `python -I -S -B codemode_child.py <sdk path>`
inside a Job Object, with an environment that holds only SYSTEMROOT and a fresh temp
directory as its cwd. In order: load the SDK by path, read the script and the output
limit (one JSON line), take stdin / stdout for the RPC and give the script buffers
instead, install the audit hook, run the script with `nx` bound, cut the output to the
limit, write one `done` line.

The hook is default-deny: every audit event raises PermissionError unless it is on the
allowlist inside `_install_hook`. It contains a buggy script; it is not a boundary
against a hostile one (PEP 578: audit hooks are not a sandbox). docs/mcp.md "Codemode"
lists what it does not protect against.
"""
import importlib.util
import io
import json
import os
import sys


def _install_hook(scratch):
    """Install the default-deny audit hook. Called last, right before the script runs.

    Everything the hook reads lives in this function's closure: the allowlists, the two
    roots, and every callable it uses (builtins and the two `nt` path functions included),
    so a script that rebinds `os.path.realpath`, `nt._getfinalpathname` or
    `builtins.isinstance` changes nothing here. The hook itself is referenced only by the
    interpreter; this function returns nothing.
    """
    import nt

    # The modules a script may import. They are loaded here, BEFORE the hook, together
    # with everything they import themselves; afterwards an import statement finds them
    # in sys.modules and raises no event at all.
    imports = ("json", "re", "math", "itertools", "collections", "functools", "datetime",
               "statistics", "string", "textwrap")
    for name in imports + ("_strptime",):        # _strptime: datetime.strptime imports it on first use
        __import__(name)
    # Raised by the import machinery, and by this file's own compile() / exec() of the script.
    plain = frozenset(("compile", "exec", "marshal.loads"))
    paths = frozenset(("open", "os.listdir", "os.scandir"))
    unc = ("\\\\", "//", "\\/", "/\\")           # Windows reads / and \ alike, mixed too
    full_path, final_path = nt._getfullpathname, nt._getfinalpathname    # C functions, no audit event
    # What the OS calls the two roots. Nothing below folds case or compares the script's
    # own spelling: only names the OS returned for something that exists.
    read_root = final_path(sys.base_prefix).rstrip("\\") + "\\"      # the interpreter's own files
    write_root = final_path(scratch).rstrip("\\") + "\\"             # the temp cwd
    type_, str_, repr_, Denied, OSError_ = type, str, repr, PermissionError, OSError

    def hook(event, args):
        if event in plain:
            return
        if event == "import":
            # args[1] is the file of an extension module being loaded: never after the hook,
            # or a script could load a DLL it wrote under an allowed module's name.
            if type_(args[0]) is str_ and args[0] in imports and args[1] is None:
                return
            raise Denied("codemode: import of " + repr_(args[0]) + " is not allowed; the modules are "
                         + ", ".join(imports))
        if event not in paths:
            raise Denied("codemode: the audit event " + repr_(event) + " is not on the allowlist")
        path = args[0]
        # By text, before anything touches the path: resolving a UNC path is an SMB connection.
        if type_(path) is not str_ or path[:2] in unc:
            raise Denied("codemode: " + repr_(path) + " is refused by its spelling, before any I/O: "
                         "a path must be a str and must not start with two slashes (UNC, \\\\?\\, \\\\.\\)")
        head = full_path(path).rstrip("\\")      # lexical: no I/O, `..` and trailing dots resolved
        # After the drive letter a colon starts an NTFS stream: bytes the disk cap cannot
        # see, a directory made without os.mkdir, a name Win32 cannot spell afterwards.
        if ":" in head[2:]:
            raise Denied("codemode: " + repr_(path) + ": file names may not contain ':' "
                         "(an NTFS stream or a colon in a name)")
        if head[:2] in unc:                      # a device name (NUL, CON) becomes \\.\NUL
            raise Denied("codemode: " + repr_(path) + " names a device")
        # The nearest ancestor that exists, as the OS names it. The part that does not
        # exist yet is not compared at all: a new file is allowed only DIRECTLY under an
        # existing directory that is itself inside a root. (Comparing the script's text
        # let the Kelvin sign U+212A stand in for "k": str.lower() folds it, NTFS does not.)
        while True:
            try:
                final = final_path(head if head[2:] else head + "\\")
                break
            except OSError_:
                cut = head.rfind("\\")
                if cut < 2:
                    raise Denied("codemode: " + repr_(path) + " is on a drive that does not answer") from None
                head = head[:cut]
        resolved = final.rstrip("\\") + "\\"
        if resolved.startswith(write_root):
            return
        mode = args[1] if event == "open" else "r"
        if resolved.startswith(read_root) and type_(mode) is str_ and not (
                "w" in mode or "a" in mode or "x" in mode or "+" in mode):
            return
        raise Denied("codemode: " + repr_(path) + " is outside the script's scratch directory "
                     "(read and write) and the interpreter's own files (read only)")

    sys.addaudithook(hook)


def _error(e):
    """'Type: message (script line n)' for whatever the script raised."""
    # The traceback's first entry is this file's exec() line, the second the script's top
    # level. (Reading frame.f_code to look deeper is itself an audit event the hook refuses.)
    tb = e.__traceback__.tb_next
    line = tb.tb_lineno if tb is not None else getattr(e, "lineno", None)    # lineno: a SyntaxError
    return f"{type(e).__name__}: {e}" + (f" (script line {line})" if line else "")


def _cut(result, stdout, budget):
    """(result, stdout, truncated) within `budget` characters, measured as the parent's
    `_result` measures them: the result as JSON text (None counts nothing) first, then
    stdout from what is left. A result over the budget on its own becomes a string holding
    the start of its JSON text. NaN and Infinity are not JSON: they raise ValueError."""
    text = "" if result is None else json.dumps(result, ensure_ascii=False, allow_nan=False)
    truncated = len(text) + len(stdout) > budget
    if len(text) > budget:
        result = text = text[:budget]
    return result, (stdout[:budget - len(text)] if truncated else stdout), truncated


def main():
    # Private: the RPC channel. detach(), or dropping the text wrappers below would close it.
    rpc_in, rpc_out = sys.stdin.detach(), sys.stdout.detach()

    def send(message):
        rpc_out.write(json.dumps(message).encode("ascii") + b"\n")
        rpc_out.flush()

    try:
        spec = importlib.util.spec_from_file_location("noetrix", sys.argv[1])
        sdk = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sdk)
        first = json.loads(rpc_in.readline())
        script, budget = first["script"], first["max_output_chars"]
    except Exception as e:                       # noqa: BLE001 - the parent has no other trace of it
        send({"done": True, "result": None, "stdout": "", "truncated": False,
              "error": f"codemode could not start the script: {type(e).__name__}: {e}"})
        return
    out = io.StringIO()
    sys.stdout = sys.stderr = sys.__stdout__ = sys.__stderr__ = out
    sys.stdin = sys.__stdin__ = io.StringIO()

    def rpc(op, params):
        """The SDK transport: one call line out, one answer line in."""
        try:
            send({"call": {"op": op, "params": params}})
            line = rpc_in.readline()
        except OSError as e:
            raise sdk.NoetrixError(None, f"the pipe to the MCP server broke ({type(e).__name__})", op) from e
        if not line:
            raise sdk.NoetrixError(None, "the MCP server closed the pipe", op)
        reply = json.loads(line)
        if reply["is_error"]:
            raise sdk.NoetrixError(None, reply["text"], op)
        try:
            return 200, json.loads(reply["text"])
        except ValueError:                       # a route that answered text, not JSON
            return 200, reply["text"]

    scope = {"__name__": "__script__", "nx": sdk.Noetrix(transport=rpc)}
    error = None
    _install_hook(os.getcwd())
    try:
        exec(compile(script, "<script>", "exec"), scope)
    except BaseException as e:                   # noqa: BLE001 - reported in the result, SystemExit too
        error = _error(e)
    # Cut HERE, before the line is written: the pipe's JSON is ASCII, so one non-ASCII
    # character is 6 or 12 of them, and an uncut result would pass the parent's line limit.
    try:
        result, stdout, truncated = _cut(scope.get("result"), out.getvalue(), budget)
    except (TypeError, ValueError, RecursionError) as e:
        error = error or f"`result` is not JSON-serialisable: {type(e).__name__}: {e}"
        result, stdout, truncated = _cut(None, out.getvalue(), budget)
    send({"done": True, "result": result, "stdout": stdout, "truncated": truncated,
          "error": error[:budget] if error else None})


if __name__ == "__main__":
    main()
