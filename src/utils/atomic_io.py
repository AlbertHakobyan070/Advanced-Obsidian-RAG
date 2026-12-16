"""
atomic_io.py — write a file whole or not at all.

`Path.write_text` truncates first and writes after, so a crash, a kill or a full disk in
between leaves config.yaml or .env empty or half-written: the next start then fails, or
silently loses every provider key. Here the text goes to a temp file beside the target,
is flushed to disk, and os.replace swaps it in, which readers see as one step.

The temp file is <the target's name>.<pid>.<thread>.tmp, so .env's is .env.<pid>.<thread>.tmp:
.gitignore's `.env.*` covers it, and a kill between the write and the replace cannot leave
every key in a file git offers to commit (config.yaml's matches no ignore rule; it holds no
secrets). It is created exclusively and with the requested mode, so a 0600 file is never
readable by anyone else, not even before the chmod.

Three cases cannot be replaced and are rewritten in place instead (the old behaviour):

- a directory that refuses the temp file (EACCES, EPERM, EROFS making or writing it). The
  Docker image is the real case: the app runs as uid 10001 in a root-owned /app, where
  only the bind-mounted config.yaml and .env themselves are writable;
- a single bind-mounted file. Docker mounts config.yaml and .env that way, and a mount
  point is not a directory entry rename can move (EBUSY on Linux, EXDEV elsewhere);
- Windows refusing the replace because another handle (an editor, a scanner) holds the
  target open, after a few short retries.

Any other failure raises and leaves the target as it was.

atomic_open is the streaming form, for a file written record by record over a long run:
the ingest loaders' chunk JSONLs (primary data: most of the corpus has no recorded ingest
command) and the BM25 pickle. It never rewrites in place; its docstring says why.
"""
from __future__ import annotations

import errno
import os
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path

_TRIES = 6
_WAIT = 0.1                      # seconds before the 2nd try; doubles each time (~3 s in all)
_IN_PLACE = {errno.EBUSY, errno.EXDEV, errno.EPERM, errno.EACCES}
_NO_TEMP = {errno.EACCES, errno.EPERM, errno.EROFS}     # the directory refuses a new file


def _tmp_path(path: Path) -> Path:
    """Unique to this process and thread. index_ops.rewrite_jsonl and versioning's _swap_jsonl
    stage through it too: a fixed <name>.tmp was shared by every writer of the same file."""
    return path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")


def _replace(src: Path, dst: Path) -> None:
    for attempt in range(_TRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == _TRIES - 1:
                raise
            time.sleep(_WAIT * 2 ** attempt)


def _swap_error(e: OSError, tmp: Path, path: Path, kept: bool) -> OSError:
    """The error to raise (from `e`) when the swap of `tmp` over `path` gives up, in atomic_open
    and the two JSONL rewriters. The bare one (WinError 5 when another program holds `path`
    open) named both files but not that `path` was untouched or what became of the new content,
    so a long ingest that failed at its very last step read as lost. `kept` says which: atomic_open
    keeps its output, the rewriters delete their copy (a re-run makes it again). Same errno, so
    the same OSError subclass (PermissionError stays one) for every caller that catches it."""
    then = (f"the new content is kept at {tmp}. If another program holds {path.name} open, close "
            f"it, then move the kept file over {path.name} or run again" if kept else
            f"the new content at {tmp} is deleted. If another program holds {path.name} open, "
            f"close it, then run again")
    msg = f"{path} was not replaced ({e}), so it is as it was; {then}."
    return OSError(e.errno, msg) if e.errno is not None else OSError(msg)


def _write(path: Path, text: str, encoding: str, newline: str | None,
           create_mode: int | None = None) -> None:
    """Write `text` to `path` and fsync it. With `create_mode`, `path` must not exist yet
    and is created with those permission bits (O_EXCL: never a file someone else made);
    without it the existing file is rewritten in place, keeping its inode."""
    if create_mode is None:
        f = open(path, "w", encoding=encoding, newline=newline)
    else:
        f = open(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, create_mode),
                 "w", encoding=encoding, newline=newline)
    with f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def _write_in_place(path: Path, text: str, encoding: str, newline: str | None,
                    mode: int | None) -> None:
    _write(path, text, encoding, newline)
    if mode is not None:
        try:
            os.chmod(path, mode)
        except OSError:
            pass


def atomic_write_text(path, text: str, *, encoding: str = "utf-8", mode: int | None = None,
                      newline: str | None = None) -> None:
    """Write `text` to `path` atomically (see the module docstring).

    `mode` sets the file's permission bits (POSIX; 0o600 for a file holding secrets).
    Without it an existing file keeps its own. `newline` is passed to open() as
    Path.write_text would, so line endings are what they were before."""
    path = Path(path)
    tmp = _tmp_path(path)
    ours = True                      # the finally below deletes the temp file only if this call made it
    try:
        try:
            _write(tmp, text, encoding, newline, 0o666 if mode is None else mode)
        except FileExistsError:
            # The name is taken: by the output an atomic_open of this thread kept after a failed
            # swap (the only copy of a finished run), or by a dead process whose pid and thread id
            # came round again. Not this call's file, so it is left exactly as it is.
            ours = False
            raise
        except OSError as e:
            if e.errno not in _NO_TEMP:
                raise
            _write_in_place(path, text, encoding, newline, mode)
            return
        try:
            if mode is not None:
                os.chmod(tmp, mode)
            elif path.exists():
                shutil.copymode(path, tmp)
        except OSError:
            pass                     # permission bits are best effort (Windows, odd filesystems)
        try:
            _replace(tmp, path)
        except OSError as e:
            if e.errno not in _IN_PLACE:
                raise
            _write_in_place(path, text, encoding, newline, mode)
    finally:
        # Gone once the replace has happened. Checked rather than unlink(missing_ok=True):
        # on a read-only mount unlinking even a name that is not there raises EROFS.
        if ours and tmp.exists():
            tmp.unlink()


@contextmanager
def atomic_open(path, mode: str = "w", *, encoding: str | None = None,
                newline: str | None = None):
    """open(path, mode) for a file written whole over a long run. The handle is on a temp
    file beside `path`, which replaces `path` only when the block exits cleanly, after a
    flush and an fsync (with atomic_write_text's Windows retries). If the block raises (an
    exception, Ctrl-C) the temp file is deleted and `path` is untouched. A hard kill
    (the console's cancel: taskkill /F, SIGTERM) runs no cleanup and leaves the temp file,
    whose .tmp name keeps it out of every *_chunks.jsonl glob. `encoding` and `newline`
    reach open() as given, so the bytes are what a plain open() wrote, and an existing
    file keeps its permission bits. The disk needs room for both files while it runs.

    Unlike atomic_write_text there is no in-place fallback: for a chunk JSONL or the BM25
    pickle it would mean truncating the target and copying over it, the very loss this
    exists to prevent (and those files live in a data directory, never on a single-file
    mount). So a swap that still fails after the retries raises, the old file stays as it
    was, and the finished output is kept at the temp path the error names (and says it is
    kept there): an hours-long OCR run is not thrown away over a lock.

    The temp file is created exclusively ("x"): a file already at its name (the output an
    earlier call of this thread kept, or a dead run's whose pid and thread id came round
    again) raises FileExistsError and is left as it was, never truncated."""
    if mode not in ("w", "wb"):
        # The temp file starts empty: an append would replace the file with the new rows alone.
        raise ValueError(f"atomic_open writes a whole file: mode 'w' or 'wb', not {mode!r}")
    path = Path(path)
    tmp = _tmp_path(path)
    # "x" writes what "w" writes; failing here (FileExistsError included) leaves nothing behind
    f = open(tmp, mode.replace("w", "x"), encoding=encoding, newline=newline)
    try:
        with f:
            yield f
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    try:
        if path.exists():
            shutil.copymode(path, tmp)
    except OSError:
        pass                         # permission bits are best effort, as in atomic_write_text
    try:
        _replace(tmp, path)
    except OSError as e:
        raise _swap_error(e, tmp, path, kept=True) from e
