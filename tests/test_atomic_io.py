"""src/utils/atomic_io.py: a file is written whole or not at all.

Run:  python -m pytest tests/test_atomic_io.py -q

atomic_write_text guards config.yaml and .env (the console's settings, vault and provider
writers); atomic_open guards what the ingest loaders and the sparse build stream out: chunk
JSONLs that cannot be regenerated, and the BM25 pickle. Every failure is simulated on
tmp_path: a replace or a temp-file creation that raises, a write that dies midway.
"""
import errno
import fnmatch
import os
import stat
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from src.utils import atomic_io

ROOT = Path(__file__).resolve().parents[1]
POSIX_ONLY = pytest.mark.skipif(os.name == "nt", reason="Windows has no owner/group/other "
                                                        "permission bits, only a read-only flag")


def _leftovers(d: Path) -> list[str]:
    """The temp files a write left behind in `d` (every temp name ends in .tmp)."""
    return sorted(p.name for p in d.iterdir() if p.name.endswith(".tmp"))


def _stream(path, text):
    """atomic_open used the way the loaders use it."""
    with atomic_io.atomic_open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _refuse_replace(code):
    def replace(src, dst):
        raise OSError(code, os.strerror(code), str(src), None, str(dst))
    return replace


# ---- atomic_write_text --------------------------------------------------------------

def test_text_and_encoding_round_trip_to_the_bytes_path_write_text_wrote(tmp_path):
    text = "café — ünïcode\nsecond line\n"
    for encoding in ("utf-8", "cp1252", "utf-16"):
        target, reference = tmp_path / f"t.{encoding}", tmp_path / f"r.{encoding}"
        atomic_io.atomic_write_text(target, text, encoding=encoding)
        reference.write_text(text, encoding=encoding)            # what the writers did before
        assert target.read_bytes() == reference.read_bytes()
        assert target.read_text(encoding=encoding) == text
    atomic_io.atomic_write_text(tmp_path / "lf", text, newline="\n")
    assert b"\r\n" not in (tmp_path / "lf").read_bytes()         # newline= reaches open() as given
    assert _leftovers(tmp_path) == []


def test_an_overwrite_replaces_the_content_and_leaves_no_temp_file(tmp_path):
    target = tmp_path / "config.yaml"
    target.write_text("old: 1\n", encoding="utf-8")
    atomic_io.atomic_write_text(target, "new: 2\n")
    assert target.read_text(encoding="utf-8") == "new: 2\n"
    assert _leftovers(tmp_path) == []


def test_a_write_that_dies_midway_leaves_the_target_and_no_temp_file(tmp_path):
    target = tmp_path / "config.yaml"
    target.write_bytes(b"old: 1\n")
    with pytest.raises(UnicodeEncodeError):                      # the euro sign is not ascii
        atomic_io.atomic_write_text(target, "new: 2\n" * 100 + "€", encoding="ascii")
    assert target.read_bytes() == b"old: 1\n"
    assert _leftovers(tmp_path) == []


def test_a_full_disk_under_the_temp_file_raises_and_never_touches_the_target(tmp_path, monkeypatch):
    """ENOSPC is an ordinary failure: no in-place rewrite, which would truncate the target."""
    target = tmp_path / "config.yaml"
    target.write_bytes(b"old: 1\n")

    def fsync(fd):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(atomic_io.os, "fsync", fsync)
    with pytest.raises(OSError, match="No space left"):
        atomic_io.atomic_write_text(target, "new: 2\n")
    assert target.read_bytes() == b"old: 1\n"
    assert _leftovers(tmp_path) == []


def test_mode_0600_writes_the_file_on_every_platform(tmp_path):
    target = tmp_path / ".env"
    atomic_io.atomic_write_text(target, "KEY=value\n", mode=0o600)
    assert target.read_text(encoding="utf-8") == "KEY=value\n"
    assert _leftovers(tmp_path) == []


@POSIX_ONLY
def test_mode_0600_is_owner_only_from_the_temp_files_creation(tmp_path, monkeypatch):
    """REGRESSION (critic S1): the temp file was made with open() (0644 under the usual
    umask) and chmodded only afterwards, so the keys sat world-readable in between."""
    real_fsync, at_fsync = os.fsync, []

    def fsync(fd):
        at_fsync.append(stat.S_IMODE(os.fstat(fd).st_mode))     # the temp file, before any chmod
        real_fsync(fd)

    monkeypatch.setattr(atomic_io.os, "fsync", fsync)
    target = tmp_path / ".env"
    target.write_text("OLD=1\n", encoding="utf-8")
    os.chmod(target, 0o644)
    atomic_io.atomic_write_text(target, "KEY=value\n", mode=0o600)
    assert at_fsync == [0o600]
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_the_temp_file_for_dotenv_is_one_gitignore_covers_and_is_made_exclusively(tmp_path, monkeypatch):
    """REGRESSION (critic S1): the temp name was "." + the target's name, so .env's was
    ..env.<pid>.<thread>.tmp, which .gitignore's `.env.*` does not match: a kill between the
    write and the replace left every key in a file git offers to commit."""
    real_open, made = os.open, []

    def record(p, flags, mode=0o777, **kw):
        if flags & os.O_CREAT:
            made.append((Path(p).name, flags, mode))
        return real_open(p, flags, mode, **kw)

    monkeypatch.setattr(atomic_io.os, "open", record)
    atomic_io.atomic_write_text(tmp_path / ".env", "KEY=value\n", mode=0o600)
    ((name, flags, mode),) = made
    assert name == f".env.{os.getpid()}.{threading.get_ident()}.tmp"
    assert flags & os.O_EXCL and mode == 0o600                  # its own mode, never a reused file
    ignored = [ln.strip() for ln in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
    assert ".env.*" in ignored and fnmatch.fnmatch(name, ".env.*")


def test_a_replace_refused_once_is_retried(tmp_path, monkeypatch):
    """Windows refuses a replace while another handle (an editor, a scanner) holds the target."""
    target = tmp_path / ".env"
    target.write_text("OLD=1\n", encoding="utf-8")
    real_replace, calls, sleeps = os.replace, [], []

    def replace(src, dst):
        calls.append(Path(dst).name)
        if len(calls) == 1:
            raise PermissionError(errno.EACCES, "Access is denied", str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(atomic_io.os, "replace", replace)
    monkeypatch.setattr(atomic_io.time, "sleep", sleeps.append)
    atomic_io.atomic_write_text(target, "KEY=value\n")
    assert target.read_text(encoding="utf-8") == "KEY=value\n"
    assert calls == [".env", ".env"] and sleeps == [atomic_io._WAIT]
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("code", [errno.EBUSY, errno.EXDEV])
def test_a_bind_mounted_target_is_rewritten_in_place(tmp_path, monkeypatch, code):
    """Docker mounts config.yaml and .env as single files: rename cannot move a mount point."""
    target = tmp_path / "config.yaml"
    target.write_text("old: 1\n", encoding="utf-8")
    monkeypatch.setattr(atomic_io.os, "replace", _refuse_replace(code))
    atomic_io.atomic_write_text(target, "new: 2\n")
    assert target.read_text(encoding="utf-8") == "new: 2\n"
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EIO, errno.ENOENT])
def test_an_ordinary_replace_failure_raises_and_never_rewrites_in_place(tmp_path, monkeypatch, code):
    target = tmp_path / "config.yaml"
    target.write_bytes(b"old: 1\n")
    monkeypatch.setattr(atomic_io.os, "replace", _refuse_replace(code))
    with pytest.raises(OSError) as raised:
        atomic_io.atomic_write_text(target, "new: 2\n")
    assert raised.value.errno == code
    assert target.read_bytes() == b"old: 1\n"
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("code", [errno.EACCES, errno.EPERM, errno.EROFS])
def test_a_directory_that_refuses_the_temp_file_gets_the_target_rewritten_in_place(tmp_path, monkeypatch, code):
    """REGRESSION (critic B1): the Docker image runs as uid 10001 in a root-owned /app, where
    only the bind-mounted config.yaml and .env are writable. The temp file beside them cannot
    be made there, and every settings, vault and provider write failed with it."""
    target = tmp_path / ".env"
    target.write_text("OLD=1\n", encoding="utf-8")
    real_open, refused = os.open, []

    def refuse_new_files(p, flags, mode=0o777, **kw):
        if flags & os.O_CREAT:
            refused.append(Path(p).name)
            raise OSError(code, os.strerror(code), str(p))
        return real_open(p, flags, mode, **kw)

    monkeypatch.setattr(atomic_io.os, "open", refuse_new_files)
    if code == errno.EROFS:         # a read-only mount refuses even unlinking a name that is not there
        def unlink(self, missing_ok=False):
            raise OSError(errno.EROFS, os.strerror(errno.EROFS), str(self))
        monkeypatch.setattr(atomic_io.Path, "unlink", unlink)
    atomic_io.atomic_write_text(target, "KEY=value\n", mode=0o600)
    assert refused                                              # the temp file was really refused
    assert target.read_text(encoding="utf-8") == "KEY=value\n"
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EIO, errno.ENAMETOOLONG])
def test_an_unrelated_error_making_the_temp_file_still_raises(tmp_path, monkeypatch, code):
    target = tmp_path / ".env"
    target.write_bytes(b"OLD=1\n")
    real_open = os.open

    def fail_new_files(p, flags, mode=0o777, **kw):
        if flags & os.O_CREAT:
            raise OSError(code, os.strerror(code), str(p))
        return real_open(p, flags, mode, **kw)

    monkeypatch.setattr(atomic_io.os, "open", fail_new_files)
    with pytest.raises(OSError) as raised:
        atomic_io.atomic_write_text(target, "KEY=value\n")
    assert raised.value.errno == code
    assert target.read_bytes() == b"OLD=1\n"


# ---- atomic_open: the streaming form ------------------------------------------------

def test_atomic_open_writes_the_bytes_a_plain_open_wrote(tmp_path):
    rows = ['{"doc_id": "a", "text": "café — ü"}', '{"doc_id": "b", "text": "x"}']
    with atomic_io.atomic_open(tmp_path / "x_chunks.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(r + "\n")
    with open(tmp_path / "reference", "w", encoding="utf-8") as f:     # what every loader did
        for r in rows:
            f.write(r + "\n")
    assert (tmp_path / "x_chunks.jsonl").read_bytes() == (tmp_path / "reference").read_bytes()
    with atomic_io.atomic_open(tmp_path / "bm25_index.pkl", "wb") as f:
        f.write(b"\x80\x04payload\n")
    assert (tmp_path / "bm25_index.pkl").read_bytes() == b"\x80\x04payload\n"
    assert _leftovers(tmp_path) == []


def test_atomic_open_leaves_the_old_file_byte_identical_when_the_run_dies(tmp_path):
    target = tmp_path / "pdf_chunks.jsonl"
    target.write_bytes(b'{"doc_id": "SENTINEL"}\r\n')

    class Cancelled(BaseException):                             # Ctrl-C is not an Exception either
        pass

    with pytest.raises(Cancelled):
        with atomic_io.atomic_open(target, "w", encoding="utf-8") as f:
            f.write('{"doc_id": "new"}\n' * 1000)
            f.flush()
            raise Cancelled
    assert target.read_bytes() == b'{"doc_id": "SENTINEL"}\r\n'
    assert _leftovers(tmp_path) == []


def test_atomic_open_temp_file_never_joins_the_sparse_union(tmp_path):
    """A hard kill (the console's cancel is taskkill /F, or SIGTERM) runs no cleanup and
    leaves the temp file behind. build_sparse_union and index_ops.chunk_jsonls glob
    *_chunks.jsonl, so the temp name must never end that way."""
    target = tmp_path / "pdf_chunks.jsonl"
    target.write_text("old\n", encoding="utf-8")
    with atomic_io.atomic_open(target, "w", encoding="utf-8") as f:
        f.write("new\n")
        (tmp_name,) = _leftovers(tmp_path)
        assert tmp_name.startswith("pdf_chunks.jsonl.")
        assert [p.name for p in tmp_path.glob("*_chunks.jsonl")] == ["pdf_chunks.jsonl"]
    assert target.read_text(encoding="utf-8") == "new\n"


def test_atomic_open_puts_the_data_on_disk_before_the_swap(tmp_path, monkeypatch):
    events, real_fsync, real_replace = [], os.fsync, os.replace

    def fsync(fd):
        events.append(("fsync", os.fstat(fd).st_size))
        real_fsync(fd)

    def replace(src, dst):
        events.append(("replace", Path(dst).name))
        real_replace(src, dst)

    monkeypatch.setattr(atomic_io.os, "fsync", fsync)
    monkeypatch.setattr(atomic_io.os, "replace", replace)
    with atomic_io.atomic_open(tmp_path / "a_chunks.jsonl", "wb") as f:
        f.write(b"x" * 1000)
    assert events == [("fsync", 1000), ("replace", "a_chunks.jsonl")]


def test_atomic_open_retries_a_refused_replace(tmp_path, monkeypatch):
    target = tmp_path / "pdf_chunks.jsonl"
    target.write_text("old\n", encoding="utf-8")
    real_replace, calls, sleeps = os.replace, [], []

    def replace(src, dst):
        calls.append(Path(dst).name)
        if len(calls) == 1:
            raise PermissionError(errno.EACCES, "Access is denied", str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(atomic_io.os, "replace", replace)
    monkeypatch.setattr(atomic_io.time, "sleep", sleeps.append)
    _stream(target, "new\n")
    assert target.read_text(encoding="utf-8") == "new\n"
    assert len(calls) == 2 and sleeps == [atomic_io._WAIT]
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("code", [errno.EXDEV, errno.EACCES])
def test_atomic_open_never_rewrites_in_place_and_keeps_the_finished_output(tmp_path, monkeypatch, code):
    """No in-place fallback here: rewriting a chunk file in place is the truncation this
    exists to prevent. A swap that still fails (EXDEV at once, a held file after every
    retry) raises, the old file stays as it was, and the finished output stays beside it,
    named in the error, so an hours-long OCR run is not thrown away over a lock."""
    target = tmp_path / "pdf_chunks.jsonl"
    target.write_bytes(b"old\r\n")
    calls = []

    def replace(src, dst):
        calls.append(src)
        raise OSError(code, os.strerror(code), str(src), None, str(dst))

    monkeypatch.setattr(atomic_io.os, "replace", replace)
    monkeypatch.setattr(atomic_io.time, "sleep", lambda s: None)
    with pytest.raises(OSError) as raised:
        _stream(target, "new\n")
    assert raised.value.errno == code
    assert len(calls) == (atomic_io._TRIES if code == errno.EACCES else 1)
    assert target.read_bytes() == b"old\r\n"
    (kept,) = _leftovers(tmp_path)
    assert (tmp_path / kept).read_text(encoding="utf-8") == "new\n"
    assert kept in str(raised.value)


def test_atomic_open_says_what_became_of_the_output_when_the_swap_gives_up(tmp_path, monkeypatch):
    """REGRESSION (review 036, item 4): a target another program holds open failed the swap
    after ~3 s of retries with a bare WinError 5. It named the two files, but not that the
    target was untouched or that the output was safe, so a long ingest that died at its very
    last step read as lost. The error says both, and stays a PermissionError with its errno."""
    target = tmp_path / "pdf_chunks.jsonl"
    target.write_bytes(b"old\r\n")
    monkeypatch.setattr(atomic_io.os, "replace", _refuse_replace(errno.EACCES))
    monkeypatch.setattr(atomic_io.time, "sleep", lambda s: None)
    with pytest.raises(PermissionError) as raised:
        _stream(target, "new\n")
    kept, msg = atomic_io._tmp_path(target), str(raised.value)
    assert f"{target} was not replaced" in msg and "so it is as it was" in msg
    assert f"the new content is kept at {kept}" in msg
    assert raised.value.errno == errno.EACCES and isinstance(raised.value.__cause__, PermissionError)
    assert kept.read_text(encoding="utf-8") == "new\n" and target.read_bytes() == b"old\r\n"


def test_atomic_open_never_truncates_a_file_already_at_its_temp_name(tmp_path):
    """REGRESSION (review 036, item 2): the temp file was opened with "w", so a file already at
    <name>.<pid>.<thread>.tmp (the output an earlier atomic_open of this thread kept after a
    failed swap, or a dead run's whose pid and thread id came round again) was truncated and
    then swapped in. It is created exclusively: FileExistsError, and both files as they were."""
    target = tmp_path / "pdf_chunks.jsonl"
    target.write_bytes(b"old\r\n")
    taken = atomic_io._tmp_path(target)
    taken.write_bytes(b"a finished run's output\r\n")
    with pytest.raises(FileExistsError):
        _stream(target, "new\n")
    assert taken.read_bytes() == b"a finished run's output\r\n"
    assert target.read_bytes() == b"old\r\n"


def test_atomic_write_text_never_deletes_the_output_a_failed_swap_kept(tmp_path, monkeypatch):
    """REGRESSION (review 036, item 2): atomic_open keeps its finished output at the temp path
    when the swap fails. A later atomic_write_text of the same target in the same thread meets
    that name, its exclusive create raises FileExistsError, and its cleanup then deleted the
    kept file, the only copy of the run. It removes only a temp file it made itself."""
    target = tmp_path / "pdf_chunks.jsonl"
    target.write_bytes(b"old\r\n")
    monkeypatch.setattr(atomic_io.os, "replace", _refuse_replace(errno.EXDEV))
    with pytest.raises(OSError):
        _stream(target, "the finished output\n")
    monkeypatch.undo()
    (kept,) = _leftovers(tmp_path)
    with pytest.raises(FileExistsError):
        atomic_io.atomic_write_text(target, "something else\n")
    assert (tmp_path / kept).read_text(encoding="utf-8") == "the finished output\n"
    assert target.read_bytes() == b"old\r\n"


def test_atomic_open_refuses_a_mode_that_would_drop_the_old_content(tmp_path):
    """The temp file starts empty, so an append would silently replace the file with only
    the new rows: whole-file writes only."""
    target = tmp_path / "hype_questions.jsonl"
    target.write_text("kept\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'a'"):
        with atomic_io.atomic_open(target, "a", encoding="utf-8"):
            pass
    assert target.read_text(encoding="utf-8") == "kept\n"


@POSIX_ONLY
def test_atomic_open_keeps_the_old_files_permission_bits(tmp_path):
    target = tmp_path / "chunks.jsonl"
    target.write_text("old\n", encoding="utf-8")
    os.chmod(target, 0o640)
    _stream(target, "new\n")
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
