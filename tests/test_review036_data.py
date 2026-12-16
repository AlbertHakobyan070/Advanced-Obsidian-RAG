"""Review 036: no code path may truncate, interleave or half-write a chunk JSONL. They are
primary data (most of the corpus has no recorded ingest command), so a damaged one is lost.

Run:  python -m pytest tests/test_review036_data.py -q

The two JSONL rewriters (index_ops.rewrite_jsonl, versioning's _swap_jsonl) staged through
one fixed <name>.tmp opened "wb": a second writer of the same file (a versions_update job
beside a console delete or canvas re-index, or two console requests) truncated the first
one's temp mid-write, and a temp holding both writers' rows plus NUL bytes replaced the
JSONL. dedup_jsonl.py wrote a chunk JSONL through atomic_write_text, whose fallback
rewrites the target in place when the replace is refused. Everything runs on tmp_path.
"""
import errno
import itertools
import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

import dedup_jsonl
from src import index_ops
from src.index_ops import DROP
from src.utils import atomic_io
from src.versioning import update as vup

KINDS = ["rewrite_jsonl", "_swap_jsonl"]
# 20 KB rows: each write passes the 8 KiB buffer, so a writer's rows are in its temp file,
# where a second writer could truncate them, long before it has finished.
LINES = [json.dumps({"doc_id": f"r{i}", "text": f"row {i} " + "x" * 20_000,
                     "metadata": {"source_file": "x.md"}}).encode("utf-8") + b"\r\n" for i in range(6)]
ORIGINAL = b"".join(LINES)


def _rewrite(kind, path, drop, tag):
    """`kind` dropping the lines drop(rec) is true for and changing nothing else:
    index_ops.rewrite_jsonl (`tag` names its .bak) or versioning's _swap_jsonl (appends none)."""
    if kind == "rewrite_jsonl":
        return index_ops.rewrite_jsonl(path, lambda r: DROP if drop(r) else None, tag=tag)
    return vup._swap_jsonl(path, drop, [])


def _refuse(src, dst):
    """os.replace as Windows answers it while another program holds `dst` open (WinError 5)."""
    raise PermissionError(errno.EACCES, "Access is denied", str(src), None, str(dst))


# ---- item 1: each writer stages through a temp file of its own -----------------------

@pytest.mark.parametrize("kind", KINDS)
def test_a_second_writer_cannot_truncate_the_first_ones_temp(tmp_path, monkeypatch, kind):
    """The review's interleave, made deterministic. Writer A has two rows in its temp file when
    writer B (another thread, as a console request beside a job is) rewrites the same JSONL
    from start to end. B truncated A's temp, A wrote on at its own offset, and the file A then
    swapped in held B's row, NUL bytes and A's tail. With a temp each: on Windows B's replace
    is refused while A reads the JSONL, elsewhere B's lands and A's replaces it. Either way the
    JSONL ends as one writer's whole output, never a mix."""
    stamps = itertools.count()          # _swap_jsonl's .bak name has one-second resolution
    monkeypatch.setattr(vup, "time", SimpleNamespace(strftime=lambda fmt: f"20261216-{next(stamps):06d}"))
    monkeypatch.setattr(atomic_io.time, "sleep", lambda s: None)    # B's refused swap retries: no waits
    path = tmp_path / "a_chunks.jsonl"
    path.write_bytes(ORIGINAL)
    second = []

    def second_writer():
        try:
            second.append(_rewrite(kind, path, lambda r: r["doc_id"] != "r0", "b"))
        except OSError as e:
            second.append(e)

    def first_writers_drop(rec):
        if rec["doc_id"] == "r3":       # r0 and r2 are in A's temp file by now
            t = threading.Thread(target=second_writer)
            t.start()
            t.join()
        return rec["doc_id"] == "r1"

    assert _rewrite(kind, path, first_writers_drop, "a") == 1
    assert len(second) == 1             # B ran to its end: refused (Windows) or done
    out = path.read_bytes()
    assert b"\x00" not in out
    assert out == b"".join(LINES[i] for i in (0, 2, 3, 4, 5))
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("kind", KINDS)
def test_a_file_already_at_the_temp_name_is_neither_truncated_nor_deleted(tmp_path, kind):
    """The temp file is created exclusively, and a failure removes only a temp this call made.
    A file already at the name (the output an atomic_open of this thread kept after a failed
    swap, or a dead run's whose pid and thread id came round again) stops the rewrite before
    it starts: FileExistsError, that file and the JSONL as they were, and no .bak."""
    path = tmp_path / "a_chunks.jsonl"
    path.write_bytes(ORIGINAL)
    taken = atomic_io._tmp_path(path)
    taken.write_bytes(b"someone else's output\r\n")
    with pytest.raises(FileExistsError):
        _rewrite(kind, path, lambda r: r["doc_id"] == "r1", "a")
    assert taken.read_bytes() == b"someone else's output\r\n"
    assert path.read_bytes() == ORIGINAL
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([path.name, taken.name])


# ---- item 4: a swap that gives up says what became of the output -----------------------

@pytest.mark.parametrize("kind", KINDS)
def test_a_refused_swap_names_both_files_and_says_the_copy_is_deleted(tmp_path, monkeypatch, kind):
    """Windows refuses the replace while another program holds the JSONL open (WinError 5).
    The error names the JSONL and the temp file, says the JSONL is as it was and the copy is
    deleted, and stays a PermissionError (manage_api answers any OSError there with a 409)."""
    path = tmp_path / "a_chunks.jsonl"
    path.write_bytes(ORIGINAL)
    monkeypatch.setattr(os, "replace", _refuse)
    monkeypatch.setattr(atomic_io.time, "sleep", lambda s: None)    # it gives up after the retries
    with pytest.raises(PermissionError) as raised:
        _rewrite(kind, path, lambda r: r["doc_id"] == "r1", "a")
    tmp, msg = atomic_io._tmp_path(path), str(raised.value)
    assert f"{path} was not replaced" in msg and "so it is as it was" in msg
    assert f"the new content at {tmp} is deleted" in msg
    assert isinstance(raised.value.__cause__, PermissionError)
    assert path.read_bytes() == ORIGINAL and not tmp.exists()


@pytest.mark.parametrize("kind", KINDS)
def test_a_swap_refused_for_a_moment_is_retried_and_the_rewrite_lands(tmp_path, monkeypatch, kind):
    """Both rewriters swapped with one bare os.replace, where atomic_io's _replace retries a
    PermissionError for about 3 s (an antivirus scan or an indexer holding the file for a moment).
    In a console delete that failure came after Chroma had already lost the rows. Refused twice,
    then allowed: the rewrite lands, with its one .bak and no temp file left (review 0.36.x)."""
    path = tmp_path / "a_chunks.jsonl"
    path.write_bytes(ORIGINAL)
    real, calls = os.replace, []

    def held_for_a_moment(src, dst):
        calls.append(Path(dst).name)
        if len(calls) <= 2:
            _refuse(src, dst)
        real(src, dst)
    monkeypatch.setattr(os, "replace", held_for_a_moment)
    monkeypatch.setattr(atomic_io.time, "sleep", lambda s: None)

    assert _rewrite(kind, path, lambda r: r["doc_id"] == "r1", "a") == 1
    assert calls == [path.name] * 3
    assert path.read_bytes() == b"".join(LINES[i] for i in (0, 2, 3, 4, 5))
    assert len(list(tmp_path.glob("*.bak"))) == 1 and not list(tmp_path.glob("*.tmp"))


# ---- item 3: dedup_jsonl.py never rewrites a chunk JSONL in place ----------------------

DUPES = [{"doc_id": "a", "text": "café — first"}, {"doc_id": "b"}, {"doc_id": "a", "text": "second"},
         {"id": "c"}, {"text": "no id, so kept"}, {"id": "c"}]


def _dedup(monkeypatch, path):
    monkeypatch.setattr(sys, "argv", ["dedup_jsonl.py", str(path)])
    dedup_jsonl.main()


def test_dedup_jsonl_writes_the_bytes_it_wrote_before(tmp_path, monkeypatch, capsys):
    """A guard on the switch to atomic_open: the bytes of the atomic_write_text call it
    replaced (utf-8, "\\n" written as the platform's line ending) for a CRLF file with a
    blank line, an "id"-only record and a record with no id at all."""
    path = tmp_path / "lecture_chunks.jsonl"
    lines = [json.dumps(r, ensure_ascii=False) for r in DUPES]
    path.write_bytes(("\r\n".join(lines[:3]) + "\r\n\r\n" + "\r\n".join(lines[3:]) + "\r\n").encode("utf-8"))
    reference = tmp_path / "reference"
    atomic_io.atomic_write_text(reference, "\n".join(lines[i] for i in (0, 1, 3, 4)) + "\n")  # the old call
    _dedup(monkeypatch, path)
    assert path.read_bytes() == reference.read_bytes()
    assert "kept 4, removed 2 duplicate(s)" in capsys.readouterr().out
    assert not list(tmp_path.glob("*.tmp"))


def test_dedup_jsonl_never_rewrites_a_chunk_jsonl_in_place(tmp_path, monkeypatch):
    """REGRESSION (review 036, item 3): atomic_write_text rewrites its target in place (truncate,
    then write) when the replace is refused, as Windows does while another program holds the
    file open. Through atomic_open a refused replace raises, the JSONL stays byte-identical,
    and the deduped copy is kept at the temp path the error names."""
    path = tmp_path / "lecture_chunks.jsonl"
    original = b'{"doc_id": "a"}\r\n{"doc_id": "a"}\r\n{"doc_id": "b"}\r\n'
    path.write_bytes(original)
    monkeypatch.setattr(atomic_io.os, "replace", _refuse)
    monkeypatch.setattr(atomic_io.time, "sleep", lambda s: None)
    with pytest.raises(PermissionError) as raised:
        _dedup(monkeypatch, path)
    kept = atomic_io._tmp_path(path)
    assert path.read_bytes() == original
    assert f"the new content is kept at {kept}" in str(raised.value)
    assert kept.read_text(encoding="utf-8") == '{"doc_id": "a"}\n{"doc_id": "b"}\n'
