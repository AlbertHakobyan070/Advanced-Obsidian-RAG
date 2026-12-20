"""One guard for every writer of a chunk file: the console's jobs (manage_api),
main.py's ingest commands, and the loaders' `python -m` entry points.

WHY. Every loader opens its output with "w", and the md export and OCR Studio's
write_chunks replace their whole file. A run that writes a lane's canonical file
from a narrowed scope, or ANOTHER lane's file at all, truncates it: those rows
leave the sparse index (re-derived from the JSONLs) while they stay in the dense
one -- a silent dense/sparse drift from a job that reported success. A scoped md
parse also replaces the whole-vault parents sidecar with a partial one.

A run that finds nothing, or fails on a file an earlier run read, would lose rows the
same way: refuse_empty_output and keep_failed_rows are the last lines of the loaders'
atomic_open blocks (canvas needs only the first: a bad canvas stops its run). The PDF lane
adds keep_unread_pages, for a scan whose OCR is not there today. A folder the walk could
not list stops the run before it writes: refuse_unlisted.

Names are compared case-insensitively, and only AFTER the alias spellings are
refused: NTFS opens a file under spellings the by-name checks miss.

Stdlib only (src.index_ops is too); callers pass `cfg` (the console passes its
live CFG, main.py the config it just loaded).
"""
from __future__ import annotations

import contextlib
import fnmatch
import json
import logging
import re
import sys
import unicodedata
from bisect import bisect_right
from pathlib import Path

from src.index_ops import HYPE_SIDECAR

# Every chunk-writing lane's canonical chunk file: (the config key that names it,
# the loader's built-in default). One table, so every output guard agrees on which
# file names are protected. "markdown" is the whole-vault parse, chunks.jsonl.
LANE_CHUNK_FILES = {
    "pdf": ("pdf.output_file", "pdf_chunks.jsonl"),
    "notebooks": ("notebooks.output_file", "ipynb_chunks.jsonl"),
    "code": ("code.output_file", "code_chunks.jsonl"),
    "canvas": ("canvas.output_file", "canvas_chunks.jsonl"),
    "markdown": ("paths.chunks_file", "chunks.jsonl"),
}

# The config keys that narrow a lane as its flags do: exactly those its loader's from_config
# reads. Not here: what says which files a lane IS (only_book_folders, skip_books, extensions,
# the skip lists). Counting those would leave no way to write the canonical file at all.
LANE_SCOPE_KEYS = {
    "pdf": ("pdf.include_path", "pdf.exclude_path", "pdf.max_pages_per_pdf"),
    "code": ("code.include_path", "code.exclude_path"),
    "canvas": ("canvas.include_path",),
}

# One chunk file PER DOCUMENT, so no fixed name to put in the table above, but each is
# owned by one lane just the same: OCR Studio's ocrstudio_<slug>_<key>_chunks.jsonl and the
# canvas re-index's canvas_edit_<slug>_<key>_chunks.jsonl. Another lane pointed at one
# truncates it. Lowercase, matched against the lowercased name.
LANE_CHUNK_PATTERNS = {
    "ocrstudio": "ocrstudio_*_chunks.jsonl",
    "canvas": "canvas_edit_*_chunks.jsonl",
}

PARENTS_FILE = ("retrieval.parents_file", "parents_md.jsonl")


def sidecar_names(cfg) -> set[str]:
    """The lowercased names of the parents and HyPE sidecars: whole-vault stores that a
    delete and a relocate rewrite, so no lane's output and no report may take them."""
    return {Path(cfg.get(PARENTS_FILE[0]) or PARENTS_FILE[1]).name.lower(), HYPE_SIDECAR.lower()}


def refuse_alias(p: str) -> None:
    """Refuse the NTFS alias spellings of a path.

    The console refuses drives and `..` before this; an absolute CLI path is
    legitimate, so one leading drive or UNC share (//server/share, which the
    console's resolve()d paths carry for a data folder on a network or mapped
    drive) and then one leading "/" are dropped first.
    """
    p = p.replace("\\", "/")
    tail = re.sub(r"^(?:[A-Za-z]:|//[^/]+/[^/]+(?=/))", "", p)
    tail = tail[1:] if tail.startswith("/") else tail
    # Windows opens a file under other spellings than the name the lane guards
    # compare: it drops a segment's trailing dots and spaces ("chunks.jsonl." and
    # "chunks.jsonl " are chunks.jsonl, "data./" is data/) and reads "x::$DATA" as x
    # itself. An empty segment ("data//x") makes the tail rooted, and DATA_DIR / "/x"
    # is the drive root.
    if ":" in tail or any(not s or s.endswith((".", " ")) for s in tail.split("/")):
        raise ValueError(f"path must name its file plainly (no ':', no empty "
                         f"segment, no segment ending in '.' or a space): {p!r}")


def refuse_scoped_canonical(cfg, lane: str, out, scoped: bool) -> None:
    """A run narrowed to one folder, file or page range must not write `lane`'s
    canonical file (`out` None = the loader's own default, which IS that file).

    The canonical name is the one the loader would pick itself (config's output
    file, else its built-in default). A filter set in config.yaml narrows the run
    as its flag does, so it counts too (LANE_SCOPE_KEYS).
    """
    key, default = LANE_CHUNK_FILES[lane]
    canonical = Path(cfg.get(key) or default).name
    by_config = [k for k in LANE_SCOPE_KEYS.get(lane, ()) if cfg.get(k)]
    if (scoped or by_config) and (out is None or Path(out).name.lower() == canonical.lower()):
        raise ValueError(
            f"a scoped {lane} run must not write "
            f"{canonical} — the loader truncates its output, so everything "
            f"outside this scope would drop out of the sparse index while "
            f"staying in the dense one, and out of this lane's only chunk "
            f"file. Give this run its own output file (name it *_chunks.jsonl "
            f"so the sparse rebuild picks it up)."
            + (f" config.yaml narrows this lane: {', '.join(by_config)}." if by_config else ""))


def refuse_other_lanes_file(cfg, out: str | None, lane: str) -> None:
    """Refuse an --output that is ANOTHER lane's canonical chunk file.

    Every loader opens its output with "w", so a run pointed at a different
    lane's file (or at chunks.jsonl) replaces that lane's rows with its own: they
    drop out of the sparse index, which is re-derived from the JSONLs, while they
    stay in the dense one. This holds for a whole-lane run as much as a scoped
    one. `lane`'s OWN file is the caller's business (a whole-lane run may write
    it; a scoped run is refused by refuse_scoped_canonical). A `lane` outside the
    table (OCR Studio) makes every lane "other". Names are compared
    case-insensitively because NTFS is, and against the file each lane would
    write itself (config's output file, else the built-in default) or, for the
    per-document files, the pattern its lane names them by (LANE_CHUNK_PATTERNS).
    The parents and HyPE sidecars (sidecar_names) are no lane's to write either, nor is
    the route pointer sidecar (kept out of sidecar_names: delete and relocate never
    rewrite it).
    """
    if out is None:
        return
    name = Path(out).name.lower()
    if name in sidecar_names(cfg):
        raise ValueError(
            f"{Path(out).name} is the parents or HyPE sidecar, and the loader truncates its "
            f"output: this {lane} run would replace that store with chunk rows. Give this run "
            f"its own output file (name it *_chunks.jsonl so the sparse rebuild picks it up).")
    if name == Path(cfg.get("retrieval.route.pointers_file") or "route_pointers.json").name.lower():
        raise ValueError(
            f"{Path(out).name} is the route pointer sidecar (retrieval.route.pointers_file), and "
            f"the loader truncates its output: this {lane} run would replace it with chunk rows. "
            f"Give this run its own output file (name it *_chunks.jsonl so the sparse rebuild "
            f"picks it up).")
    owners = sorted({other for other, (key, default) in LANE_CHUNK_FILES.items()
                     if other != lane
                     and Path(cfg.get(key) or default).name.lower() == name}
                    | {other for other, pattern in LANE_CHUNK_PATTERNS.items()
                       if other != lane and fnmatch.fnmatchcase(name, pattern)})
    if owners:
        raise ValueError(
            f"{Path(out).name} is the chunk file of the {' and '.join(owners)} lane, "
            f"and the loader truncates its output: this {lane} run would wipe that "
            f"lane's rows out of the sparse index while they stay in the dense one. "
            f"Give this run its own output file (name it *_chunks.jsonl so the "
            f"sparse rebuild picks it up).")


def refuse_scoped_parents(cfg, parents_out, scoped: bool) -> None:
    """A scoped md parse writes a PARTIAL parents sidecar, which replaces the
    whole-vault one."""
    if (scoped and parents_out
            and Path(parents_out).name.lower()
            == Path(cfg.get(PARENTS_FILE[0]) or PARENTS_FILE[1]).name.lower()):
        raise ValueError("a scoped md parse writes a partial parents sidecar, "
                         "which replaces the whole-vault one: pass --parents-out ''")


def refuse_parents_out_clash(cfg, parents_out, out) -> None:
    """The md export opens --parents-out with "w" too: it must not be any lane's chunk
    file (this run's own -o included), a *_chunks.jsonl (the sparse union would read
    parent rows as chunks) or the HyPE sidecar."""
    name = Path(parents_out).name.lower()
    taken = {Path(cfg.get(key) or default).name.lower() for key, default in LANE_CHUNK_FILES.values()}
    taken |= {HYPE_SIDECAR.lower()} | ({Path(out).name.lower()} if out is not None else set())
    if name in taken or name.endswith("_chunks.jsonl"):
        raise ValueError(
            f"--parents-out {Path(parents_out).name} would overwrite a chunk file or the HyPE "
            f"sidecar, or join the sparse union: name it {PARENTS_FILE[1]} (a whole-vault "
            f"run) or pass --parents-out ''")


# ---- the last lines of a writer's atomic_open block: the old file is still whole there, and an
# error deletes the temp file and leaves it so ------------------------------------------------

class EmptyOutput(ValueError):
    """A run that produced no rows would have emptied a chunk file that holds some."""


class UnlistedFolder(EmptyOutput):
    """The same loss in part: the walk could not list a folder the chunk file holds rows from."""


def _source_key(source_file) -> str:
    """One spelling per vault path: stored rows carry '/' or '\\', NFC or NFD, by the lane
    and the machine that wrote them, and the letter case the path had then (versioning's
    norm_key folds the same). Two files that differ in case alone keep both's rows."""
    return unicodedata.normalize("NFC", str(source_file)).replace("\\", "/").lower()


def keep_failed_rows(out_f, path, failed, written_ids) -> int:
    """Copy the rows of the sources that FAILED in this run from the old chunk file at `path` into
    its replacement `out_f` (text mode). Returns how many. A file that cannot be read today is
    no reason to lose what an earlier run read from it.

    `failed`: the vault-relative paths the loader could not read; `written_ids`: the ids this run
    wrote, never written twice. A kept row is marked `"kept": true` beside doc_id (never in its
    metadata, so no index sees it): its text is from an earlier run, and versioning's
    record_append must not record the file's present bytes as the ones indexed. The md parents
    sidecar goes through here too: its records carry source_file and parent_id at the top."""
    if not failed:
        return 0
    kept = 0
    for _key, rec in _old_rows(path, {_source_key(f) for f in failed}.__contains__):
        if rec.get("doc_id", rec.get("parent_id")) not in written_ids:
            _keep(out_f, rec)
            kept += 1
    return kept


def _old_rows(path, wanted):
    """(source key, row) for each row of the old chunk file, if there is one, whose source key
    wanted() is true for."""
    path = Path(path)
    if not path.exists():
        return
    with open(path, "rb") as old:           # bytes: lines end at b"\n" only, never at U+2028
        for n, raw in enumerate(old, 1):
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
                key = _source_key((rec.get("metadata") or rec).get("source_file") or "")
            except (ValueError, AttributeError) as e:       # not JSON, or not the object a row is
                raise ValueError(f"{path}: line {n} is damaged ({e}), and this run could not read every "
                                 f"file it found, so rows must be kept from there. Nothing was replaced: "
                                 f"repair that line or fix the files, then run again.") from e
            if wanted(key):
                yield key, rec


def _keep(out_f, rec) -> None:
    out_f.write(json.dumps({**rec, "kept": True}, ensure_ascii=False) + "\n")


def _page_span(rec) -> tuple[int, int] | None:
    meta = rec.get("metadata") or {}
    first, last = meta.get("page_start"), meta.get("page_end")
    if not isinstance(first, int):
        return None
    return first, last if isinstance(last, int) else first


def keep_unread_pages(out_f, path, unread, written_ids) -> dict[str, list]:
    """keep_failed_rows for PDFs that were read in part: copy the old rows of the pages this run
    could not read. Returns {source_file: [(first page, last page) or None, one per row kept]}.

    `unread`: source_file -> ({doc_id: page} of the rows this run made from it, the pages it could
    not read: anything `in` answers for). One page never ends up with two versions of its text: a
    row that touches a page this run made rows from is not kept, nor one without a page number. A
    PDF this run made no row from at all keeps every row, as a failed file does.

    An edited PDF can have the same page under another number. Rows that came out the same (same
    id) show how far it moved, and the rows behind them are taken to have moved as far, up to the
    next such row: that decides which unread page a row belongs to, and becomes its page number."""
    if not unread:
        return {}
    wanted = {_source_key(s): v for s, v in unread.items()}
    old: dict[str, list] = {}
    for key, rec in _old_rows(path, wanted.__contains__):
        old.setdefault(key, []).append((_page_span(rec), rec))
    kept: dict[str, list] = {}
    for key, rows in old.items():
        now, missed = wanted[key]
        read = set(now.values())
        same = sorted((span[0], now[rec["doc_id"]]) for span, rec in rows if span and rec.get("doc_id") in now)
        for span, rec in rows:
            if rec.get("doc_id") in written_ids:
                continue
            if read:
                if span is None:
                    continue
                was, is_now = same[max(0, bisect_right(same, (span[0], sys.maxsize)) - 1)] if same else (0, 0)
                span = span[0] + is_now - was, span[1] + is_now - was
                pages = range(span[0], span[1] + 1)
                if not read.isdisjoint(pages) or not any(p in missed for p in pages):
                    continue
                rec = {**rec, "metadata": {**rec["metadata"], "page_start": span[0], "page_end": span[1]}}
            _keep(out_f, rec)
            kept.setdefault(rec["metadata"]["source_file"], []).append(span)
    return kept


def refuse_unlisted(path, vault, errors) -> None:
    """Raise UnlistedFolder when the chunk file at `path`, about to be replaced, holds rows of files
    in a folder the walk of `vault` could not list: they would drop out as if deleted. `errors`:
    the OSErrors os.walk gave. A folder without such rows costs nothing, so it is only warned about
    (a vault at the root of a drive always has one). Nor is the vault root itself refused here: no
    file is found then, which refuse_empty_output answers."""
    folders = {}
    for e in errors:
        rel = Path(e.filename).relative_to(vault).as_posix()
        if rel != ".":
            folders[_source_key(rel) + "/"] = f"{e.filename} ({e.strerror})"
    if not folders:
        return
    hit = {f for key, _rec in _old_rows(path, lambda k: k.startswith(tuple(folders)))
           for f in folders if key.startswith(f)}
    if hit:
        raise UnlistedFolder(
            f"cannot list {'; '.join(folders[f] for f in sorted(hit))}, and {path} holds rows of files in "
            f"there, which this run would have dropped: it was left as it is. Make the folder readable (is "
            f"its drive or link there?) and run again. If its documents really are to go, delete them in "
            f"the console (POST /api/documents/delete) and add the folder's name to parser.skip_dirs.")
    logging.getLogger(__name__).warning("cannot list %s: whatever is in there was not ingested.",
                                        "; ".join(folders.values()))


def refuse_empty_output(path, rows: int) -> None:
    """Raise EmptyOutput when this run wrote no rows and the chunk file it would replace holds some."""
    path = Path(path)
    if rows or not path.exists():
        return
    with open(path, "rb") as old:
        if not any(line.strip() for line in old):
            return
    raise EmptyOutput(
        f"this run produced no rows, and {path} holds some: it was left as it is. Emptying it would "
        f"drop them from the sparse index at its next rebuild and leave them in the dense one. Is the "
        f"vault (and its drive) there, and do the run's filters match any file? If these documents "
        f"really are gone, delete them in the console (POST /api/documents/delete), which removes "
        f"them from every store.")


@contextlib.contextmanager
def exit_if_empty():
    """For a loader run by itself (`python -m src.ingestion.<loader>`): EmptyOutput as its message
    and exit 3, what main.py's _ingest_vault makes of it, instead of a traceback."""
    try:
        yield
    except EmptyOutput as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(3) from e


def check_output(cfg, lane: str, out, *, scoped: bool, parents_out=None) -> None:
    """Every refusal that applies to one run's outputs. Raises ValueError."""
    if out is not None:
        refuse_alias(str(out))
    if lane in LANE_CHUNK_FILES:
        refuse_scoped_canonical(cfg, lane, out, scoped)
    refuse_other_lanes_file(cfg, out, lane)
    if parents_out:
        refuse_alias(str(parents_out))
        refuse_parents_out_clash(cfg, parents_out, out)
    refuse_scoped_parents(cfg, parents_out, scoped)


def exit_if_refused(cfg, lane: str, out, *, scoped: bool, parents_out=None,
                    note: str = "") -> None:
    """The one entry point for every CLI caller: check_output, and on a refusal
    print `ERROR: <message>` (then `note`, when given) to stderr and exit 2."""
    try:
        check_output(cfg, lane, out, scoped=scoped, parents_out=parents_out)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        if note:
            print(note, file=sys.stderr)
        raise SystemExit(2) from e
