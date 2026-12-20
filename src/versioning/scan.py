"""Scan: which indexed documents changed since indexing (a job: main.py versions scan).

Every vault file in scope gets one state against the indexed sources (every chunk JSONL)
and the records (state.json):
  unchanged  a record, and (size, mtime_ns) equal it, or the bytes hash equal (the record's
             size and mtime are then refreshed)
  modified   a record, and the sha256 differs
  unknown    indexed with no record; touched_since_ingest when its mtime is later than every
             JSONL holding its rows (can under-report, never over-report)
  new        on disk, not indexed; not listed under parser.skip_roots, which no ingest lane
             reads, unless the scope names a folder
  missing    indexed (or recorded), not on disk
  moved      missing, and a new file holds the bytes of its record (moved_to; the fix is
             main.py relocate)
A file is hashed only when its (size, mtime_ns) differs from its record, or when its size
equals a missing record's (the moved check).
"""
from __future__ import annotations

import json
import os
import posixpath
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path, PurePosixPath

from src.index_ops import chunk_jsonls
from src.versioning.state import (
    VersioningError, iso, iso_or_none, load_state, locked_state, norm_key, recorded, require_enabled,
    settings, versions_dir)

SNAPSHOT_VERSION = 1
# The console's tree skips (manage_api._TREE_SKIP) but _ingested, which holds what the inbox
# indexed (the alias below), and with every dot-name skipped as the tree does.
TREE_SKIP = frozenset({"node_modules", "_Backups"})
# Each lane's vault fallback chain, as its loader's from_config / main.py reads it.
_VAULT_KEYS = {"md": ("parser", "pdf"), "pdf": ("pdf", "parser"),
               "canvas": ("canvas", "code", "notebooks", "pdf", "parser"),
               "code": ("code", "notebooks", "pdf", "parser"),
               "ipynb": ("notebooks", "pdf", "parser")}
_LANE_OF_TYPE = {"note": "md", "daily_note": "md", "canvas": "canvas", "code": "code", "pdf": "pdf",
                 "ipynb": "ipynb", "py": "ipynb", "r": "ipynb", "rmd": "ipynb"}
STATES = ("unchanged", "modified", "unknown", "new", "missing", "moved")


def vault_root(cfg) -> Path:
    """The one vault every lane reads. Versioning maps a source_file to one file, so lanes
    configured onto different vaults are refused, naming the keys."""
    roots = {}
    for lane, keys in _VAULT_KEYS.items():
        v = next((cfg.get(f"{k}.vault_path") for k in keys if cfg.get(f"{k}.vault_path")), None)
        if v is None:
            raise VersioningError("parser.vault_path is not set: there is no vault to version")
        roots[lane] = Path(v)
    if len({os.path.normcase(os.path.abspath(p)) for p in roots.values()}) > 1:
        raise VersioningError("versioning needs every lane on one vault, but the lanes' vault_path keys "
                              "differ: " + ", ".join(f"{k} {p}" for k, p in roots.items()))
    if not roots["md"].is_dir():
        raise VersioningError(f"parser.vault_path {roots['md']} is not a folder")
    return roots["md"]


def lane_exts(cfg) -> dict[str, set[str]]:
    """The extensions each ingest lane reads (its loader built from config)."""
    from src.ingestion.code_loader import CodeLoader
    from src.ingestion.ipynb_loader import NotebookLoader
    return {"md": {".md"}, "canvas": {".canvas"}, "pdf": {".pdf"},
            "ipynb": {e.lower() for e in NotebookLoader.from_config(cfg).exts},
            "code": {e.lower() for e in CodeLoader.from_config(cfg).exts}}


def lane_of(file_type, name, exts: dict) -> str:
    """An indexed row's lane by its file_type; a file with none (not indexed) by extension."""
    if file_type in _LANE_OF_TYPE:
        return _LANE_OF_TYPE[file_type]
    ext = PurePosixPath(str(name).replace("\\", "/")).suffix.lower()
    for lane in ("md", "canvas", "pdf", "ipynb", "code"):
        if ext in exts[lane]:
            return lane
    return "pdf"        # any other indexed type came through the PDF lane (OCR Studio images)


def _posix(sf) -> str:
    return str(sf).replace("\\", "/").lstrip("/")


def _alias(key: str) -> str | None:
    """The inbox alias the Vault tab honours (manage_api._file_row): Inbox/_ingested/x.pdf on
    disk is what was indexed as Inbox/x.pdf (the PDF lane archives after indexing)."""
    return key.replace("/_ingested/", "/") if "/_ingested/" in key else None


def _inside(vault: Path, p: Path) -> bool:
    """Whether `p` lies in the vault, by lexically normalised absolute paths. Never resolve(): a
    vault may hold a junction or symlink to another drive, and what is under it is the vault's.
    The separator keeps <vault>2/x.md out, whose path string starts with the vault's."""
    root = os.path.normcase(os.path.normpath(os.path.abspath(vault)))
    q = os.path.normcase(os.path.normpath(os.path.abspath(p)))
    return q == root or q.startswith(root.rstrip(os.sep) + os.sep)


def inside_vault(vault: Path, source_file) -> bool:
    """Whether a source_file names a path in the vault: not a drive path (C:/x), and no .. that
    climbs out of it."""
    return _inside(vault, vault / _posix(source_file))


def resolve_file(vault: Path, source_file) -> Path | None:
    """The vault file a source_file names: itself, else its _ingested/ twin; None if neither. None
    as well for a path outside the vault, whether or not a file is there, decided before the disk
    is asked: POST /api/versions/plan is a read-tier route agents call unprompted, and its answers
    for an existing and a missing file outside the vault probed the disk."""
    rel = _posix(source_file)
    p = vault / rel
    if _inside(vault, p) and p.is_file():
        return p
    head, name = posixpath.split(rel)
    q = vault / head / "_ingested" / name
    return q if _inside(vault, q) and q.is_file() else None


def indexed_sources(cfg) -> dict[str, dict]:
    """Norm key -> {source_file, file_type, chunks, jsonls {name: rows}, jsonl_mtime_ns}, by
    streaming every chunk JSONL (index_ops.chunk_jsonls)."""
    from src.embeddings.embedder import iter_jsonl_records
    out: dict[str, dict] = {}
    for f in chunk_jsonls(cfg):
        mt = f.stat().st_mtime_ns
        for rec in iter_jsonl_records(f):
            m = (rec.get("metadata") or {}) if isinstance(rec, dict) else {}
            sf = str(m.get("source_file") or "")
            if not sf:
                continue
            d = out.setdefault(norm_key(sf), {"source_file": sf, "file_type": m.get("file_type"), "chunks": 0,
                                              "jsonls": {}, "jsonl_mtime_ns": 0})
            d["chunks"] += 1
            d["jsonls"][f.name] = d["jsonls"].get(f.name, 0) + 1
            d["jsonl_mtime_ns"] = max(d["jsonl_mtime_ns"], mt)
    return out


def _walk(vault: Path, rel_root: str, exts: set[str], skip: set[str]):
    """(vault-relative posix path, size, mtime_ns) of every file with one of `exts` under
    rel_root, pruning `skip` and dot-names as the walk goes."""
    stack = [vault / rel_root if rel_root else vault]
    while stack:
        with os.scandir(stack.pop()) as it:
            for e in it:
                if e.name.startswith("."):
                    continue
                if e.is_dir(follow_symlinks=False):
                    if e.name not in skip:
                        stack.append(Path(e.path))
                elif e.is_file() and os.path.splitext(e.name)[1].lower() in exts:
                    st = e.stat()
                    yield Path(e.path).relative_to(vault).as_posix(), st.st_size, st.st_mtime_ns


def scope_folders(scope: str, s: dict) -> list[str]:
    """[] = the whole vault; else the vault-relative folders a scan covers."""
    if scope == "all":
        return []
    out = []
    for f in (s["scopes"] if scope == "monitored" else [scope]):
        rel = str(f).replace("\\", "/").strip().strip("/")
        if not rel or ".." in rel.split("/") or re.match(r"^[A-Za-z]:", rel):
            raise VersioningError(f"scope {f!r} must be all, monitored or a vault-relative folder")
        out.append(rel)
    return out


def sha256_of(path: Path) -> str:
    from src.knowledge_map.staged import sha256_of as _sha
    return _sha(path)


def _indexed_block(rec) -> dict | None:
    if not recorded(rec):
        return None
    return {k: rec.get(k) for k in ("size", "mtime_ns", "sha256", "indexed_at", "basis")}


def reconcile(e: dict, rec: dict | None) -> dict:
    """A snapshot row as it stands now. A snapshot is never rewritten, so a record written after
    it for the very bytes it saw (same size and mtime: an update, an adopt, an append since then)
    makes a modified or unknown row unchanged, and its indexed block that record's."""
    if (e["state"] in ("modified", "unknown", "unchanged") and recorded(rec) and e["size"] is not None
            and (rec["size"], rec["mtime_ns"]) == (e["size"], e["mtime_ns"])):
        return {**e, "state": "unchanged", "indexed": _indexed_block(rec)}
    return e


def live_files(snap: dict, recs: dict) -> dict:
    """A snapshot's files, each reconciled with the records as they stand now."""
    return {k: reconcile(e, recs.get(k)) for k, e in snap["files"].items()}


def tally(files: dict) -> tuple[dict, dict]:
    """(counts per state, counts per state in each top folder; root files under "(root)")."""
    by_folder: dict[str, Counter] = {}
    for e in files.values():
        top = e["path"].split("/", 1)[0] if "/" in e["path"] else "(root)"
        by_folder.setdefault(top, Counter())[e["state"]] += 1
    return dict(Counter(e["state"] for e in files.values())), {f: dict(c) for f, c in sorted(by_folder.items())}


def maps_outdated(cfg, vault: Path) -> list[dict]:
    """Staged knowledge maps whose source PDF's bytes are no longer the ones mapped."""
    if not cfg.get("knowledge_map.staging_dir"):
        return []
    from src.knowledge_map import staged
    out = []
    for m in staged.list_maps(cfg.path("knowledge_map.staging_dir")):
        src = resolve_file(vault, m["source_file"]) if m["source_file"] else None   # an archived inbox PDF too
        cur = staged.sha256_of(src) if src else None
        if cur != m["sha256"]:
            out.append({"path": m["path"], "label": m["label"], "source_file": m["source_file"],
                        "sha256": m["sha256"], "current_sha256": cur})
    return out


def scans_dir(cfg) -> Path:
    return versions_dir(cfg) / "scans"


def scan(cfg, scope: str = "all", indexed_only: bool = False, label: str | None = None) -> tuple[str, dict]:
    """Write one snapshot and return (file name, snapshot). Prunes beyond keep_scans."""
    s = require_enabled(cfg)
    vault = vault_root(cfg)
    folders = scope_folders(scope, s)
    for f in folders:
        if not (vault / f).is_dir():
            raise VersioningError(f"scope {f!r} is not a folder in the vault {vault}")
    prefixes = [norm_key(f) for f in folders]

    def in_scope(k: str) -> bool:
        return not prefixes or any(k == p or k.startswith(p + "/") for p in prefixes)

    exts = lane_exts(cfg)
    skip = set(TREE_SKIP) | set(cfg.get("parser.skip_dirs") or [])
    indexed = {k: v for k, v in indexed_sources(cfg).items() if in_scope(k)}
    # A record under a key its own source_file no longer has (a casefold() key, from before
    # norm_key lower-cased) belongs to no current name: shown, it read as the file "recorded once,
    # no longer indexed" beside the same file's own row, for good. It stays in state.json.
    records = {k: r for k, r in load_state(cfg)["files"].items()
               if recorded(r) and in_scope(k) and norm_key(r["source_file"]) == k}
    known = indexed.keys() | records.keys()
    # Files whose names have one key (NFC and NFD names on NTFS, case on a case-sensitive disk)
    # are distinct to the disk but one document here. One overwrote the other in `disk`, so the
    # scan showed one; now the row names them all (twins, never updatable) and describes the one
    # spelled as indexed or recorded.
    spelled = {k: _posix((indexed.get(k) or records[k])["source_file"]) for k in known}
    disk: dict[str, tuple] = {}
    twins: dict[str, set] = {}
    for root in folders or [""]:
        for rel, size, mt in _walk(vault, root, set().union(*exts.values()), skip):
            k = norm_key(rel)
            if k in disk and disk[k][0] != rel:
                twins.setdefault(k, {disk[k][0]}).add(rel)
                if rel != spelled.get(k):
                    continue
            disk[k] = (rel, size, mt)

    at = {k: v for k, v in disk.items() if k in known}            # known key -> where it is on disk
    new = {k: v for k, v in disk.items() if k not in known}
    for dk in list(new):
        a = _alias(dk)
        if a in known and a not in at:
            at[a] = new.pop(dk)
            if dk in twins:
                twins[a] = twins.pop(dk)
    for k in known - at.keys():         # not walked (another extension, a skipped folder): look directly
        p = resolve_file(vault, (indexed.get(k) or records[k])["source_file"])
        if p is not None:
            st = p.stat()
            at[k] = (p.relative_to(vault).as_posix(), st.st_size, st.st_mtime_ns)

    files, refresh, missing = {}, [], []
    for k in sorted(known):
        idx, rec = indexed.get(k), records.get(k)
        sf = (idx or rec)["source_file"]
        e = {"source_file": sf,
             "lane": lane_of(idx["file_type"], sf, exts) if idx else (rec.get("lane") or lane_of(None, sf, exts)),
             "chunks": idx["chunks"] if idx else 0, "indexed": _indexed_block(rec)}
        if k not in at:
            e.update(path=_posix(sf), state="missing", size=None, mtime_ns=None)
            missing += [k] if rec else []
        else:
            rel, size, mt = at[k]
            e.update(path=rel, size=size, mtime_ns=mt)
            if idx is None:
                e["state"] = "new"                     # recorded once, no longer indexed
            elif rec is None:
                e["state"] = "unknown"
                e["touched_since_ingest"] = mt > idx["jsonl_mtime_ns"]
            elif (size, mt) == (rec.get("size"), rec.get("mtime_ns")):
                e["state"] = "unchanged"
            elif sha256_of(vault / rel) == rec.get("sha256"):
                e["state"] = "unchanged"
                refresh.append((k, size, mt, rec["sha256"]))
            else:
                e["state"] = "modified"
        files[k] = e
    def roots(key):
        return set() if folders else {str(r).lower() for r in (cfg.get(key) or [])}
    skip_roots = roots("parser.skip_roots")                 # code.skip_roots, when set, replaces it there
    code_roots = skip_roots if cfg.get("code.skip_roots") is None else roots("code.skip_roots")
    for dk, (rel, size, mt) in new.items():
        lane = lane_of(None, rel, exts)
        if "/" in rel and rel.split("/", 1)[0].lower() in (code_roots if lane == "code" else skip_roots):
            continue                    # only the row: a moved file is still looked for there (below)
        files[dk] = {"source_file": rel, "lane": lane, "chunks": 0, "indexed": None,
                     "path": rel, "state": "new", "size": size, "mtime_ns": mt}
    by_size: dict[int, list[str]] = {}
    for rel, size, _mt in new.values():
        by_size.setdefault(size, []).append(rel)
    hashed: dict[str, str] = {}
    for k in missing:
        rec = records[k]
        for rel in by_size.get(rec.get("size"), []):
            if rel not in hashed:
                hashed[rel] = sha256_of(vault / rel)
            if hashed[rel] == rec.get("sha256"):
                files[k].update(state="moved", moved_to=rel)
                break
    for k, paths in twins.items():
        if k in files:                  # not one of a skipped folder: it has no row
            files[k]["twins"] = sorted(paths)
    if indexed_only:
        files = {k: e for k, e in files.items() if e["state"] != "new"}

    counts, by_folder = tally(files)
    now = time.time_ns()
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", label or "").strip("-.")[:40]
    name = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now / 1e9)) + (f"-{slug}" if slug else "") + ".json"
    snap = {"version": SNAPSHOT_VERSION, "created": iso(now), "label": label, "scope": scope,
            "indexed_only": bool(indexed_only), "vault": str(vault),
            "counts": counts, "by_folder": by_folder, "files": files, "maps_outdated": maps_outdated(cfg, vault)}
    d = scans_dir(cfg)
    if (d / name).exists():
        raise VersioningError(f"{d / name} exists: two scans inside one second. Retry in a second")
    from src.ocr_studio.pages import atomic_write
    atomic_write(d / name, json.dumps(snap, ensure_ascii=False).encode("utf-8"))
    for old in scan_names(cfg)[s["keep_scans"]:]:
        (d / old).unlink()
    if refresh:                         # same bytes, new (size, mtime): the record follows the file
        with locked_state(cfg) as st:
            for k, size, mt, sha in refresh:
                rec = st["files"].get(k)
                if rec and rec.get("sha256") == sha:
                    rec.update(size=size, mtime_ns=mt)
    return name, snap


# ---- reading snapshots back (cached by name and mtime: they can be megabytes) -----------

def scan_names(cfg) -> list[str]:
    """Snapshot file names, newest first."""
    d = scans_dir(cfg)
    return sorted((p.name for p in d.glob("*.json")), reverse=True) if d.is_dir() else []


@lru_cache(maxsize=4)
def _read(path: str, mtime_ns: int) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


_HEAD = ("created", "label", "scope", "indexed_only", "counts", "by_folder")


@lru_cache(maxsize=256)
def _head(path: str, mtime_ns: int) -> dict:
    snap = _read(path, mtime_ns)
    return {"file": Path(path).name, **{k: snap.get(k) for k in _HEAD}}


def load_scan(cfg, name: str | None = "latest") -> tuple[str, dict] | None:
    """(name, snapshot) of `name` or the newest; None when there is no snapshot yet. The dict
    is shared by the cache: read it, never change it. A name that is not a snapshot here
    raises FileNotFoundError."""
    names = scan_names(cfg)
    if name in (None, "", "latest"):
        if not names:
            return None
        name = names[0]
    elif name not in names:
        raise FileNotFoundError(f"no scan snapshot {name!r} in {scans_dir(cfg)}")
    p = scans_dir(cfg) / name
    return name, _read(str(p), p.stat().st_mtime_ns)


def scan_heads(cfg) -> list[dict]:
    """{file, created, label, scope, indexed_only, counts, by_folder} per snapshot, newest first."""
    d = scans_dir(cfg)
    return [_head(str(d / n), (d / n).stat().st_mtime_ns) for n in scan_names(cfg)]


# ---- the console's views -------------------------------------------------------------------

def status(cfg) -> dict:
    """GET /api/versions/status: the settings, the newest scan and the snapshot list. Works off."""
    s = settings(cfg)
    heads = scan_heads(cfg)
    got = load_scan(cfg) if heads else None
    last = None
    if got is not None:
        counts, by_folder = tally(live_files(got[1], load_state(cfg)["files"]))
        last = {**heads[0], "counts": counts, "by_folder": by_folder}
    return {**s, "last_scan": last,
            "scans": [{k: h[k] for k in ("file", "created", "label", "counts")} for h in heads],
            "maps_outdated": got[1].get("maps_outdated", []) if got else []}


def twins_why(paths) -> str:
    """Why files whose names have one norm key are not updated (a scan row and a plan alike)."""
    return (f"{' and '.join(paths)} are distinct files versioning cannot tell apart (its key ignores case "
            f"and Unicode normalization): rename one of them, then update")


def row_why_not(e: dict) -> str | None:
    """Why a snapshot row cannot be updated as it stands (plan's refusals, without a re-parse)."""
    if e.get("twins"):
        return twins_why(e["twins"])
    state = e["state"]
    if state == "unchanged":
        return "unchanged"
    if state == "new":
        return "new: not indexed (ingest it first)"
    if state == "missing":
        return "not on disk"
    if state == "moved":
        return f"moved to {e.get('moved_to')}: main.py relocate moves an indexed file"
    if e["lane"] == "pdf":
        return "pdf: detect-only in this release (a page-range ingest cannot be reproduced)"
    if state == "unknown":
        return "unknown: indexed with no record; adopt it, or update with allow_unknown"
    return None


def changes(cfg, scan: str = "latest", state: str = "changed", path: str = "") -> dict:
    """GET /api/versions/changes: one snapshot's rows in `state` (changed = all but unchanged)
    under the folder prefix `path`, with each document's current keep number and history."""
    require_enabled(cfg)
    if state != "changed" and state not in STATES:
        raise VersioningError(f"state must be changed or one of {', '.join(STATES)}, got {state!r}")
    got = load_scan(cfg, scan)
    if got is None:
        return {"scan": None, "counts": {}, "rows": []}
    name, snap = got
    pre = norm_key(path).rstrip("/") if path else ""
    recs = load_state(cfg)["files"]
    files = live_files(snap, recs)
    rows = []
    for k, e in files.items():
        changed = e["state"] != "unchanged" or bool(e.get("twins"))    # twins show, to be renamed apart
        if (not changed) if state == "changed" else (e["state"] != state):
            continue
        p = norm_key(e["path"])
        if pre and p != pre and not p.startswith(pre + "/"):
            continue
        rec, ix, why = recs.get(k) or {}, e["indexed"], row_why_not(e)
        rows.append({"source_file": e["source_file"], "path": e["path"], "state": e["state"],
                     "current": None if e["size"] is None else {"size": e["size"], "mtime": iso_or_none(e["mtime_ns"])},
                     "indexed": None if ix is None else {"size": ix["size"], "mtime": iso_or_none(ix["mtime_ns"]),
                                                         "sha256": ix["sha256"], "indexed_at": ix["indexed_at"],
                                                         "basis": ix["basis"]},
                     "touched_since_ingest": bool(e.get("touched_since_ingest")), "moved_to": e.get("moved_to"),
                     "lane": e["lane"], "chunks": e["chunks"], "keep_history": rec.get("keep_history"),
                     "history": len(rec.get("history") or []), "updatable": why is None, "why_not": why})
    rows.sort(key=lambda r: r["path"].casefold())
    return {"scan": name, "counts": tally(files)[0], "rows": rows}


def compare(cfg, a: str, b: str) -> dict:
    """GET /api/versions/compare: the files whose state, size or mtime differ between two snapshots."""
    require_enabled(cfg)
    ga, gb = load_scan(cfg, a), load_scan(cfg, b)
    if ga is None or gb is None:
        raise FileNotFoundError("no scan snapshot yet: run a scan first")
    fa, fb = ga[1]["files"], gb[1]["files"]

    def brief(e):
        return None if e is None else {"state": e["state"], "size": e["size"], "mtime": iso_or_none(e["mtime_ns"])}

    rows = []
    for k in sorted(fa.keys() | fb.keys()):
        x, y = brief(fa.get(k)), brief(fb.get(k))
        if x != y:
            rows.append({"source_file": (fb.get(k) or fa.get(k))["source_file"], "a": x, "b": y})
    counts = {"only_a": sum(r["b"] is None for r in rows), "only_b": sum(r["a"] is None for r in rows)}
    counts["changed"] = len(rows) - counts["only_a"] - counts["only_b"]
    return {"a": ga[0], "b": gb[0], "counts": counts, "rows": rows}


def payload_view(cfg) -> tuple[dict, dict] | None:
    """(the newest snapshot's files, state.json's records), for the version block the Vault tab
    tree and the Documents rows gain; None when versioning is off (nothing else is read)."""
    if not cfg.get("versioning.enabled", False):
        return None
    require_enabled(cfg)                # on: the whole block must be valid
    got, recs = load_scan(cfg), load_state(cfg)["files"]
    return (live_files(got[1], recs) if got else {}), recs
