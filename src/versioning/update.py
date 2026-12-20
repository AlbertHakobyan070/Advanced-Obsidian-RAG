"""Adopt, plan, update, keep, history, and the recording hook of `index --append`.

A document is re-parsed in memory with the loader and settings its console ingest uses, and
diffed against the active collection's rows by (id, text): a tail edit past char 500 and a
canvas text edit keep their ids, so ids alone would miss them.

  keep       same id, same text, same metadata    nothing
  meta_only  same id, same text, other metadata   collection.update
  reembed    same id, other text                  embed + upsert
  new        id not indexed                       embed + upsert
  vanished   indexed id not in the new parse      delete

Update's write order (spec order changed so an interrupted run converges on a re-run, which
re-plans from the store): history, every OTHER collection, the active collection, the
sidecars, the chunk JSONLs, one sparse rebuild, the records. Until the JSONLs are rewritten
they still show the old rows, so the stale-id set a re-run derives from them (plus the plan)
reaches the other collections and the HyPE sidecar again.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

from src import index_ops
from src.utils.atomic_io import _replace, _swap_error, _tmp_path
from src.versioning.scan import (
    indexed_sources, inside_vault, lane_exts, lane_of, load_scan, resolve_file, sha256_of, twins_why, vault_root)
from src.versioning.state import (
    VersioningError, history_dir, iso, iso_or_none, keep_of, load_state, locked_state, norm_key, prune,
    recorded, require_enabled, write_meta)

CLASSES = ("keep", "meta_only", "reembed", "new", "vanished")
LABEL_KEYS = ("domain", "course_name", "course_code", "tags")
GET_BATCH = 100                     # source_file spellings per Chroma $in (append_conflicts batches 100)
VERIFY_BATCH = 200                  # documents whose rows adopt's verify holds at once (a whole vault would not fit)
PARSE_ERRORS = (VersioningError, ValueError, OSError)


def fingerprint(p: Path) -> tuple[int, int, str] | None:
    """(size, mtime_ns, sha256), or None when the file changed while it was hashed."""
    a = p.stat()
    sha = sha256_of(p)
    b = p.stat()
    return None if (a.st_size, a.st_mtime_ns) != (b.st_size, b.st_mtime_ns) else (a.st_size, a.st_mtime_ns, sha)


def reparse(cfg, lane: str, path: Path) -> tuple[list[dict], list[dict]]:
    """(rows, parents) of one vault file, built the way the console's ingest of its lane builds
    them (manage_api._build_argv -> main.py ingest-md | ingest-canvas | ingest-code |
    ingest-notebooks, with the job defaults). Rows are {doc_id, text, metadata}, deduped by
    doc_id keeping the first (as index --append does); parents are the md parent sections
    those rows link. A loader that reports the file failed raises VersioningError."""
    parents: list[dict] = []
    if lane != "pdf" and path.suffix.lower() not in lane_exts(cfg)[lane]:
        raise VersioningError(f"{path.name}: indexed through the {lane} lane, which reads "
                              f"{'/'.join(sorted(lane_exts(cfg)[lane]))} files only: a converter made its "
                              f"chunks, so re-ingest it the way it was made")
    if lane == "md":                    # main.py cmd_ingest_md, plus the configured chunk sizes
        from src.ingestion.obsidian_parser import (
            MAX_CHUNK_SIZE, MIN_CHUNK_SIZE, OVERLAP_SIZE, ObsidianParser)
        from src.utils.provenance import provenance_rule
        # The parser's own defaults equal the shipped parser.* values; a vault built with other
        # sizes (--min-chunk 50) records them there, and only those sizes re-parse to its chunks.
        parser = ObsidianParser(cfg.get("parser.vault_path") or cfg.get("pdf.vault_path"), config={
            "max_chunk_size": cfg.get("parser.max_chunk_size", MAX_CHUNK_SIZE),
            "min_chunk_size": cfg.get("parser.min_chunk_size", MIN_CHUNK_SIZE),
            "overlap_size": cfg.get("parser.overlap_size", OVERLAP_SIZE),
            "chunking": cfg.get("parser.chunking", "heading"),
            "skip_dirs": list(cfg.get("parser.skip_dirs") or []),
            "skip_roots": [],
            "provenance_rule": provenance_rule(cfg)})
        docs = parser.parse_file(path)
        parents = list(parser.parents.values())
    elif lane in ("canvas", "code", "ipynb"):
        if lane == "canvas":
            from src.ingestion.canvas_loader import CanvasLoader as Loader
        elif lane == "code":
            from src.ingestion.code_loader import CodeLoader as Loader
        else:
            from src.ingestion.ipynb_loader import NotebookLoader as Loader
        loader = Loader.from_config(cfg)
        docs = loader.load_file(path)
        if loader.stats.get("files_failed"):
            raise VersioningError(f"{path}: the {lane} loader could not read or parse it (its warning is in the log)")
    else:
        raise VersioningError(f"{path}: the {lane} lane is detect-only")
    rows, seen = [], set()
    for d in docs:
        if d.doc_id not in seen:
            seen.add(d.doc_id)
            rows.append({"doc_id": d.doc_id, "text": d.text, "metadata": d.metadata})
    return rows, parents


def fetch_indexed(col, sources) -> dict[str, dict[str, tuple[str, dict]]]:
    """norm key -> {id: (text, metadata)} of the collection's rows of `sources`, matched by
    `source_file $in` every spelling of each (graph_expand._forms)."""
    from src.retrieval.graph_expand import _forms
    forms = sorted({f for s in sources for f in _forms(s)})
    out: dict[str, dict] = {}
    for k in range(0, len(forms), GET_BATCH):
        got = col.get(where={"source_file": {"$in": forms[k:k + GET_BATCH]}}, include=["documents", "metadatas"])
        for i, t, m in zip(got["ids"], got["documents"], got["metadatas"]):
            out.setdefault(norm_key((m or {}).get("source_file", "")), {})[i] = (t, m or {})
    return out


def _label(key, v):
    """A label comparable across Chroma's ", "-joined lists and the parser's lists."""
    if v is None:
        return None
    if key == "tags":
        return tuple(str(t) for t in (v.split(", ") if isinstance(v, str) else v) if str(t))
    return v


def _carry(rows: list[dict], stored: dict) -> list[str]:
    """carry_labels: each label the indexed rows hold by majority goes onto every new row.
    One line per difference from what the parse said. An empty label is none: an untagged
    document is stored with tags "", and carrying that dropped the first tag written into it."""
    changes = []
    for key in LABEL_KEYS:
        value = Counter(_label(key, m.get(key)) for _t, m in stored.values()).most_common(1)[0][0]
        if not value:
            continue
        diff = Counter(_label(key, r["metadata"].get(key)) for r in rows)
        diff.pop(value, None)
        changes += [f"{key}: {n} chunk(s) parse as {parsed!r}, keep the indexed {value!r}"
                    for parsed, n in diff.items()]
        for r in rows:
            r["metadata"][key] = list(value) if key == "tags" else value
    return changes


def _classify(rows: list[dict], stored: dict) -> dict[str, list]:
    from src.embeddings.embedder import Embedder
    out = {c: [] for c in CLASSES[:4]}
    for r in rows:
        old = stored.get(r["doc_id"])
        cls = ("new" if old is None else "reembed" if old[0] != r["text"]
               else "meta_only" if Embedder._clean_meta(r["metadata"]) != old[1] else "keep")
        out[cls].append(r)
    ids = {r["doc_id"] for r in rows}
    out["vanished"] = sorted(i for i in stored if i not in ids)
    return out


def _client(cfg, client):
    if client is None:
        from src.utils.chroma_client import persistent_client
        client = persistent_client(cfg.path("paths.chroma_dir"))
    return client


def _same_key(vault: Path, path: Path, folders: dict) -> list[str]:
    """Vault-relative paths of the files in `path`'s folder whose names have its norm key. Two or
    more are distinct files to the disk (NFC and NFD names on NTFS, case on a case-sensitive
    disk) but one key to versioning: one record and one history for both. `folders` caches each
    folder's names by key for one plan (update all modified lists a folder once, not per file).
    ponytail: its folder only; two folders whose names differ by case alone, on a case-sensitive
    disk, pass."""
    if path.parent not in folders:
        by = folders[path.parent] = {}
        with os.scandir(path.parent) as it:
            for e in it:
                if e.is_file():
                    by.setdefault(norm_key(e.name), []).append((path.parent / e.name).relative_to(vault).as_posix())
    return sorted(folders[path.parent].get(norm_key(path.name), []))


def _targets(cfg, files, every: bool, state: str) -> list[str]:
    """The source files an operation covers: the names given, each in the spelling the newest
    scan knows it by, or every `state` file of the newest scan (modified: never a pdf)."""
    files = [str(f).strip() for f in (files or []) if str(f).strip()]
    if bool(files) == bool(every):
        raise VersioningError(f"name the source files, or ask for all {state} ones: exactly one of the two")
    got = load_scan(cfg)
    if every:
        if got is None:
            raise VersioningError(f"no scan yet: all {state} reads the newest scan, so run a scan first")
        from src.versioning.scan import live_files
        return sorted(e["source_file"] for e in live_files(got[1], load_state(cfg)["files"]).values()
                      if e["state"] == state and not (state == "modified" and e["lane"] == "pdf"))
    known = {k: e["source_file"] for k, e in got[1]["files"].items()} if got else {}
    return list(dict.fromkeys(known.get(norm_key(f), f) for f in files))


def _plan(cfg, s: dict, targets: list[str], allow_unknown: bool, col) -> list[dict]:
    """One public plan row per target; an updatable one also carries `_detail`."""
    vault, exts = vault_root(cfg), lane_exts(cfg)
    records = load_state(cfg)["files"]
    stored_all = fetch_indexed(col, targets)
    out, folders = [], {}
    for sf in targets:
        key = norm_key(sf)
        stored = stored_all.get(key, {})
        e = {"source_file": sf, **{c: 0 for c in CLASSES}, "label_changes": [], "why_not": None}
        out.append(e)
        lane = None
        if stored:
            e["source_file"] = sf = Counter(m.get("source_file") for _t, m in stored.values()).most_common(1)[0][0]
            lane = lane_of(Counter(m.get("file_type") for _t, m in stored.values()).most_common(1)[0][0], sf, exts)
        rec = records.get(key)
        path = resolve_file(vault, sf)
        if not inside_vault(vault, sf):     # one answer whether or not a file is there (resolve_file)
            e["why_not"] = "outside the vault: name a file by its path relative to the vault folder"
            continue
        if not stored:
            e["why_not"] = ("not on disk and not indexed" if path is None
                            else "new: not indexed (ingest it first)")
            continue
        if lane == "pdf":
            e["why_not"] = "pdf: detect-only in this release (a page-range ingest cannot be reproduced)"
            continue
        if path is None:
            e["why_not"] = "not on disk: missing, or moved (main.py relocate moves an indexed file)"
            continue
        same = _same_key(vault, path, folders)
        if len(same) > 1:
            e["why_not"] = twins_why(same)
            continue
        if not recorded(rec) and not allow_unknown:
            e["why_not"] = "unknown: indexed with no record; pass allow_unknown, or adopt it first"
            continue
        fp = fingerprint(path)
        try:
            rows, parents = reparse(cfg, lane, path) if fp else ([], [])
        except PARSE_ERRORS as ex:
            e["why_not"] = f"re-parse failed: {ex}"
            continue
        if fp is None or path.stat().st_mtime_ns != fp[1]:
            e["why_not"] = "the file changed while it was being read: retry"
            continue
        if not rows:
            e["why_not"] = ("the re-parse produced 0 chunks: to drop the document from the index, delete it "
                            "(POST /api/documents/delete)")
            continue
        parsed_sf = rows[0]["metadata"].get("source_file")
        if parsed_sf != sf:
            e["why_not"] = (f"indexed as {sf!r}, but the {lane} loader here names it {parsed_sf!r}: every id "
                            f"would change. Update it on the machine that indexed it")
            continue
        if s["carry_labels"]:
            e["label_changes"] = _carry(rows, stored)
        c = _classify(rows, stored)
        fresh = [r["doc_id"] for r in c["new"]]
        clash = []
        for k in range(0, len(fresh), 500):
            got = col.get(ids=fresh[k:k + 500], include=["metadatas"])
            clash += [(i, (m or {}).get("source_file")) for i, m in zip(got["ids"], got["metadatas"])
                      if norm_key((m or {}).get("source_file", "")) != key]
        if clash:
            e["why_not"] = (f"{len(clash)} of its new id(s) are indexed under another source_file (e.g. "
                            f"{clash[0][0]} under {clash[0][1]}): the same text at another path, e.g. a "
                            f"relocated copy; delete one of the two first")
            continue
        e.update({k: len(v) for k, v in c.items()})
        e["_detail"] = {"key": key, "sf": sf, "lane": lane, "fp": fp, "rows": rows, "parents": parents,
                        "stored": stored, "classes": c, "rec": rec}
    return out


def _public(planned: list[dict], s: dict) -> dict:
    files = [{k: v for k, v in r.items() if k != "_detail"} for r in planned]
    totals = {c: sum(f[c] for f in files) for c in CLASSES}
    embeds = totals["reembed"] + totals["new"]
    return {"files": files, "totals": totals, "embeds": embeds, "over_cap": embeds > s["max_embed_chunks"]}


def plan(cfg, files=None, all_modified: bool = False, allow_unknown: bool = False, client=None) -> dict:
    """{files:[{source_file, keep, meta_only, reembed, new, vanished, label_changes, why_not}],
    totals, embeds, over_cap}. Reads only; loads no embedding model."""
    s = require_enabled(cfg)
    targets = _targets(cfg, files, all_modified, "modified")
    col = _client(cfg, client).get_collection(cfg.get("paths.collection_name", "obsidian_vault"))
    return _public(_plan(cfg, s, targets, allow_unknown, col), s)


# ---- update ---------------------------------------------------------------------------

def _canon(rows) -> list[str]:
    return sorted(json.dumps([r.get("doc_id"), r.get("text"), r.get("metadata")], sort_keys=True,
                             ensure_ascii=False) for r in rows)


def _terminator(path: Path) -> bytes:
    """The file's own line ending (the live JSONLs are CRLF): its first line's."""
    with open(path, "rb") as f:
        head = f.read(1 << 20)
    i = head.find(b"\n")
    return b"\r\n" if i > 0 and head[i - 1:i] == b"\r" else b"\n"


def _source(r) -> str | None:
    """A chunk row's metadata source_file, when it is a string."""
    sf = ((r.get("metadata") or {}) if isinstance(r, dict) else {}).get("source_file")
    return sf if isinstance(sf, str) else None


def _swap_jsonl(path: Path, drop, rows: list[dict]) -> int:
    """Rewrite `path` in ONE atomic step: its lines but those `drop(record)` is true for, then
    `rows` in the file's own line ending. Returns how many lines went. A drop and an append
    done as two writes left, when a run died between them, a file with a document's rows gone
    and not re-added; here a crash leaves the file wholly old or wholly new. Lines are split,
    parsed and passed through as index_ops.rewrite_jsonl does, and the same way: a temp file,
    fsynced, the original copied to rewrite_jsonl's .bak name (tag versions), then replaced (atomic_io._replace, which retries a briefly locked file),
    and only when something changed. rewrite_jsonl itself replaces or drops lines only: it
    cannot append."""
    end = _terminator(path)
    tmp = _tmp_path(path)
    n, last = 0, b"\n"
    # This call's own temp file, made exclusively and before the try, so the finally deletes
    # only a temp this call made (index_ops.rewrite_jsonl says why). `out` is entered first:
    # closed even when `path` cannot be opened, so that delete works on Windows too.
    out = open(tmp, "xb")
    try:
        with out, open(path, "rb") as f:
            for raw in f:
                if raw.strip():
                    try:
                        rec = json.loads(raw.decode("utf-8", errors="replace"))
                    except json.JSONDecodeError:
                        rec = None
                    if isinstance(rec, dict) and drop(rec):
                        n += 1
                        continue
                out.write(raw)
                last = raw[-1:]
            if rows and last != b"\n":
                out.write(end)
            out.write(b"".join(json.dumps(r, ensure_ascii=False).encode("utf-8") + end for r in rows))
            if n or rows:
                out.flush()
                os.fsync(out.fileno())
        if n or rows:
            index_ops.backup_jsonl(path, "versions")
            try:
                _replace(tmp, path)             # atomic_io's retries: index_ops.rewrite_jsonl says why
            except OSError as e:                # the finally below deletes tmp: say so
                raise _swap_error(e, tmp, path, kept=False) from e
    finally:
        tmp.unlink(missing_ok=True)
    return n


def update(cfg, files=None, all_modified: bool = False, allow_unknown: bool = False,
           confirm_embeds: bool = False, client=None, embedder=None) -> dict:
    """Update the selected documents at chunk level, keeping their previous versions. Any
    refused document refuses the batch before anything is written. Returns the summary."""
    from src.embeddings import embedder as E
    from src.embeddings.sidecar import role_for
    s = require_enabled(cfg)
    client = _client(cfg, client)
    index_ops.refuse_if_building(cfg.path("paths.chroma_dir"), client)
    active = cfg.get("paths.collection_name", "obsidian_vault")
    col = client.get_collection(active)
    planned = _plan(cfg, s, _targets(cfg, files, all_modified, "modified"), allow_unknown, col)
    pub = _public(planned, s)
    refused = [f"{f['source_file']}: {f['why_not']}" for f in pub["files"] if f["why_not"]]
    if refused:
        raise VersioningError("update refused, nothing was written:\n" + "\n".join(refused))
    if not planned:
        raise VersioningError("update: no document selected (the newest scan holds no updatable modified file)")
    if pub["over_cap"] and not confirm_embeds:
        raise VersioningError(f"update refused, nothing was written: it would embed {pub['embeds']} chunk(s), "
                              f"over versioning.max_embed_chunks {s['max_embed_chunks']}. Pass confirm_embeds "
                              f"(--confirm-embeds) to go ahead")
    docs = [p["_detail"] for p in planned]
    keys = {d["key"] for d in docs}

    # -- every chunk JSONL row of the documents, read before anything is written. A row is a
    # document's when its source_file is one of the exact spellings fetch_indexed asked Chroma for
    # (graph_expand._forms), never by norm key: a key can fold names that are distinct files, and
    # selecting by it dropped another file's rows from the JSONLs, BM25 and the other
    # collections, while the active collection (fetched by exact spelling) kept them.
    from src.retrieval.graph_expand import _forms
    owner = {f: d["key"] for d in docs for f in _forms(d["sf"])}
    old = {k: [] for k in keys}
    per_file = {k: Counter() for k in keys}
    jsonls = {p.name: p for p in index_ops.chunk_jsonls(cfg)}
    for name, p in jsonls.items():
        for rec in E.iter_jsonl_records(p):
            k = owner.get(_source(rec))
            if k is not None:
                old[k].append(rec)
                per_file[k][name] += 1
    lost = [d["sf"] for d in docs if not old[d["key"]]]
    if lost:
        raise VersioningError("update refused, nothing was written: no chunk JSONL holds a row of "
                              + ", ".join(lost) + f" although {active} does (dense and sparse disagree): "
                              "re-ingest it as a REPLACE")
    for d in docs:
        new_text = {r["doc_id"]: r["text"] for r in d["rows"]}
        old_text = {}
        for r in old[d["key"]]:
            old_text.setdefault(str(r.get("doc_id")), r.get("text"))
        c = d["classes"]
        gone = set(c["vanished"]) | {i for i in old_text if i not in new_text}
        d["vanished_all"] = gone
        d["stale"] = gone | {r["doc_id"] for r in c["reembed"]} | {
            i for i, t in old_text.items() if i in new_text and new_text[i] != t}
    embeds = [r for d in docs for r in d["classes"]["reembed"] + d["classes"]["new"]]
    if embeds:
        if embedder is None:
            embedder = E.Embedder.from_config(cfg)
        if embedder._prepare_dense_write() == "new":       # a fingerprint mismatch raises here
            raise VersioningError(f"{active} holds nothing to update: build the index first")
    now = iso()

    # -- 1. history: the old JSONL rows of every document whose rows change, saved as a new
    # version and recorded at once, with pending_n naming it until step 7 writes the record. The
    # entry used to wait for step 7: a run killed after the JSONLs held the new rows left an
    # <n>.jsonl no record listed, and its re-run saved nothing (the rows already matched), so it
    # failed for good on the folder write_meta could not remove, or recorded the version before
    # and let the next update overwrite this one. pending_n tells a re-run the version is saved:
    # it neither saves it again (from rows that may be half new by then) nor loses it. The files
    # go first, then one lock records the batch: a crash between leaves a file no record lists,
    # which the re-run writes again under the same n.
    hist: dict[str, int] = {}
    saved: dict[str, dict] = {}
    from src.ocr_studio.pages import atomic_write
    for d in docs:
        rec = d["rec"] or {}
        if rec.get("pending_n"):
            hist[d["key"]] = rec["pending_n"]
            continue
        if keep_of(rec, s["keep_history"]) == 0 or _canon(old[d["key"]]) == _canon(d["rows"]):
            continue
        n = max((h["n"] for h in rec.get("history") or []), default=0) + 1
        atomic_write(history_dir(cfg, d["key"]) / f"{n}.jsonl", b"".join(
            json.dumps(r, ensure_ascii=False).encode("utf-8") + b"\n" for r in old[d["key"]]))
        hist[d["key"]] = n
        saved[d["key"]] = {"n": n, "sha256": rec.get("sha256"), "size": rec.get("size"),
                           "mtime_ns": rec.get("mtime_ns"), "indexed_at": rec.get("indexed_at"),
                           "replaced_at": now, "chunks": len(old[d["key"]])}
    if saved:
        with locked_state(cfg) as st:
            for d in docs:
                if d["key"] not in saved:
                    continue
                rec = st["files"].setdefault(d["key"], {     # unknown (allow_unknown): a stub holds it
                    "source_file": d["sf"], "lane": d["lane"], "size": None, "mtime_ns": None, "sha256": None,
                    "indexed_at": None, "basis": None, "keep_history": None, "history": []})
                rec["history"] = list(rec.get("history") or []) + [saved[d["key"]]]
                rec["pending_n"] = saved[d["key"]]["n"]
                write_meta(cfg, d["key"], rec)

    # -- 2. every OTHER collection loses the ids whose old text it holds
    stale = sorted(set().union(*(d["stale"] for d in docs)))
    added = sorted({r["doc_id"] for r in embeds})
    gtype = cfg.get("graph.file_type", "canvas")
    added_graph = sorted({r["doc_id"] for r in embeds if r["metadata"].get("file_type") == gtype})
    collections = {}
    for c in client.list_collections():
        if c.name == active:
            continue
        oc, role = client.get_collection(c.name), role_for(cfg, c.name)
        gone, asked = [], set()
        for k in range(0, len(stale), GET_BATCH):
            batch = stale[k:k + GET_BATCH]
            if role == "hype":           # its ids are <doc_id>::q<n>; the chunk id is in its metadata
                got = oc.get(where={"doc_id": {"$in": batch}}, include=["metadatas"])
                asked |= {(m or {}).get("doc_id") for m in got["metadatas"]}
            else:
                got = oc.get(ids=batch, include=[])
            gone += got["ids"]
        for k in range(0, len(gone), index_ops.PAGE):
            oc.delete(ids=gone[k:k + index_ops.PAGE])
        want = added if role == "chunks" else added_graph if role == "graph" else []
        held = set()
        for k in range(0, len(want), 500):
            held |= set(oc.get(ids=want[k:k + 500], include=[])["ids"])
        collections[c.name] = {"role": role, "deleted": len(gone),
                               "lacks": len(asked) if role == "hype" else len(want) - len(held)}

    # -- 3. the active collection
    stored_meta = {i: m for d in docs for i, (_t, m) in d["stored"].items()}

    def payload(r):
        return index_ops.replacing_meta(E.Embedder._clean_meta(r["metadata"]), stored_meta.get(r["doc_id"]))

    bs = int(getattr(embedder, "batch_size", 100) or 100)
    for k in range(0, len(embeds), bs):
        b = embeds[k:k + bs]
        col.upsert(ids=[r["doc_id"] for r in b], embeddings=embedder.embed_documents([r["text"] for r in b]),
                   documents=[r["text"] for r in b], metadatas=[payload(r) for r in b])
    meta_only = [r for d in docs for r in d["classes"]["meta_only"]]
    for k in range(0, len(meta_only), index_ops.PAGE):
        b = meta_only[k:k + index_ops.PAGE]
        col.update(ids=[r["doc_id"] for r in b], metadatas=[payload(r) for r in b])
    vanished = sorted({i for d in docs for i in d["classes"]["vanished"]})
    for k in range(0, len(vanished), index_ops.PAGE):
        col.delete(ids=vanished[k:k + index_ops.PAGE])
    collections[active] = {"role": "active", "embedded": len(embeds), "meta_updated": len(meta_only),
                           "deleted": len(vanished)}

    # -- 4. sidecars: md parents, HyPE questions, route pointers (counted)
    sidecars, notes = {}, []
    md = [d for d in docs if d["lane"] == "md"]
    pp = index_ops.parents_path(cfg)
    if md and pp.exists():
        md_forms = {f for d in md for f in _forms(d["sf"])}        # exact spellings, as the JSONL rows
        new_parents = [p for d in md for p in d["parents"]]
        dropped = _swap_jsonl(pp, lambda r: isinstance(r.get("source_file"), str) and r["source_file"] in md_forms,
                              new_parents)
        sidecars["parents"] = {"dropped": dropped, "added": len(new_parents)}
    hype = cfg.path("paths.chunks_file").parent / index_ops.HYPE_SIDECAR
    if hype.exists():
        stale_set, hit = set(stale), set()

        def drop_q(r):
            if str(r.get("doc_id")) in stale_set:
                hit.add(str(r.get("doc_id")))
                return index_ops.DROP
            return None

        sidecars["hype"] = {"dropped": index_ops.rewrite_jsonl(hype, drop_q, tag="versions"),
                            "chunks_without_questions": len(hit)}
        if hit:
            notes.append(f"{len(hit)} chunks have no HyPE questions until build_hype runs")
    vanished_all = set().union(*(d["vanished_all"] for d in docs))
    if cfg.get("retrieval.route.pointers_file") and cfg.path("retrieval.route.pointers_file").exists():
        pointers = json.loads(cfg.path("retrieval.route.pointers_file").read_text(encoding="utf-8")).get("pointers") or {}
        sidecars["route_pointers_to_vanished"] = n = sum(1 for i in vanished_all if i in pointers)
        if n:
            notes.append(f"{n} route pointer(s) name vanished chunks: run the route_pointers job")
    for name, info in collections.items():
        if info.get("lacks"):
            notes.append(f"{name} ({info['role']}) now lacks {info['lacks']} updated chunk(s): "
                         + ("build_hype restores their questions" if info["role"] == "hype"
                            else "graph_embed rebuilds it" if info["role"] == "graph"
                            else f"its re-embed top-up (main.py index --rebuild-into {name} --embedding "
                                 f"<the provider it was built with>) restores them"))

    # -- 5. chunk JSONLs: each file changes in one atomic step (_swap_jsonl), losing the batch's
    # old rows and gaining the new rows of each document it held most of. Dropping in every file
    # before appending to any left, when a run died between, files with a document's rows gone
    # and not re-added: the re-run found no JSONL row of it and refused for good. Now a file is
    # wholly old or wholly new, and the re-run reads the old rows from the files still old.
    names = sorted({n for k in keys for n in per_file[k]})
    appended: dict[str, list] = {}
    for d in docs:
        appended.setdefault(per_file[d["key"]].most_common(1)[0][0], []).extend(d["rows"])
    dropped = {n: _swap_jsonl(jsonls[n], lambda r: _source(r) in owner, appended.get(n, [])) for n in names}

    # -- 6. one sparse rebuild for the batch
    sparse = E.build_sparse_union(cfg.path("paths.chunks_file"), cfg.path("paths.bm25_index"),
                                  tantivy=cfg.get("retrieval.sparse_backend", "bm25s") == "tantivy")

    # -- 7. records
    pruned = 0
    with locked_state(cfg) as st:
        for d in docs:
            prev = st["files"].get(d["key"]) or {}
            size, mt, sha = d["fp"]
            rec = {"source_file": d["sf"], "lane": d["lane"], "size": size, "mtime_ns": mt, "sha256": sha,
                   "indexed_at": now, "basis": "recorded", "keep_history": prev.get("keep_history"),
                   "history": list(prev.get("history") or [])}         # step 1 recorded this update's version
            st["files"][d["key"]] = rec
            gone, left = prune(cfg, d["key"], rec, keep_of(rec, s["keep_history"]))
            pruned += gone
            if left:
                notes.append(f"{d['sf']}: no kept version lists {', '.join(left)}: left in place")
    return {"ok": True,
            "files": [{**{k: v for k, v in p.items() if k != "_detail"},
                       "history_n": hist.get(p["_detail"]["key"])} for p in planned],
            "totals": pub["totals"], "embedded": len(embeds), "collections": collections,
            "jsonl": {"dropped": dropped, "appended": {n: len(r) for n, r in appended.items()}},
            "sidecars": sidecars, "sparse_rows": sparse, "history_pruned": pruned, "notes": notes}


# ---- adopt, keep, history ------------------------------------------------------------------

def adopt(cfg, files=None, all_unknown: bool = False, verify: bool = False, client=None) -> dict:
    """Give unknown documents (indexed, no record) a record of their current bytes: `verified`
    when a re-parse equals the active collection's (id, text) set exactly, else (without
    verify) `adopted`. PDFs are never verified. Documents with a record are skipped."""
    require_enabled(cfg)
    targets = _targets(cfg, files, all_unknown, "unknown")
    vault, exts = vault_root(cfg), lane_exts(cfg)
    idx = indexed_sources(cfg)
    records = load_state(cfg)["files"]
    out = {"verified": [], "adopted": [], "differs": [], "skipped": []}
    col = _client(cfg, client).get_collection(cfg.get("paths.collection_name", "obsidian_vault")) if verify else None
    todo = {}
    for b0 in range(0, len(targets), VERIFY_BATCH):
        batch = targets[b0:b0 + VERIFY_BATCH]
        stored_all = {}
        if verify:                      # this batch's rows only, and never a pdf's (it is not verified)
            want = [d["source_file"] for d in (idx.get(norm_key(t)) for t in batch)
                    if d is not None and lane_of(d["file_type"], d["source_file"], exts) != "pdf"]
            stored_all = fetch_indexed(col, want) if want else {}
        for t in batch:
            key = norm_key(t)
            d = idx.get(key)
            why = None
            if d is None:
                why = "not indexed"
            elif recorded(records.get(key)):
                why = f"has a record (basis {records[key]['basis']}): it is not unknown"
            if why is None:
                sf, lane = d["source_file"], lane_of(d["file_type"], d["source_file"], exts)
                path = resolve_file(vault, sf)
                fp = fingerprint(path) if path else None
                if path is None:
                    why = "not on disk"
                elif fp is None:
                    why = "the file changed while it was being read: retry"
                elif verify and lane == "pdf":
                    why = "pdf: never verified (a page-range ingest cannot be reproduced); adopt it without verify"
            if why is not None:
                out["skipped"].append({"source_file": t, "why": why})
                continue
            basis = "adopted"
            if verify:
                try:
                    rows, _parents = reparse(cfg, lane, path)
                except PARSE_ERRORS as e:
                    out["skipped"].append({"source_file": sf, "why": f"re-parse failed: {e}"})
                    continue
                if {(r["doc_id"], r["text"]) for r in rows} != {(i, tx) for i, (tx, _m) in stored_all.get(key, {}).items()}:
                    out["differs"].append(sf)       # an edit, or parser drift: it stays unknown
                    continue
                basis = "verified"
            out[basis].append(sf)
            todo[key] = (sf, lane, fp, basis)
    now = iso()
    with locked_state(cfg) as st:
        for key, (sf, lane, (size, mt, sha), basis) in todo.items():
            prev = st["files"].get(key) or {}
            if recorded(prev):
                continue                        # recorded meanwhile (an append): that record stands
            st["files"][key] = {"source_file": sf, "lane": lane, "size": size, "mtime_ns": mt, "sha256": sha,
                                "indexed_at": now, "basis": basis, "keep_history": prev.get("keep_history"),
                                "history": list(prev.get("history") or [])}
    return {**out, "counts": {k: len(v) for k, v in out.items()}}


def set_keep(cfg, files, keep) -> dict:
    """A document's own history depth (None = versioning.keep_history), pruned at once. A
    document with no record yet gets a keep-only one (basis null), if the newest scan shows
    it indexed. Returns {ok, updated, pruned}, plus leftovers: the files a history folder
    that has no version left still holds (write_meta), when there are any."""
    s = require_enabled(cfg)
    if keep is not None and (isinstance(keep, bool) or not isinstance(keep, int) or keep < 0):
        raise VersioningError(f"keep must be a whole number >= 0, or null for versioning.keep_history; got {keep!r}")
    files = [str(f) for f in (files or []) if str(f).strip()]
    if not files:
        raise VersioningError("name at least one source file")
    got = load_scan(cfg)
    seen = got[1]["files"] if got else {}
    pruned, leftovers = 0, []
    with locked_state(cfg) as st:
        keys = [norm_key(f) for f in files]
        for f, key in zip(files, keys):
            e = seen.get(key)
            if key not in st["files"] and (not e or e["state"] == "new"):
                raise VersioningError(f"{f}: no record, and the newest scan does not show it indexed: there is "
                                      f"no history to keep (scan again if it was indexed since)")
        for key in keys:
            rec = st["files"].get(key)
            if rec is None:
                e = seen[key]
                rec = st["files"][key] = {"source_file": e["source_file"], "lane": e["lane"], "size": None,
                                          "mtime_ns": None, "sha256": None, "indexed_at": None, "basis": None,
                                          "keep_history": None, "history": []}
            rec["keep_history"] = keep
            gone, left = prune(cfg, key, rec, keep_of(rec, s["keep_history"]))
            pruned += gone
            leftovers += left
    return {"ok": True, "updated": len(set(keys)), "pruned": pruned, **({"leftovers": leftovers} if leftovers else {})}


def history(cfg, source_file: str) -> dict:
    require_enabled(cfg)
    rec = load_state(cfg)["files"].get(norm_key(source_file)) or {}
    return {"source_file": rec.get("source_file", source_file), "keep_history": rec.get("keep_history"),
            "versions": [{"n": h["n"], "sha256": h["sha256"], "size": h["size"], "mtime": iso_or_none(h["mtime_ns"]),
                          "indexed_at": h["indexed_at"], "replaced_at": h["replaced_at"], "chunks": h["chunks"]}
                         for h in sorted(rec.get("history") or [], key=lambda h: h["n"])]}


def history_version(cfg, source_file: str, n: int) -> dict:
    """{chunks:[{id, text, metadata}]} of one saved version. FileNotFoundError when there is none."""
    from src.embeddings.embedder import iter_jsonl_records
    require_enabled(cfg)
    key = norm_key(source_file)
    rec = load_state(cfg)["files"].get(key) or {}
    p = history_dir(cfg, key) / f"{n}.jsonl"
    if not any(h["n"] == n for h in rec.get("history") or []) or not p.is_file():
        raise FileNotFoundError(f"{source_file}: no saved version {n}")
    return {"chunks": [{"id": r.get("doc_id"), "text": r.get("text"), "metadata": r.get("metadata")}
                       for r in iter_jsonl_records(p, strict=True)]}


# ---- the recording hook of index --append -------------------------------------------------

def record_append(cfg, jsonl: Path, started_ns: int) -> str | None:
    """After a successful `index --append <jsonl>` with versioning on: record every source in
    the file whose vault file exists and was last written before the cutoff, basis recorded; a
    file written since gets no record and stays unknown or modified. None when versioning is off
    (nothing else is read).

    The cutoff is the earlier of `started_ns` and the JSONL's own mtime. Only the start of the
    ingest that wrote the JSONL (it read the files after that) keeps an edit made while that
    ingest ran from being recorded. Given a later time, such as the index process's own start,
    the cutoff is the JSONL's mtime, when the ingest finished writing, and a file edited after
    the ingest read it but before then is recorded with bytes its rows did not come from.

    A row marked `kept` is from an earlier run: its ingest could not read the file this time, or
    not those pages of it (lane_guard.keep_failed_rows, keep_unread_pages). A source with any such
    row gets no record: the index does not hold the file's present bytes, or not all of them."""
    if not cfg.get("versioning.enabled", False):
        return None
    require_enabled(cfg)                # on: the whole block must be valid
    from src.embeddings.embedder import iter_jsonl_records
    jsonl = Path(jsonl)
    cutoff = min(started_ns, jsonl.stat().st_mtime_ns)
    sources: dict[str, tuple] = {}
    kept = {}
    for rec in iter_jsonl_records(jsonl):
        m = (rec.get("metadata") or {}) if isinstance(rec, dict) else {}
        if m.get("source_file"):
            sources.setdefault(norm_key(m["source_file"]), (str(m["source_file"]), m.get("file_type")))
            if rec.get("kept"):
                kept[norm_key(m["source_file"])] = str(m["source_file"])
    for key in kept:
        del sources[key]
    vault, exts = vault_root(cfg), lane_exts(cfg)
    fps, late, absent = {}, [], []
    for key, (sf, ftype) in sources.items():
        p = resolve_file(vault, sf)
        fp = fingerprint(p) if p else None
        if p is None:
            absent.append(sf)
        elif fp is None or fp[1] >= cutoff:
            late.append(sf)
        else:
            fps[key] = (sf, lane_of(ftype, sf, exts), fp)
    now = iso()
    with locked_state(cfg) as st:
        for key, (sf, lane, (size, mt, sha)) in fps.items():
            prev = st["files"].get(key) or {}
            st["files"][key] = {"source_file": sf, "lane": lane, "size": size, "mtime_ns": mt, "sha256": sha,
                                "indexed_at": now, "basis": "recorded", "keep_history": prev.get("keep_history"),
                                "history": list(prev.get("history") or [])}
    msg = f"versioning: recorded {len(fps)} of {len(sources)} source(s)"
    if late:
        msg += f"; {len(late)} edited since their ingest got no record (e.g. {late[0]})"
    if kept:
        msg += (f"; {len(kept)} with chunks kept from an earlier ingest got no record "
                f"(e.g. {next(iter(kept.values()))})")
    if absent:
        msg += f"; {len(absent)} not found in the vault (e.g. {absent[0]})"
    return msg
