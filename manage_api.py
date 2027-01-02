"""
manage_api.py — Corpus management console (backend) for Noetrix.

Everything serve_api.py deliberately is NOT: ingest, index, OCR passes,
document search/inspection, deletion, uploads — driven from a browser at
http://127.0.0.1:8052 (webui/index.html), with live job logs.

Design rules (they encode this project's hard-won gotchas — don't undo them):

  * NO pipeline in-process. Heavy work runs as SUBPROCESSES of the existing
    entry points (main.py / rebuild_bm25.py / recalibrate_courses.py), one at
    a time, from a queue. ChromaDB is effectively single-writer and two
    concurrent ingests would fight over the JSONLs, so the worker is serial
    by construction. The query endpoint (:8051) stays untouched and warm.
  * Every ChromaDB scan/delete is PAGED in 5000-row batches ("too many SQL
    variables" at ~168K chunks otherwise).
  * JSONL is the source of truth. Deleting from Chroma alone resurrects
    chunks at the next BM25 rebuild — so deletion here removes the rows from
    the JSONL files too, then queues a rebuild.
  * JSONL lines split on "\\n" ONLY (never .splitlines(): some Other/ chunk
    text contains U+2028/U+2029/\\x85 which would shred records).

Run (inside the venv, from project root):
    python -m uvicorn manage_api:app --host 127.0.0.1 --port 8052

Then open http://127.0.0.1:8052 — the console UI is served from webui/.
Restart the QUERY endpoint (:8051) after index-changing jobs finish; it loads
the indexes at startup and stays warm.
"""
from __future__ import annotations

import ast
import copy
from functools import lru_cache, wraps
import itertools
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from queue import Queue
from typing import Annotated, Any, Iterator, Literal, Optional

import yaml
from fastapi import FastAPI, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from eval.bench.questions import (
    STATUSES, SUITES, SchemaError, load_sets, question_from_dict, question_to_dict,
    save_suite, sets_lock)
from eval.bench.relevance import norm_file
from src import index_ops
from src.index_ops import DROP, HYPE_SIDECAR, rewrite_jsonl
from src.generation.citation_audit import AUDIT_MODES, resolve_mode
from src.retrieval.sparse_tantivy import SPARSE_BACKENDS
from src.utils.atomic_io import atomic_write_text
from src.utils.branding import CONSOLE_API_TITLE, CONSOLE_SERVICE
from src.utils.chroma_client import persistent_client
from src.utils import lane_guard
from src.utils import release
from src.utils.config_loader import Config, load_config, serve_only
from src.utils.http_guard import check_serve_only_routes, guard_settings, install_cors, install_guard
from src.utils.release import PRODUCT_VERSION
from src.utils.logger import configure_logging, get_logger

log = get_logger("manage_api")

ROOT = Path(__file__).resolve().parent
CFG: Config = load_config()
# A no-op in practice: get_logger() above already configured logging with the
# defaults, and the first configuration wins (see src/utils/logger.py).
configure_logging(level=CFG.get("logging.level", "INFO"), console=True)

# Under security.serve_only there is no console at all. Refused here, before the first folder is
# made below, and with an exit code of its own: docker-entrypoint.sh then keeps :8051 running.
CONSOLE_OFF_EXIT = 78                # sysexits.h's EX_CONFIG
if serve_only(CFG):
    print("The console did not start: security.serve_only is true in config.yaml, so this install only "
          "answers queries, on :8051. Set it to false to get the console back.", file=sys.stderr)
    raise SystemExit(CONSOLE_OFF_EXIT)

JOBS_DIR = CFG.path("webui.jobs_dir") if CFG.get("webui.jobs_dir") else ROOT / "logs" / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = CFG.path("paths.chunks_file").parent
MANIFEST_CACHE = (CFG.path("webui.manifest_cache")
                  if CFG.get("webui.manifest_cache")
                  else DATA_DIR / ".manifest_cache.json")
RAG_API = (CFG.get("webui.rag_api") or "http://127.0.0.1:8051").rstrip("/")
COLLECTION = CFG.get("paths.collection_name", "obsidian_vault")
PAGE = 5000                      # ChromaDB paging batch (see module docstring)

app = FastAPI(title=CONSOLE_API_TITLE, version=PRODUCT_VERSION)
# The commit this process started from, for /api/releases (None outside git).
_STARTED_COMMIT = (release.git_head(ROOT) or {}).get("commit")
# The request guard goes on BEFORE CORS: Starlette runs the middleware added last
# outermost, so CORS wraps the guard and its refusals carry CORS headers. CFG is
# read when the first request arrives, not here. The page shell GET / needs no
# token: it holds no data, and it must load before it can ask for one. CORS
# answers the guard's origins only, never every local port (install_cors).
def _guard_settings():
    return guard_settings(CFG, own_port=int(CFG.get("webui.port", 8052)))


install_guard(app, _guard_settings, exempt={("GET", "/")})
install_cors(app, _guard_settings)

# ============================================================================
# JSONL streaming (the "\n"-only rule, without loading 200MB files into RAM)
# ============================================================================

def iter_jsonl_lines(path: Path) -> Iterator[bytes]:
    """Yield raw lines split strictly on b'\\n' (U+2028 etc. stay inside)."""
    buf = b""
    with open(path, "rb") as f:
        while True:
            block = f.read(1 << 20)
            if not block:
                break
            buf += block
            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                yield buf[:nl]
                buf = buf[nl + 1:]
    if buf.strip():
        yield buf


def chunk_files() -> list[Path]:
    """chunks.jsonl + every data/*_chunks.jsonl — same union rebuild_bm25 uses."""
    base = CFG.path("paths.chunks_file")
    files = [base] if base.exists() else []
    files += sorted(p for p in DATA_DIR.glob("*_chunks.jsonl") if p != base)
    return files

# ============================================================================
# Document manifest — per-source_file aggregates, cached per JSONL mtime/size
# ============================================================================

_manifest_lock = threading.Lock()


def _scan_one_jsonl(path: Path) -> dict[str, dict]:
    docs: dict[str, dict] = {}
    for raw in iter_jsonl_lines(path):
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            continue
        m = rec.get("metadata") or {}
        sf = str(m.get("source_file") or m.get("filename") or "?")
        d = docs.setdefault(sf, {
            "source_file": sf,
            "filename": str(m.get("filename") or Path(sf).stem),
            "chunks": 0,
            "course": "",
            "domain": "",
            "file_types": [],
            "tags": [],
            "jsonls": [path.name],
        })
        d["chunks"] += 1
        c = str(m.get("course_name") or m.get("course") or "")
        if c and c.lower() != "unknown":
            d["course"] = c
        dom = str(m.get("domain") or "")
        if dom and dom.lower() != "general" or not d["domain"]:
            d["domain"] = dom or d["domain"]
        ft = str(m.get("file_type") or "")
        if ft and ft not in d["file_types"]:
            d["file_types"].append(ft)
        tg = m.get("tags") or []
        if isinstance(tg, str):
            tg = [t.strip() for t in tg.split(",") if t.strip()]
        for t in tg:
            if t not in d["tags"] and len(d["tags"]) < 15:
                d["tags"].append(t)
    return docs


MANIFEST_CACHE_VERSION = 2      # bump when _scan_one_jsonl's shape changes


def _load_cache() -> dict:
    try:
        cache = json.loads(MANIFEST_CACHE.read_text(encoding="utf-8"))
        if cache.get("version") != MANIFEST_CACHE_VERSION:
            return {"version": MANIFEST_CACHE_VERSION, "files": {}}
        return cache
    except Exception:
        return {"version": MANIFEST_CACHE_VERSION, "files": {}}


def _save_cache(cache: dict) -> None:
    try:
        MANIFEST_CACHE.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    except Exception as e:                                  # non-fatal
        log.warning("manifest cache not saved: %s", e)


def build_manifest(force: bool = False) -> dict:
    """
    {source_file -> {chunks, course, domain, file_types, jsonls}} across all
    chunk files, rebuilt per-file only when a JSONL's (size, mtime) changed.
    First cold build walks every line once (~169K lines, a few seconds off
    the HDD); after that it's a cache read.
    """
    with _manifest_lock:
        cache = {"files": {}} if force else _load_cache()
        changed = False
        seen_names = set()
        for path in chunk_files():
            st = path.stat()
            key = path.name
            seen_names.add(key)
            entry = cache["files"].get(key)
            if entry and entry.get("size") == st.st_size and entry.get("mtime") == st.st_mtime:
                continue
            log.info("manifest: scanning %s ...", key)
            cache["files"][key] = {
                "size": st.st_size, "mtime": st.st_mtime,
                "docs": _scan_one_jsonl(path),
            }
            changed = True
        for gone in set(cache["files"]) - seen_names:
            del cache["files"][gone]
            changed = True
        if changed:
            _save_cache(cache)

        merged: dict[str, dict] = {}
        for key, entry in cache["files"].items():
            for sf, d in entry["docs"].items():
                if sf in merged:
                    t = merged[sf]
                    t["chunks"] += d["chunks"]
                    t["course"] = t["course"] or d["course"]
                    t["domain"] = t["domain"] or d["domain"]
                    for ft in d["file_types"]:
                        if ft not in t["file_types"]:
                            t["file_types"].append(ft)
                    for tg in d.get("tags", []):
                        if tg not in t.setdefault("tags", []):
                            t["tags"].append(tg)
                    if key not in t["jsonls"]:
                        t["jsonls"].append(key)
                else:
                    merged[sf] = {**d, "jsonls": [key]}
        return merged

# ============================================================================
# Job queue — one worker, subprocesses of the existing entry points
# ============================================================================

@dataclass
class Job:
    id: str
    kind: str
    argv: list[str]
    params: dict
    status: str = "queued"          # queued | running | done | failed | cancelled
    created: float = field(default_factory=time.time)
    started: float | None = None
    ended: float | None = None
    returncode: int | None = None
    log_file: str = ""
    # True for a job rebuilt from its on-disk record rather than run by this
    # process. The console shows it so nobody waits for output that is never
    # coming, and so "interrupted" is readable as "the console died", not "the
    # job failed".
    restored: bool = False
    # The vault (parser.vault_path) active when the job was queued, so the
    # console can show each vault its own jobs. "" for a record that has none.
    vault: str = ""
    # The id of the job this one depends on (an ingest's index_append runs
    # `after` the ingest); "" = none. A predecessor that did not end `done`
    # skips this job instead of running it.
    after: str = ""

    def public(self) -> dict:
        d = asdict(self)
        d["argv"] = " ".join(self.argv)
        d["record"] = _job_record_path(self.id).name
        d.update(_agent_view(self))
        return d


_JOBS: dict[str, Job] = {}
# Jobs whose success changes what :8051 serves once it reloads: the auto-restart and the
# console's "index changed since :8051 started" banner (GET /api/index/freshness) both key on it.
_INDEX_CHANGING_KINDS = ("index_append", "index_rebuild", "rebuild_bm25", "graph_embed",
                         "route_pointers", "versions_update")
_ORDER: list[str] = []
_QUEUE: "Queue[str]" = Queue()
_PROCS: dict[str, subprocess.Popen] = {}
_jobs_lock = threading.Lock()
# Held by a delete or a retag from its first check to its answer, and by the worker while it marks a job
# running. Two that overlap each rewrite chunks.jsonl from the rows they read: the later replace brings
# back what the earlier one dropped. Taken BEFORE every other lock here.
_store_claim = threading.Lock()

# Each job runs in a process group of its own, so a cancel ends what the job started
# too (an OCR engine, a headless browser, a pip run), not only main.py: terminate() on
# the child alone left those running and writing. Its own group also means the
# terminal's Ctrl-C no longer reaches a job, so the console ends its jobs' groups
# itself when it exits (_end_running_jobs, registered with atexit).
_JOB_GROUP = ({"start_new_session": True} if os.name != "nt"
              else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP})


def _terminate_tree(proc: subprocess.Popen) -> None:
    """End `proc` and every process it started (its process group / tree)."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            done = subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                  capture_output=True, timeout=30)
            # 128 is "no such process": it ended between poll() and here. Any other non-zero is
            # a tree that did not die (access denied, a child stuck in a driver): say so.
            if done.returncode not in (0, 128):
                log.warning("taskkill could not end the process tree of pid %s (rc %s): %s",
                            proc.pid, done.returncode,
                            (done.stderr or done.stdout or b"").decode(errors="replace").strip())
        else:
            import signal
            os.killpg(proc.pid, signal.SIGTERM)
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("could not end the process tree of pid %s (%s); terminating it alone",
                    proc.pid, e)
        try:
            proc.terminate()
        except OSError:
            pass


def _end_running_jobs() -> None:
    with _jobs_lock:
        procs = list(_PROCS.values())
    for proc in procs:
        _terminate_tree(proc)


import atexit as _atexit  # noqa: E402  (beside its one use)
_atexit.register(_end_running_jobs)


def _safe_rel(p: str, *, default_dir: str = "data") -> str:
    """Constrain user-supplied paths to inside the project (no drive/.. escapes)."""
    p = (p or "").strip().replace("\\", "/")
    if not p:
        raise ValueError("empty path")
    if ".." in p.split("/") or re.match(r"^([A-Za-z]:|/)", p):
        raise ValueError(f"path must be project-relative: {p!r}")
    lane_guard.refuse_alias(p)       # the NTFS alias spellings: see there
    if "/" not in p:
        p = f"{default_dir}/{p}"
    return p


def _vault_data_path(p: str, *, default_dir: str = "data") -> str:
    """_safe_rel, then ANCHORED TO THE ACTIVE VAULT's data directory.

    `_safe_rel` returns a project-relative "data/x.jsonl", and main.py resolves
    that against its CWD — the project root. That is only correct while the
    active vault's chunks_file also lives under the project. After a vault
    switch it does not: chunks_file moves (e.g. to <second-vault-data>), so
    DATA_DIR, chunk_files() and the BM25 union all follow it while ingest jobs
    kept writing into the PREVIOUS vault's data folder. Two consequences, both
    silent: the new vault's Ledger showed nothing, and the stray *_chunks.jsonl
    got swept into the OLD vault's sparse union on its next rebuild — one
    vault's material indexed into another's corpus.

    Validation still happens on the RELATIVE form first, so drive letters and
    `..` are rejected before anything is joined.
    """
    rel = _safe_rel(p, default_dir=default_dir)
    head, _, tail = rel.partition("/")
    # Any case: NTFS reads "Data/" as "data/", and left project-relative it
    # skipped both this anchoring and resolve().
    if head.lower() == default_dir.lower() and tail:
        return str((DATA_DIR / tail).resolve())
    return rel


def _files_csv(files) -> str:
    """Validate + join a filename list for --include-files/--files flags.
    Plain filenames only (the upload sanitizer never produces commas or path
    separators, so anything else here is a caller bug or an escape attempt)."""
    if isinstance(files, str):
        files = [f for f in files.split(",")]
    names = [str(f).strip() for f in (files or []) if str(f).strip()]
    if not names:
        raise ValueError("file list is empty")
    for n in names:
        if n != Path(n).name or "," in n:
            raise ValueError(f"plain filenames only: {n!r}")
    return ",".join(names)


def _lane_output(lane: str, prm: dict, scope: tuple[str, ...]) -> list[str]:
    """The ["--output", path] pair for a lane whose loader opens its output
    with "w", or [] to leave the loader's own default in force.

    A run narrowed by any `scope` param must not write the lane's canonical
    file, and no run may take ANOTHER lane's (lane_guard has the why: a silent
    dense/sparse drift from a job that reported success).
    """
    out = _vault_data_path(str(prm["output"])) if prm.get("output") else None
    lane_guard.refuse_scoped_canonical(CFG, lane, out, any(prm.get(k) for k in scope))
    lane_guard.refuse_other_lanes_file(CFG, out, lane)
    return ["--output", out] if out else []


_COMMA_REFUSAL = ("a source file with a comma cannot pass `main.py versions --files a,b`; select it with "
                  "all_modified / all_unknown, or rename it")


def _build_argv(kind: str, prm: dict) -> list[str]:
    py = sys.executable
    if kind == "ingest_pdfs":
        argv = [py, "main.py", "ingest-pdfs"]
        if prm.get("only_books"):
            argv.append("--only-books")
        if prm.get("skip_books"):
            argv.append("--skip-books")
        if prm.get("include_path"):
            argv += ["--include-path", str(prm["include_path"])]
        if prm.get("exclude_path"):
            argv += ["--exclude-path", str(prm["exclude_path"])]
        argv += _lane_output("pdf", prm,
                             ("include_path", "exclude_path", "include_files",
                              "only_books", "skip_books", "max_pages", "pages"))
        if prm.get("max_pages"):
            argv += ["--max-pages", str(int(prm["max_pages"]))]
        if prm.get("pages"):
            from src.ingestion.pdf_loader import parse_page_spec
            parse_page_spec(str(prm["pages"]))       # ValueError -> 400 (caught in jobs_create)
            argv += ["--pages", str(prm["pages"])]
        if prm.get("no_ocr"):
            argv.append("--no-ocr")
        if prm.get("ocr_engine"):
            if prm["ocr_engine"] not in ("auto", "tesseract", "paddle", "vlm", "none"):
                raise ValueError("ocr_engine must be auto|tesseract|paddle|vlm|none")
            argv += ["--ocr-engine", prm["ocr_engine"]]
        if prm.get("include_files"):
            argv += ["--include-files", _files_csv(prm["include_files"])]
        if prm.get("chunking"):
            if prm["chunking"] not in ("heading", "fixed", "document", "none"):
                raise ValueError("chunking must be heading|fixed|document|none")
            argv += ["--chunking", prm["chunking"]]
        if prm.get("no_images"):
            argv.append("--no-images")
        if prm.get("archive_processed"):
            argv.append("--archive-processed")
        if prm.get("force_domain"):
            argv += ["--force-domain", str(prm["force_domain"])]
        if prm.get("force_tags"):
            tags = prm["force_tags"]
            if isinstance(tags, (list, tuple)):
                tags = ",".join(str(t) for t in tags)
            argv += ["--force-tags", str(tags)]
        return argv
    if kind == "ingest_notebooks":
        argv = [py, "main.py", "ingest-notebooks"]
        argv += _lane_output("notebooks", prm,
                             ("include_path", "include_files", "exts"))
        if prm.get("no_outputs"):
            argv.append("--no-outputs")
        if prm.get("save_figures"):
            argv.append("--save-figures")
        if prm.get("exts"):
            argv += ["--exts", str(prm["exts"])]
        if prm.get("include_path"):
            argv += ["--include-path", str(prm["include_path"])]
        if prm.get("include_files"):
            argv += ["--include-files", _files_csv(prm["include_files"])]
        if prm.get("force_domain"):
            argv += ["--force-domain", str(prm["force_domain"])]
        if prm.get("force_tags"):
            tags = prm["force_tags"]
            if isinstance(tags, (list, tuple)):
                tags = ",".join(str(t) for t in tags)
            argv += ["--force-tags", str(tags)]
        return argv
    if kind == "ingest_code":
        argv = [py, "main.py", "ingest-code"]
        argv += _lane_output("code", prm,
                             ("include_path", "exclude_path", "include_files", "exts"))
        if prm.get("include_path"):
            argv += ["--include-path", str(prm["include_path"])]
        if prm.get("exclude_path"):
            argv += ["--exclude-path", str(prm["exclude_path"])]
        if prm.get("include_files"):
            argv += ["--include-files", _files_csv(prm["include_files"])]
        if prm.get("exts"):
            argv += ["--exts", str(prm["exts"])]
        if prm.get("force_domain"):
            argv += ["--force-domain", str(prm["force_domain"])]
        if prm.get("force_tags"):
            tags = prm["force_tags"]
            if isinstance(tags, (list, tuple)):
                tags = ",".join(str(t) for t in tags)
            argv += ["--force-tags", str(tags)]
        return argv
    if kind == "ingest_canvas":
        argv = [py, "main.py", "ingest-canvas"]
        out = _vault_data_path(str(prm.get("output") or "data/canvas_chunks.jsonl"))
        # A SCOPED run must not write the canonical file (lane_guard says why),
        # in any case: on NTFS, CANVAS_CHUNKS.JSONL opens canvas_chunks.jsonl.
        lane_guard.refuse_scoped_canonical(CFG, "canvas", out, bool(prm.get("include_path")))
        lane_guard.refuse_other_lanes_file(CFG, out, "canvas")
        if prm.get("output") or prm.get("include_path"):
            argv += ["--output", out]
        if prm.get("include_path"):
            argv += ["--include-path", str(prm["include_path"])]
        if prm.get("max_chunk_size"):
            argv += ["--max-chunk-size", str(int(prm["max_chunk_size"]))]
        if prm.get("chunking"):
            if prm["chunking"] not in ("heading", "fixed", "document", "none"):
                raise ValueError("chunking must be heading|fixed|document|none")
            argv += ["--chunking", str(prm["chunking"])]
        if prm.get("context_depth") is not None:
            depth = int(prm["context_depth"])
            if depth not in (0, 1, 2):
                raise ValueError("context_depth must be 0, 1 or 2")
            argv += ["--context-depth", str(depth)]
        if prm.get("force_domain"):
            argv += ["--force-domain", str(prm["force_domain"])]
        if prm.get("force_tags"):
            tags = prm["force_tags"]
            if isinstance(tags, (list, tuple)):
                tags = ",".join(str(t) for t in tags)
            argv += ["--force-tags", str(tags)]
        return argv
    if kind == "ingest_md":
        # Scoped md parse (inbox md lane): include filter + own output are
        # REQUIRED so the canonical chunks.jsonl can never be clobbered.
        if not prm.get("include_path"):
            raise ValueError("ingest_md requires include_path")
        out = _vault_data_path(str(prm.get("output") or ""))
        # Always scoped; case-insensitive: on NTFS, CHUNKS.JSONL opens chunks.jsonl.
        lane_guard.refuse_scoped_canonical(CFG, "markdown", out, True)
        lane_guard.refuse_other_lanes_file(CFG, out, "markdown")
        argv = [py, "main.py", "ingest-md",
                "--include-path", str(prm["include_path"]),
                "--output", out]
        if prm.get("chunking"):
            if prm["chunking"] not in ("heading", "fixed", "document", "none"):
                raise ValueError("chunking must be heading|fixed|document|none")
            argv += ["--chunking", prm["chunking"]]
        if prm.get("force_domain"):
            argv += ["--force-domain", str(prm["force_domain"])]
        if prm.get("force_tags"):
            tags = prm["force_tags"]
            if isinstance(tags, (list, tuple)):
                tags = ",".join(str(t) for t in tags)
            argv += ["--force-tags", str(tags)]
        return argv
    if kind == "ocrstudio_ingest":
        # One document's OCR Studio pages -> ITS OWN chunk file. The name is
        # pinned to ocrstudio_*_chunks.jsonl so this lane can never be pointed
        # at (and truncate) another lane's canonical file.
        doc = _vault_rel(str(prm.get("doc") or ""))
        if not doc or ".." in doc.split("/") or re.match(r"^[A-Za-z]:", doc):
            raise ValueError("ocrstudio_ingest needs a vault-relative doc path")
        out = _vault_data_path(str(prm.get("output") or ""))
        name = Path(out).name
        if not (name.startswith("ocrstudio_") and name.endswith("_chunks.jsonl")):
            raise ValueError("ocrstudio_ingest writes only data/ocrstudio_*_chunks.jsonl")
        lane_guard.refuse_other_lanes_file(CFG, out, "ocrstudio")
        pages = prm.get("pages") or "done"
        if pages not in ("done", "all"):
            raise ValueError("pages must be done|all")
        return [py, "main.py", "ocr-studio-ingest", "--doc", doc, "--output", out,
                "--pages", pages]
    if kind == "fetch_web":
        urls = prm.get("urls") or []
        if isinstance(urls, str):
            urls = [u for u in urls.replace("\n", ",").split(",") if u.strip()]
        urls = [str(u).strip() for u in urls if str(u).strip()]
        if not urls:
            raise ValueError("fetch_web requires urls")
        for u in urls:
            if not re.match(r"^https?://", u):
                raise ValueError(f"only http(s) URLs are fetched: {u!r}")
        backend = prm.get("backend") or "auto"
        if backend not in ("auto", "requests", "crawl4ai", "scrapling", "crawlee"):
            raise ValueError("backend must be auto|requests|crawl4ai|scrapling|crawlee")
        fmt = prm.get("format") or "md"
        if fmt not in ("md", "pdf"):
            raise ValueError("format must be md|pdf")
        return [py, "main.py", "fetch-web", "--urls", ",".join(urls),
                "--backend", backend, "--format", fmt]
    if kind == "convert_files":
        argv = [py, "main.py", "convert-files",
                "--files", _files_csv(prm.get("files"))]
        if prm.get("ocr_pages"):
            from src.ingestion.pdf_loader import parse_page_spec
            parse_page_spec(str(prm["ocr_pages"]))   # ValueError -> 400
            argv += ["--ocr-pages", str(prm["ocr_pages"])]
        return argv
    if kind == "index_append":
        # replace: the file is the whole of each document it holds (canvas re-index, OCR Studio's
        # replace). A real boolean only: the string "false" must not remove rows.
        replace = prm.get("replace", False)
        if not isinstance(replace, bool):
            raise ValueError(f"index_append replace must be true or false, got {replace!r}")
        return [py, "main.py", "index", "--append",
                _vault_data_path(str(prm.get("file", "")))] + (["--replace"] if replace else [])
    if kind == "index_rebuild":
        # DESTRUCTIVE in effect: `main.py index` deletes the dense collection
        # and rebuilds both indexes from chunks.jsonl ALONE, so every appended
        # lane (pdf / notebook / code / canvas / inbox files) drops out — see
        # Embedder.build_indexes. Hence the "destructive" tier in api_schema
        # and the warning in the Ingest tab's hint. main.py refuses while a lane
        # file holds rows unless the job's params say drop_appended_lanes.
        argv = [py, "main.py", "index"]
        return argv + ["--drop-appended-lanes"] if prm.get("drop_appended_lanes") else argv
    if kind == "rebuild_bm25":
        return [py, "rebuild_bm25.py"]
    if kind == "route_pointers":
        return [py, "main.py", "route-pointers"]
    if kind == "engine_update":
        from src.fetch_engines import ENGINES, update_refusal
        name = prm.get("name")
        if name not in ENGINES:
            raise ValueError(f"engine_update name must be one of {list(ENGINES)}, got {name!r}")
        refusal = update_refusal()
        if refusal:
            raise ValueError(f"engine_update refused: {refusal}")
        return [py, "-m", "src.fetch_engines", name]
    if kind == "build_tantivy":
        return [py, "build_tantivy.py"]
    if kind == "build_hype":
        argv = [py, "build_hype.py"]
        if prm.get("include_path"):
            argv += ["--include-path", str(prm["include_path"])]
        if prm.get("file_types"):
            argv += ["--file-types", str(prm["file_types"])]
        if prm.get("questions"):
            argv += ["--questions", str(int(prm["questions"]))]
        if prm.get("max_chunks"):
            argv += ["--max-chunks", str(int(prm["max_chunks"]))]
        if prm.get("dry_run"):
            argv.append("--dry-run")
        return argv
    if kind == "graph_embed":
        # Checked against config.yaml ON DISK at queue time: a null, unknown or
        # main embedder would otherwise only fail inside the job.
        from src.embeddings.graph_twin import graph_spec
        if graph_spec(load_config()) is None:
            raise ValueError("graph.embedding_provider is null: graph mode seeds from the main "
                             "collection, so there is no graph index to build")
        argv = [py, "main.py", "graph-embed"]
        limit = prm.get("limit")
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ValueError(f"limit must be a positive integer, got {limit!r}")
            argv += ["--limit", str(limit)]
        return argv
    if kind == "recalibrate":
        argv = [py, "recalibrate_courses.py"]
        if prm.get("dry_run", True):
            argv.append("--dry-run")
        return argv
    if kind == "map":
        pdf, chapter, pages = prm.get("pdf"), prm.get("chapter"), prm.get("pages")
        if not isinstance(pdf, str) or not pdf.strip():
            raise ValueError("pdf is required: the path of the PDF to map")
        # main.py takes map's pdf with nargs="?", so "--estimate=C:/Users" would be read as THAT
        # option (an inventory of any folder), not as a file. Nothing after it is positional.
        if pdf.strip().startswith("-"):
            raise ValueError(f"pdf must be a path, not an option: {pdf!r} (a file whose name starts "
                             f"with '-' can be given as ./{pdf.strip()})")
        # The run's scout.py asks is_file() of an absolute pdf before it checks the vault, and asking
        # that of \\host\share\a.pdf connects to host and offers this account's NTLM hash: refused
        # here by its text, before anything (the job, _km_busy's resolve()) touches it.
        if refused := _remote_path_refusal(pdf.strip()):
            raise ValueError(refused)
        if bool(chapter) == bool(pages):
            raise ValueError("pass exactly one of chapter or pages")
        if pages and not re.fullmatch(r"\d+-\d+", str(pages)):
            raise ValueError(f"pages must look like 140-240, got {pages!r}")
        argv = [py, "main.py", "map", pdf]
        argv += ["--chapter", str(chapter)] if chapter else ["--pages", str(pages)]
        if prm.get("template"):
            argv += ["--template", str(prm["template"])]
        if prm.get("title"):
            argv += ["--title", str(prm["title"])]
        if prm.get("dry_run"):
            argv.append("--dry-run")
        return argv
    if kind in ("versions_scan", "versions_adopt", "versions_update"):
        from src.versioning.state import VersioningError, require_enabled
        try:
            require_enabled(_vcfg())
        except VersioningError as e:
            raise ValueError(str(e)) from e
        argv = [py, "main.py", "versions", kind.split("_", 1)[1]]
        if kind == "versions_scan":
            scope = str(prm.get("scope") or "all")
            if scope not in ("all", "monitored"):
                rel = _vault_rel(scope)
                if not rel or ".." in rel.split("/") or re.match(r"^[A-Za-z]:", rel) \
                        or not (_vault_root() / rel).is_dir():
                    raise ValueError(f"scope must be all, monitored or a folder in the vault, got {scope!r}")
                scope = rel
            argv += ["--scope", scope]
            if prm.get("indexed_only"):
                argv.append("--indexed-only")
            label = prm.get("label")
            if label:
                if not isinstance(label, str) or len(label) > 80 or any(c in label for c in "\r\n"):
                    raise ValueError("label must be one line of at most 80 characters")
                argv += ["--label", label]
            return argv
        files = prm.get("source_files") or []
        files = [files] if isinstance(files, str) else [str(f).strip() for f in files if str(f).strip()]
        comma = [f for f in files if "," in f]
        if comma:
            raise ValueError(f"{comma[0]!r}: {_COMMA_REFUSAL}")
        every = "all_unknown" if kind == "versions_adopt" else "all_modified"
        if bool(files) == bool(prm.get(every)):
            raise ValueError(f"{kind} takes source_files or {every}: true, exactly one of the two")
        argv += ["--files", ",".join(files)] if files else ["--" + every.replace("_", "-")]
        if kind == "versions_adopt" and prm.get("verify", True):
            argv.append("--verify")
        if kind == "versions_update" and prm.get("allow_unknown"):
            argv.append("--allow-unknown")
        if kind == "versions_update" and prm.get("confirm_embeds"):
            argv.append("--confirm-embeds")
        return argv
    raise ValueError(f"unknown job kind {kind!r}")


# ---------------------------------------------------------------------------
#  Job records — the durable half of the job system
# ---------------------------------------------------------------------------
#
# WHY THIS EXISTS. `_JOBS` is in-memory and dies with the process, so until now
# the only trace a finished job left was its .log file. That was enough to see
# WHAT happened and not enough to see HOW: a 2026-09-20 audit found that ~97%
# of this corpus — every large lane — had no recorded ingest command anywhere,
# which makes those chunk files primary data rather than regenerable artefacts.
#
# A record is written beside the log at QUEUE time (so a crash still leaves
# one) and rewritten when the job ends. It carries the argv, so the run can be
# repeated by hand, plus the two things argv alone does not capture:
#
#   * WHICH VAULT was active. The vault switcher moves DATA_DIR, and replaying
#     an ingest against the wrong one writes a corpus into its neighbour —
#     silently, which is the trap `_vault_data_path` exists to prevent.
#   * WHAT THE CONFIG SAID. The loaders read chunk sizes, splitter choice and
#     the taxonomy from config.yaml, so identical argv under a different config
#     produces different chunks and different doc_ids. The digest answers "has
#     anything changed since?" and the subset answers "changed from what?"
#     without needing the old file.
#
# It is a record, not a guarantee: it cannot reproduce a vault whose FILES have
# changed. What it does is make a replay's divergence visible instead of
# silent.

_JOB_RECORD_VERSION = 1

# Keys that actually shape chunks, and therefore doc_ids. Kept explicit rather
# than dumping the whole config: this file is written on every job, config.yaml
# carries machine paths, and an enumerated list says which settings the author
# believed were load-bearing at the time.
_FINGERPRINT_KEYS = (
    "parser.chunking", "parser.max_chunk_size", "parser.min_chunk_size",
    "parser.overlap_size", "parser.skip_dirs", "parser.skip_roots",
    "pdf.chunking", "pdf.max_chunk_size", "pdf.min_chunk_size",
    "pdf.overlap_size", "pdf.ocr_engine",
    "code.max_chunk_size", "code.min_chunk_size", "code.overlap_size",
    "notebooks.max_chunk_size", "notebooks.min_chunk_size",
    "notebooks.overlap_size",
    "canvas.chunking", "canvas.max_chunk_size", "canvas.min_chunk_size",
    "canvas.chunk_overlap", "canvas.context_depth",
    "canvas.label_tags",
    "canvas.footer_subpath", "canvas.generated_markers", "canvas.source_lines",
    "embedding.local_model", "embedding.provider",
    "paths.collection_name",
    "graph.embedding_provider",
)


def _ingestion_fingerprint() -> dict:
    """The config state a replay would need to match, read fresh from disk."""
    cfg_path = ROOT / "config.yaml"
    try:
        raw = cfg_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()[:16]
    except OSError:
        digest = None
    try:
        disk = load_config()
        values = {k: disk.get(k) for k in _FINGERPRINT_KEYS}
    except Exception:                       # never fail a job over bookkeeping
        values = {}
    return {"config_sha256_16": digest, "values": values}


def _output_of(argv: list[str]) -> str | None:
    """The --output this job writes, so a chunk file can be traced back to the
    command that produced it. That lookup is the whole point of the record."""
    for flag in ("--output", "--append"):
        if flag in argv:
            i = argv.index(flag)
            if i + 1 < len(argv):
                return Path(argv[i + 1]).name
    return None


def _job_record_path(jid: str) -> Path:
    return JOBS_DIR / f"{jid}.json"


def _write_job_record(job: "Job") -> None:
    """Persist (or refresh) a job's record. Bookkeeping must never take a job
    down with it, so every failure here is logged and swallowed."""
    try:
        rec = {
            "record_version": _JOB_RECORD_VERSION,
            "id": job.id,
            "kind": job.kind,
            "status": job.status,
            "argv": list(job.argv),
            "params": job.params,
            "cwd": str(ROOT),
            "output": _output_of(job.argv),
            "log_file": Path(job.log_file).name,
            "returncode": job.returncode,
            "created": job.created,
            "started": job.started,
            "ended": job.ended,
            "created_iso": time.strftime("%Y-%m-%dT%H:%M:%S",
                                         time.localtime(job.created)),
            "vault_path": str(CFG.get("parser.vault_path") or ""),
            "data_dir": str(DATA_DIR),
            "ingestion": _ingestion_fingerprint(),
        }
        p = _job_record_path(job.id)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str),
                       encoding="utf-8")
        tmp.replace(p)                      # atomic: never a half-written record
    except Exception as e:
        log.warning("could not write job record for %s: %s", job.id, e)


def _load_job_records(limit: int = 200) -> int:
    """Rehydrate finished jobs from disk at import, newest first.

    Restored jobs exist so the console's history survives a restart and so a
    past run can be inspected and re-queued (`/api/jobs/{id}/retry` rebuilds
    the argv from `params`). They are never re-run on their own: they come back
    with their recorded terminal status, and a job left `running` by a killed
    process is marked `interrupted` rather than resurrected — nothing is
    waiting on it and the worker queue is empty at this point.
    """
    try:
        records = sorted(JOBS_DIR.glob("*.json"),
                         key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
    except OSError:
        return 0
    restored: list[Job] = []
    for p in records:
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            job = Job(id=str(rec["id"]), kind=str(rec["kind"]),
                      argv=list(rec.get("argv") or []),
                      params=dict(rec.get("params") or {}))
            status = str(rec.get("status") or "done")
            job.status = "interrupted" if status in ("queued", "running") else status
            job.created = float(rec.get("created") or p.stat().st_mtime)
            job.started = rec.get("started")
            job.ended = rec.get("ended")
            job.returncode = rec.get("returncode")
            job.log_file = str(JOBS_DIR / (rec.get("log_file") or f"{job.id}.log"))
            job.restored = True
            job.vault = str(rec.get("vault_path") or "")
            restored.append(job)
        except Exception as e:
            log.warning("skipping unreadable job record %s: %s", p.name, e)
    restored.sort(key=lambda j: j.created)          # _ORDER is oldest-first
    with _jobs_lock:
        for job in restored:
            if job.id not in _JOBS:
                _JOBS[job.id] = job
                _ORDER.append(job.id)
    if restored:
        log.info("restored %d job record(s) from %s", len(restored), JOBS_DIR)
    return len(restored)


# ---- what an agent waiting on a job can read instead of polling blind ----

# A counter in a log line: "[3/9] file.pdf", "dense append: 1/1", a tqdm bar's
# "87000/174939 [", "page.number=41/42". Bounded on both sides so a path or a
# date is not read as one; done > total is dropped for the same reason.
_COUNTER_RE = re.compile(r"(?:^|[\s\[=|:])(\d+)\s*/\s*(\d+)(?=[\s\],.|]|$)")


def _rendered_lines(path: Path, max_bytes: int = 1 << 16) -> list[str]:
    """The log's last `max_bytes` as a terminal shows them: tqdm redraws its bar
    in place with \\r, so each line keeps only its newest redraw."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            f.seek(max(0, size - max_bytes))
            blob = f.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    lines = blob.split("\n")
    if size > max_bytes:
        lines = lines[1:]                   # the cut landed mid-line
    shown = (ln.rstrip("\r").rsplit("\r", 1)[-1].rstrip() for ln in lines)
    return [ln for ln in shown if ln.strip()]


def _progress(job: Job) -> dict | None:
    """The newest counter the job's log shows, with the line it came from. It is
    the current PHASE (a file, a page, a BM25 bar), not the whole job: the line
    is returned so the reader can tell which."""
    for line in reversed(_rendered_lines(Path(job.log_file))):
        for m in reversed(list(_COUNTER_RE.finditer(line))):
            done, total = int(m.group(1)), int(m.group(2))
            if 0 < total and done <= total:
                return {"done": done, "total": total, "line": line[-200:]}
    return None


def _typical_seconds(kind: str) -> dict | None:
    """Median wall time of this kind's successful runs (live and restored), or
    None until one has finished: an ETA is never guessed. Runs of one kind can
    differ in size (one PDF vs fifty), so this is a rough guide, not a promise."""
    with _jobs_lock:
        runs = [j.ended - j.started for j in _JOBS.values()
                if j.kind == kind and j.status == "done"
                and j.started is not None and j.ended is not None]
    if not runs:
        return None
    return {"median_s": round(statistics.median(runs), 1), "runs": len(runs)}


def _agent_view(job: Job) -> dict:
    """Elapsed time, place in the queue, the latest progress line and an ETA
    from how long this kind of job usually takes. The ETA is null when there is
    no finished run to go by or the job is already past its usual time."""
    elapsed = (((job.ended if job.ended is not None else time.time()) - job.started)
               if job.started is not None else None)
    typical = _typical_seconds(job.kind) if job.status in ("queued", "running") else None
    eta = None
    if job.status == "running" and typical and elapsed is not None:
        left = typical["median_s"] - elapsed
        eta = round(left, 1) if left > 0 else None
    position = None
    if job.status == "queued":
        with _jobs_lock:
            queued = [j for j in _ORDER if _JOBS[j].status == "queued"]
        position = queued.index(job.id) + 1 if job.id in queued else None
    return {
        "elapsed_s": round(elapsed, 1) if elapsed is not None else None,
        "queue_position": position,
        "progress": _progress(job) if job.status == "running" else None,
        "typical": typical,
        "eta_s": eta,
    }


def enqueue(kind: str, params: dict, after: str = "") -> Job:
    argv = _build_argv(kind, params or {})
    job = Job(id=uuid.uuid4().hex[:10], kind=kind, argv=argv, params=params or {},
              vault=str(CFG.get("parser.vault_path") or ""), after=after)
    job.log_file = str(JOBS_DIR / f"{job.id}.log")
    with _jobs_lock:
        _JOBS[job.id] = job
        _ORDER.append(job.id)
    # Written BEFORE the job is queued: a process that dies mid-run must still
    # leave behind what it was about to do.
    _write_job_record(job)
    _QUEUE.put(job.id)
    log.info("job %s queued: %s", job.id, " ".join(argv))
    return job


def _skip_if_blocked(job: Job) -> bool:
    """A chained job whose predecessor did not end `done` is marked `skipped`
    and never run (the queue is FIFO and serial, so the predecessor has ended)."""
    if not job.after:
        return False
    pred = _JOBS.get(job.after)
    pred_status = pred.status if pred else "unknown"
    if pred_status == "done":
        return False
    job.status, job.ended = "skipped", time.time()
    try:
        with open(job.log_file, "ab") as lf:
            lf.write(f"[manage_api] skipped: it runs after job {job.after}, which ended "
                     f"{pred_status}, not done\n".encode())
    except OSError as e:
        log.warning("could not write skip note for %s: %s", job.id, e)
    _write_job_record(job)
    log.info("job %s skipped (predecessor %s %s)", job.id, job.after, pred_status)
    return True


def _other_vault(job: Job) -> str | None:
    """The vault config.yaml names now, when it is not the one `job` was queued for; None when the
    job may run. Its command holds paths of the vault this console started on, and its process reads
    config.yaml as it starts: after a switch (or a vault path saved in Settings) with no restart, it
    would put one vault's chunks into the other's index. Both sides are expanded, so a container's
    ${RAG_HOST_HOME} is the same vault. A job with no vault on record has nothing to compare."""
    if not job.vault:
        return None
    now = str(load_config(ROOT / "config.yaml").get("parser.vault_path") or "")
    return None if _norm_vault(now) == _norm_vault(job.vault) else now


def _killed_note(rc: int) -> str | None:
    """A job killed with SIGKILL leaves no traceback: its log just stops. Say why."""
    if rc != -9:
        return None
    return ("\n[manage_api] killed by the system (SIGKILL, rc -9): nothing after the last line "
            "above ran. In Docker this is the out-of-memory killer: the job needed more RAM than "
            "the container had free. An index job may already have changed the dense index; "
            "Retry it once memory is free.\n")


def _wants_rag_restart(job: Job, auto_restart_rag) -> bool:
    """After a successful index-changing job: restart :8051 when webui.auto_restart_rag is
    on, or when the job itself asks (params.restart_rag, set by a map escalation)."""
    return str(auto_restart_rag).lower() == "true" or job.params.get("restart_rag") is True


def _worker() -> None:
    while True:
        jid = _QUEUE.get()
        job = _JOBS.get(jid)
        if job is None or job.status == "cancelled" or _skip_if_blocked(job):
            continue
        # The claim: no job starts inside a delete or a retag that has already looked for running jobs.
        with _store_claim, _jobs_lock:      # a cancel between the check above and here wins
            if job.status == "cancelled":
                continue
            job.status, job.started = "running", time.time()
        try:
            with open(job.log_file, "ab") as lf:
                lf.write((" ".join(job.argv) + "\n\n").encode())
                lf.flush()
                if (now := _other_vault(job)) is not None:
                    lf.write(f"[manage_api] skipped, nothing ran: this job was queued for the vault "
                             f"{job.vault}, and config.yaml now names {now or 'no vault'}. Restart the "
                             f"console to work on that one, or switch back and retry this job.\n".encode())
                    with _jobs_lock:
                        if job.status != "cancelled":
                            job.status = "skipped"
                    continue                # the finally below records it
                # Child stdout is this log FILE, so Python would pick the
                # locale codepage (cp1251 here) and crash on emoji/box-drawing
                # output from main.py. Force UTF-8 for every job subprocess.
                # Unbuffered too, so a job's [n/m] progress lines reach the log (and
                # the console) as they happen, not in one block at the end.
                env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
                proc = subprocess.Popen(
                    job.argv, cwd=str(ROOT), stdout=lf,
                    stderr=subprocess.STDOUT, env=env, **_JOB_GROUP,
                )
                with _jobs_lock:
                    _PROCS[jid] = proc
                    # A cancel that landed while the child was starting found no process
                    # to end: end it now, before it changes anything.
                    cancelled_at_start = job.status == "cancelled"
                if cancelled_at_start:
                    _terminate_tree(proc)
                rc = proc.wait()
                if job.status != "cancelled" and (note := _killed_note(rc)):
                    lf.write(note.encode())
            # Under the lock jobs_cancel takes, which refuses once this process has ended: so a
            # "cancelled" here was set while the job still ran, and a job that finished on its own is
            # never relabelled (that skipped its auto-restart, and /retry would run it again). An exit
            # 0 is done whatever the flag says: a cancel's kill exits 1 (taskkill /F) or -15, and on
            # POSIX poll() cannot see an exit wait() has not reaped yet, so a cancel can land there.
            with _jobs_lock:
                job.returncode = rc
                if job.status != "cancelled" or rc == 0:
                    job.status = "done" if rc == 0 else "failed"
        except Exception as e:
            job.returncode = -1
            job.status = "failed"
            try:
                with open(job.log_file, "ab") as lf:
                    lf.write(f"\n[manage_api] launch failed: {e}\n".encode())
            except OSError:
                pass
        finally:
            job.ended = time.time()
            with _jobs_lock:
                _PROCS.pop(jid, None)
            # Rewrite the record with the terminal status, so a later session
            # can tell a completed ingest from one that never finished.
            _write_job_record(job)
            log.info("job %s %s (rc=%s)", jid, job.status, job.returncode)
            # Opt-in autopilot: after a SUCCESSFUL index-changing job, restart
            # the warm query API so it serves the new state. The flag is read
            # fresh from disk so the Settings toggle applies immediately. A job
            # queued with params.restart_rag (a knowledge-map escalation's
            # append, whose user goes on to the Query tab) restarts regardless.
            if (job.status == "done"
                    and job.kind in _INDEX_CHANGING_KINDS):
                try:
                    auto = load_config().get("webui.auto_restart_rag", False)
                except Exception as e:
                    auto = False
                    try:
                        with open(job.log_file, "ab") as lf:
                            lf.write(f"\n[manage_api] auto-restart skipped: config.yaml could not be read ({e})\n".encode())
                    except OSError:
                        pass
                if _wants_rag_restart(job, auto):
                    try:
                        info = _restart_rag_api()
                        msg = (f"\n[manage_api] auto-restarted :{info['port']} "
                               f"(pid {info['killed_pid']} -> {info['new_pid']}) "
                               f"— {'the job asked for it' if job.params.get('restart_rag') is True else 'webui.auto_restart_rag is on'}\n")
                    except Exception as e:
                        msg = f"\n[manage_api] auto-restart failed: {e}\n"
                    try:
                        with open(job.log_file, "ab") as lf:
                            lf.write(msg.encode())
                    except OSError:
                        pass


# Restore history BEFORE the worker starts: the queue is empty at this point,
# so there is no chance of a restored entry being picked up and re-run.
_load_job_records()

threading.Thread(target=_worker, daemon=True, name="job-worker").start()


_CONFIG_FILE = ROOT / "config.yaml"     # the file CFG was loaded from and Settings writes


@lru_cache(maxsize=4)
def _versioning_block(path: str, mtime_ns: int) -> dict:
    import yaml
    return (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("versioning") or {}


def _vcfg() -> Config:
    """CFG with the versioning block as config.yaml holds it now (read per request): a save of
    versioning.* from Settings or the Vault tab applies at once, as the jobs already see it."""
    p = _CONFIG_FILE
    block = _versioning_block(str(p), p.stat().st_mtime_ns) if p.exists() else (CFG.get("versioning") or {})
    return Config({**CFG._data, "versioning": block}, CFG.project_root)


def _versions_timer() -> None:
    """versioning.scan_every_min: queue a monitored scan every N minutes, unless a scan is
    already queued or running. Read every minute, so a Settings change applies without a
    restart; off (or blank) it only sleeps."""
    from src.versioning.state import VersioningError, settings
    last = time.monotonic()
    while True:
        time.sleep(60)
        # Anything that escapes ends this daemon thread, and every scheduled scan with it, with
        # no sign: a locked or torn config.yaml (OSError, YAMLError from _vcfg), or enqueue
        # refusing (ValueError). Logged; the next round tries again a minute later.
        try:
            s = settings(_vcfg())
            every = s["scan_every_min"] if s["enabled"] else None
            if not every or time.monotonic() - last < every * 60:
                continue
            last = time.monotonic()
            with _jobs_lock:
                busy = any(j.kind == "versions_scan" and j.status in ("queued", "running") for j in _JOBS.values())
            if not busy:
                enqueue("versions_scan", {"scope": "monitored"})
        except VersioningError as e:
            log.warning("versions timer: %s", e)
        except Exception:
            log.exception("versions timer: this round failed; the next runs in a minute")


threading.Thread(target=_versions_timer, daemon=True, name="versions-timer").start()

# ============================================================================
# ChromaDB helpers (always paged)
# ============================================================================

def _collection():
    client = persistent_client(CFG.path("paths.chroma_dir"))
    return client.get_collection(COLLECTION)


def _store_building() -> JSONResponse | None:
    """The 409 for a store with a collection being built (or a fingerprint that cannot be read)."""
    chroma_dir = CFG.path("paths.chroma_dir")
    try:
        index_ops.refuse_if_building(chroma_dir, persistent_client(chroma_dir))
    except index_ops.StoreBusy as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=409)
    return None


def _will_replace(indexed: dict[str, dict]) -> list[dict]:
    """What a queued replace will take out once its new rows are in: the document as indexed now."""
    return [{"source_file": sf, "chunks": d["chunks"], "jsonls": d["jsonls"]} for sf, d in indexed.items()]


def _chroma_delete_by_source(source_files: set[str]) -> int:
    """Exact-match delete on metadata.source_file from EVERY collection in the store:
    the active one, the eg2 re-embeds, the HyPE questions and the graph twin (contract
    P10: a chunk deleted from the active collection alone stays searchable through
    the others). Refuses, before anything is deleted, while a collection is mid
    re-embed (status building): a delete now would race its upserts. The active
    collection goes LAST, so a failure leaves the served one untouched and a retry heals.
    Returns the ACTIVE collection's count."""
    chroma_dir = CFG.path("paths.chroma_dir")
    client = persistent_client(chroma_dir)
    index_ops.refuse_if_building(chroma_dir, client)
    counts = index_ops.delete_sources(client, COLLECTION, source_files)
    log.info("deleted by source_file, per collection: %s", counts)
    return counts[COLLECTION]


def _jsonl_remove_sources(source_files: set[str], jsonl_names: set[str]) -> dict[str, int]:
    """Drop the matching rows from each affected chunk JSONL, then from the HyPE
    sidecar and the parents sidecar (a deleted note's questions and parent sections
    go with it). Every rewritten file keeps a `.delete-<stamp>.bak` beside it
    (index_ops.rewrite_jsonl); unparseable lines are kept, not destroyed."""
    def chunk_row(r):
        return DROP if str((r.get("metadata") or {}).get("source_file", "")) in source_files else None

    def top_row(r):
        return DROP if str(r.get("source_file", "")) in source_files else None

    targets = [(p, chunk_row) for p in chunk_files() if p.name in jsonl_names]
    targets += [(p, top_row) for p in (DATA_DIR / HYPE_SIDECAR, index_ops.parents_path(CFG))
                if p.exists()]
    removed: dict[str, int] = {}
    for path, fix in targets:
        n = rewrite_jsonl(path, fix, tag="delete")
        if n:
            removed[path.name] = n
    return removed


def _chunk_file_locked(e: OSError, chroma_deleted: int) -> JSONResponse:
    """The answer when Chroma has already lost the rows but a chunk file could not be
    rewritten (typically held open by a running index or rebuild job: Windows refuses
    os.replace onto an open file). The delete is not atomic across stores, so say what is
    where; "nothing changed" would be false."""
    return JSONResponse({
        "ok": False, "chroma_deleted": chroma_deleted,
        "error": (f"The rows are ALREADY deleted from Chroma, but a chunk file could not be "
                  f"rewritten ({type(e).__name__}: {e}). It still holds them, so the next BM25 "
                  f"rebuild would bring them back into the sparse index only. Once the job "
                  f"holding the file has finished, repeat the same request: it is safe to "
                  f"repeat, and it finishes the delete.")}, status_code=409)


def _chroma_delete_failed(e: Exception) -> JSONResponse:
    """The answer when _chroma_delete_by_source raised part way: it deletes from the other
    collections before the active one, so "nothing changed" would be false."""
    return JSONResponse({"ok": False, "error": (
        f"ChromaDB delete failed part way ({type(e).__name__}: {e}). The active collection is "
        f"deleted last and still holds the rows, but the other collections (re-embeds, HyPE, "
        f"graph twin) may already have lost them; the chunk files are untouched. Repeat the "
        f"same request: it is safe to repeat, and it finishes the delete.")}, status_code=500)

# ============================================================================
# API models
# ============================================================================

class JobIn(BaseModel):
    kind: str
    params: dict[str, Any] = Field(default_factory=dict)


class DeleteIn(BaseModel):
    source_files: list[str] = Field(min_length=1)
    rebuild: bool = True            # queue rebuild_bm25 after (keep indexes in sync)
    # chunk files (by name) whose rows stay: the file a refused `index --append` is about to
    # append again (its REPLACE recipe), which the manifest lists like any other
    keep_jsonls: list[str] = Field(default_factory=list)


class InboxIngestIn(BaseModel):
    force: bool = False             # ingest even if a file looks already-indexed
    ocr_engine: Optional[str] = None  # optional override (auto|tesseract|paddle|vlm|none)
    chunking: Optional[str] = None  # heading|fixed|document|none (oversized sections)
    # Batch-level metadata (inbox files carry no course path): stamped on every
    # chunk of this batch. domain feeds scope routing; tags feed tag search +
    # the retrieval tag boost.
    domain: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    # Optional subset: restrict the lane to these inbox filenames (the custom-
    # jobs designer routes its custom files elsewhere and sends the rest here).
    # None/empty = the whole inbox, the classic behavior.
    files: Optional[list[str]] = None
    # Optional vault-relative destination folder: files are MOVED there BEFORE
    # the ingest job runs, so source_file (and therefore doc_ids) match the
    # file's final home — moving after ingest would orphan the indexed path.
    # Unset = classic behavior (stay in the inbox, archive to _ingested).
    dest_dir: Optional[str] = None


class InboxDeleteIn(BaseModel):
    names: list[str] = Field(min_length=1)   # plain filenames inside the inbox
    # Which folder holds them. None = whichever does, refused when both hold a
    # name: the delete is permanent, so a guess must never pick the wrong file.
    folder: Optional[Literal["inbox", "converted"]] = None


class ImportFetchIn(BaseModel):
    urls: list[str] = Field(min_length=1)
    backend: str = "auto"           # auto | requests | crawl4ai | scrapling | crawlee
    format: str = "md"              # md (markitdown) | pdf (Chromium print)


class ImportConvertIn(BaseModel):
    files: list[str] = Field(min_length=1)   # inbox filenames to convert to .md
    ocr_pages: Optional[str] = None          # e.g. "1-4,9" — OCR these PDF pages too


class ImportPromoteIn(BaseModel):
    names: list[str] = Field(min_length=1)   # _converted .md files -> inbox root


class CustomGroupIn(BaseModel):
    kind: str                                # pdf | code | md | nb
    files: list[str] = Field(min_length=1)   # inbox filenames in this group
    chunking: Optional[str] = None           # heading|fixed|document|none
    ocr_engine: Optional[str] = None         # pdf groups only
    pages: Optional[str] = None              # pdf groups only ("1-50,60")
    domain: Optional[str] = None             # pdf groups only (force_domain)
    tags: list[str] = Field(default_factory=list)  # pdf groups only
    exts: Optional[str] = None               # code groups only (".sql,.js")
    output: Optional[str] = None             # override the timestamped JSONL
    # Vault-relative destination: the group's files MOVE there before the
    # ingest job runs (source_file/doc_ids match the final home). Unset =
    # files stay in the inbox.
    dest_dir: Optional[str] = None


class CustomIngestIn(BaseModel):
    groups: list[CustomGroupIn] = Field(min_length=1)
    force: bool = False             # override the already-indexed dup guard


class RetagIn(BaseModel):
    source_files: list[str] = Field(min_length=1)
    domain: Optional[str] = None            # set/replace domain (None = keep)
    course: Optional[str] = None            # set/replace course_name+course_code (None = keep)
    add_tags: list[str] = Field(default_factory=list)
    remove_tags: list[str] = Field(default_factory=list)
    rebuild: bool = True                    # queue rebuild_bm25 after

# ============================================================================
# Routes — console
# ============================================================================

@app.get("/")
def index_page():
    ui = ROOT / "webui" / "index.html"
    if ui.exists():
        # Without a Cache-Control header the browser falls back to HEURISTIC
        # freshness: with only Last-Modified to go on it treats a file edited
        # weeks ago as fresh for days and serves the stale copy WITHOUT ASKING.
        # That is the "my handler isn't firing" trap that has cost this project
        # time in two separate sessions.
        #
        # `no-cache` means revalidate before reuse. FileResponse sends an ETag
        # but does NOT implement conditional responses (that lives in
        # StaticFiles), so in practice every load re-sends the file — measured
        # 200, not 304. Over loopback, for a single-user admin console, that is
        # a few hundred KB nobody notices, and it is the right trade against a
        # console that silently runs last week's JavaScript.
        return FileResponse(ui, headers={"Cache-Control": "no-cache"})
    return JSONResponse({"error": "webui/index.html not found next to manage_api.py"},
                        status_code=404)


# What "missing" means per metadata field, for the Ledger's gap counters (/api/overview
# `gaps`) and the Documents filter they open (/api/documents?missing=). One table for
# both, so a counter always equals the list it links to. No domain = "" or the literal
# "unknown": by_domain files both under "unknown".
_MISSING = {
    "domain": lambda d: (d["domain"] or "unknown").lower() == "unknown",
    "course": lambda d: not d["course"],
    "tags": lambda d: not d.get("tags"),
}


@app.get("/api/overview")
def overview() -> dict:
    manifest = build_manifest()
    by_domain: dict[str, int] = {}
    by_jsonl: dict[str, int] = {}
    by_type: dict[str, dict] = {}
    gaps = {f"no_{k}": 0 for k in _MISSING}
    total_chunks = 0
    for d in manifest.values():
        total_chunks += d["chunks"]
        by_domain[d["domain"] or "unknown"] = by_domain.get(d["domain"] or "unknown", 0) + d["chunks"]
        for j in d["jsonls"]:
            by_jsonl[j] = by_jsonl.get(j, 0) + d["chunks"]
        # ponytail: a document counts under its FIRST file type, exact while every
        # document has one (true of the whole live store); per-type chunk counts in
        # _scan_one_jsonl if mixed-type documents ever appear.
        t = by_type.setdefault((d["file_types"] or ["unknown"])[0], {"chunks": 0, "docs": 0})
        t["chunks"] += d["chunks"]
        t["docs"] += 1
        for k, is_missing in _MISSING.items():
            gaps[f"no_{k}"] += is_missing(d)

    chroma_count: Any
    try:
        chroma_count = _collection().count()
    except Exception as e:
        chroma_count = f"unavailable ({type(e).__name__})"

    # Sparse count from the build-time sidecar (never unpickle the payload
    # here — that's a multi-GB RAM spike on the 16 GB box).
    sparse_count = sparse_built = None
    try:
        meta_p = Path(str(CFG.path("paths.bm25_index")) + ".meta.json")
        if meta_p.exists():
            sm = json.loads(meta_p.read_text(encoding="utf-8"))
            sparse_count = sm.get("count")
            sparse_built = sm.get("built_at")
    except Exception:
        pass

    def _size(p: Path) -> int:
        if p.is_file():
            return p.stat().st_size
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0

    rag_ready = None
    try:
        import requests
        rag_ready = requests.get(f"{RAG_API}/health", timeout=1.5).json().get("ready")
    except Exception:
        rag_ready = False

    # Snapshot under the lock, render outside it (as jobs_list does): public()
    # takes the lock itself for a queued or running job, and it is not
    # reentrant, so rendering in here deadlocked the console for good.
    with _jobs_lock:
        recent = [_JOBS[j] for j in _ORDER[-6:]][::-1]
    recent = [j.public() for j in recent]

    return {
        "files": len(manifest),
        "chunks": total_chunks,
        "by_domain": dict(sorted(by_domain.items(), key=lambda x: -x[1])),
        "by_jsonl": dict(sorted(by_jsonl.items(), key=lambda x: -x[1])),
        # The Ledger's Domains card: content mix (chunks + documents per file type,
        # biggest first) and the metadata-gap counters.
        "by_file_type": dict(sorted(by_type.items(), key=lambda x: -x[1]["chunks"])),
        "gaps": gaps,
        "chroma_count": chroma_count,
        "sparse_count": sparse_count,
        "sparse_built": sparse_built,
        "disk": {
            "chroma_db": _size(CFG.path("paths.chroma_dir")),
            "bm25_index": _size(CFG.path("paths.bm25_index")),
            "jsonl_total": sum(_size(p) for p in chunk_files()),
        },
        "rag_api": {"url": RAG_API, "ready": rag_ready},
        "recent_jobs": recent,
        "jsonl_files": [p.name for p in chunk_files()],
        # Last-modified time per chunk file (epoch seconds), for the Ledger's
        # "newest first" sort. A file that vanishes mid-scan is left out.
        "jsonl_mtime": {p.name: p.stat().st_mtime for p in chunk_files() if p.exists()},
    }


@app.get("/api/documents")
def documents(q: str = "", domain: str = "", course: str = "",
              jsonl: str = "", tag: str = "", missing: str = "",
              limit: int = 50, offset: int = 0) -> dict:
    # missing=domain|course|tags: only documents without that metadata (the Ledger's
    # gap counters link here). An unknown field is refused: ignoring it would list
    # every document under a label that promised a gap.
    if missing and missing not in _MISSING:
        return JSONResponse({"ok": False, "error": f"missing={missing!r}: use one of "
                             + ", ".join(_MISSING)}, status_code=400)
    manifest = build_manifest()
    ql = q.strip().lower()
    tagl = tag.strip().lstrip("#").lower()
    rows = []
    for d in manifest.values():
        if ql and ql not in d["source_file"].lower() and ql not in d["filename"].lower():
            continue
        if domain and (d["domain"] or "unknown") != domain:
            continue
        if course and course.lower() not in (d["course"] or "").lower():
            continue
        if jsonl and jsonl not in d["jsonls"]:
            continue
        if tagl and tagl not in [str(t).lower() for t in (d.get("tags") or [])]:
            continue
        if missing and not _MISSING[missing](d):
            continue
        rows.append(d)
    rows.sort(key=lambda r: (-r["chunks"], r["source_file"]))
    limit = max(1, min(limit, 500))
    page = rows[offset:offset + limit]
    view = _versions_view()
    if view is not None:                  # versioning on: each row's state (newest scan) and record
        from src.versioning.state import norm_key
        files, recs = view

        def version(sf):
            k = norm_key(sf)
            rec = recs.get(k) or {}
            return {"state": (files.get(k) or {}).get("state"), "basis": rec.get("basis"),
                    "indexed_at": rec.get("indexed_at"), "keep_history": rec.get("keep_history"),
                    "history": len(rec.get("history") or [])}

        page = [{**r, "version": version(r["source_file"])} for r in page]
    return {"total": len(rows), "rows": page}


def _versions_view():
    """(newest scan's files, records) for the version blocks, or None when versioning is off."""
    from src.versioning.scan import payload_view
    return payload_view(_vcfg())


@app.get("/api/facets")
def facets() -> dict:
    manifest = build_manifest()
    domains: dict[str, int] = {}
    courses: dict[str, int] = {}
    tags: dict[str, int] = {}
    for d in manifest.values():
        domains[d["domain"] or "unknown"] = domains.get(d["domain"] or "unknown", 0) + 1
        if d["course"]:
            courses[d["course"]] = courses.get(d["course"], 0) + 1
        for t in (d.get("tags") or []):
            tags[str(t)] = tags.get(str(t), 0) + 1
    return {
        "domains": dict(sorted(domains.items(), key=lambda x: -x[1])),
        "courses": dict(sorted(courses.items(), key=lambda x: -x[1])[:40]),
        "tags": dict(sorted(tags.items(), key=lambda x: -x[1])[:60]),
        "jsonls": [p.name for p in chunk_files()],
    }


@app.get("/api/documents/preview")
def doc_preview(source_file: str, n: int = 3) -> dict:
    """First n chunk texts for one document (read from the JSONLs)."""
    manifest = build_manifest()
    d = manifest.get(source_file)
    if not d:
        return {"error": "unknown source_file", "chunks": []}
    wanted = min(max(n, 1), 10)
    out = []
    for path in chunk_files():
        if path.name not in d["jsonls"]:
            continue
        for raw in iter_jsonl_lines(path):
            if len(out) >= wanted:
                break
            try:
                rec = json.loads(raw.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            if str((rec.get("metadata") or {}).get("source_file", "")) == source_file:
                t = str(rec.get("text") or "")
                out.append(t[:1500] + ("…" if len(t) > 1500 else ""))
        if len(out) >= wanted:
            break
    return {"source_file": source_file, "chunks": out, "meta": d}


def _index_writers_busy() -> list[Job]:
    """The queued or running jobs a document delete or retag must wait for, and why each kind is here.

    Queued or running, as each writes what the delete rewrites and so undoes it:
      index_append      re-upserts its file's rows, then rebuilds the sparse index from the JSONLs
      ingest_*          rewrites its chunk file; ocrstudio_ingest too (its ocrstudio_*_chunks.jsonl)
      index_rebuild     rebuilds both indexes from chunks.jsonl
      versions_update   rewrites the chunk JSONLs and the parents sidecar
      build_hype        writes the HyPE sidecar and collection, from the chunks it read at its start
      graph_embed       writes the graph twin collection, a copy of the chunks
    Running only, as each just reads: rebuild_* reads the JSONLs, and build_tantivy reads the BM25
    pickle (which a delete leaves as it is: listed so a delete never overlaps an index build). A
    running reader must block: it reads the JSONLs as the delete rewrites them, and on Windows it
    holds the one it is reading open, so the delete's replace of that file fails, and by then
    Chroma has already lost the rows (the delete empties Chroma first). Queued, such a job runs
    after the delete and reads what it left.

    What the queued exemption buys, exactly: the console's Delete always sends rebuild: true (a
    retag with rebuild: true queues one the same way), so each delete queues a rebuild_bm25 of its
    own, and an idle worker starts it within milliseconds. In practice, then, the next delete meets
    that rebuild RUNNING and is a 409 naming it until it finishes (minutes on a large vault). The
    exemption matters only while the worker is busy with another job, one that does not block a
    delete (a web fetch, an eval run), so the rebuild still waits in the queue: a delete then goes
    ahead, where counting the queued rebuild made it a 409 until that rebuild had run."""
    with _jobs_lock:
        return [j for j in _JOBS.values()
                if j.status == "running" and (j.kind.startswith("rebuild_") or j.kind == "build_tantivy")
                or j.status in ("queued", "running") and (
                    j.kind.startswith("ingest_") or j.kind in (
                        "index_append", "ocrstudio_ingest", "index_rebuild", "versions_update",
                        "build_hype", "graph_embed"))]


def _writers_busy_answer(what: str, done: str, readers: bool = True) -> JSONResponse | None:
    """The 409 a delete or a retag gives while _index_writers_busy names a job, else None.
    readers=False: not for the jobs that only read (a running rebuild_* or build_tantivy)."""
    busy = [j for j in _index_writers_busy()
            if readers or not (j.kind.startswith("rebuild_") or j.kind == "build_tantivy")]
    if not busy:
        return None
    return JSONResponse({"ok": False, "error": (
        f"{', '.join(f'job {j.id} ({j.kind}, {j.status})' for j in busy)} writes the index, and "
        f"would undo a {what} made now. Wait for it to finish (or cancel it), then repeat. "
        f"Nothing was {done}.")}, status_code=409)


def _store_writer(route):
    """For every route that writes the stores itself: one at a time, and no job starts meanwhile. The
    other one is refused, not queued: a delete can take minutes. The second of waiting is for the worker,
    which holds the claim only while it marks a job running."""
    @wraps(route)
    def one_at_a_time(body):
        if not _store_claim.acquire(timeout=1):
            return JSONResponse({"ok": False, "error": (
                "Another delete or retag is running. Nothing was changed. "
                "Repeat this request when it has finished (one request can name several documents).")},
                status_code=409)
        try:
            return route(body)
        finally:
            _store_claim.release()
    return one_at_a_time


@app.post("/api/documents/delete")
@_store_writer
def documents_delete(body: DeleteIn) -> dict:
    """
    Remove documents from the INDEX (never from the vault): paged delete from
    EVERY collection in the store, plus row removal from the JSONLs, the HyPE
    sidecar and the parents sidecar (so a rebuild can't resurrect them), each
    rewritten with a `.bak`, + optional queued BM25 rebuild. Refused (409) while
    a collection is mid re-embed. Restart the query endpoint afterwards.
    `keep_jsonls` names chunk files whose rows stay (an unknown name is a 400).
    """
    # Refused (409) while an index-writing job is queued or running too, before anything is
    # touched: such a job undoes the delete (_index_writers_busy names the kinds, and why each).
    # refuse_if_building covers the re-embeds.
    if busy := _writers_busy_answer("delete", "deleted"):
        return busy
    targets = {s for s in body.source_files if s}
    keep = {n.lower() for n in body.keep_jsonls}
    unknown = sorted(keep - {p.name.lower() for p in chunk_files()})
    if unknown:
        return JSONResponse({"ok": False, "error": (
            f"keep_jsonls names {', '.join(unknown)}, which is not a chunk file in {DATA_DIR}: "
            f"pass the exact name of the file to keep, or leave it out (a file outside the data "
            f"folder is never touched by a delete). Nothing was deleted.")}, status_code=400)
    manifest = build_manifest()
    jsonl_names: set[str] = set()
    for sf in targets:
        d = manifest.get(sf)
        if d:
            jsonl_names.update(j for j in d["jsonls"] if j.lower() not in keep)

    # Eval questions whose gold cites a deleted source: a warning, never a refusal
    # (D10: update the gold). Read BEFORE the delete — a broken sets file raises
    # SchemaError, and that must not surface with the rows already gone. Rejected
    # questions are skipped: there is no gold of theirs left to update.
    gone = {norm_file(s) for s in targets}
    eval_gold = sorted({q.id for q in _eval_questions()
                        if q.provenance.get("status") != "rejected"
                        for g in q.gold for s in g.sources() if norm_file(s.file) in gone})

    try:
        chroma_deleted = _chroma_delete_by_source(targets)
    except index_ops.StoreBusy as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=409)
    except Exception as e:                   # other collections may be emptied already: say so
        return _chroma_delete_failed(e)

    try:
        removed = _jsonl_remove_sources(targets, jsonl_names)
    except OSError as e:
        return _chunk_file_locked(e, chroma_deleted)
    build_manifest(force=False)            # touched files re-scan on next read

    rebuild_job = enqueue("rebuild_bm25", {}).id if body.rebuild else None
    return {
        "ok": True,
        "chroma_deleted": chroma_deleted,
        "jsonl_removed": removed,
        "rebuild_job": rebuild_job,
        "eval_gold": eval_gold,
        "note": "Vault files were NOT touched. Restart serve_api (:8051) once "
                "the rebuild job finishes so the warm pipeline reloads.",
    }

def _retag_meta(m: dict, set_domain: Optional[str], set_course: Optional[str],
                add: list[str], rem: set[str]) -> dict:
    """Apply one retag to a chunk metadata dict, in place. `course` sets BOTH
    course_name and course_code — the loaders keep them equal for folder-map
    matches, and the manifest/eval read course_name first."""
    if set_domain:
        m["domain"] = set_domain
    if set_course:
        m["course_name"] = set_course
        m["course_code"] = set_course
    tags = m.get("tags") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]
    tags = [t for t in tags if t.lower() not in rem]
    tags += [t for t in add if t not in tags]
    if tags or "tags" in m:
        m["tags"] = tags
    return m


@app.post("/api/documents/retag")
@_store_writer
def documents_retag(body: RetagIn) -> dict:
    """
    Set domain and/or course and/or add/remove tags on whole documents.
    METADATA ONLY — chunk text never changes, so doc_ids (and embeddings)
    are untouched:
      1. stream-rewrite the affected JSONLs (source of truth), each keeping a
         `.retag-<stamp>.bak` beside it (index_ops.rewrite_jsonl),
      2. paged ChromaDB metadata update for the same doc_ids in EVERY collection
         that holds chunks (the eg2 re-embeds and the graph twin copy the active
         one's metadata; HyPE questions have their own), the active one LAST so a
         failure leaves the served one as it was and a retry heals,
      3. optional queued rebuild_bm25 (the sparse payload carries its own
         metadata copy — without it, tag boosts won't see sparse-lane hits).
    Refused (409), before anything is written, while a collection is mid re-embed or an
    index-writing job is queued or running (it would write the old labels back). Not for a
    running rebuild_bm25, which a retag queues itself and which only reads: if it holds a chunk
    file open, the rewrite gives up (409) before Chroma is touched, and a retry heals.
    """
    if busy := _writers_busy_answer("retag", "changed", readers=False):
        return busy
    targets = {s for s in body.source_files if s}
    set_domain = body.domain.strip().lower() if body.domain else None
    set_course = body.course.strip() if body.course and body.course.strip() else None
    add = [t.strip().lstrip("#").lower() for t in body.add_tags if t.strip()]
    rem = {t.strip().lstrip("#").lower() for t in body.remove_tags if t.strip()}
    if not (set_domain or set_course or add or rem):
        return JSONResponse({"ok": False, "error": "nothing to change"},
                            status_code=400)

    manifest = build_manifest()
    jsonl_names: set[str] = set()
    missing = []
    for sf in targets:
        d = manifest.get(sf)
        if d:
            jsonl_names.update(d["jsonls"])
        else:
            missing.append(sf)
    if not jsonl_names:
        return JSONResponse({"ok": False, "error": "no matching documents",
                             "missing": missing}, status_code=404)

    from src.embeddings.sidecar import role_for
    chroma_dir = CFG.path("paths.chroma_dir")
    client = persistent_client(chroma_dir)
    if building := _store_building():
        return building
    client.get_collection(COLLECTION)          # the served collection must exist: raises
    names = [c.name for c in client.list_collections()
             if c.name != COLLECTION and role_for(CFG, c.name) != "hype"] + [COLLECTION]

    changed_meta: dict[str, dict] = {}       # doc_id -> cleaned new metadata

    def fix(rec):
        m = rec.get("metadata") or {}
        if str(m.get("source_file", "")) not in targets:
            return None
        rec["metadata"] = _retag_meta(m, set_domain, set_course, add, rem)
        changed_meta[str(rec.get("doc_id", ""))] = rec["metadata"]
        return rec

    try:
        rows_changed = sum(rewrite_jsonl(p, fix, tag="retag")
                           for p in chunk_files() if p.name in jsonl_names)
    except OSError as e:
        return JSONResponse({"ok": False, "error": (
            f"A chunk file could not be rewritten ({type(e).__name__}: {e}); a running rebuild may "
            f"hold it open. The index still has the old labels, but other chunk files may have the "
            f"new ones already: retag again once that job has finished.")}, status_code=409)

    # Chroma metadata update (paged; only ids that actually exist there —
    # known dedup means a few JSONL rows never got vectors).
    def clean(meta: dict) -> dict:
        out: dict[str, Any] = {}
        for k, v in meta.items():
            if v is None:
                continue
            if isinstance(v, (str, int, float, bool)):
                out[k] = v
            elif isinstance(v, (list, tuple)):
                out[k] = ", ".join(str(x) for x in v)
            else:
                out[k] = str(v)
        return out

    updated: dict[str, int] = {}             # collection -> rows updated, active last
    try:
        ids = [i for i in changed_meta if i]
        for name in names:
            col = client.get_collection(name)
            updated[name] = 0
            for k in range(0, len(ids), PAGE):
                batch = ids[k:k + PAGE]
                found = col.get(ids=batch, include=[])["ids"]
                if found:
                    col.update(ids=found,
                               metadatas=[clean(changed_meta[i]) for i in found])
                    updated[name] += len(found)
    except Exception as e:
        return {"ok": False, "rows_changed": rows_changed,
                "chroma_updated_by_collection": updated,
                "error": f"JSONLs updated but ChromaDB update failed "
                         f"({type(e).__name__}: {e}) — retag again to heal.",
                "missing": missing}
    log.info("retag updated, per collection: %s", updated)

    rebuild_job = enqueue("rebuild_bm25", {}).id if body.rebuild else None
    return {"ok": True, "rows_changed": rows_changed,
            "chroma_updated": updated[COLLECTION],
            "chroma_updated_by_collection": updated,
            "missing": missing, "rebuild_job": rebuild_job,
            "note": "Restart serve_api (:8051) after the rebuild finishes so "
                    "warm retrieval sees the new metadata."}


# ---- jobs ----

@app.post("/api/jobs")
def jobs_create(body: JobIn) -> dict:
    try:
        job = enqueue(body.kind, body.params)
    except (ValueError, KeyError) as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    return {"ok": True, "job": job.public()}


@app.post("/api/jobs/preview")
def jobs_preview(body: JobIn) -> dict:
    """The command a job would run, refused exactly as POST /api/jobs refuses it. Queues nothing."""
    try:
        return {"ok": True, "argv": _build_argv(body.kind, body.params)}
    except (ValueError, KeyError) as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)


@app.get("/api/jobs")
def jobs_list() -> dict:
    # Snapshot under the lock, render outside it: public() takes the lock
    # itself (queue position, typical duration) and it is not reentrant.
    with _jobs_lock:
        jobs = [_JOBS[j] for j in _ORDER[::-1]]
    return {"jobs": [j.public() for j in jobs]}


@app.get("/api/releases")
def releases() -> dict:
    """The version on disk, what each part of this install runs or holds, and
    the release notes. A part is `current`, `behind` (an older version, or a
    running service started from another commit: restart or reinstall it),
    `missing` (not there to check), `not running` (the query API did not
    answer) or `invalid` (its VERSION file is malformed). One part failing to
    check never hides the others."""
    import requests
    cfg = load_config()                      # fresh: Settings edits apply at once
    disk = release.read_version()
    head = release.git_head(ROOT)

    def state(version, commit=None):
        if version != disk:
            return "behind"
        if commit and head and commit != head["commit"]:
            return "behind"
        return "current"

    comps = [{"name": "console", "where": "this console process",
              "version": PRODUCT_VERSION, "commit": _STARTED_COMMIT,
              "state": state(PRODUCT_VERSION, _STARTED_COMMIT),
              "note": "restart the console to run the files on disk"
                      if state(PRODUCT_VERSION, _STARTED_COMMIT) == "behind" else ""}]

    q = {"name": "query API", "where": RAG_API, "version": None, "commit": None}
    try:
        h = requests.get(f"{RAG_API}/health", timeout=3).json()
    except (requests.RequestException, ValueError) as e:
        q.update(state="not running", note=f"no answer from {RAG_API}/health "
                                           f"({type(e).__name__})")
    else:
        q.update(version=h.get("version"), commit=h.get("commit"))
        if q["version"] is None:
            q.update(state="behind", note="it predates version reporting: restart :8051")
        else:
            q.update(state=state(q["version"], q["commit"]))
            q["note"] = "restart :8051 to serve the files on disk" if q["state"] == "behind" else ""
    comps.append(q)

    for d in cfg.get("webui.release_check.skill_dirs") or []:
        for name in ("personal-rag", "rag-ops"):
            p = Path(d).expanduser() / name / "SKILL.md"
            row = {"name": f"skill {name}", "where": str(p), "version": None, "commit": None}
            if not p.is_file():
                row.update(state="missing", note="not installed here")
            else:
                row["version"] = release.skill_version(p)
                row["state"] = state(row["version"]) if row["version"] else "behind"
                row["note"] = ("" if row["state"] == "current" else
                               "it predates version lines: reinstall it" if not row["version"]
                               else "reinstall it from this checkout")
            comps.append(row)

    bundle = cfg.get("webui.release_check.bundle_app_dir")
    if bundle:
        p = cfg.path("webui.release_check.bundle_app_dir").resolve()
        row = {"name": "bundle", "where": str(p), "version": None, "commit": None}
        if not p.is_dir():
            row.update(state="missing", note="no packaged app folder here")
        elif not (p / "VERSION").is_file():
            row.update(state="behind", note="it predates versioning: rebuild the archive")
        else:
            try:
                row["version"] = release.read_version(p / "VERSION")
            except RuntimeError as e:
                row.update(state="invalid", note=str(e))
            else:
                row["state"] = state(row["version"])
                row["note"] = "rebuild the archive" if row["state"] == "behind" else ""
        comps.append(row)

    try:
        notes = release.parse_changelog(release.CHANGELOG_FILE.read_text(encoding="utf-8"))
        notes_error = None
    except FileNotFoundError:
        notes, notes_error = [], f"{release.CHANGELOG_FILE.name} is not in this install"
    return {"version": disk, "checkout": head, "components": comps,
            "notes": notes, "notes_error": notes_error}


@app.get("/api/jobs/provenance")
def jobs_provenance() -> dict:
    """Which command produced each chunk file — and which ones nothing records.

    This answers the question that motivated job records at all. A chunk file
    with no record is not regenerable: the flags it was ingested with (scope,
    chunking strategy, forced domain/tags) are gone, so the JSONL itself is the
    only surviving copy of that decision and must be treated as primary data,
    not as a build artefact.

    Records only exist for jobs run AFTER this was added, and only for jobs run
    through the console — a `main.py` invocation from a terminal leaves none.
    `unrecorded` is therefore expected to be large at first and to shrink; it
    is a backlog, not a fault.
    """
    by_output: dict[str, list[dict]] = {}
    for p in sorted(JOBS_DIR.glob("*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        out = rec.get("output")
        # An append carries the file it READ as its output: it cannot make that file again.
        if out and rec.get("kind") != "index_append":
            by_output.setdefault(out, []).append(rec)

    recorded, unrecorded = [], []
    for f in chunk_files():
        runs = sorted(by_output.get(f.name, []),
                      key=lambda r: r.get("created") or 0, reverse=True)
        rows = None
        try:
            with open(f, "rb") as fh:
                rows = sum(1 for line in fh if line.strip())
        except OSError:
            pass
        entry = {"file": f.name, "rows": rows,
                 "bytes": f.stat().st_size if f.exists() else None}
        if runs:
            latest = runs[0]
            entry.update({
                "job_id": latest.get("id"),
                "kind": latest.get("kind"),
                "status": latest.get("status"),
                "when": latest.get("created_iso"),
                "replay": " ".join(latest.get("argv") or []),
                "cwd": latest.get("cwd"),
                "vault_path": latest.get("vault_path"),
                "config_sha256_16": (latest.get("ingestion") or {}).get("config_sha256_16"),
                "runs": len(runs),
            })
            recorded.append(entry)
        else:
            unrecorded.append(entry)

    current = _ingestion_fingerprint().get("config_sha256_16")
    for e in recorded:
        # A replay under a different config can produce different chunks and
        # therefore different doc_ids, so say so rather than implying the
        # command alone is sufficient.
        e["config_changed_since"] = bool(
            e.get("config_sha256_16") and e["config_sha256_16"] != current)

    return {
        "config_sha256_16": current,
        "recorded": recorded,
        "unrecorded": unrecorded,
        "summary": {
            "files": len(recorded) + len(unrecorded),
            "with_a_recorded_command": len(recorded),
            "rows_recorded": sum(e["rows"] or 0 for e in recorded),
            "rows_unrecorded": sum(e["rows"] or 0 for e in unrecorded),
        },
        "note": "A file under `unrecorded` cannot be regenerated from records. "
                "Treat it as primary data: never truncate or rebuild it "
                "casually, and prove any change that would alter doc_ids "
                "set-identical instead of planning to re-ingest.",
    }


@app.get("/api/jobs/{jid}")
def jobs_get(jid: str) -> dict:
    job = _JOBS.get(jid)
    if not job:
        return JSONResponse({"error": "no such job"}, status_code=404)
    return job.public()


@app.get("/api/jobs/{jid}/log")
def jobs_log(jid: str, offset: int = 0,
             tail: Annotated[int, Query(ge=0, le=500)] = 0,
             wait: Annotated[float, Query(ge=0, le=60)] = 0) -> dict:
    """Bytes from `offset` (resume where the last read stopped), or with `tail`
    the last N lines as a terminal shows them. `wait` makes it a long poll: it
    returns as soon as the log grows past `offset` or the job's status changes,
    else after `wait` seconds — one call instead of a polling loop. `job` is the
    job's record with its progress and ETA."""
    job = _JOBS.get(jid)
    if not job:
        return JSONResponse({"error": "no such job"}, status_code=404)
    p = Path(job.log_file)
    if wait > 0 and job.status in ("queued", "running"):
        status0, deadline = job.status, time.monotonic() + wait
        while (time.monotonic() < deadline and job.status == status0
               and (not p.exists() or p.stat().st_size <= offset)):
            time.sleep(0.25)
    if not p.exists():
        return {"offset": 0, "data": "", "status": job.status, "job": job.public()}
    size = p.stat().st_size
    if tail:
        return {"offset": size, "data": "\n".join(_rendered_lines(p)[-tail:]),
                "status": job.status, "job": job.public()}
    offset = max(0, min(offset, size))
    with open(p, "rb") as f:
        f.seek(offset)
        blob = f.read(1 << 16)
    return {"offset": offset + len(blob),
            "data": blob.decode("utf-8", errors="replace"),
            "status": job.status, "job": job.public()}


@app.post("/api/jobs/{jid}/retry")
def jobs_retry(jid: str) -> dict:
    """
    Re-enqueue a failed/cancelled job with the SAME kind+params. This is the
    sanctioned checkpoint-recovery path: every job here is idempotent by
    design (ingest archives processed PDFs so a retry only touches leftovers;
    index_append upserts deterministic ids, so its committed dense half is
    never duplicated; rebuild_bm25 is derived from the JSONLs). A new job id
    and log file are created; the failed job's log stays for the post-mortem.
    A job queued for another vault than this console's is a 409.
    """
    job = _JOBS.get(jid)
    if not job:
        return JSONResponse({"error": "no such job"}, status_code=404)
    if job.status not in ("failed", "cancelled", "skipped"):
        return JSONResponse({"ok": False,
                             "error": f"job is {job.status} — only failed/"
                                      f"cancelled/skipped jobs can be retried"},
                            status_code=409)
    # Its parameters are relative to the vault it was queued for, and enqueue would stamp the new
    # job with the one this console runs on, so the worker's own check (_other_vault) lets it run.
    here = str(CFG.get("parser.vault_path") or "")
    if job.vault and _norm_vault(job.vault) != _norm_vault(here):
        return JSONResponse({"ok": False,
                             "error": f"job {jid} was queued for the vault {job.vault}, and this "
                                      f"console runs on {here or 'no vault'}: to retry it, switch back "
                                      f"to that vault, restart the console, then retry"},
                            status_code=409)
    new = enqueue(job.kind, job.params)
    return {"ok": True, "job": new.public(), "retried_from": jid}


@app.post("/api/jobs/{jid}/cancel")
def jobs_cancel(jid: str) -> dict:
    """Cancel a queued or running job: a running one's whole process tree is ended.
    A job that already ended is a 409: relabelling a finished index job "cancelled"
    would let /retry run it again, and it would skip the auto-restart its change needs."""
    with _jobs_lock:
        job = _JOBS.get(jid)
        if not job:
            return JSONResponse({"error": "no such job"}, status_code=404)
        if job.status not in ("queued", "running"):
            return JSONResponse({"ok": False, "error": f"job is {job.status}: only a queued or "
                                                      f"running job can be cancelled"},
                                status_code=409)
        proc = _PROCS.get(jid)
        # Its process has already ended: the job finished on its own, and the worker is about to
        # record how (done or failed, under this lock). A cancel now would relabel a finished job.
        if proc is not None and proc.poll() is not None:
            return JSONResponse({"ok": False, "error": f"job {jid} has already finished (its process "
                                                      f"ended): there is nothing to cancel"},
                                status_code=409)
        was = job.status
        job.status = "cancelled"
        if was == "queued":
            job.ended = time.time()         # never runs: the worker skips it
    if proc is not None:
        _terminate_tree(proc)
    if was == "queued":
        _write_job_record(job)              # a running job's record is written as it ends
    return {"ok": True, "job": job.public()}

# ---- uploads into the vault inbox ----

def _inbox() -> Path:
    vault = Path(CFG.get("pdf.vault_path") or CFG.get("parser.vault_path"))
    inbox = vault / (_vault_rel(CFG.get("webui.inbox_dir")) or "Inbox")
    inbox.mkdir(parents=True, exist_ok=True)
    return inbox


from fastapi import Form as _Form        # the upload's subdir field and the OCR Studio import's pages

_UPLOAD_SUBDIRS = {"_canvas": ".canvas"}  # staging folder -> the one extension it takes


@app.post("/api/upload")
def upload(files: list[UploadFile], subdir: str = _Form("")) -> dict:
    """Save files INTO the vault inbox; ingest them with an Inbox-scoped job.

    subdir "_canvas" stages canvases in <inbox>/_canvas/ instead (0.37): the canvas lane never
    walks that folder, and POST /api/canvas/place moves one into the vault. Every file must be a
    .canvas there, checked before anything is written; any other subdir is refused.

    Plain def, so the copy runs in the threadpool, not on the event loop. Each file is held to
    webui.upload_max_mb WHILE it is copied (413: that file is deleted, the ones saved before it
    stay and are named), and its name is claimed with "xb", which fails when the name exists:
    two uploads of one name each get their own file, where an exists() check let both write it."""
    inbox = _inbox()
    cap_mb = CFG.get("webui.upload_max_mb", 500)
    # null is "off", as elsewhere in config.yaml: no cap. Anything else must be a number of MB above 0
    # (float() read true as 1 MB, and null was a 500 on every upload): said before a file is written.
    if cap_mb is not None and (isinstance(cap_mb, bool) or not isinstance(cap_mb, (int, float)) or cap_mb <= 0):
        return JSONResponse({"ok": False, "saved": [], "inbox": str(inbox),
                             "error": f"webui.upload_max_mb must be null (no cap) or a number of MB above "
                                      f"0, got {cap_mb!r} (config.yaml): nothing was saved"}, status_code=500)
    if subdir:
        if subdir not in _UPLOAD_SUBDIRS:
            return JSONResponse({"ok": False, "saved": [], "inbox": str(inbox),
                                 "error": f"subdir {subdir!r} is not a staging folder: use one of "
                                          f"{sorted(_UPLOAD_SUBDIRS)} or none"}, status_code=400)
        ext = _UPLOAD_SUBDIRS[subdir]
        wrong = [uf.filename for uf in files if not (uf.filename or "").lower().endswith(ext)]
        if wrong:
            return JSONResponse({"ok": False, "saved": [], "inbox": str(inbox),
                                 "error": f"only {ext} files go to {subdir}/, not: {', '.join(wrong)} "
                                          f"(nothing was saved)"}, status_code=400)
        inbox = inbox / subdir
        inbox.mkdir(exist_ok=True)
    saved = []
    for uf in files:
        name = re.sub(r"[^\w.\- ()\[\]]", "_", Path(uf.filename or "upload").name)
        dest = inbox / name
        for i in itertools.count(2):        # never overwrite
            try:
                out = open(dest, "xb")
                break
            except FileExistsError:
                dest = inbox / f"{Path(name).stem} ({i}){Path(name).suffix}"
        size, over = 0, False
        with out:
            while blob := uf.file.read(1 << 20):
                size += len(blob)
                if cap_mb is not None and size > cap_mb * 1024 * 1024:
                    over = True
                    break
                out.write(blob)
        if over:
            dest.unlink()
            return JSONResponse({"ok": False, "saved": saved, "inbox": str(inbox),
                                 "error": f"{name} is larger than webui.upload_max_mb ({cap_mb} MB) "
                                          f"and was not saved"
                                          + (f"; saved before it: {', '.join(saved)}" if saved else "")},
                                status_code=413)
        saved.append(dest.name)
    return {"ok": True, "saved": saved, "inbox": str(inbox),
            "hint": "Click 'Ingest inbox now' (POST /api/ingest_inbox) to "
                    "index these."}


@app.get("/api/inbox")
def inbox_list() -> dict:
    inbox = _inbox()
    rows = [{"name": f.name, "bytes": f.stat().st_size}
            for f in sorted(inbox.iterdir()) if f.is_file()]
    return {"inbox": str(inbox), "files": rows}


def _same_path_refusal(manifest: dict, scope_rel: str, names: list[str]):
    """A 409 when any of these inbox PDFs, at scope_rel/name (the OS form the PDF lane stores),
    already has rows under exactly that source_file; else None.

    `force` is "ingest anyway" for a file that only looks indexed (its stem is, elsewhere).
    The SAME path is a re-ingest of that source: an edited file mints new doc_ids, `index
    --append` refuses to keep the old rows beside them, and by then the ingest job has
    already archived the PDFs to _ingested/ (it does so inside the job). One such file would
    strand its whole batch, so nothing is queued or moved: delete the old rows first. A
    DIFFERENT document that only shares the name must not have the indexed one deleted."""
    again = [n for n in names if str(Path(scope_rel) / n) in manifest]
    if not again:
        return None
    return JSONResponse(
        {"ok": False, "already_indexed": again,
         "error": f"{len(again)} file(s) are already indexed at exactly this path "
                  f"({', '.join(again)}); force cannot add them again. If a file is an EDITED "
                  f"version of the indexed one, delete its rows first (POST /api/documents/"
                  f"delete) so the new ingest is a REPLACE, then repeat. If it is a DIFFERENT "
                  f"document that only shares the name, do not delete: that drops the indexed "
                  f"one for good (its original sits in Inbox/_ingested/, which no lane "
                  f"rediscovers); rename it in the inbox or give the group a dest_dir, then "
                  f"repeat. Nothing was queued or moved."}, status_code=409)


@app.post("/api/ingest_inbox")
def ingest_inbox(body: InboxIngestIn) -> dict:
    """
    The ONE sanctioned way to index inbox uploads. Owns the job parameters
    server-side because the old UI-hardcoded ones (`only_books:true`) silently
    matched 0 files — Inbox is not a book folder, so three jobs ran "done"
    while ingesting nothing.

    Guards, in order:
      * empty inbox            -> 400, nothing queued
      * filename already known -> 409 with the matches (force:true overrides);
                                  doc_ids are path-dependent, so re-ingesting a
                                  file that lives elsewhere in the corpus WOULD
                                  create real duplicates
    Then queues ingest -> index_append (serial worker keeps the order). Each
    batch gets its own timestamped JSONL so a later batch can never clobber an
    earlier one, and processed PDFs are archived to Inbox/_ingested/.
    """
    inbox = _inbox()
    subset = {n.strip() for n in (body.files or []) if n.strip()} or None
    pdfs = [f for f in sorted(inbox.iterdir())
            if f.is_file() and f.suffix.lower() == ".pdf"
            and (subset is None or f.name in subset)]
    non_pdfs = [f.name for f in sorted(inbox.iterdir())
                if f.is_file() and f.suffix.lower() != ".pdf"
                and (subset is None or f.name in subset)]
    if not pdfs:
        return JSONResponse(
            {"ok": False, "error": "No PDFs in the inbox — drop files in first."
             if subset is None else "None of the requested files are inbox PDFs.",
             "non_pdfs_ignored": non_pdfs}, status_code=400)

    # Duplicate guard: match inbox filenames against everything already indexed.
    manifest = build_manifest()
    known: dict[str, str] = {}
    for sf, d in manifest.items():
        known.setdefault(Path(sf).stem.lower(), sf)
        fn = str(d.get("filename") or "")
        if fn:
            known.setdefault(Path(fn).stem.lower(), sf)
    conflicts = [{"file": f.name, "existing_source": known[f.stem.lower()]}
                 for f in pdfs if f.stem.lower() in known]
    if conflicts and not body.force:
        return JSONResponse(
            {"ok": False,
             "error": f"{len(conflicts)} inbox file(s) look already indexed.",
             "conflicts": conflicts,
             "hint": "Remove them from the inbox, or repeat with force:true "
                     "to ingest anyway (this WILL duplicate their chunks if "
                     "they are the same files)."}, status_code=409)

    vault = Path(CFG.get("pdf.vault_path") or CFG.get("parser.vault_path"))
    include_rel = inbox.relative_to(vault).as_posix()   # exact folder, not "Inbox"
    # uuid tail: per-file metadata sends several of these calls in the same
    # second, and same-name outputs would make the batches clobber each other
    out = (f"data/inbox_{time.strftime('%Y%m%d_%H%M%S')}"
           f"_{uuid.uuid4().hex[:4]}_chunks.jsonl")
    # Validate the enums BEFORE any file moves — a 400 after moving would
    # strand files in the destination with nothing queued for them.
    if body.ocr_engine and body.ocr_engine not in ("auto", "tesseract", "paddle", "vlm", "none"):
        return JSONResponse({"ok": False,
                             "error": "ocr_engine must be auto|tesseract|paddle|vlm|none"},
                            status_code=400)
    if body.chunking and body.chunking not in ("heading", "fixed", "document", "none"):
        return JSONResponse({"ok": False,
                             "error": "chunking must be heading|fixed|document|none"},
                            status_code=400)
    names = [f.name for f in pdfs]
    try:
        _files_csv(names)              # a comma in a name cannot pass --include-files
    except ValueError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    if not body.dest_dir:              # a destination move renames on collision; the inbox path does not
        refused = _same_path_refusal(manifest, include_rel, names)
        if refused:
            return refused
    moved_to = None
    if body.dest_dir:
        # Move FIRST so source_file/doc_ids carry the final path; no archive
        # step afterwards — the destination IS the file's home.
        try:
            dest_abs, dest_rel = _resolve_vault_dest(body.dest_dir)
        except ValueError as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
        names = _move_to_dest(names, dest_abs)
        include_rel, moved_to = dest_rel, dest_rel
    params: dict[str, Any] = {"include_path": include_rel, "output": out,
                              "no_images": True,
                              "archive_processed": not body.dest_dir,
                              "include_files": names}
    if body.ocr_engine:
        params["ocr_engine"] = body.ocr_engine
    if body.chunking:
        params["chunking"] = body.chunking   # validated in _build_argv
    if body.domain:
        params["force_domain"] = body.domain.strip().lower()
    if body.tags:
        params["force_tags"] = [t.strip().lstrip("#").lower()
                                for t in body.tags if t.strip()]
    try:
        j1 = enqueue("ingest_pdfs", params)   # ValueError (bad ocr_engine/chunking) -> 400
    except (ValueError, KeyError) as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    j2 = enqueue("index_append", {"file": out}, after=j1.id)
    return {"ok": True,
            "files": names,
            "missing": sorted((subset or set()) - {f.name for f in pdfs} - set(non_pdfs)),
            "moved_to": moved_to,
            "non_pdfs_ignored": non_pdfs,
            "forced_past_conflicts": conflicts if body.force else [],
            "output": out,
            "jobs": [j1.public(), j2.public()],
            "note": "index --append rebuilds the sparse index itself; restart "
                    "serve_api (:8051) once the append job finishes."}


# ---- destination-folder support (move BEFORE ingest, doc_id-stable) ----

def _resolve_vault_dest(dest_dir: str) -> tuple[Path, str]:
    """Validate a vault-relative destination folder; create it if missing.
    Returns (absolute_path, vault_relative_posix). Rejects escapes."""
    vault = _vault_root().resolve()
    rel = (dest_dir or "").strip().replace("\\", "/").strip("/")
    if not rel:
        raise ValueError("empty destination")
    if ".." in rel.split("/") or re.match(r"^([A-Za-z]:|/)", rel):
        raise ValueError(f"destination must be vault-relative: {dest_dir!r}")
    dest = (vault / rel).resolve()
    if not _vault_contains(vault, dest):         # components: <vault>2 is a sibling, not inside
        raise ValueError("destination escapes the vault")
    dest.mkdir(parents=True, exist_ok=True)
    return dest, dest.relative_to(vault).as_posix()


def _move_to_dest(names: list[str], dest: Path) -> list[str]:
    """Move inbox files into their destination folder (collision-safe rename).
    Returns the FINAL filenames — ingest jobs must scope on these."""
    inbox = _inbox()
    final: list[str] = []
    for name in names:
        src = inbox / name
        tgt = dest / name
        for i in itertools.count(2):
            if not tgt.exists():
                break
            tgt = dest / f"{src.stem} ({i}){src.suffix}"
        shutil.move(str(src), str(tgt))
        final.append(tgt.name)
    return final


# ---- inbox housekeeping + import lane (fetch / convert / promote) ----

def _converted_dir() -> Path:
    d = _inbox() / "_converted"
    d.mkdir(parents=True, exist_ok=True)
    return d


@app.post("/api/inbox/delete")
def inbox_delete(body: InboxDeleteIn) -> dict:
    """Remove added-by-accident files from the inbox (and/or its _converted
    staging). Deletes the FILES ON DISK inside the inbox only — nothing that
    was already indexed is touched (that's /api/documents/delete). `folder`
    says which of the two a name is in; without it, a name both hold is
    refused before anything is deleted."""
    inbox = _inbox()
    conv = _converted_dir()
    dirs = {"inbox": (inbox,), "converted": (conv,), None: (inbox, conv)}[body.folder]
    names = [(n or "").strip() for n in body.names]
    both = [n for n in names if body.folder is None and n and Path(n).name == n
            and (inbox / n).is_file() and (conv / n).is_file()]
    if both:
        return _refuse(ValueError(f"{', '.join(both)}: in both the inbox and its _converted "
                                  f"folder; say which with folder (inbox or converted)"))
    removed, missing = [], []
    for name in names:
        if not name or Path(name).name != name:
            missing.append(name)
            continue
        p = next((d / name for d in dirs if (d / name).is_file()), None)
        if p is None:
            missing.append(name)
            continue
        p.unlink()
        removed.append(name)
    return {"ok": True, "removed": removed, "missing": missing}


@app.get("/api/import/converted")
def import_converted() -> dict:
    """List staged conversions (.md and printed .pdf) awaiting promotion."""
    conv = _converted_dir()
    rows = [{"name": f.name, "bytes": f.stat().st_size,
             "ext": f.suffix.lower()}
            for f in sorted(conv.iterdir())
            if f.is_file() and f.suffix.lower() in (".md", ".pdf")]
    return {"dir": str(conv), "files": rows}


@app.get("/api/import/file")
def import_file(name: str, where: str = "converted", download: int = 0):
    """Serve one staged/inbox file for in-console preview (md rendered
    client-side; pdf shown in the browser's viewer with page numbers — that's
    how you pick OCR page ranges). Plain filenames only; read-only.

    download=1 sends it as an attachment instead: a fetched page you want to
    KEEP but not index (save the .md/.pdf and move on) shouldn't have to go
    through the ingest flow to get out of the staging pool.
    """
    if Path(name).name != name or not name:
        return JSONResponse({"error": "plain filenames only"}, status_code=400)
    base = {"converted": _converted_dir(), "inbox": _inbox()}.get(where)
    if base is None:
        return JSONResponse({"error": "where must be converted|inbox"},
                            status_code=400)
    p = base / name
    if not p.is_file() or p.suffix.lower() not in (".md", ".pdf"):
        return JSONResponse({"error": f"no such previewable file: {name}"},
                            status_code=404)
    media = "application/pdf" if p.suffix.lower() == ".pdf" else \
            "text/markdown; charset=utf-8"
    if download:
        # octet-stream so the browser saves rather than renders the .md
        return FileResponse(p, media_type="application/octet-stream",
                            filename=p.name,
                            content_disposition_type="attachment")
    return FileResponse(p, media_type=media,
                        content_disposition_type="inline")


@app.get("/api/import/ocr_scan")
def import_ocr_scan(name: str, where: str = "converted", limit: int = 400) -> dict:
    """Which pages of a staged PDF need OCR? Read-only report, no OCR run.

    Saves scrolling a 700-page book by hand: returns the page ranges with no
    extractable text (paste straight into --pages / the ⚙ OCR range box), the
    'sparse' middle ground worth eyeballing, and a per-page sample so you can
    confirm a flagged page really is a scan before spending an OCR pass on it.

    Uses the SAME threshold the ingest path uses, so its verdict matches what
    ingestion would actually do.
    """
    if Path(name).name != name or not name:
        return {"ok": False, "error": "plain filenames only"}
    base = {"converted": _converted_dir(), "inbox": _inbox()}.get(where)
    if base is None:
        return {"ok": False, "error": "where must be converted|inbox"}
    p = base / name
    if not p.is_file() or p.suffix.lower() != ".pdf":
        return {"ok": False, "error": f"not a staged PDF: {name}"}
    from src.ingestion.ocr_scan import scan_pdf
    try:
        rep = scan_pdf(p, threshold=int(CFG.get("pdf.skip_scanned_threshold", 50)))
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    # Per-page rows are only for eyeballing; cap them so a 900-page book does
    # not ship a megabyte of JSON into the browser. The ranges are complete.
    rep["pages_truncated"] = len(rep["pages"]) > limit
    rep["pages"] = rep["pages"][:limit]
    return {"ok": True, **rep}


@app.post("/api/import/fetch")
def import_fetch(body: ImportFetchIn) -> dict:
    """Queue a fetch_web job: pull the URLs into <inbox>/_converted, either as
    markdown (markitdown) or as a printed PDF of the rendered page (headless
    Chromium — LaTeX/tables/code exactly as the site shows them). Nothing is
    indexed."""
    try:
        job = enqueue("fetch_web", {"urls": body.urls, "backend": body.backend,
                                    "format": body.format})
    except ValueError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    return {"ok": True, "job": job.public(),
            "note": "Outputs land in _converted — preview, then promote to the "
                    "inbox and ingest."}


@app.post("/api/import/convert")
def import_convert(body: ImportConvertIn) -> dict:
    """Queue a convert_files job: markitdown the named inbox files to .md in
    _converted; optional Tesseract OCR for selected PDF pages."""
    inbox = _inbox()
    missing = [n for n in body.files if not (inbox / n).is_file()
               or Path(n).name != n]
    if missing:
        return JSONResponse({"ok": False, "error": "not in inbox",
                             "missing": missing}, status_code=400)
    try:
        job = enqueue("convert_files",
                      {"files": body.files, "ocr_pages": body.ocr_pages})
    except ValueError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    return {"ok": True, "job": job.public()}


@app.post("/api/import/promote")
def import_promote(body: ImportPromoteIn) -> dict:
    """Move staged _converted .md files into the inbox root so they appear in
    the uploads list and can be routed by the ingest lanes."""
    inbox = _inbox()
    conv = _converted_dir()
    moved, missing = [], []
    for name in body.names:
        name = (name or "").strip()
        src = conv / name
        if not name or Path(name).name != name or not src.is_file():
            missing.append(name)
            continue
        dest = inbox / name
        i = 1
        while dest.exists():
            dest = inbox / f"{Path(name).stem} ({i}){Path(name).suffix}"
            i += 1
        shutil.move(str(src), str(dest))
        moved.append(dest.name)
    return {"ok": True, "moved": moved, "missing": missing}


# ---- custom-jobs designer: per-group file-scoped ingest ----

_GROUP_LANES = {"pdf": "pdf", "code": "code", "nb": "notebooks", "md": "markdown"}


def _check_group_output(output: str, kind: str) -> None:
    """A custom group's `output`, checked in the plan pass, BEFORE any file moves or job is
    queued: a *_chunks.jsonl directly in the active vault's data folder (exactly the files the
    sparse rebuild's union reads, chunk_files()), and no lane's canonical file, since a group is
    a scoped run (lane_guard). Raises ValueError naming what is wrong."""
    out = Path(_vault_data_path(output))           # drive, '..' and alias spellings raise here
    if not out.is_absolute() or out.parent != DATA_DIR.resolve():
        raise ValueError(f"output {output!r} must be a file directly in the data folder "
                         f"(data/<name>_chunks.jsonl, i.e. {DATA_DIR})")
    if not out.name.lower().endswith("_chunks.jsonl"):
        raise ValueError(f"output {output!r} must end in _chunks.jsonl, the files the sparse "
                         f"rebuild reads")
    lane_guard.refuse_scoped_canonical(CFG, _GROUP_LANES[kind], str(out), True)
    lane_guard.refuse_other_lanes_file(CFG, str(out), _GROUP_LANES[kind])


@app.post("/api/ingest_custom")
def ingest_custom(body: CustomIngestIn) -> dict:
    """
    Compile the custom-jobs plan into the serial job queue. Each group is a
    set of inbox files of one kind with its own parameters:
      pdf  -> ingest_pdfs  (chunking / ocr_engine / pages / domain / tags)
      code -> ingest_code  (chunking n/a; exts subset)
      md   -> ingest_md    (chunking; one job per file — the parser scope is
                            a path substring, so each md file gets its own)
    Every group's output JSONL gets its own index_append job right after it,
    so a failed group never blocks the others' indexing.
    Guards: unknown kinds/files -> 400; already-indexed-looking files -> 409
    unless force (same stem check as the inbox lane).
    """
    from src.ingestion.pdf_loader import parse_page_spec
    inbox = _inbox()
    vault = Path(CFG.get("pdf.vault_path") or CFG.get("parser.vault_path"))
    include_rel = inbox.relative_to(vault).as_posix()
    have = {f.name for f in inbox.iterdir() if f.is_file()}

    problems = []
    dests: dict[int, tuple[Path, str]] = {}
    for gi, g in enumerate(body.groups):
        if g.kind not in ("pdf", "code", "md", "nb"):
            problems.append(f"group {gi}: kind must be pdf|code|md|nb")
        if g.chunking and g.chunking not in ("heading", "fixed", "document", "none"):
            problems.append(f"group {gi}: bad chunking {g.chunking!r}")
        if g.ocr_engine and g.ocr_engine not in ("auto", "tesseract", "paddle", "vlm", "none"):
            problems.append(f"group {gi}: bad ocr_engine {g.ocr_engine!r}")
        # What _build_argv would refuse in the enqueue loop, after earlier groups moved and queued.
        try:
            if g.kind == "pdf" and g.pages:
                parse_page_spec(g.pages)
            if g.kind != "md":                    # an md job is scoped by path, not by a name list
                _files_csv(g.files)
        except ValueError as e:
            problems.append(f"group {gi}: {e}")
        for n in g.files:
            if n not in have:
                problems.append(f"group {gi}: {n!r} is not in the inbox")
        if g.output and g.kind in _GROUP_LANES:   # in the enqueue loop it raised after earlier moves
            try:
                _check_group_output(g.output, g.kind)
            except ValueError as e:
                problems.append(f"group {gi}: {e}")
        if g.dest_dir:
            try:
                dests[gi] = _resolve_vault_dest(g.dest_dir)
            except ValueError as e:
                problems.append(f"group {gi}: {e}")
    if problems:
        return JSONResponse({"ok": False, "error": "bad plan",
                             "problems": problems}, status_code=400)

    # Dup guard across ALL custom files (stem match against the manifest).
    manifest = build_manifest()
    known: dict[str, str] = {}
    for sf, d in manifest.items():
        known.setdefault(Path(sf).stem.lower(), sf)
        fn = str(d.get("filename") or "")
        if fn:
            known.setdefault(Path(fn).stem.lower(), sf)
    all_files = [n for g in body.groups for n in g.files]
    conflicts = [{"file": n, "existing_source": known[Path(n).stem.lower()]}
                 for n in all_files if Path(n).stem.lower() in known]
    if conflicts and not body.force:
        return JSONResponse(
            {"ok": False,
             "error": f"{len(conflicts)} file(s) look already indexed.",
             "conflicts": conflicts,
             "hint": "force:true ingests anyway (duplicates if same files)."},
            status_code=409)
    # Only a pdf group that stays in the inbox is archived. A group with `pages` is a page-range
    # top-up: the append's check compares only the pages it brings (index_ops.append_conflicts).
    for gi, g in enumerate(body.groups):
        if g.kind == "pdf" and gi not in dests and not g.pages:
            refused = _same_path_refusal(manifest, include_rel, list(g.files))
            if refused:
                return refused

    ts = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
    jobs = []
    try:
        for gi, g in enumerate(body.groups):
            # Destination groups move their files FIRST (doc_ids carry the
            # final path); scope the jobs on the destination + final names.
            scope_rel, names = include_rel, list(g.files)
            if gi in dests:
                dest_abs, dest_rel = dests[gi]
                names = _move_to_dest(names, dest_abs)
                scope_rel = dest_rel
            gdomain = g.domain.strip().lower() if g.domain else None
            gtags = [t.strip().lstrip("#").lower() for t in g.tags if t.strip()] or None
            if g.kind == "md":
                # one scoped parse per md file (path-substring scope)
                for fi, name in enumerate(names):
                    out = f"data/inbox_{ts}_g{gi}f{fi}_md_chunks.jsonl"
                    jobs.append(enqueue("ingest_md", {
                        "include_path": f"{scope_rel}/{name}",
                        "output": out, "chunking": g.chunking,
                        "force_domain": gdomain, "force_tags": gtags}))
                    jobs.append(enqueue("index_append", {"file": out}, after=jobs[-1].id))
                continue
            out = g.output or f"data/inbox_{ts}_g{gi}_{g.kind}_chunks.jsonl"
            if g.kind == "pdf":
                params: dict[str, Any] = {
                    "include_path": scope_rel, "include_files": names,
                    "output": out, "no_images": True,
                    "archive_processed": gi not in dests}
                if g.chunking:
                    params["chunking"] = g.chunking
                if g.ocr_engine:
                    params["ocr_engine"] = g.ocr_engine
                if g.pages:
                    params["pages"] = g.pages
                if g.domain:
                    params["force_domain"] = g.domain.strip().lower()
                if g.tags:
                    params["force_tags"] = [t.strip().lstrip("#").lower()
                                            for t in g.tags if t.strip()]
                jobs.append(enqueue("ingest_pdfs", params))
            elif g.kind == "nb":                         # .ipynb/.py/.R/.Rmd
                params = {"include_path": scope_rel, "include_files": names,
                          "output": out, "force_domain": gdomain,
                          "force_tags": gtags}
                if g.exts:
                    params["exts"] = g.exts
                jobs.append(enqueue("ingest_notebooks", params))
            else:                                        # code
                params = {"include_path": scope_rel, "include_files": names,
                          "output": out, "force_domain": gdomain,
                          "force_tags": gtags}
                if g.exts:
                    params["exts"] = g.exts
                jobs.append(enqueue("ingest_code", params))
            jobs.append(enqueue("index_append", {"file": out}, after=jobs[-1].id))
    except (ValueError, KeyError) as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)

    return {"ok": True,
            "jobs": [j.public() for j in jobs],
            "forced_past_conflicts": conflicts if body.force else [],
            "note": "Groups run serially; each group's append follows it. "
                    "Restart serve_api (:8051) after the last append. "
                    "Code/md chunks keep path-derived metadata — use retag "
                    "for domain/course/tags afterwards if needed."}


# ---- vault tree (browse / in-RAG check / retag staging UI) ----

def _vault_root() -> Path:
    return Path(CFG.get("pdf.vault_path") or CFG.get("parser.vault_path"))


def _vault_rel(p: str) -> str:
    """Normalise a vault-RELATIVE path so it can be safely joined to the root.

    `Path(vault) / "/"` does not mean "the vault root" — a leading separator
    makes the right-hand side ABSOLUTE and pathlib throws the base away
    entirely, yielding `G:\\`. The containment check then rejects it and the
    whole Vault tab renders one red line, which is what "the tree shows
    nothing" turned out to be. Backslashes are folded too: these values are
    written by hand and by Windows users.
    """
    s = str(p or "").replace("\\", "/").strip()
    while s.startswith("/"):
        s = s[1:]
    return s.rstrip("/")


def _vault_contains(vault: Path, candidate: Path) -> bool:
    """True only when candidate is the vault itself or a real descendant.

    String-prefix checks are not path containment: ``C:\\Vault2`` starts with
    ``C:\\Vault`` even though it is a sibling.  ``relative_to`` compares path
    components and therefore closes that escape without platform-specific
    separator or case logic here.
    """
    try:
        candidate.relative_to(vault)
        return True
    except ValueError:
        return False


def _remote_path_refusal(path: str) -> str | None:
    r"""Why `path` is refused before any filesystem call, or None when it is a local path.

    Refused: network (UNC) and device paths, \\server\share and //server/share (one thing on
    Windows, as is any mix of the two slashes), \\?\... and \\.\... (which take any name as
    given, a UNC one too) and \??\... (the NT namespace, passed through as written). Merely
    asking Windows whether \\host\x is a folder connects to host and offers this account's
    NTLM hash, so the TEXT is checked. A mapped drive letter is a local path: still allowed."""
    if str(path).replace("\\", "/").startswith(("//", "/??/")):
        return (f"{path!r} is a network (UNC) or device path, refused before any filesystem "
                f"call: use a local folder or a mapped drive letter")
    return None


def _rag_lookup() -> dict[str, tuple[str, dict]]:
    """manifest keyed by lowercase-posix source_file -> (original_key, doc).
    The original key is what /api/documents/retag and /delete expect."""
    return {sf.replace("\\", "/").lower(): (sf, d)
            for sf, d in build_manifest().items()}

_TREE_SKIP = {".obsidian", ".trash", ".git", "node_modules",
              ".smart-connections", ".obsidian-git", "_ingested", "_Backups"}


def _lane_exts() -> dict[str, set[str]]:
    """Each ingest lane's file extensions, lower-cased, as the console's config sets them (0.37):
    the notebook lane owns notebooks.extensions (.ipynb/.py/.R/.Rmd by default), the code lane
    the rest of code.extensions (its built-in language map when unset)."""
    from src.ingestion.code_loader import DEFAULT_LANGUAGE_MAP
    from src.ingestion.ipynb_loader import SUPPORTED_EXTS
    nb = {str(e).lower() for e in (CFG.get("notebooks.extensions", None) or SUPPORTED_EXTS)}
    code = {str(e).lower() for e in (CFG.get("code.extensions", None) or DEFAULT_LANGUAGE_MAP)} - nb
    return {"pdf": {".pdf"}, "markdown": {".md"}, "canvas": {".canvas"}, "notebook": nb, "code": code}


def _lane_of(path: str, lanes: dict[str, set[str]] | None = None) -> str | None:
    """The ingest lane that reads this file (pdf | markdown | notebook | code | canvas), or None."""
    ext = os.path.splitext(str(path))[1].lower()
    return next((lane for lane, exts in (lanes or _lane_exts()).items() if ext in exts), None)


def _walk_vault(vault: Path, skip: set[str], hidden: bool = False,
                exts: set[str] | None = None) -> Iterator[tuple[Path, str]]:
    """(file, vault-relative posix) for every file a lane reads, in ONE os.walk that prunes the
    `skip` folder names, and dot-folders and dot-files unless hidden=True."""
    exts = set().union(*_lane_exts().values()) if exts is None else exts
    for dirpath, dirnames, filenames in os.walk(vault):
        dirnames[:] = [d for d in dirnames if d not in skip and (hidden or not d.startswith("."))]
        for name in filenames:
            if (hidden or not name.startswith(".")) and os.path.splitext(name)[1].lower() in exts:
                f = Path(dirpath) / name
                yield f, f.relative_to(vault).as_posix()


def _file_row(f: Path, rel: str, rag: dict[str, tuple[str, dict]],
              lanes: dict[str, set[str]] | None = None) -> dict:
    # Inbox PDFs are archived to _ingested/ AFTER indexing, so their disk path
    # gained a segment their indexed source_file doesn't have — strip it.
    hit = (rag.get(rel.lower())
           or rag.get(rel.lower().replace("/_ingested/", "/")))
    key, d = hit if hit else (None, None)
    return {
        "name": f.name, "path": rel, "bytes": f.stat().st_size,
        "ext": f.suffix.lower(),
        "indexable": _lane_of(f.name, lanes) is not None,
        "lane": _lane_of(f.name, lanes),
        "in_rag": bool(d),
        "chunks": d["chunks"] if d else 0,
        "domain": (d.get("domain") or "") if d else "",
        "tags": (d.get("tags") or []) if d else [],
        "source_file": key,                       # exact retag/delete key
    }


@app.get("/api/vault/tree")
def vault_tree(path: str = "") -> dict:
    """
    One folder level of the vault, with per-file in-RAG status. `path` is
    vault-relative posix; '' = the configured browse root (webui.vault_tree_root),
    which defaults to the VAULT ROOT — any other default names a folder that
    exists in one particular vault and nowhere else. The rest of the vault is
    reachable via /api/vault/search below. Read-only: never writes to the vault.
    """
    vault = _vault_root()
    if not vault.is_dir():
        return JSONResponse(
            {"error": f"the configured vault folder does not exist: {vault}. "
                      f"Pick one in Settings -> Vaults."}, status_code=404)
    vault_resolved = vault.resolve()
    root_rel = _vault_rel(CFG.get("webui.vault_tree_root"))
    here = _vault_rel(path) or root_rel
    base = (vault / here).resolve() if here else vault_resolved
    if not _vault_contains(vault_resolved, base):
        return JSONResponse({"error": "path escapes the vault"}, status_code=400)
    if not base.is_dir():
        return JSONResponse(
            {"error": f"not a folder in this vault: "
                      f"{here or '(vault root)'}"}, status_code=404)

    rag = _rag_lookup()
    lanes = _lane_exts()
    dirs, files = [], []
    for entry in sorted(base.iterdir(), key=lambda p: (p.is_file(), p.name.lower())):
        if entry.name in _TREE_SKIP or entry.name.startswith("."):
            continue
        entry_rel = entry.relative_to(vault).as_posix()
        if entry.is_dir():
            dirs.append({"name": entry.name, "path": entry_rel})
        elif _lane_of(entry.name, lanes):
            files.append(_file_row(entry, entry_rel, rag, lanes))
    view = _versions_view()
    if view is not None:                  # versioning on: each file's state in the newest scan
        from src.versioning.state import iso_or_none, norm_key
        for row in files:
            e = view[0].get(norm_key(row["source_file"] or row["path"]))
            ix = (e or {}).get("indexed") or {}
            row["version"] = None if e is None else {
                "state": e["state"], "basis": ix.get("basis"), "indexed_at": ix.get("indexed_at"),
                "mtime": iso_or_none(e["mtime_ns"]), "touched_since_ingest": bool(e.get("touched_since_ingest"))}
    return {"root": root_rel, "path": here, "vault": str(vault),
            "dirs": dirs, "files": files}


# ---- document versioning (src/versioning; off unless versioning.enabled) ----

class VersionsScanIn(BaseModel):
    scope: str = "all"                     # all | monitored | a vault-relative folder
    indexed_only: bool = False
    label: Optional[str] = None


class VersionsAdoptIn(BaseModel):
    source_files: list[str] = Field(default_factory=list)
    all_unknown: bool = False
    verify: bool = True


class VersionsPlanIn(BaseModel):
    source_files: list[str] = Field(default_factory=list)
    all_modified: bool = False
    allow_unknown: bool = False


class VersionsUpdateIn(VersionsPlanIn):
    confirm_embeds: bool = False


class VersionsKeepIn(BaseModel):
    source_files: list[str]
    keep: Optional[int] = None             # null = versioning.keep_history


def _versions_call(fn, *a, **kw):
    """A versioning call whose refusal is a 400 naming why (404: no such scan or version), and
    whose OSError (a scan file held open, a permission refused) is a 500 naming it, not a bare
    traceback."""
    from src.versioning.state import VersioningError
    try:
        return fn(*a, **kw)
    except (VersioningError, FileNotFoundError) as e:
        return _refuse(e)
    except OSError as e:
        return JSONResponse({"ok": False, "error": f"the versioning files could not be read or written "
                                                    f"({type(e).__name__}: {e}); retry once whatever "
                                                    f"holds them lets go"}, status_code=500)


def _versions_job(kind: str, params: dict):
    try:
        return {"ok": True, "job": enqueue(kind, params).public()}
    except (ValueError, KeyError) as e:     # versioning off, a bad scope or file list: _build_argv says which
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)


@app.get("/api/versions/status")
def versions_status() -> dict:
    from src.versioning.scan import status
    return _versions_call(status, _vcfg())


@app.post("/api/versions/scan")
def versions_scan(body: VersionsScanIn) -> dict:
    return _versions_job("versions_scan", {"scope": body.scope, "indexed_only": body.indexed_only,
                                           "label": body.label})


@app.get("/api/versions/changes")
def versions_changes(scan: str = "latest", state: str = "changed", path: str = "") -> dict:
    from src.versioning.scan import changes
    return _versions_call(changes, _vcfg(), scan, state, path)


@app.get("/api/versions/compare")
def versions_compare(a: str, b: str) -> dict:
    from src.versioning.scan import compare
    return _versions_call(compare, _vcfg(), a, b)


@app.post("/api/versions/adopt")
def versions_adopt(body: VersionsAdoptIn) -> dict:
    return _versions_job("versions_adopt", {"source_files": body.source_files,
                                            "all_unknown": body.all_unknown, "verify": body.verify})


@app.post("/api/versions/plan")
def versions_plan(body: VersionsPlanIn) -> dict:
    from src.versioning.update import plan
    return _versions_call(plan, _vcfg(), files=body.source_files, all_modified=body.all_modified,
                          allow_unknown=body.allow_unknown)


@app.post("/api/versions/update")
def versions_update(body: VersionsUpdateIn) -> dict:
    return _versions_job("versions_update", {"source_files": body.source_files, "all_modified": body.all_modified,
                                             "allow_unknown": body.allow_unknown,
                                             "confirm_embeds": body.confirm_embeds})


# ---- Vault → Ingest (0.37) -------------------------------------------------------------------
# Files ticked in the Vault tab become a job PLAN the user reviews, then the same plan is built
# again here and queued. New files: one scoped ingest + append per group, writing its own chunk
# file. Indexed files: canvases through the canvas re-index chain; notes, notebooks and code
# through document versioning (the author's rule, 2026-12-16); PDFs are not refreshable yet.

class FromVaultIn(BaseModel):
    paths: list[str] = Field(min_length=1, max_length=500)
    allow_unknown: bool = False


class FromVaultQueueIn(FromVaultIn):
    confirm_embeds: bool = False


_LANE_INGEST = {"pdf": "ingest_pdfs", "notebook": "ingest_notebooks", "code": "ingest_code",
                "markdown": "ingest_md"}


def _versions_plan_for(source_files: list[str], allow_unknown: bool) -> dict:
    """The versioning update plan for these indexed files (reads only, loads no model)."""
    from src.versioning.update import plan
    return plan(_vcfg(), files=source_files, allow_unknown=allow_unknown)


def _vault_out(lane: str, stem: str, paths: list[str]) -> str:
    """A group's own chunk file: ASCII whatever the file names, stable for the same paths."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", stem)[:40].strip("_.") or "files"
    h = hashlib.sha256("\n".join(sorted(paths)).encode("utf-8")).hexdigest()[:8]
    return f"data/vault_{lane}_{slug}_{h}_chunks.jsonl"


def _from_vault_plan(paths: list[str], allow_unknown: bool) -> dict:
    """{new, refresh, skipped} for these vault files; queues nothing.

    The lanes scope a run by a path SUBSTRING (plus exact file names for pdf, notebook and code),
    so a group whose filter would also catch a file nobody picked is skipped, named: one walk of
    the vault pruning only parser.skip_dirs (which every lane prunes) gives a superset of what any
    loader could select. A loader rule that drops a picked file only makes its job ingest less."""
    from src.versioning.state import VersioningDisabled
    vault = _vault_root().resolve()
    lanes, rag = _lane_exts(), _rag_lookup()
    skipped, seen, picked = [], set(), []          # picked: (rel, lane, manifest key | None)
    for raw in paths:
        why = _remote_path_refusal(raw)
        rel = _vault_rel(raw)
        p = (vault / rel).resolve() if rel and not why else vault
        if why or p == vault or not _vault_contains(vault, p):
            skipped.append({"path": raw, "reason": why or "outside the vault: name a file by its "
                                                         "path relative to the vault folder"})
            continue
        if not p.is_file():
            skipped.append({"path": raw, "reason": "not on disk"})
            continue
        rel = p.relative_to(vault).as_posix()
        if rel.lower() in seen:
            continue
        seen.add(rel.lower())
        lane = _lane_of(rel, lanes)
        if lane is None:
            skipped.append({"path": rel, "reason": f"no ingest lane reads {p.suffix or 'extensionless'} files"})
            continue
        hit = rag.get(rel.lower()) or rag.get(rel.lower().replace("/_ingested/", "/"))
        picked.append((rel, lane, hit[0] if hit else None))

    new, refresh, groups = [], [], {}
    cwalk = None

    def canvas_group(rel: str) -> dict | None:
        """The canvas re-index group, or None with the chain's own refusal in `skipped`."""
        nonlocal cwalk
        cwalk = _canvas_walk() if cwalk is None else cwalk      # one canvas walk for every canvas
        try:
            _canvas_reindex_check(rel, vault / rel, cwalk)
        except (ValueError, FileNotFoundError) as e:
            why = str(e)                    # the page prints "<path> — <reason>": don't say the path twice
            skipped.append({"path": rel, "reason": why[len(rel) + 1:] if why.startswith(rel + " ") else why})
            return None
        return {"lane": "canvas", "paths": [rel], "action": "canvas_reindex", "jobs": []}

    for rel, lane, key in picked:
        if key is not None:
            continue
        if lane == "canvas":
            new += filter(None, [canvas_group(rel)])
            continue
        folder = rel.rsplit("/", 1)[0] if "/" in rel else ""
        groups.setdefault((lane, rel if lane == "markdown" else folder), []).append(rel)
    walk = None
    for (lane, where), rels in groups.items():
        if lane == "markdown":
            prm, stem = {"include_path": rels[0].lower()}, Path(rels[0]).stem
        else:
            prm = {"include_path": f"{where.lower()}/" if where else "",
                   "include_files": sorted(Path(r).name for r in rels)}
            stem = Path(where).name if where else "vault_root"
        if walk is None:
            walk = [r for _f, r in _walk_vault(vault, set(CFG.get("parser.skip_dirs", None) or []),
                                                hidden=True)]
        names = {n.lower() for n in prm.get("include_files", [])}
        extra = sorted({r for r in walk if _lane_of(r, lanes) == lane and prm["include_path"] in r.lower()
                        and (not names or r.rsplit("/", 1)[-1].lower() in names)} - set(rels))
        reason = None
        if extra:
            reason = (f"the {lane} lane's include filter would also match: {', '.join(extra[:5])}"
                      + (f" and {len(extra) - 5} more" if len(extra) > 5 else ""))
        else:
            prm["output"] = _vault_out(lane, stem, rels)
            jobs = [{"kind": _LANE_INGEST[lane], "params": prm},
                    {"kind": "index_append", "params": {"file": prm["output"]}}]
            try:
                for j in jobs:
                    _build_argv(j["kind"], j["params"])      # refused now, not when it is queued
            except (ValueError, KeyError) as e:
                reason = str(e)
        if reason:
            skipped += [{"path": r, "reason": reason} for r in rels]
        else:
            new.append({"lane": lane, "paths": sorted(rels), "action": "ingest", "jobs": jobs})

    vfiles = {}                                    # manifest key -> rel
    for rel, lane, key in picked:
        if key is None:
            continue
        if lane == "canvas":
            refresh += filter(None, [canvas_group(rel)])
        elif lane == "pdf":
            skipped.append({"path": rel, "reason": "not refreshable yet: versioning only detects PDF "
                                                   "changes (a page-range ingest cannot be reproduced)"})
        elif "," in key:                           # _build_argv would refuse the whole group for it
            skipped.append({"path": rel, "reason": _COMMA_REFUSAL})
        else:
            vfiles[key] = rel
    if vfiles:
        try:
            vp = _versions_plan_for(sorted(vfiles), allow_unknown)
        except VersioningDisabled:
            skipped += [{"path": r, "reason": "turn on document versioning to refresh indexed files "
                                              "(Settings → Versioning)"} for r in vfiles.values()]
        else:
            ok = []
            for f in vp["files"]:
                rel = vfiles.get(f["source_file"], f["source_file"])
                if f.get("why_not"):
                    skipped.append({"path": rel, "reason": f["why_not"]})
                else:
                    ok.append(f["source_file"])
            if ok:
                refresh.append({"lane": "versioning", "paths": sorted(vfiles.get(k, k) for k in ok),
                                "action": "versions_update",
                                "jobs": [{"kind": "versions_update",
                                          "params": {"source_files": ok, "all_modified": False,
                                                     "allow_unknown": allow_unknown}}],
                                "estimate": {"embeds": vp["embeds"], "over_cap": vp["over_cap"]}})
    return {"new": new, "refresh": refresh, "skipped": skipped}


@app.post("/api/ingest/from_vault/plan")
def from_vault_plan(body: FromVaultIn):
    """What sending these vault files to Ingest would queue. Queues nothing."""
    try:
        return {"ok": True, **_from_vault_plan(body.paths, body.allow_unknown)}
    except ValueError as e:
        return _refuse(e)


@app.post("/api/ingest/from_vault/queue")
def from_vault_queue(body: FromVaultQueueIn):
    """Builds the plan again (a client's plan is never trusted) and queues exactly it. Group by
    group: the first one refused stops the run with its refusal (the chain's own status code), the
    jobs already queued and the paths they cover (`queued_paths`), never a silent partial."""
    try:
        p = _from_vault_plan(body.paths, body.allow_unknown)
    except ValueError as e:
        return _refuse(e)
    groups, skipped, jobs, queued_paths = p["new"] + p["refresh"], list(p["skipped"]), [], []
    if not groups:
        return JSONResponse({"ok": False, "jobs": [], "queued_paths": [], "skipped": skipped,
                             "error": "nothing to queue: "
                             + "; ".join(f"{s['path']}: {s['reason']}" for s in skipped)}, status_code=400)

    def refused(g: dict, why: str, code: int) -> JSONResponse:
        return JSONResponse({"ok": False, "jobs": jobs, "queued_paths": queued_paths, "skipped": skipped,
                             "refused": [{"path": x, "reason": why} for x in g["paths"]],
                             "error": f"queued {len(jobs)} job(s), then the {g['lane']} group "
                                      f"({', '.join(g['paths'][:3])}) was refused: {why}"}, status_code=code)

    vault = _vault_root().resolve()
    for g in groups:
        try:
            if g["action"] == "canvas_reindex":
                r = _canvas_reindex_jobs((vault / g["paths"][0]).resolve(), g["paths"][0])
                if isinstance(r, JSONResponse):     # planned fine, refused now (the index busy, say)
                    return refused(g, json.loads(r.body).get("error", ""), r.status_code)
                jobs += [j["id"] for j in r["jobs"]]
            elif g["action"] == "versions_update":
                prm = {**g["jobs"][0]["params"], "confirm_embeds": body.confirm_embeds}
                jobs.append(enqueue("versions_update", prm).id)
            else:
                j1 = enqueue(g["jobs"][0]["kind"], g["jobs"][0]["params"])
                jobs.append(j1.id)
                jobs.append(enqueue("index_append", g["jobs"][1]["params"], after=j1.id).id)
        except (ValueError, KeyError) as e:
            return refused(g, str(e), 400)
        queued_paths += g["paths"]
    return {"ok": True, "jobs": jobs, "queued_paths": queued_paths, "skipped": skipped}


@app.post("/api/versions/keep")
def versions_keep(body: VersionsKeepIn) -> dict:
    from src.versioning.update import set_keep
    return _versions_call(set_keep, _vcfg(), body.source_files, body.keep)


@app.get("/api/versions/history")
def versions_history(source_file: str) -> dict:
    from src.versioning.update import history
    return _versions_call(history, _vcfg(), source_file)


@app.get("/api/versions/history/version")
def versions_history_version(source_file: str, n: int) -> dict:
    from src.versioning.update import history_version
    return _versions_call(history_version, _vcfg(), source_file, n)


# ---- graph / canvas lane: scope discovery + dry-run preview ----
#
# Canvas ingestion is NOT "one more file type", and the console shouldn't file
# it as one. Canvases live in several unrelated trees, their filenames almost
# never carry a course keyword, and the thing worth checking before committing
# is the GRAPH (how many chunks actually carry edges), which no other lane has.
# These two endpoints serve the Ingest tab's Graph section.

# Vault-wide canvas scan, cached. Walking the vault is the slow part and the
# Ingest tab asks for it on every visit; the console's rescan button sends
# refresh=1 when the operator knows files changed.
_CANVAS_SCAN: dict[str, dict] = {}
_CANVAS_SCAN_TTL = 300.0


class CanvasPreviewIn(BaseModel):
    include_path: str | None = None
    max_chunk_size: int | None = Field(default=None, ge=200, le=20000)
    chunking: str | None = None
    context_depth: int | None = Field(default=None, ge=0, le=2)
    min_chunk_size: int | None = Field(default=None, ge=1, le=5000)


@app.get("/api/canvas/folders")
def canvas_folders(refresh: int = 0) -> dict:
    """Where the canvases actually are, with counts.

    A free-text include_path box asks the operator to guess a substring that
    matches trees they cannot see. This lists the real ones instead.
    """
    vault = _vault_root()
    if not vault.is_dir():
        return JSONResponse(
            {"error": f"the configured vault folder does not exist: {vault}"},
            status_code=404)
    entry, cached = _canvas_scan(vault, bool(refresh))
    if cached:
        return {**entry["result"], "cached": True,
                "age_s": int(time.time() - entry["at"])}
    return {**entry["result"], "cached": False}


def _canvas_scan(vault: Path, refresh: bool) -> tuple[dict, bool]:
    """The vault-wide canvas walk, cached: ({at, result, files}, was_cached).

    Cached because it walks the whole vault and the Ingest and Graph tabs ask on
    every visit. `refresh` (the console's ⟳ rescan) bypasses it. One walk serves
    both the folder counts and the Graph tab's file list. It prunes what the canvas lane
    prunes (canvas.skip_dirs + parser.skip_dirs), so neither offers a canvas the lane
    would never index."""
    cached = _CANVAS_SCAN.get(str(vault))
    if cached and not refresh and (time.time() - cached["at"]) < _CANVAS_SCAN_TTL:
        return cached, True

    from src.ingestion.canvas_loader import CanvasLoader, iter_canvas_files
    t0 = time.time()
    roots: dict[str, int] = {}
    files = []
    for f in iter_canvas_files(vault, CanvasLoader.from_config(CFG).skip_dirs):
        rel = f.relative_to(vault).parts
        key = rel[0] if len(rel) > 1 else "(vault root)"
        roots[key] = roots.get(key, 0) + 1
        files.append(f.relative_to(vault).as_posix())
    result = {
        "vault": str(vault),
        "total": len(files),
        "ms": int((time.time() - t0) * 1000),
        "folders": [{"path": k, "canvases": v}
                    for k, v in sorted(roots.items(), key=lambda kv: -kv[1])],
    }
    entry = {"at": time.time(), "result": result, "files": sorted(files, key=str.lower)}
    _CANVAS_SCAN[str(vault)] = entry
    return entry, False


@app.post("/api/canvas/preview")
def canvas_preview(body: CanvasPreviewIn) -> dict:
    """Run the canvas loader for real, WITHOUT touching the index.

    Writes to a scratch directory and deletes it. It must never write into
    `data/`: build_sparse_union globs `data/*_chunks.jsonl`, so a preview file
    parked there would silently join the sparse index while the dense half
    knows nothing about it.
    """
    import tempfile
    from src.ingestion.canvas_loader import CanvasLoader, decode_canvas_edges

    tmp = Path(tempfile.mkdtemp(prefix="canvas_preview_"))
    try:
        loader = CanvasLoader.from_config(CFG)
        loader.output_file = tmp / "preview.jsonl"
        if body.include_path:
            loader.include_path = body.include_path.strip().lower()
        if body.min_chunk_size is not None:
            loader.min_chunk = int(body.min_chunk_size)
        if body.max_chunk_size is not None:
            loader.max_chunk = int(body.max_chunk_size)
        if body.chunking:
            from src.ingestion.obsidian_parser import CHUNKING_STRATEGIES
            if body.chunking not in CHUNKING_STRATEGIES:
                return JSONResponse(
                    {"error": f"chunking must be one of {CHUNKING_STRATEGIES}"},
                    status_code=400)
            loader.chunking = body.chunking
        if body.context_depth is not None:
            loader.context_depth = int(body.context_depth)
        try:
            loader.ingest_vault(verbose=False)
        except ValueError as e:
            # A malformed .canvas names itself; that is worth seeing BEFORE a
            # real run rather than as a failed job.
            return JSONResponse({"error": str(e)}, status_code=400)

        with_edges = 0
        richest = None
        rows = 0
        with open(loader.output_file, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rows += 1
                rec = json.loads(line)
                edges = decode_canvas_edges(rec["metadata"].get("canvas_edges"))
                if edges:
                    with_edges += 1
                if richest is None or len(edges) > richest[0]:
                    richest = (len(edges), rec)
        st = loader.stats
        chars = st["chars_total"]
        sample = richest[1] if richest else None
        return {
            "chunks": rows,
            "files_found": st["files_found"],
            "files_skipped": st["files_skipped"],
            "nodes_skipped": st["nodes_skipped"],
            "nodes_split": st["nodes_split"],
            "edges_total": st["edges_total"],
            "with_edges": with_edges,
            "with_edges_pct": round(100.0 * with_edges / rows, 1) if rows else 0.0,
            "chars_total": chars,
            "chars_context": st["chars_context"],
            "context_pct": round(100.0 * st["chars_context"] / chars, 1) if chars else 0.0,
            "settings": {"include_path": loader.include_path,
                         "min_chunk_size": loader.min_chunk,
                         "max_chunk_size": loader.max_chunk,
                         "chunking": loader.chunking,
                         "context_depth": loader.context_depth},
            "sample": {
                "doc_id": sample["doc_id"],
                "source_file": sample["metadata"].get("source_file"),
                "edges": decode_canvas_edges(sample["metadata"].get("canvas_edges")),
                "domain": sample["metadata"].get("domain"),
                "course_name": sample["metadata"].get("course_name"),
                "text": sample["text"][:2500],
            } if sample else None,
            "note": "nothing was indexed; this ran the real loader into a "
                    "scratch file and deleted it",
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---- Graph tab: view and edit one .canvas file ----
#
# The only console feature that WRITES INTO THE VAULT, so every write is
# fenced:
#   * only an existing *.canvas file inside the vault, nothing else;
#   * only on an explicit Save, which carries the sha256 of the bytes the
#     editor loaded — a file changed on disk since then is refused (409);
#   * the save is merged onto the file as it is on disk (canvas_edit.py): only
#     the fields the editor edits are copied, everything else is the file's own;
#   * the old bytes are backed up OUTSIDE the vault first (canvas.backup_dir,
#     default logs/canvas_backups/<timestamp>_<key>_<name>.canvas);
#   * the new bytes go to a dot-named temp file beside the canvas (same volume,
#     so the replace is atomic; Obsidian ignores dotfiles) and replace it, with
#     the Windows PermissionError retry the eval sets use.

class CanvasSaveIn(BaseModel):
    path: str
    base_sha256: str = Field(min_length=64, max_length=64)
    data: dict[str, Any]


class CanvasPathIn(BaseModel):
    path: str


class CanvasLabelIn(BaseModel):
    # Unknown fields are ignored (pydantic's default; keep it): a pre-v2 client
    # still sending from_text/to_text/examples is not refused for them.
    path: str
    edge_id: str = Field(min_length=1, max_length=200)
    data: dict[str, Any]
    provider: str | None = None
    model: str | None = Field(default=None, max_length=200)
    guidance: str | None = Field(default=None, max_length=2000)


def _canvas_file(path: str) -> tuple[Path, str]:
    """(absolute file, vault-relative posix path) of an EXISTING canvas."""
    vault = _vault_root().resolve()
    rel = _vault_rel(path)
    if not rel:
        raise ValueError("no canvas path given")
    p = (vault / rel).resolve()
    if p == vault or not _vault_contains(vault, p):
        raise ValueError("path escapes the vault")
    if p.suffix.lower() != ".canvas":
        raise ValueError("only .canvas files can be opened or saved here")
    if not p.is_file():
        raise FileNotFoundError(f"no such canvas in the vault: {rel}")
    return p, p.relative_to(vault).as_posix()


def _canvas_backup_dir() -> Path:
    d = (CFG.path("canvas.backup_dir") if CFG.get("canvas.backup_dir")
         else ROOT / "logs" / "canvas_backups")
    if _vault_contains(_vault_root().resolve(), d.resolve()):
        raise ValueError(f"canvas.backup_dir {d} is inside the vault; backups must live "
                         f"outside it")
    return d


# ---- knowledge maps: escalate a fetched PDF; list / open / remove staged maps ----
# A map is built by the `map` job into knowledge_map.staging_dir (outside the vault)
# and is shown read-only in the Graph tab from there: it never enters the vault or
# the index. A fetched PDF whose bytes are a vault file's is mapped (and, on request,
# indexed) as THAT vault file, so one document keeps one identity: no second map,
# no second set of chunks when the vault is ingested later.

class KmEscalateIn(BaseModel):
    name: str = Field(min_length=1)                      # a plain file name in the fetched list / inbox
    where: Literal["converted", "inbox"] = "converted"
    pages: Optional[str] = None                          # "A-B"; default the whole PDF
    title: Optional[str] = Field(default=None, max_length=120)
    index: bool = True                                   # also add the vault copy to the index
    replace: bool = False                                # rebuild a map of the same bytes and pages


class KmMapPathIn(BaseModel):
    path: str = Field(min_length=1)                      # "<book>/<chapter>" under the staging folder


def _km_staging() -> Path:
    """The active vault's staging folder, resolved as the map job resolves it (from ROOT)."""
    return CFG.path("knowledge_map.staging_dir")


def _km_file(name: str, where: str) -> Path:
    if not name or Path(name).name != name:
        raise ValueError("give a plain file name from the list")
    p = (_converted_dir() if where == "converted" else _inbox()) / name
    if not p.is_file():
        raise FileNotFoundError(f"{name} is not in the {'fetched files' if where == 'converted' else 'inbox'}")
    if p.suffix.lower() != ".pdf":
        raise ValueError(f"{name} is not a PDF: only PDFs can be mapped (fetch PDF links with the PDF format)")
    return p


def _km_source(p: Path) -> dict | None:
    """What a map of `p` reads: the vault file with the same bytes, else `p` itself when it
    lies inside the vault (the map harness reads only vault PDFs), else None."""
    from src.knowledge_map import staged
    vault = Path(CFG.get("parser.vault_path")).resolve()
    twin = staged.find_twin(p, vault, skip_dirs=set(CFG.get("parser.skip_dirs") or []),
                            exclude=[_inbox()])
    if twin is not None:
        return {"kind": "twin", "rel": twin.resolve().relative_to(vault).as_posix(), "path": str(twin)}
    try:
        rel = p.resolve().relative_to(vault).as_posix()
    except ValueError:
        return None
    return {"kind": "fetched", "rel": rel, "path": str(p)}


def _km_indexed(rel: str) -> bool:
    manifest = build_manifest()
    return rel in manifest or str(Path(rel)) in manifest


def _km_busy(pdf_path: str, sha256: str | None = None) -> dict | None:
    """A queued or running map job of this PDF: the same file (a job's `pdf` may be vault-
    relative, as the map form sends it) or the same bytes (an escalation records sha256)."""
    vault = Path(CFG.get("parser.vault_path"))
    want = Path(pdf_path).resolve()
    with _jobs_lock:
        for jid in reversed(_ORDER):
            j = _JOBS[jid]
            if j.kind != "map" or j.status not in ("queued", "running"):
                continue
            same_bytes = sha256 is not None and j.params.get("sha256") == sha256
            if same_bytes or (vault / str(j.params.get("pdf") or "")).resolve() == want:
                return {"job_id": j.id, "status": j.status}
    return None


def _km_scope_matches(vault: Path, rel: str) -> int:
    """How many vault PDFs an ingest_pdfs scoped by include_path=rel + include_files=[name]
    picks up (PDFLoader: path substring, file name, no skip_roots once include_path is set)."""
    name, sub = Path(rel).name.lower(), rel.lower()
    n = 0
    for root, _dirs, files in os.walk(vault):
        for f in files:
            if f.lower() == name and sub in (Path(root) / f).relative_to(vault).as_posix().lower():
                n += 1
    return n


def _km_pages(p: Path) -> int:
    import fitz
    with fitz.open(p) as doc:
        return len(doc)


def _km_note(src: dict | None, p: Path) -> str:
    if src is None:
        return (f"{p.name} is outside the vault and no vault file has the same bytes, so it cannot be "
                f"mapped here: a map must cite a file in the vault. Put the PDF in the vault, then map that copy.")
    if src["kind"] == "twin":
        return (f"Same file as the vault's {src['rel']}: the map (and the index, if you add it) use the "
                f"vault copy, so the document is never stored twice.")
    return f"Not in the vault yet: the map cites this fetched copy ({src['rel']})."


@app.get("/api/km/inspect")
def km_inspect(name: str, where: Literal["converted", "inbox"] = "converted"):
    """What escalating this fetched PDF to a knowledge map would do."""
    from src.knowledge_map import staged
    try:
        p = _km_file(name, where)
        src = _km_source(p)
        sha = staged.sha256_of(p)
        indexed = bool(src) and _km_indexed(src["rel"])
        return {"ok": True, "name": name, "where": where, "bytes": p.stat().st_size, "sha256": sha,
                "pages": _km_pages(p), "source": src, "source_note": _km_note(src, p),
                "indexed": indexed, "can_index": bool(src) and src["kind"] == "twin" and not indexed,
                "title": Path(src["rel"] if src else name).stem,
                "mapped": staged.mapped(_km_staging(), sha),
                "busy": _km_busy(src["path"], sha) if src else None}
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)


@app.post("/api/km/escalate")
def km_escalate(body: KmEscalateIn):
    """Queue a knowledge map of a fetched PDF (and, for a vault twin not yet indexed, its
    ingest -> index_append first, which restarts :8051 so the Query tab sees it)."""
    from src.knowledge_map import staged
    try:
        p = _km_file(body.name, body.where)
        src = _km_source(p)
        if src is None:
            raise ValueError(_km_note(None, p))
        n = _km_pages(p)
        pages = (body.pages or f"1-{n}").strip()
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", pages)
        if not m or not 1 <= int(m[1]) <= int(m[2]) <= n:
            raise ValueError(f"pages must be A-B within 1-{n}, got {pages!r}")
        a, b = int(m[1]), int(m[2])
        title = (body.title or Path(src["rel"]).stem).strip()
        folder = staged.folder_for(title, a, b)            # ValueError when the title has no letters
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    sha = staged.sha256_of(p)
    busy = _km_busy(src["path"], sha)
    if busy:
        return JSONResponse({"ok": False, "busy": busy, "error": (
            f"a map of this document is already {busy['status']} (job {busy['job_id']}); "
            f"wait for it or cancel it in the Jobs tab")}, status_code=409)
    staging = _km_staging()
    same = [s for s in staged.mapped(staging, sha) if s["pages"] == [a, b]]
    taken = (staging / folder / "map.json").is_file() and not any(s["path"] == folder for s in same)
    if taken:                                            # never overwritten, rebuild or not
        return JSONResponse({"ok": False, "error": (
            f"another document already has a map named {folder}; choose another title")}, status_code=409)
    if same and not body.replace:
        return JSONResponse({"ok": False, "already_mapped": same[0], "error": (
            f"this document's pages {a}-{b} are already mapped ({same[0]['label']}): open it in the "
            f"Graph tab, or rebuild it")}, status_code=409)
    if body.replace:
        for s in same:
            staged.remove_map(staging, s["path"])
        try:
            staged.remove_map(staging, folder)           # a failed run's checkpoints, or a renamed one
        except FileNotFoundError:
            pass
    jobs: list[Job] = []
    indexed = _km_indexed(src["rel"])
    if not body.index:
        note = "Not added to the index (you chose map only)."
    elif src["kind"] != "twin":
        note = ("Not added to the index: this fetched copy is not a vault file. Promote it and use "
                "Ingest inbox if you want to search it.")
    elif indexed:
        note = f"{src['rel']} is already in the index."
    elif _km_scope_matches(Path(CFG.get("parser.vault_path")), src["rel"]) != 1:
        note = (f"Not added to the index: other vault PDFs share the name and path of {src['rel']}, "
                f"so an ingest scoped to it would take them too. Index it from the Ingest tab.")
    else:
        out = f"data/km_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}_chunks.jsonl"
        # include_path is the file's own path (a substring scope) and include_files its name:
        # exactly this one vault file. Never archive_processed: that MOVES the file.
        j1 = enqueue("ingest_pdfs", {"include_path": src["rel"], "include_files": [Path(src["rel"]).name],
                                     "output": out, "no_images": True})
        jobs += [j1, enqueue("index_append", {"file": out, "restart_rag": True}, after=j1.id)]
        note = f"{src['rel']} is added to the index first; the query API restarts when that is done."
    jm = enqueue("map", {"pdf": src["path"], "pages": f"{a}-{b}", "title": title, "sha256": sha})
    jobs.append(jm)
    label = f"{title} · Pages {a}-{b}"
    view = ["Open the Graph tab.",
            f"Under “Knowledge maps”, click “{label}”.",
            "Drag to move and scroll to zoom; click a node to read its summary, the quotes it rests "
            "on and their pages."]
    if body.index and src["kind"] == "twin":
        view.append(f"Ask about it in the Query tab: answers cite {src['rel']}.")
    return {"ok": True, "title": title, "pages": f"{a}-{b}", "folder": folder, "label": label,
            "source": src, "jobs": [j.public() for j in jobs], "map_job": jm.public(),
            "index": {"queued": len(jobs) > 1, "note": note}, "view": view}


@app.get("/api/km/maps")
def km_maps() -> dict:
    """The active vault's finished knowledge maps, newest first; maps_skipped names each one
    that could not be read ({map, reason})."""
    from src.knowledge_map import staged
    staging, skipped = _km_staging(), []
    return {"ok": True, "staging": str(staging), "maps": staged.list_maps(staging, skipped),
            "maps_skipped": skipped}


@app.get("/api/km/maps/canvas")
def km_map_canvas(path: str):
    """One staged map's JSON Canvas (read-only) and its summary."""
    from src.knowledge_map import staged
    try:
        data, summary = staged.read_canvas(_km_staging(), path)
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    return {"ok": True, "path": summary["path"], "data": data, "map": summary}


@app.post("/api/km/maps/delete")
def km_map_delete(body: KmMapPathIn):
    """Remove one staged map folder (with its checkpoints). The vault and the index are
    not touched: a map is never in either."""
    from src.knowledge_map import staged
    try:
        staged.remove_map(_km_staging(), body.path)
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    return {"ok": True, "removed": body.path}


@app.get("/api/canvas/files")
def canvas_files(refresh: int = 0, status: int = 0) -> dict:
    """Every .canvas in the vault (vault-relative paths), from the cached scan."""
    vault = _vault_root()
    if not vault.is_dir():
        return JSONResponse({"ok": False, "error": f"the vault folder does not exist: {vault}"},
                            status_code=404)
    entry, cached = _canvas_scan(vault, bool(refresh))
    out = {"ok": True, "files": entry["files"], "cached": cached, "age_s": int(time.time() - entry["at"])}
    if status:                               # the chips: only when asked (it reads the chunk manifest)
        out["status"] = _canvas_status(vault, entry["files"])
    return out


def _canvas_status(vault: Path, files: list[str]) -> dict[str, dict]:
    """{rel: {chunks, changed}} per canvas, computed fresh (the file list may be cached).

    changed = the canvas file is newer than the newest chunk file holding its chunks. It can
    under-report: a retag, a delete or another canvas's re-index rewrites a shared chunk file and
    bumps its mtime (versioning's touched_since_ingest states the same limit). Cheap on purpose:
    a re-parse against the indexed rows on every list load would cost seconds.
    excluded = under canvas.skip_roots or parser.skip_roots: a whole-vault canvas ingest leaves it
    out, so bulk actions leave it out too (a scoped run, Make walkable, still reads parser.skip_roots,
    never canvas.skip_roots)."""
    from src.ingestion.canvas_loader import CanvasLoader
    loader = CanvasLoader.from_config(CFG)
    man = {sf.replace("\\", "/").lower(): d for sf, d in build_manifest().items()}
    mtime = {p.name: p.stat().st_mtime for p in chunk_files()}
    out = {}
    for rel in files:
        d = man.get(rel.lower())
        if not d:
            out[rel] = {"chunks": 0, "changed": False}
        else:
            newest = max((mtime[j] for j in d.get("jsonls", []) if j in mtime), default=None)
            try:
                changed = newest is not None and (vault / rel).stat().st_mtime > newest
                out[rel] = {"chunks": int(d.get("chunks", 0)), "changed": changed}
            except FileNotFoundError:        # deleted since the (cached) scan: say so, keep the list
                out[rel] = {"chunks": int(d.get("chunks", 0)), "changed": False, "missing": True}
        top = rel.split("/")[0]
        if top in loader.skip_roots or top.lower() in loader.extra_skip_roots:
            out[rel]["excluded"] = True
    return out


@app.get("/api/index/freshness")
def index_freshness() -> dict:
    """Has :8051 loaded the latest index changes? stale = an index-changing job ended after :8051
    started. null (with the reason) when :8051 does not answer: never guessed."""
    import requests
    with _jobs_lock:
        ended = [j.ended for j in _JOBS.values()
                 if j.status == "done" and j.kind in _INDEX_CHANGING_KINDS and j.ended]
    last = max(ended, default=None)
    try:
        uptime = requests.get(f"{RAG_API}/health", timeout=2).json().get("uptime_s")
        if uptime is None:
            raise ValueError("its /health reports no uptime_s")
    except Exception as e:                   # down, refused, not JSON, or too old to say: report it
        # A requests failure's text is a urllib3 retry traceback; the banner shows this string.
        why = f"{RAG_API}/health failed ({type(e).__name__})" if isinstance(
            e, requests.RequestException) else str(e)
        return {"ok": True, "rag_started_at": None, "last_index_job_at": last, "stale": None,
                "error": f"query API down: {why}"}
    started = time.time() - float(uptime)
    return {"ok": True, "rag_started_at": started, "last_index_job_at": last,
            "stale": bool(last is not None and last > started), "error": None}


def _canvas_staging() -> Path:
    return _inbox() / "_canvas"


@app.get("/api/canvas/staged")
def canvas_staged() -> dict:
    """Canvases dropped into the console, waiting in <inbox>/_canvas/ to be placed (newest first)."""
    d = _canvas_staging()
    files = [{"name": f.name, "bytes": st.st_size, "mtime": st.st_mtime}
             for f in (d.iterdir() if d.is_dir() else []) if f.is_file() and f.suffix.lower() == ".canvas"
             for st in [f.stat()]]
    return {"ok": True, "dir": str(d), "files": sorted(files, key=lambda f: -f["mtime"])}


@app.get("/api/canvas/file")
def canvas_file(path: str) -> dict:
    """One canvas, parsed, with the sha256 of its bytes (Save must send it back)."""
    try:
        p, rel = _canvas_file(path)
        raw = p.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"))
    except (ValueError, FileNotFoundError) as e:          # JSONDecodeError is a ValueError
        return _refuse(e)
    if not isinstance(data, dict) or not isinstance(data.get("nodes", []), list):
        return _refuse(ValueError(f"{rel} is not a canvas (no nodes list)"))
    return {"ok": True, "path": rel, "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw), "data": data,
            "indexed": [{"source_file": sf, "chunks": d["chunks"], "jsonls": d["jsonls"]}
                        for sf, d in _indexed_as(rel).items()]}


@app.post("/api/canvas/file")
def canvas_save(body: CanvasSaveIn) -> dict:
    """Save edits to one canvas (see the fence list above)."""
    from eval.bench.questions import _retry_locked
    from src.ingestion.canvas_edit import dump_canvas, merge_canvas
    try:
        p, rel = _canvas_file(body.path)
        raw = p.read_bytes()
        current = hashlib.sha256(raw).hexdigest()
        if current != body.base_sha256:
            return JSONResponse(
                {"ok": False, "current_sha256": current,
                 "error": f"{rel} changed on disk since it was loaded (Obsidian or "
                          f"another tab saved it). Nothing was written; reload it and "
                          f"redo the edit."}, status_code=409)
        text = raw.decode("utf-8-sig")
        merged = merge_canvas(json.loads(text), body.data)
        bom = b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b""   # kept as found
        new = bom + dump_canvas(merged, text).encode("utf-8")
        backup_dir = _canvas_backup_dir()
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    if new == raw:
        return {"ok": True, "unchanged": True, "sha256": current, "path": rel}

    from src.ocr_studio.pages import doc_key
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{doc_key(rel)[:8]}_{p.name}"
    for i in itertools.count(2):                  # two saves in one second
        if not backup.exists():
            break
        backup = backup.with_name(f"{backup.stem}-{i}{backup.suffix}")
    backup.write_bytes(raw)

    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(new)
        if hashlib.sha256(p.read_bytes()).hexdigest() != current:   # changed while merging
            return JSONResponse({"ok": False, "backup": str(backup),
                                 "error": f"{rel} changed on disk during the save; nothing "
                                          f"was written. Reload and redo the edit."},
                                status_code=409)
        _retry_locked(os.replace, tmp, p)
    finally:
        tmp.unlink(missing_ok=True)
    log.info("canvas saved: %s (%d -> %d bytes, backup %s)", rel, len(raw), len(new), backup)
    return {"ok": True, "path": rel, "sha256": hashlib.sha256(new).hexdigest(),
            "bytes": len(new), "backup": str(backup)}


@app.post("/api/canvas/reindex")
def canvas_reindex(body: CanvasPathIn) -> dict:
    """Re-index ONE canvas through the scoped canvas lane.

    Only queues. The scoped ingest writes its own file, and the append after it
    replaces (index --append --replace): once the new rows are in the dense index
    it removes the canvas's other ones, so a deleted node does not stay and
    canvas_chunks.jsonl does not keep the old text under the same ids. An ingest
    that fails, is cancelled or finds nothing changes nothing.
    """
    try:
        p, rel = _canvas_file(body.path)
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    return _canvas_reindex_jobs(p, rel)


def _canvas_walk(loader=None) -> list[str]:
    """Every canvas the canvas lane's walk finds, vault-relative (it prunes the lane's skip folders)."""
    from src.ingestion.canvas_loader import CanvasLoader, iter_canvas_files
    loader = loader or CanvasLoader.from_config(CFG)
    return [f.relative_to(loader.vault_path).as_posix()
            for f in iter_canvas_files(loader.vault_path, loader.skip_dirs)]


def _canvas_reindex_check(rel: str, src: Path, walked: list[str] | None = None) -> tuple[int, bool]:
    """Every refusal the canvas re-index chain can give, checked WITHOUT changing anything:
    (chunks, graph embedder configured), or ValueError / FileNotFoundError naming the problem.

    `rel` is the canvas's vault path; `src` the file to read: the canvas itself once it is in the
    vault, or the staged / knowledge-map file Place has not moved yet. `walked` = _canvas_walk(),
    so a caller checking several canvases walks the vault once."""
    from src.embeddings.graph_twin import configured_provider
    from src.ingestion.canvas_loader import CanvasLoader
    # A graph embedder means the twin must follow the append. A broken one
    # (unknown, or the main embedder) is refused here, before anything is queued.
    graph = configured_provider(load_config()) is not None
    if graph:
        _build_argv("graph_embed", {})
    loader = CanvasLoader.from_config(CFG)
    root = loader.vault_path.resolve()
    if root != _vault_root().resolve():
        # The scoped job selects by include_path = rel, a path relative to the CONSOLE's vault; a
        # canvas lane rooted elsewhere (canvas/code/notebooks.vault_path come first) would find nothing.
        raise ValueError(f"the canvas lane reads {loader.vault_path} (canvas.vault_path, or code / notebooks "
                         f".vault_path before pdf / parser), not the console's vault {_vault_root()}: its "
                         f"scoped job would not find {rel}")
    parts = rel.split("/")
    if parts[0] in loader.skip_roots or any(d in loader.skip_dirs for d in parts[:-1]):
        raise ValueError(f"the canvas lane would never read {rel}: it sits under canvas.skip_roots or a "
                         f"folder the lane prunes (canvas.skip_dirs / parser.skip_dirs, or _canvas)")
    # The scoped ingest selects by include_path = rel (a substring test, CanvasLoader.discover_files):
    # any other canvas it would also pick up is refused, named.
    walked = _canvas_walk(loader) if walked is None else walked
    others = [w for w in walked
              if w != rel and rel.lower() in w.lower() and w.split("/")[0] not in loader.skip_roots]
    if others:
        raise ValueError(f"the canvas lane's include filter would match {len(others) + 1} file(s) for "
                         f"{rel} (it is a substring test): it also takes "
                         f"{', '.join(others[:5])}{' and more' if len(others) > 5 else ''}; rename one of them")
    s = src.resolve()
    if _vault_contains(root, s):
        src = loader.vault_path / s.relative_to(root)    # in the lane's own frame (a vault behind a junction)
    else:
        loader.vault_path = s.parent      # staged outside the vault (a knowledge map, an inbox at ../): count only
        src = s
    try:
        n = len(loader.load_file(src))    # malformed JSON raises ValueError here, not in the job
    except (TypeError, AttributeError, KeyError) as e:    # valid JSON, not a canvas's shape
        raise ValueError(f"{rel} is not a canvas the lane can read ({type(e).__name__}: {e})") from e
    if n == 0:
        raise ValueError(f"{rel} has no text node long enough to become a chunk (a board of file nodes only, "
                         f"say)" + ("; to drop the chunks it has, delete it in the Documents tab"
                                    if _indexed_as(rel) else ""))
    return n, graph


def _canvas_reindex_jobs(p: Path, rel: str, checked: tuple[int, bool] | None = None):
    """The re-index chain for one canvas in the vault (scoped ingest, append that replaces its rows,
    graph_embed when configured): a dict of what was queued, or the JSONResponse refusal.
    Shared by Make walkable (POST /api/canvas/reindex), Place and Vault → Ingest (0.37).
    `checked` = the _canvas_reindex_check result its caller already holds."""
    from src.ocr_studio.pages import doc_key
    try:
        n, graph = checked or _canvas_reindex_check(rel, p)
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", p.stem)[:40].strip("_") or "canvas"
    out = f"data/canvas_edit_{slug}_{doc_key(rel)[:8]}_chunks.jsonl"
    indexed = _indexed_as(rel)
    # Not _index_writers_busy: the jobs run one after another, so a bulk re-index or a Vault to
    # Ingest run may queue the next canvas while the first one's jobs wait.
    if indexed and (building := _store_building()):
        return building
    try:
        j1 = enqueue("ingest_canvas", {"include_path": rel, "output": out})
    except ValueError as e:
        return _refuse(e)
    # Only with rows to replace: a replacing append refuses while ANY collection is being built.
    j2 = enqueue("index_append", {"file": out, "replace": bool(indexed)}, after=j1.id)
    jobs = [j1.public(), j2.public()]
    if graph:
        jobs.append(enqueue("graph_embed", {}, after=j2.id).public())
    return {"ok": True, "chunks": n, "output": out, "will_replace": _will_replace(indexed), "jobs": jobs,
            "note": "restart serve_api (:8051) once the "
                    + ("graph_embed" if graph else "append") + " job finishes."}


class CanvasPlaceIn(BaseModel):
    source: Literal["inbox", "map"]
    name: str = ""                       # source inbox: a file in <inbox>/_canvas/
    map_path: str = ""                   # source map: <book>/<chapter> under the map staging folder
    dest_dir: str                        # an EXISTING vault folder, vault-relative


@app.post("/api/canvas/place")
def canvas_place(body: CanvasPlaceIn):
    """Move a dropped canvas out of <inbox>/_canvas/ (or copy a staged knowledge map's canvas,
    which keeps its "(generated)" name) into a vault folder, then queue its re-index chain.

    Never overwrites (409), never creates a folder (404), and refuses a staged file that already
    has indexed rows where it waits (409: moving it would orphan them). Every refusal the chain
    can know about is checked BEFORE the move; one it meets after (the index busy, say) is
    answered with `placed`, and the file stays where it went."""
    from src.ingestion.canvas_loader import CanvasLoader
    from src.utils.provenance import marks_generated_canvas
    dest_dir = body.dest_dir.strip()
    why = _remote_path_refusal(dest_dir)
    if why:
        return _refuse(ValueError(why))
    d = dest_dir.replace("\\", "/")
    if re.match(r"[A-Za-z]:", d) or d.startswith("/") or ".." in d.split("/"):
        # Checked here, not left to _vault_rel: on POSIX "C:/x" is a folder name inside the vault,
        # and "/x" would quietly become the vault folder "x".
        return _refuse(ValueError(f"{body.dest_dir!r}: name the folder by its path relative to the vault"))
    vault = _vault_root().resolve()
    dest_rel = _vault_rel(dest_dir)
    dest = (vault / dest_rel).resolve()
    if not _vault_contains(vault, dest):
        return _refuse(ValueError(f"{body.dest_dir!r} is not a folder inside the vault"))
    if not dest.is_dir():
        return _refuse(FileNotFoundError(f"no such vault folder: {dest_rel or '(vault root)'}"))
    if body.source == "inbox":
        name = body.name
        if not name or Path(name).name != name or name in (".", ".."):
            return _refuse(ValueError(f"{name!r} is not the name of a staged canvas"))
        src = _canvas_staging() / name
        if not src.is_file():
            return _refuse(FileNotFoundError(f"no staged canvas named {name}"))
        s_res = src.resolve()            # an inbox may sit outside the vault (webui.inbox_dir: ../…)
        staged_rel = s_res.relative_to(vault).as_posix() if _vault_contains(vault, s_res) else None
        if staged_rel and _indexed_as(staged_rel):
            return JSONResponse({"ok": False, "error": f"{staged_rel} has indexed rows where it is "
                                 f"staged; moving it would orphan them. Delete them in the Documents "
                                 f"tab first."}, status_code=409)
    else:
        from src.knowledge_map import staged
        try:
            _canvas, s = staged.read_canvas(_km_staging(), body.map_path)
            src = staged.map_dir(_km_staging(), body.map_path) / s["canvas"]
        except (ValueError, FileNotFoundError) as e:
            return _refuse(e)
        name = src.name
    if src.suffix.lower() != ".canvas":
        return _refuse(ValueError(f"{name} is not a .canvas file"))
    target = dest / name
    rel = target.relative_to(vault).as_posix()
    if target.exists():
        return JSONResponse({"ok": False, "error": f"{rel} already exists: nothing was moved"},
                            status_code=409)
    try:
        checked = _canvas_reindex_check(rel, src)
    except (ValueError, FileNotFoundError) as e:
        return _refuse(type(e)(f"nothing was moved: {e}"))
    if target.exists():                  # again: the check above walks the vault, which takes seconds
        # ponytail: still a check-then-act race of microseconds; an exclusive create would close it
        return JSONResponse({"ok": False, "error": f"{rel} appeared while it was being checked: nothing was "
                             f"moved"}, status_code=409)
    if body.source == "inbox":
        shutil.move(str(src), str(target))       # not a rename: the two can be on different drives
    else:
        shutil.copy2(src, target)
    r = _canvas_reindex_jobs(target, rel, checked)
    if isinstance(r, JSONResponse):
        err = json.loads(r.body).get("error", "")
        return JSONResponse({"ok": False, "placed": rel, "error": f"placed at {rel} but not queued: {err}"},
                            status_code=r.status_code)
    if (marks_generated_canvas(rel, CanvasLoader.from_config(CFG).generated_markers)
            and load_config().get("retrieval.generated_mode") == "route"):
        r["jobs"].append(enqueue("route_pointers", {}, after=r["jobs"][-1]["id"]).public())
    return {**r, "placed": rel}


@app.get("/api/canvas/embedder")
def canvas_embedder() -> dict:
    """Graph mode's seed embedder, from config.yaml on disk: graph.embedding_provider,
    the <collection>__graph index's fingerprint and freshness against the main
    collection's graph lane (a verdict and why), and the embedders it can be built
    with. Reads only: a missing store or collection is reported, never created."""
    from src.embeddings.graph_twin import embedder_choices, twin_status
    cfg = load_config()
    try:
        choices = embedder_choices(cfg)          # resolves the main embedder: a broken one is a 400
    except ValueError as e:
        return _refuse(e)
    try:
        status = twin_status(cfg)
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"ChromaDB read failed: {type(e).__name__}: {e}"},
                            status_code=500)
    twin = status["twin"]
    if twin is not None:
        # :8051's startup check compares ids. Node text edited under a kept id (a
        # whole-lane re-ingest) shows only as a chunk file written after the build.
        twin["files_newer"] = []
        if twin["completed_at"]:
            built = time.mktime(time.strptime(twin["completed_at"], "%Y-%m-%dT%H:%M:%S"))
            lane = {j for d in build_manifest().values()
                    if status["file_type"] in d["file_types"] for j in d["jsonls"]}
            twin["files_newer"] = sorted(n for n in lane if (DATA_DIR / n).stat().st_mtime > built)
        if status["verdict"] == "ready" and twin["files_newer"]:
            status["reason"] += (f". Chunk files written since the build: "
                                 f"{', '.join(twin['files_newer'])}; rebuild it (graph_embed) in "
                                 f"case node text changed, which the id check cannot see")
    return {"ok": True, **status, "choices": choices}


_DEFAULT_RELATIONS = ["is-a", "part-of", "example-of", "prerequisite-of", "leads-to",
                      "causes", "contrasts-with", "implements", "uses", "defines",
                      "related-to"]


@app.post("/api/canvas/suggest_label")
def canvas_suggest_label(body: CanvasLabelIn) -> dict:
    """Ask a language model for one edge's label, relation, tags, alternatives,
    confidence and reason. What it is shown is built from the POSTED canvas, so
    unsaved edits count (src/ingestion/canvas_label.py); file nodes are read from
    the vault, read-only. Writes nothing: the label is put in the editor's label
    box and only reaches the file on Save, so a human reviews every one (the
    canvas-augmentation plan's rule)."""
    from src.ingestion.canvas_label import (LONG_NODES, context_out, edge_context, fit_node,
                                            parse_reply, render_prompt)
    from src.llm.llm_client import LLMClient
    from src.prompts.loader import load_prompt
    try:
        _, rel = _canvas_file(body.path)
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    cfg = load_config()
    vocab = list(cfg.get("canvas.augment.vocabulary") or _DEFAULT_RELATIONS)
    max_tokens = cfg.get("canvas.augment.max_tokens", 4000)
    temperature = cfg.get("canvas.augment.temperature", 0.0)
    node_chars = cfg.get("canvas.augment.node_chars", 2500)
    long_nodes = cfg.get("canvas.augment.long_nodes", "summarize")
    input_chars = cfg.get("canvas.augment.summarize_input_chars", 20000)
    max_items = cfg.get("canvas.augment.max_items", 12)
    max_image_mb = cfg.get("canvas.augment.max_image_mb", 4)
    if long_nodes not in LONG_NODES:
        return _refuse(ValueError(f"canvas.augment.long_nodes must be one of {LONG_NODES}, "
                                  f"got {long_nodes!r}"))

    # Who answers: the request, then canvas.augment, then the generation role.
    # With none of them set this is exactly the generation client. A backend
    # that cannot be built is refused here; nothing ever falls back to another.
    provider = body.provider or cfg.get("canvas.augment.provider")
    model = body.model or cfg.get("canvas.augment.model") or None     # blank = unset
    registry = cfg.get("providers", {}) or {}
    known = ([n for n in registry if n not in LLMClient.RESERVED_PROVIDERS]
             + list(LLMClient.RESERVED_PROVIDERS))
    if provider and provider not in known:
        source = "provider" if body.provider else "canvas.augment.provider"
        return JSONResponse({"ok": False, "stage": "client",
                             "error": f"{source} = {provider!r} is not a providers: entry or "
                                      f"one of {', '.join(LLMClient.RESERVED_PROVIDERS)} "
                                      f"(known: {', '.join(known)})"}, status_code=400)
    try:
        if provider or model:
            client = LLMClient.from_provider_override(
                cfg, provider or cfg.get("generation.provider", "anthropic"), model=model)
        else:
            client = LLMClient.from_config(cfg)
    except (ValueError, RuntimeError, ImportError) as e:
        return JSONResponse({"ok": False, "stage": "client",
                             "error": f"{type(e).__name__}: {e}"}, status_code=400)

    try:
        ctx = edge_context(body.data, body.edge_id, rel, _vault_root(),
                           read_chars=max(node_chars, input_chars), max_items=max_items,
                           images=client.vision,
                           max_image_bytes=int(max_image_mb * 1024 * 1024))
    except ValueError as e:
        return _refuse(e)

    responses = []                                  # every call, for `usage`

    def call(system: str, user: str, **kw):
        resp = client.complete(system, user, temperature=temperature, max_tokens=max_tokens, **kw)
        responses.append(resp)
        return resp

    def failed(stage: str, e: Exception) -> JSONResponse:
        return JSONResponse({"ok": False, "stage": stage, "backend": client.backend,
                             "model": client.model,
                             "error": f"{client.backend}: {type(e).__name__}: {e}"},
                            status_code=502)
    for side in ("from", "to"):
        try:
            fit_node(ctx[side], node_chars=node_chars, long_nodes=long_nodes,
                     input_chars=input_chars, complete=call)
        except Exception as e:                      # transport, HTTP, timeout, empty summary
            return failed(f"summary:{side}", e)
    system, user = render_prompt(ctx, vocab, body.guidance)
    images = [n["image"] for n in (ctx["from"], ctx["to"]) if n.get("image")]
    try:
        resp = call(system, user, **({"images": images} if images else {}))
    except Exception as e:                          # transport, HTTP, timeout
        return failed("label", e)
    try:
        got = parse_reply(resp.text, vocab, max_items)
    except ValueError as e:
        return JSONResponse({"ok": False, "stage": "parse", "error": str(e),
                             "reply": (resp.text or "")[:2000], "backend": client.backend,
                             "model": resp.model}, status_code=502)
    reported = [r.usage for r in responses if r.usage]
    usage = ({"input_tokens": sum(u.get("input_tokens") or 0 for u in reported),
              "output_tokens": sum(u.get("output_tokens") or 0 for u in reported),
              "calls": len(responses)} if reported else None)
    log.info("canvas suggest_label: %s edge %s -> %r (%s) via %s · %s, %d call(s)",
             rel, body.edge_id, got["label"], got["relation"], client.backend, resp.model,
             len(responses))
    return {"ok": True, "edge_id": body.edge_id, **got, "backend": client.backend,
            "protocol": resp.provider, "model": resp.model, "usage": usage,
            "prompt_version": load_prompt("canvas_label")["version"],
            "label_tags_indexed": bool(cfg.get("canvas.label_tags", False)),
            "context": context_out(ctx),
            "note": "nothing was written; the label reaches the file only on Save"}


@app.get("/api/canvas/suggest_options")
def canvas_suggest_options() -> dict:
    """The Graph tab's suggest-label picker, read from config.yaml on disk. Light
    on purpose: GET /api/settings imports torch for its device list."""
    cfg = load_config()
    _, details = _provider_choices(cfg)
    entries = {d["name"]: d for d in details}          # the registry, reserved names excluded
    aug_provider = cfg.get("canvas.augment.provider")
    aug_model = cfg.get("canvas.augment.model") or None    # blank = the backend's own
    backend = aug_provider or cfg.get("generation.provider", "anthropic")
    # The model the default call sends, resolved exactly as LLMClient does it:
    # from_config when canvas.augment sets nothing (the role's model, then the
    # entry's), from_provider_override otherwise (the pinned model, then the
    # entry's own, never the role's). None = that call is refused.
    if backend in entries:
        model = (aug_model or (None if aug_provider else cfg.get("generation.model"))
                 or entries[backend]["model"])
    elif backend == "local":
        model = aug_model or cfg.get("generation.local.model", "local-model")
    elif backend in ("anthropic", "openai"):
        model = aug_model or cfg.get("generation.model", {
            "anthropic": "claude-sonnet-4-20250514", "openai": "gpt-4o-mini"}[backend])
    else:
        model = None
    return {"ok": True,
            "default": {"backend": backend, "model": model,
                        "source": "canvas.augment" if (aug_provider or aug_model) else "generation"},
            "providers": details,
            "vocabulary": list(cfg.get("canvas.augment.vocabulary") or _DEFAULT_RELATIONS),
            "long_nodes": cfg.get("canvas.augment.long_nodes", "summarize"),
            "node_chars": cfg.get("canvas.augment.node_chars", 2500),
            "label_tags": bool(cfg.get("canvas.label_tags", False))}


@app.get("/api/vault/search")
def vault_search(q: str, limit: int = 60) -> dict:
    """Whole-vault filename search (books outside the tree root get their
    in-RAG check + retag here). Case-insensitive substring; capped."""
    ql = q.strip().lower()
    if len(ql) < 2:
        return JSONResponse({"error": "query too short"}, status_code=400)
    vault = _vault_root()
    rag = _rag_lookup()
    rows = []
    limit = max(1, min(limit, 200))
    # unlike the tree, search DOES look inside _ingested (archived inbox
    # PDFs stay findable + show their in-RAG status via the path-strip above)
    search_skip = _TREE_SKIP - {"_ingested"}
    # ONE walk for every lane's extensions (it was one rglob per extension), pruning the skipped
    # and dotted folders BELOW the vault root only: a vault stored under a dotted folder still works.
    lanes = _lane_exts()
    for f, rel in _walk_vault(vault, search_skip, exts=set().union(*lanes.values())):
        if ql not in f.name.lower():
            continue
        rows.append(_file_row(f, rel, rag, lanes))
        if len(rows) >= limit:
            return {"rows": rows, "truncated": True}
    return {"rows": rows, "truncated": False}


# Editable config surface for the Settings tab. Maps dotted key -> spec.
# Everything here is persisted into config.yaml IN PLACE (comments preserved);
# none of it hot-applies — the response says which services need a restart.
EDITABLE_SETTINGS: dict[str, dict] = {
    "parser.vault_path":            {"kind": "dir",  "restart": ":8051 + :8052",
                                     "label": "Vault / documents root"},
    "paths.chunks_file":            {"kind": "str",  "restart": ":8052",
                                     "label": "Markdown chunks JSONL (data dir anchor)"},
    "paths.chroma_dir":             {"kind": "str",  "restart": ":8051 + :8052",
                                     "label": "ChromaDB directory (dense vectors)"},
    "paths.bm25_index":             {"kind": "str",  "restart": ":8051 + :8052",
                                     "label": "BM25 index pickle (sparse)"},
    "paths.collection_name":        {"kind": "str",  "restart": ":8051 + :8052",
                                     "label": "Chroma collection name"},
    # values: local + every embedding.providers entry, at request time. The
    # console's model picker sets these four together.
    "embedding.provider":           {"kind": "enum", "restart": ":8051", "values": [],
                                     "label": "Embedding provider"},
    "embedding.local_model":        {"kind": "str",  "restart": ":8051",
                                     "label": "Embedding model (HF id or local path)"},
    "embedding.query_prefix":       {"kind": "str",  "restart": ":8051", "allow_empty": True,
                                     "label": "Embedding query prefix (local model)"},
    "embedding.doc_prefix":         {"kind": "str",  "restart": ":8051", "allow_empty": True,
                                     "label": "Embedding document prefix (local model)"},
    # Free text on purpose (any HF cross-encoder id works); the console offers
    # the known-good ones as suggestions with their measured cost.
    "retrieval.cross_encoder_model": {"kind": "str", "restart": ":8051",
                                     "label": "Cross-encoder rerank model"},
    "retrieval.cross_encoder_max_length": {"kind": "str", "restart": ":8051",
                                     "label": "Cross-encoder max tokens per pair"},
    # Values are filled in at request time from what torch ACTUALLY reports —
    # see _device_choices(). Offering "cuda" on a CPU-only build is a trap: the
    # only symptom is a query that silently runs many times slower.
    "retrieval.cross_encoder_device": {"kind": "enum", "restart": ":8051",
                                     "values": [],
                                     "label": "Cross-encoder device"},
    "retrieval.cross_encoder_backend": {"kind": "enum", "restart": ":8051",
                                     "values": ["torch", "onnx"],
                                     "label": "Cross-encoder backend",
                                     "desc": "onnx is opt-in: MiniLM-style cross-encoders only, on CPU, its "
                                             "file downloaded once on first use; measure it before switching."},
    "retrieval.cross_encoder_onnx_file": {"kind": "str", "restart": ":8051",
                                     "label": "ONNX file in the model's Hugging Face repo (onnx backend)"},
    # A whole number, written bare so YAML reads an int; a bad one is refused at Save
    # with the startup check's message.
    "retrieval.rerank_pool":        {"kind": "str",  "restart": ":8051",
                                     "label": "Rerank pool (fused candidates the reranker scores)",
                                     "desc": "The first N fused candidates are reranked, the rest are cut "
                                             "(0 = all; never fewer than a call's top_k)."},
    "retrieval.rerank_mode":        {"kind": "enum", "restart": ":8051",
                                     "values": ["cross_encoder", "lexical",
                                                "http", "none", "laya"],
                                     "label": "Default rerank method"},
    # Free text: it IS the feature. Blank turns it off.
    "retrieval.rerank_instruction": {"kind": "str",  "restart": ":8051",
                                     "allow_empty": True,
                                     "label": "Rerank instruction (ranking criterion)"},
    "retrieval.rerank_instruction_format": {"kind": "enum", "restart": ":8051",
                                     "values": ["prefix", "instruct"],
                                     "label": "Rerank instruction format"},
    # Two independent halves of query routing. `desc` is the one-line
    # explanation the Settings grid prints under the control.
    "retrieval.scope_lanes":        {"kind": "enum", "restart": ":8051",
                                     "values": ["true", "false"],
                                     "label": "Scope lanes",
                                     "desc": "Add domain/content-filtered dense and sparse lanes "
                                             "to the fusion when the query names a domain or course "
                                             "(detection itself stays on)."},
    "retrieval.decompose.enabled":  {"kind": "enum", "restart": ":8051",
                                     "values": ["true", "false"],
                                     "label": "Query decomposition",
                                     "desc": "Split a multi-part question into one search per part "
                                             "(one LLM call per question; LLM errors are shown)."},
    "retrieval.max_per_file":       {"kind": "enum", "restart": ":8051",
                                     "values": ["0", "1", "2", "3", "4"],
                                     "label": "Max chunks per file",
                                     "desc": "Cap how many chunks of one source file the final "
                                             "list may hold, so a second source is not crowded "
                                             "out (0 = no cap)."},
    "retrieval.metadata_boost":     {"kind": "enum", "restart": ":8051",
                                     "values": ["true", "false"],
                                     "label": "Metadata boost",
                                     "desc": "Nudge up chunks whose course, domain or tag is "
                                             "named in the query, after fusion."},
    "pdf.ocr_engine":               {"kind": "enum", "restart": "none (read per job)",
                                     "values": ["auto", "tesseract", "paddle", "vlm", "none"],
                                     "label": "OCR engine for scanned pages"},
    # Values are filled in at request time from pdf.vlm_ocr_presets.
    "pdf.vlm_ocr.preset":           {"kind": "enum", "restart": "none (read per job)",
                                     "values": [],
                                     "label": "VLM-OCR preset (vision model)"},
    "pdf.vlm_ocr.base_url":         {"kind": "str",  "restart": "none (read per job)",
                                     "label": "VLM-OCR endpoint (OpenAI-compatible)"},
    "pdf.paddle_ocr.base_url":      {"kind": "str",  "restart": "none (read per job)",
                                     "label": "PaddleOCR sidecar endpoint"},
    "parser.chunking":              {"kind": "enum", "restart": ":8052",
                                     "values": ["heading", "fixed", "document", "none"],
                                     "label": "Default chunking strategy"},
    # Values are filled in at request time from the `providers:` registry —
    # see _provider_choices(). Switching this rewrites generation.model too
    # (see settings_update), because a provider and a stale model id from the
    # previous provider is the one combination that fails at call time.
    "generation.provider":          {"kind": "enum", "restart": ":8051",
                                     "values": [],
                                     "label": "Generation backend (providers: registry)"},
    "generation.base_url":          {"kind": "str",  "restart": ":8051",
                                     "label": "Generation endpoint (legacy providers only)"},
    "generation.model":             {"kind": "str",  "restart": ":8051",
                                     "label": "Generation model id"},
    # "null" keeps the legacy generation.verify_citations switch; "off" lands quoted
    # (see _persist_section_keys), since YAML reads a bare off as false.
    "generation.audit_mode":        {"kind": "enum", "restart": ":8051",
                                     "values": ["null", *AUDIT_MODES],
                                     "label": "Citation audit",
                                     "desc": "deterministic = free checks only; gated = one more LLM call "
                                             "for a flagged answer; full = for every cited answer; "
                                             "null = follow generation.verify_citations."},
    "generation.audit.min_coverage": {"kind": "str", "restart": ":8051",
                                     "label": "Citation audit: minimum coverage (0 to 1)",
                                     "desc": "deterministic / gated: a citation whose citing sentence shares "
                                             "less than this share of its content words with the cited "
                                             "chunk is flagged."},
    "generation.audit.timeout_s":   {"kind": "str", "restart": ":8051",
                                     "label": "Citation audit: LLM call time limit (seconds)",
                                     "desc": "gated / full: seconds each attempt of the audit's LLM call "
                                             "may wait; the client's own retries come on top."},
    # Graph tab "suggest label" backend. Values are filled in at request time
    # from the providers: registry; "null" = the generation role's backend.
    # Read per request, so nothing restarts.
    "canvas.augment.provider":      {"kind": "enum", "restart": "none (read per request)",
                                     "values": [],
                                     "label": "Suggest-label backend (null = generation)"},
    "canvas.augment.model":         {"kind": "str",  "restart": "none (read per request)",
                                     "allow_empty": True,
                                     "label": "Suggest-label model id (blank = the backend's own)"},
    "canvas.label_tags":            {"kind": "enum", "restart": "none (read per job)",
                                     "values": ["true", "false"],
                                     "label": "Index #tags in edge labels as chunk tags",
                                     "desc": "On the next ingest of a canvas, #tags written in an edge "
                                             "label also become tags of both nodes it joins "
                                             "(metadata only; no id or text changes)."},
    # kind "relpath": must stay INSIDE the vault. A leading separator makes the
    # value absolute, and `Path(vault) / "/x"` discards the vault entirely —
    # which silently emptied the whole Vault tab.
    "webui.inbox_dir":              {"kind": "relpath", "restart": ":8052",
                                     "label": "Inbox folder (vault-relative)"},
    "webui.vault_tree_root":        {"kind": "relpath", "restart": ":8052",
                                     "allow_empty": True,
                                     "label": "Vault-tab browse root (blank = vault root)"},
    "webui.auto_restart_rag":       {"kind": "enum", "restart": "none (read per job)",
                                     "values": ["true", "false"],
                                     "label": "Auto-restart :8051 after index-changing jobs"},
    # The feature flag behind the Experimental features panel. It is an
    # ordinary editable setting so it uses the SAME writer, validator and
    # restart reporting as everything else — an experimental feature with its
    # own bespoke save path would be the one setting nobody had tested.
    "graph.enabled":                {"kind": "enum", "restart": ":8051 + reload this page",
                                     "values": ["true", "false"],
                                     "label": "Graph RAG mode (canvas traversal)"},
    # Graph mode's seed embedder. Values are filled in at request time from
    # embedding.providers ("null" = the main collection's embedder). GET
    # /api/canvas/embedder says which choices can actually be built.
    "graph.embedding_provider":     {"kind": "enum", "restart": ":8051",
                                     "values": [],
                                     "label": "Graph-mode seed embedder (null = the main one)"},
    # Likewise the flag behind the Laya reranker's row below. It has no console
    # controls to hide, so no page reload is needed — only the :8051 restart.
    "retrieval.laya.enabled":       {"kind": "enum", "restart": ":8051",
                                     "values": ["true", "false"],
                                     "label": "Laya reranker (experimental)"},
    # tantivy needs its index built first (the build_tantivy job). POST
    # /api/engines/set checks that before writing; a Save from this tab does
    # not, and :8051 then fails to build with the job named in /health.
    "retrieval.sparse_backend":     {"kind": "enum", "restart": ":8051",
                                     "values": list(SPARSE_BACKENDS),
                                     "label": "Sparse (BM25) ranking engine"},
    # Document versioning (src/versioning). The console reads these at boot (routes, the scan
    # timer), its jobs per run: so :8052. kind "list" = vault-relative folders, written as a
    # YAML flow list; the page may post them comma-separated.
    "versioning.enabled":           {"kind": "enum", "restart": "none (read per request)",
                                     "values": ["true", "false"],
                                     "label": "Document versioning",
                                     "desc": "Record which bytes each document was indexed from, scan for "
                                             "changed documents and update them at chunk level, keeping "
                                             "their previous versions. Off = every versions call refuses."},
    "versioning.keep_history":      {"kind": "str",  "restart": "none (read per request)",
                                     "label": "Previous versions kept per document (default)",
                                     "desc": "A document's own number overrides it; 0 = keep none."},
    "versioning.scopes":            {"kind": "list", "restart": "none (read per request)", "allow_empty": True,
                                     "label": "Monitored folders (vault-relative, comma-separated; blank = the whole vault)"},
    "versioning.scan_every_min":    {"kind": "str",  "restart": "none (read per request)", "allow_empty": True,
                                     "label": "Scan the monitored folders every N minutes (blank = only when asked)"},
    "versioning.max_embed_chunks":  {"kind": "str",  "restart": "none (read per request)",
                                     "label": "Most chunks an update embeds without confirm_embeds"},
    "versioning.carry_labels":      {"kind": "enum", "restart": "none (read per request)",
                                     "values": ["true", "false"],
                                     "label": "An updated document keeps its indexed domain / course / tags"},
}


# Features that are built and tested but NOT part of the default workflow, and
# the config flag that turns each one on. The console renders this list; it does
# not hardcode any feature, so the next experimental feature is a row here plus
# its own flag in EDITABLE_SETTINGS.
#
# `key` must name a real EDITABLE_SETTINGS entry, so the flag is written by the
# ordinary settings path (see the note on graph.enabled above) — asserted by
# tests/test_experimental_features.py rather than left to a reviewer to notice.
EXPERIMENTAL_FEATURES: list[dict] = [
    {
        "id": "graph_rag",
        "key": "graph.enabled",
        "label": "Graph RAG · canvas traversal",
        "what": "A second query mode that walks the edges you drew between "
                "Obsidian canvas nodes, then stops and asks a human what the "
                "retrieved nodes are for: merge them into the previous "
                "result, answer from the graph alone, or take the raw nodes "
                "with no LLM at all.",
        "why_off": "It works and is covered by tests, but it has never been "
                   "scored on the bench's labelled question sets — so its "
                   "retrieval benefit is unmeasured. Until it is, it stays "
                   "out of the default Query tab instead of implying an "
                   "answer quality nobody has checked.",
        "unaffected": "Ordinary Ask / Search never touch it, and the canvas "
                      "lane keeps competing in normal retrieval either way. "
                      "Canvas INGESTION is not gated: that is how the lane "
                      "gets indexed in the first place.",
        "surfaces": ["Query tab: the Graph RAG panel",
                     "API: POST /graph/expand"],
    },
    {
        "id": "laya_rerank",
        "key": "retrieval.laya.enabled",
        "label": "Laya reranker · fine-tuned relevance scorer",
        "what": "A fifth rerank method, laya: a ~420M-parameter Laya model "
                "fine-tuned on your own notes (trained off-machine, see "
                "docs/laya-finetune.md) gives every candidate passage a "
                "probability that it answers the question, and that "
                "probability orders the pool. Pick it per call (rerank: laya) "
                "or as the default rerank method. It needs the laya package "
                "and a checkpoint in models/laya-noetrix.",
        "why_off": "It has never been scored against the eval sets, so whether "
                   "it ranks better is unmeasured, and it must pass the spec "
                   "§11 graduation rule first: beat the current default on "
                   "dev with a paired CI that excludes zero, then hold on "
                   "test. Upstream presents the base model as something to "
                   "specialise, not a zero-shot ranker, so any benefit rests "
                   "on the fine-tune alone.",
        "unaffected": "Ordinary Ask / Search keep the configured reranker "
                      "either way. While this is off, rerank: laya is "
                      "refused with a readable error, never answered by "
                      "another reranker, and nothing is imported or loaded "
                      "at startup.",
        "surfaces": ["API: rerank=laya on /search, /query, /compare",
                     "Config: retrieval.rerank_mode: laya",
                     "Bench: the laya-rerank config"],
    },
]


def _provider_models(raw) -> tuple[list[dict], list[str]]:
    """A providers: entry's optional `models:` list (contract 2.2) as [{id, label, note}].

    Each item is a model id string or a mapping {id, label?, note?}; the Settings tab offers
    them as a dropdown. Absent = [] (no dropdown, today's behaviour). A malformed item is
    reported in the second list, which the panel shows on that provider's row: an id YAML
    read as a number, say, is skipped there, never silently.
    """
    if raw is None:
        return [], []
    if not isinstance(raw, list):
        return [], [f"models: must be a list of model ids or {{id, label, note}} entries, "
                    f"not {type(raw).__name__}"]
    models, problems, seen = [], [], set()
    for i, item in enumerate(raw, 1):
        spec = item if isinstance(item, dict) else {"id": item}
        mid, label, note = spec.get("id"), spec.get("label"), spec.get("note")
        if not isinstance(mid, str) or not mid.strip():
            problems.append(f"models item {i}: expected a model id string or a mapping with "
                            f"an id string, got {mid!r} (quote ids YAML reads as numbers)")
            continue
        if any(v is not None and not isinstance(v, str) for v in (label, note)):
            problems.append(f"models item {i} ({mid.strip()}): label and note must be strings")
            continue
        mid = mid.strip()
        if mid in seen:
            problems.append(f"models item {i}: {mid} is listed twice")
            continue
        seen.add(mid)
        models.append({"id": mid, "label": (label or "").strip() or None,
                       "note": (note or "").strip() or None})
    return models, problems


def _footer_links(disk_cfg) -> dict:
    """webui.footer_links (contract 2.4) for the Info tab footer: {links, problems}.

    Each entry is {label, url, group?}. Only absolute http(s) URLs are returned, because the
    page renders them as links: anything else (javascript:, a relative path) is reported in
    `problems` instead of rendered. Absent = no footer links.
    """
    from urllib.parse import urlsplit

    raw = disk_cfg.get("webui.footer_links")
    if raw is None:
        return {"links": [], "problems": []}
    if not isinstance(raw, list):
        return {"links": [], "problems": [
            f"webui.footer_links must be a list of {{label, url, group}} entries, "
            f"not {type(raw).__name__}"]}
    links, problems = [], []
    for i, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            problems.append(f"footer link {i}: expected a mapping with label and url")
            continue
        label, url, group = item.get("label"), item.get("url"), item.get("group")
        if not isinstance(label, str) or not label.strip():
            problems.append(f"footer link {i}: label must be a non-empty string")
            continue
        parts = urlsplit(url.strip()) if isinstance(url, str) else None
        if not parts or parts.scheme.lower() not in ("http", "https") or not parts.netloc:
            problems.append(f"footer link {i} ({label.strip()}): url must be an absolute "
                            f"http(s) URL")
            continue
        if group is not None and not isinstance(group, str):
            problems.append(f"footer link {i} ({label.strip()}): group must be a string")
            continue
        links.append({"label": label.strip(), "url": url.strip(),
                      "group": (group or "").strip() or None})
    return {"links": links, "problems": problems}


def _provider_choices(disk_cfg) -> tuple[list[str], list[dict]]:
    """Selectable generation backends + their status, for the Settings tab.

    Returns (names, details). Names = the `providers:` registry plus the
    reserved legacy names, so the dropdown can never strand an existing config
    on a value it cannot re-select.

    details carries `key_present` and `key_compatible` — whether the env var
    each provider names is set and, when the provider declares a required
    prefix, whether it is the right credential type.  The key VALUE is never
    returned.
    """
    from src.llm.llm_client import LLMClient

    registry = disk_cfg.get("providers", {}) or {}
    names = [n for n in registry if n not in LLMClient.RESERVED_PROVIDERS]
    details = []
    for name in names:
        spec = registry[name] or {}
        env = spec.get("api_key_env")
        value = os.environ.get(env, "") if env else ""
        prefix = str(spec.get("api_key_prefix") or "")
        present = bool(value) if env else True
        compatible = (not prefix or value.startswith(prefix)) if present else None
        optional = bool(spec.get("api_key_optional"))
        available = bool(
            (not env)
            or (not present and optional)
            or (present and compatible is not False)
        )
        models, models_problems = _provider_models(spec.get("models"))
        details.append({
            "name": name,
            "label": spec.get("label") or name,
            "description": spec.get("description"),
            "kind": spec.get("kind", "openai"),
            "base_url": spec.get("base_url"),
            "model": spec.get("model"),
            "api_key_env": env,
            "key_optional": optional,
            "key_present": present,
            "key_compatible": compatible,
            "available": available,
            "vision": spec.get("vision") is True,
            # Contract 2.2: the Settings model picker. [] when the entry lists none.
            "models": models,
            "models_problems": models_problems,
        })
    return names + list(LLMClient.RESERVED_PROVIDERS), details


def _hub_credentials() -> list[dict]:
    """Non-provider credentials the console can manage, and their real state.

    `source` matters: huggingface_hub reads a token from an environment
    variable OR from a stored login file, and a stale one in EITHER place
    breaks every model download with a misleading "not found". The console has
    to be able to show which one is in play, not just whether an env var is set.
    """
    rows = []
    for env, why in _EXTRA_KEY_ENVS.items():
        value = os.environ.get(env, "")
        rows.append({"env": env, "why": why, "present": bool(value)})
    stored = None
    try:
        from huggingface_hub import constants, get_token
        if get_token():
            stored = str(constants.HF_TOKEN_PATH)
    except Exception:                            # hub not installed / moved
        pass
    return [{"credentials": rows, "stored_token_path": stored}][0]


def _with_current(choices: list[str], current: Any) -> list[str]:
    """Enum members + whatever the config already holds.

    A dropdown built purely from what this machine can do would STRAND a config
    written on a different machine: the value shows as selected, is not in the
    list, and the first save silently rewrites it to whatever was first. The
    provider dropdown solves this by always appending the reserved names; this
    is the same guarantee for device-shaped enums."""
    cur = str(current or "").strip()
    return choices if not cur or cur in choices else choices + [cur]


def _taxonomy(cfg) -> dict:
    """What this vault calls its folder-derived label, for the console's
    wording. The METADATA keys stay course_code / course_name whatever this
    says — renaming them would invalidate every stored chunk and force a full
    re-embed, so only the human-facing label is configurable."""
    label = str(cfg.get("taxonomy.label") or "course")
    return {
        "label": label,
        "label_plural": str(cfg.get("taxonomy.label_plural") or label + "s"),
        "detect_from_path": bool(cfg.get("taxonomy.detect_from_path", True)),
    }


def _torch_devices() -> tuple[dict, list[str]]:
    """What torch can ACTUALLY reach here, and the device values worth offering.

    Returns (info, choices). The choices list is the whole point: the dropdown
    used to offer cuda/cuda:0/cuda:1 unconditionally, which on a CPU-only build
    (every Docker image here, and every Mac) silently falls back to CPU. Apple
    Silicon reports `mps` when torch runs natively on the host — never inside a
    Linux container, which cannot reach Metal.
    """
    choices = ["auto", "cpu"]
    try:
        import torch
        info = {"torch": torch.__version__,
                "cuda_build": torch.version.cuda,
                "available": bool(torch.cuda.is_available()),
                "devices": [torch.cuda.get_device_name(i)
                            for i in range(torch.cuda.device_count())]
                if torch.cuda.is_available() else [],
                "mps": False}
        try:
            info["mps"] = bool(torch.backends.mps.is_available())
        except Exception:                        # older torch, no mps backend
            pass
        if info["available"]:
            choices.append("cuda")
            choices += [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        if info["mps"]:
            choices.append("mps")
    except Exception as e:                       # torch missing/broken
        info = {"torch": None, "cuda_build": None, "available": False,
                "devices": [], "mps": False, "error": str(e)}
    return info, choices


_YAML_KEY_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<key>[A-Za-z0-9_][A-Za-z0-9_.\-]*)"
    r"(?P<pre_tail>[ \t]*:[ \t]*)"
    # A quoted string is read whole (its # is text); a bare value ends at whitespace + #, YAML's own
    # rule for a comment, so `C# course` is one value.
    r"""(?P<val>"(?:[^"\\\r\n]|\\.)*"|'(?:[^'\r\n]|'')*'|[^\r\n]*?)"""
    r"(?P<post>(?:[ \t]+#[^\r\n]*)?[ \t]*)$")


def _yaml_key_index(lines: list[str]) -> list[tuple[int, str, "re.Match[str]"]]:
    """Index every `key: value` line as (line_no, FULL dotted path, match).

    Nesting comes from indentation, so `generation.model` and
    `generation.local.model` are two different paths instead of two hits on the
    same leaf name. That distinction is the whole point: matching on the last
    segment made every provider switch fail with "found 2 matches", because
    `generation:` carries both its own `model` and the legacy `local:` block's.

    Blank lines, comments and sequence items are skipped. A sequence item never
    holds a scalar this writer is allowed to touch, and letting `- name: x`
    push the indent stack would mis-parent every key after it.
    """
    index: list[tuple[int, str, re.Match[str]]] = []
    stack: list[tuple[int, str]] = []                 # (indent width, key)
    for i, ln in enumerate(lines):
        stripped = ln.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("-"):
            continue
        m = _YAML_KEY_RE.match(ln)
        if not m:
            continue
        indent = len(m.group("indent").expandtabs(8))
        while stack and stack[-1][0] >= indent:
            stack.pop()
        path = ".".join([k for _, k in stack] + [m.group("key")])
        index.append((i, path, m))
        stack.append((indent, m.group("key")))
    return index


# Every in-process writer of config.yaml (the Settings tab's Save, POST /api/engines/set,
# the vault switch) goes through _persist_section_keys's read-edit-write, and FastAPI runs
# them in a thread pool: one lock there serializes them all. Re-entrant, so a caller can
# hold it across its write and the read-back of what it wrote.
# ponytail: in-process only; :8051's POST /config persist=true is another process.
_CONFIG_WRITE_LOCK = threading.RLock()


def _yaml_scalar(sval: str) -> str:
    """The text the config writer puts after a key. Bare when it is safe, i.e. YAML reads it
    back as typed or as the number it spells; true / false stay bare too, the console's own
    spelling of a boolean. Quoted: anything that YAML would mangle (paths with ':' etc.),
    and every other spelling of a YAML boolean word (Off, YES, True ...): a bare off is
    false, not the audit mode "off"."""
    if re.fullmatch(r"[\w.\-/]+", sval) and (
            sval.lower() not in ("on", "off", "yes", "no", "true", "false") or sval in ("true", "false")):
        return sval
    # Backslashes first: in a double-quoted value YAML reads \n, \x41 ... as escapes.
    return '"' + sval.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _read_back(dotted: str, sval: str) -> Any:
    """What YAML reads from the line the writer writes for `sval`. A ValueError naming the
    key when it cannot read it at all (a control character, say), so a caller answers 400."""
    try:
        return yaml.safe_load(_yaml_scalar(sval))
    except yaml.YAMLError as e:
        raise ValueError(f"{dotted}: YAML cannot read this value back "
                         f"({getattr(e, 'problem', None) or type(e).__name__})") from e


def _persist_section_keys(cfg_path: Path, changes: dict[str, Any]) -> list[str]:
    """Rewrite dotted keys in config.yaml IN PLACE, preserving comments and
    layout.

    Keys are matched on their FULL path (see _yaml_key_index), so a leaf name
    that repeats at different depths or in different sections — `model`,
    `base_url`, `vault_path` — is never ambiguous. The safety guarantee is
    unchanged: a path that does not resolve to exactly one line raises instead
    of guessing which one was meant.
    """
    with _CONFIG_WRITE_LOCK:
        text = cfg_path.read_text(encoding="utf-8")
        lines = text.split("\n")
        index = _yaml_key_index(lines)
        written: list[str] = []
        expect: dict[str, Any] = {}
        for dotted, value in changes.items():
            if isinstance(value, list):         # a list setting: a JSON flow sequence, which YAML reads as is
                sval = json.dumps([str(v) for v in value], ensure_ascii=False)
                expect[dotted] = [str(v) for v in value]
            else:
                sval = ("true" if value else "false") if isinstance(value, bool) else str(value)
                if any(c in sval for c in "\r\n"):
                    raise ValueError(f"{dotted}: newlines not allowed")
                expect[dotted] = _read_back(dotted, sval)   # a line YAML cannot read is never written
                sval = _yaml_scalar(sval)
            hits = [(i, m) for i, path, m in index if path == dotted]
            if not hits:
                raise ValueError(f"{dotted}: no such key in {cfg_path.name} — add it "
                                 f"to the file before setting it from the console")
            if len(hits) > 1:
                where = ", ".join(f"line {i + 1}" for i, _ in hits)
                raise ValueError(f"{dotted}: found {len(hits)} matches in "
                                 f"{cfg_path.name} ({where}); refusing to rewrite "
                                 f"ambiguously")
            i, m = hits[0]
            lines[i] = m.group("indent") + m.group("key") + m.group("pre_tail") \
                + sval + m.group("post")
            written.append(dotted)
        if written:
            # The edited file must parse and hold every key as sent (a block list under the key, say,
            # would not): else nothing is replaced.
            edited = "\n".join(lines)
            try:
                data = yaml.safe_load(edited)
            except yaml.YAMLError as e:
                raise ValueError(f"the edit left {cfg_path.name} unreadable "
                                 f"({getattr(e, 'problem', None) or type(e).__name__}); "
                                 f"{cfg_path.name} was not changed") from e
            for dotted, want in expect.items():
                node = data
                for part in dotted.split("."):
                    node = node.get(part) if isinstance(node, dict) else None
                if node != want:
                    raise ValueError(f"{dotted}: the edit did not read back as sent; "
                                     f"{cfg_path.name} was not changed (a value written as a block "
                                     f"list or over several lines must be edited by hand)")
            atomic_write_text(cfg_path, edited)
        return written


class SettingsIn(BaseModel):
    changes: dict[str, Any] = Field(min_length=1)


# load_config expands ${NAME} inside EVERY string value from the environment, and the environment
# holds .env's API keys (config_loader.expand_env). A value carrying one, stored through this API,
# reads a secret back out of a read-tier GET (agents call those unprompted), or carries it to
# another host inside a base_url. So no route here writes a NEW ${ into config.yaml; text the file
# already holds at that key is no new value (a whole form posted back), and a reference the owner
# wants (the container's ${RAG_HOST_HOME}) is written into config.yaml by hand, where it still
# expands when the services load it.
_ENV_REF_REFUSAL = ("a value containing '${' is refused here: config.yaml expands ${NAME} from the "
                    "environment, which holds the API keys in .env, so it would read a secret back "
                    "out. Write such a reference into config.yaml by hand")


def _embedding_provider_values(cfg) -> list[str]:
    return _with_current(["local", *(cfg.get("embedding.providers") or {})],
                         cfg.get("embedding.provider"))


def _embedder_options(cfg) -> list[dict]:
    """The Settings model picker: each known local model and each
    embedding.providers entry, by name, with the finished chunk collections in
    the active chroma_dir that it built (from their fingerprint sidecars), so
    choosing one can also point the vault at vectors that already match it."""
    from src.embeddings.registry import KNOWN_EMBEDDERS, resolve_embedding_spec
    built = [c for c in _probe_embeddings(cfg)["collections"] if c.get("status") == "complete"]

    def made_by(provider, model):
        return [c["name"] for c in built if c["provider"] == provider and c["model"] == model]

    models = dict(KNOWN_EMBEDDERS)
    current = str(cfg.get("embedding.local_model") or "")
    if current and current not in models:    # a custom id or path: offered as itself
        models[current] = {"label": current, "query_prefix": cfg.get("embedding.query_prefix") or "",
                           "doc_prefix": cfg.get("embedding.doc_prefix") or "",
                           "note": "The configured model (not one with known facts)."}
    rows = [{"provider": "local", "model": mid, "label": k["label"],
             "dimension": k.get("dimension"), "query_prefix": k["query_prefix"],
             "doc_prefix": k["doc_prefix"], "note": k.get("note"),
             "collections": made_by("local", mid)} for mid, k in models.items()]
    for name in cfg.get("embedding.providers") or {}:
        try:
            spec = resolve_embedding_spec(cfg, name)
        except ValueError as e:              # a broken entry is listed, with why
            rows.append({"provider": name, "model": None, "label": name, "error": str(e),
                         "collections": []})
            continue
        rows.append({"provider": name, "model": spec.model, "label": spec.label(),
                     "dimension": spec.dimensions, "collections": made_by(name, spec.model)})
    return rows


@app.get("/api/settings")
def settings() -> dict:
    # Re-read config.yaml fresh: after a save (no restart yet) the boot-time
    # CFG is stale, and the Settings tab must show what's ON DISK.
    from src.utils.config_loader import load_config as _load
    disk_cfg = _load()
    provider_names, provider_details = _provider_choices(disk_cfg)
    # Reranker suggestions + whether torch can actually reach an accelerator.
    from src.retrieval.reranker import KNOWN_RERANKERS, RERANK_PROFILES
    gpu, device_choices = _torch_devices()
    vlm_presets = sorted((disk_cfg.get("pdf.vlm_ocr_presets") or {}).keys())
    # Every value as config.yaml SPELLS it (raw_get): a ${VAR} shows as written, never as the
    # secret load_config expands it to (_ENV_REF_REFUSAL). Only strings differ between the two.
    editable = {}
    for key, spec in EDITABLE_SETTINGS.items():
        editable[key] = {**spec, "value": disk_cfg.raw_get(key)}
    editable["generation.provider"]["values"] = provider_names
    editable["canvas.augment.provider"]["values"] = ["null"] + provider_names
    editable["canvas.augment.provider"]["value"] = (
        disk_cfg.raw_get("canvas.augment.provider") or "null")
    # Blank, not None: the label says "blank = the backend's own".
    editable["canvas.augment.model"]["value"] = disk_cfg.raw_get("canvas.augment.model") or ""
    editable["retrieval.cross_encoder_device"]["values"] = _with_current(
        device_choices, disk_cfg.get("retrieval.cross_encoder_device"))
    # "null" is a real, selectable value: it turns the preset OFF and falls back
    # to the explicit pdf.vlm_ocr.* keys, which is how this config behaved
    # before presets existed.
    editable["pdf.vlm_ocr.preset"]["values"] = ["null"] + vlm_presets
    # YAML null round-trips as the literal string "null" through the dropdown,
    # so an untouched "no preset" config doesn't read back as a pending change.
    editable["pdf.vlm_ocr.preset"]["value"] = (
        disk_cfg.raw_get("pdf.vlm_ocr.preset") or "null")
    # Same "null" round-trip as the preset above.
    editable["graph.embedding_provider"]["values"] = [
        "null", "local", *(disk_cfg.get("embedding.providers") or {})]
    editable["graph.embedding_provider"]["value"] = (
        disk_cfg.raw_get("graph.embedding_provider") or "null")
    # Same "null" round-trip. A value outside the list (a bare YAML off reads as false, which
    # :8051 refuses) is offered as its own option, spelt as the page spells it, so saving
    # another field cannot quietly rewrite it to the list's first entry.
    audit_mode = disk_cfg.raw_get("generation.audit_mode")
    shown = "null" if audit_mode is None else audit_mode
    editable["generation.audit_mode"]["value"] = shown
    editable["generation.audit_mode"]["values"] = _with_current(
        editable["generation.audit_mode"]["values"],
        json.dumps(shown) if isinstance(shown, bool) else shown)
    # What runs, read as Reranker.from_config reads it: the code default when the key is
    # absent (every config.yaml written before it), lower-cased otherwise, and any other
    # value offered as its own option; else the page would post its first option on every save.
    backend = str(disk_cfg.raw_get("retrieval.cross_encoder_backend", "torch")).lower()
    editable["retrieval.cross_encoder_backend"]["value"] = backend
    editable["retrieval.cross_encoder_backend"]["values"] = _with_current(
        editable["retrieval.cross_encoder_backend"]["values"], backend)
    editable["embedding.provider"]["values"] = _embedding_provider_values(disk_cfg)
    return {
        "embedders": _embedder_options(disk_cfg),
        # Every fingerprinted collection in the active chroma_dir and the
        # embedder that built it: the Settings embedding panel keeps the
        # collection and the embedder consistent in both directions.
        "embed_collections": _probe_embeddings(disk_cfg)["collections"],
        "rag_api": RAG_API,
        "providers": provider_details,
        "hub": _hub_credentials(),
        "rerankers": [{"id": k, **v} for k, v in KNOWN_RERANKERS.items()],
        # A setup that sets a model sets the backend too (torch): onnx scores MiniLM-style models
        # only, so applying one restores torch, and the page's active mark compares the backend.
        # ponytail: added as served, since src/retrieval is frozen after M1; into RERANK_PROFILES in 0.34.
        "rerank_profiles": [
            {"id": k, **v, "settings": {**v["settings"], **(
                {"retrieval.cross_encoder_backend": "torch"}
                if "retrieval.cross_encoder_model" in v["settings"] else {})}}
            for k, v in RERANK_PROFILES.items()],
        "gpu": gpu,
        "vault_path": str(CFG.get("pdf.vault_path") or CFG.get("parser.vault_path")),
        "inbox_dir": CFG.get("webui.inbox_dir") or "Inbox",
        "jsonl_files": [p.name for p in chunk_files()],
        "ocr_engines": ["auto", "tesseract", "paddle", "vlm", "none"],
        "taxonomy": _taxonomy(disk_cfg),
        "config_path": str(ROOT / "config.yaml"),
        "editable": editable,
        # Read off DISK (not boot-time CFG) for the same reason `editable` is:
        # after a save with no restart yet, the panel must show what was saved.
        "experimental": [
            {**feat, "on": bool(disk_cfg.get(feat["key"]))}
            for feat in EXPERIMENTAL_FEATURES
        ],
        # Contract 2.4: the Info tab footer, read off disk like the rest.
        "footer": _footer_links(disk_cfg),
    }


# The KNOWN_RERANKERS the onnx backend can score: onnx_reranker.py returns raw logits, so it takes
# only a MiniLM-style cross-encoder (one whose config declares an Identity activation) and refuses
# any other at its first load, which fails every search.
# ponytail: a hand-kept list; a per-model flag in KNOWN_RERANKERS in 0.34 (src/retrieval is frozen after M1).
_ONNX_RERANKERS = frozenset({"cross-encoder/ms-marco-MiniLM-L-6-v2"})


@app.post("/api/settings")
def settings_update(body: SettingsIn) -> dict:
    """Persist whitelisted config values into config.yaml (comment-preserving,
    section-aware). Nothing hot-applies: the response lists which services to
    restart. Vault path must exist; enums are validated; unknown keys 400."""
    from src.utils.config_loader import load_config as _load
    disk_cfg = _load()
    provider_names, _ = _provider_choices(disk_cfg)
    _, device_choices = _torch_devices()

    changes: dict[str, Any] = {}
    restarts: set[str] = set()
    notes: list[str] = []
    for key, value in body.changes.items():
        spec = EDITABLE_SETTINGS.get(key)
        if not spec:
            return JSONResponse({"ok": False, "error": f"unknown setting {key!r}"},
                                status_code=400)
        if spec["kind"] == "list":          # vault-relative folders: a list, or the page's comma-separated text
            folders = [_vault_rel(str(x)) for x in (value if isinstance(value, list) else str(value).split(","))
                       if str(x).strip()]
            bad = [f for f in folders if ".." in f.split("/") or re.match(r"^[A-Za-z]:", f)
                   or "#" in f or any(ord(c) < 32 for c in f)]
            if bad:
                return JSONResponse({"ok": False, "error": f"{key}: {bad[0]!r} is not a vault-relative folder "
                                                           f"(no '..', drive, '#' or control character)"},
                                    status_code=400)
            if any("${" in f for f in folders):      # _ENV_REF_REFUSAL says why
                if folders == disk_cfg.raw_get(key):
                    continue                         # what the file already says: nothing to write
                return JSONResponse({"ok": False, "error": f"{key}: {_ENV_REF_REFUSAL}"}, status_code=400)
            changes[key] = folders
            restarts.add(spec["restart"])
            continue
        # Enums whose members depend on this machine / this config are filled in
        # at request time, exactly as they are in GET /api/settings.
        if key == "generation.provider":
            spec = {**spec, "values": provider_names}
        elif key == "canvas.augment.provider":
            spec = {**spec, "values": ["null"] + provider_names}
        elif key == "retrieval.cross_encoder_device":
            spec = {**spec, "values": _with_current(
                device_choices, disk_cfg.get("retrieval.cross_encoder_device"))}
        elif key == "pdf.vlm_ocr.preset":
            spec = {**spec, "values": ["null"] + sorted(
                (disk_cfg.get("pdf.vlm_ocr_presets") or {}).keys())}
        elif key == "graph.embedding_provider":
            spec = {**spec, "values": [
                "null", "local", *(disk_cfg.get("embedding.providers") or {})]}
        elif key == "embedding.provider":
            spec = {**spec, "values": _embedding_provider_values(disk_cfg)}
        sval = str(value).strip()
        if key in ("embedding.query_prefix", "embedding.doc_prefix"):
            from src.embeddings.registry import check_prefix
            try:                # a trailing space is part of a prefix: not stripped
                sval = check_prefix(str(value), key)
            except ValueError as e:
                return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
        if "${" in sval:                     # _ENV_REF_REFUSAL says why
            if sval == disk_cfg.raw_get(key):
                continue                     # what the file already says: nothing to write, and
                                             # the checks below would test the unexpanded text
            return JSONResponse({"ok": False, "error": f"{key}: {_ENV_REF_REFUSAL}"}, status_code=400)
        if not sval and not spec.get("allow_empty"):
            return JSONResponse({"ok": False, "error": f"{key}: empty value"},
                                status_code=400)
        if spec["kind"] == "enum" and sval not in spec["values"]:
            return JSONResponse(
                {"ok": False,
                 "error": f"{key} must be one of {spec['values']}"}, status_code=400)
        if spec["kind"] == "relpath":
            norm = _vault_rel(sval)
            if norm != sval.replace("\\", "/").strip():
                return JSONResponse(
                    {"ok": False,
                     "error": f"{key} is relative to the vault root — drop the "
                              f"leading separator (use {norm!r}, or blank for "
                              f"the vault root)"}, status_code=400)
            if ".." in norm.split("/"):
                return JSONResponse(
                    {"ok": False, "error": f"{key}: '..' is not allowed"},
                    status_code=400)
            sval = norm
        if spec["kind"] == "dir" and (refused := _remote_path_refusal(sval)):
            return JSONResponse({"ok": False, "error": f"{key}: {refused}"}, status_code=400)
        if spec["kind"] == "dir" and not Path(sval).is_dir():
            return JSONResponse(
                {"ok": False,
                 "error": f"{key}: directory does not exist: {sval}"}, status_code=400)
        # No boot-time-CFG "unchanged" skip here: CFG goes stale after a save
        # without a restart, and rewriting an identical value is harmless.
        changes[key] = sval
        restarts.add(spec["restart"])
    # A stored address is used with whatever key a LATER choice brings: another preset, or the legacy
    # `openai` provider (the only one that reads generation.base_url). So a new address is refused
    # while any key could ever go to it, not only the one today's choice sends. For OCR that is
    # pdf.vlm_ocr.api_key_env; unset, each preset's own and OPENAI_API_KEY (an empty name sends
    # none). _provider_spec does the same for providers. Posting the stored address back stays allowed.
    ocr_env = disk_cfg.get("pdf.vlm_ocr.api_key_env")
    could_send = {
        "pdf.vlm_ocr.base_url": (
            [ocr_env] if ocr_env is not None else
            ["OPENAI_API_KEY", *((p or {}).get("api_key_env")
                                 for p in (disk_cfg.get("pdf.vlm_ocr_presets") or {}).values())],
            "give OCR a variable of its own, or an empty pdf.vlm_ocr.api_key_env (no key sent) "
            "for a local server"),
        "generation.base_url": (["OPENAI_API_KEY"],
                                "use a providers: entry with its own key variable instead"),
    }
    for key, (envs, way_out) in could_send.items():
        if key not in changes or changes[key] == str(disk_cfg.get(key) or ""):
            continue
        env = next((e for e in envs if e and os.environ.get(str(e))), None)
        if env:
            return JSONResponse({"ok": False, "error": (
                f"{key}: {env} holds a key, and it could be sent to the new address. In config.yaml "
                f"first, {way_out}; then save this address")}, status_code=400)
    # A blank canvas.augment.model means unset, so it is written as null: posting
    # back the blank GET /api/settings shows over a null rewrites nothing.
    if changes.get("canvas.augment.model") == "":
        changes["canvas.augment.model"] = "null"
    if changes.get("versioning.scan_every_min") == "":       # blank = only when asked, written as null
        changes["versioning.scan_every_min"] = "null"
    # Switching backend without switching model sends the OLD provider's model
    # id to the NEW endpoint, which fails at call time with a confusing 4xx.
    # Carry the new provider's default model along unless the caller set one.
    new_provider = changes.get("generation.provider")
    if new_provider:
        spec = (disk_cfg.get("providers", {}) or {}).get(new_provider) or {}
        if "generation.model" not in changes:
            default_model = spec.get("model")
            if default_model and default_model != disk_cfg.get("generation.model"):
                changes["generation.model"] = str(default_model)
                restarts.add(EDITABLE_SETTINGS["generation.model"]["restart"])
                notes.append(
                    f"generation.model set to {default_model!r} to match "
                    f"provider {new_provider!r}")
        env = spec.get("api_key_env")
        if env:
            key_value = os.environ.get(env, "")
            expected_prefix = str(spec.get("api_key_prefix") or "")
            if not key_value and not spec.get("api_key_optional"):
                notes.append(f"WARNING: {env} is not set in this environment — "
                             f"{new_provider} will fail until you export it "
                             f"(or add it to .env)")
            elif expected_prefix and not key_value.startswith(expected_prefix):
                notes.append(
                    f"WARNING: {env} has the wrong credential type for "
                    f"{new_provider}; it must begin with {expected_prefix!r}")

    # A known cross-encoder's hard context window is not a performance hint:
    # sentence-transformers can accept a larger configured max_length and then
    # fail inside the model with an opaque position-embedding IndexError. Catch
    # that invalid pair before it is persisted and before :8051 is restarted.
    reranker_keys = {
        "retrieval.cross_encoder_model",
        "retrieval.cross_encoder_max_length",
    }
    if reranker_keys.intersection(changes):
        from src.retrieval.reranker import KNOWN_RERANKERS

        model = str(changes.get(
            "retrieval.cross_encoder_model",
            disk_cfg.get("retrieval.cross_encoder_model"),
        ))
        raw_length = changes.get(
            "retrieval.cross_encoder_max_length",
            disk_cfg.get("retrieval.cross_encoder_max_length"),
        )
        try:
            max_length = int(raw_length)
        except (TypeError, ValueError):
            return JSONResponse(
                {"ok": False,
                 "error": "retrieval.cross_encoder_max_length must be an integer"},
                status_code=400,
            )
        if max_length < 1:
            return JSONResponse(
                {"ok": False,
                 "error": "retrieval.cross_encoder_max_length must be positive"},
                status_code=400,
            )
        known = KNOWN_RERANKERS.get(model)
        if known and max_length > int(known["context_length"]):
            return JSONResponse(
                {"ok": False,
                 "error": "retrieval.cross_encoder_max_length="
                          f"{max_length} exceeds {model!r}'s "
                          f"{known['context_length']}-token context limit"},
                status_code=400,
            )

    # Keys :8051 checks when it starts: the same rules here, on the value as YAML will read
    # the written line, so a save cannot write one that stops the next restart.
    # ponytail: the rules are copied from src/pipeline._pool_cap and Generator.__init__ (importing
    # them would load the pipeline's modules into the console); tests/test_config_writer.py
    # holds each message to the startup check's.
    def read_back(key):
        return _read_back(key, changes[key])

    def merged(key, default):           # the saved value, else the one on disk
        return read_back(key) if key in changes else disk_cfg.get(key, default)

    refusal = None
    try:                                # ValueError: a value YAML cannot read, or a pair startup refuses
        if "retrieval.rerank_pool" in changes:
            v = read_back("retrieval.rerank_pool")
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                refusal = (f"retrieval.rerank_pool must be a whole number >= 0 (0 = every fused "
                           f"candidate reaches the reranker), got {v!r}")
        if refusal is None and "generation.audit.min_coverage" in changes:
            v = read_back("generation.audit.min_coverage")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
                refusal = f"generation.audit.min_coverage must be a number from 0 to 1, got {v!r}"
        if refusal is None and "generation.audit.timeout_s" in changes:
            v = read_back("generation.audit.timeout_s")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < float("inf"):
                refusal = (f"generation.audit.timeout_s must be a finite number of seconds greater "
                           f"than 0, got {v!r}")
        for vkey, lo in (("versioning.keep_history", 0), ("versioning.max_embed_chunks", 1)):
            if refusal is None and vkey in changes:
                v = read_back(vkey)
                if isinstance(v, bool) or not isinstance(v, int) or v < lo:
                    refusal = f"{vkey} must be a whole number >= {lo}, got {v!r}"
        if refusal is None and "versioning.scan_every_min" in changes:
            v = read_back("versioning.scan_every_min")
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < float("inf")):
                refusal = f"versioning.scan_every_min must be blank (null) or a number of minutes > 0, got {v!r}"
        if refusal is None and "generation.audit_mode" in changes:
            # the pair startup refuses: a mode other than full next to verify_citations: true
            resolve_mode(read_back("generation.audit_mode"),
                         disk_cfg.get("generation.verify_citations", False))
        if refusal is None and {"retrieval.cross_encoder_backend",
                                "retrieval.cross_encoder_device"} & changes.keys():
            # The pair startup refuses: the onnx backend runs on CPU. Reranker's own check
            # (_check_backend, run by __init__, which loads no model), on the values as
            # Reranker.from_config reads them.
            from src.retrieval.reranker import Reranker
            Reranker("(backend / device check)",
                     device=merged("retrieval.cross_encoder_device", "auto"),
                     backend=str(merged("retrieval.cross_encoder_backend", "torch")).lower())
        if refusal is None and {"retrieval.cross_encoder_backend",
                                "retrieval.cross_encoder_model"} & changes.keys():
            # The pair every search refuses (see _ONNX_RERANKERS), for the known models; any other
            # model id is left to onnx_reranker.py's own check at its first load.
            from src.retrieval.reranker import KNOWN_RERANKERS
            model = merged("retrieval.cross_encoder_model", None)
            if (str(merged("retrieval.cross_encoder_backend", "torch")).lower() == "onnx"
                    and model in KNOWN_RERANKERS and model not in _ONNX_RERANKERS):
                refusal = (f"retrieval.cross_encoder_backend: onnx scores only MiniLM-style "
                           f"cross-encoders, and retrieval.cross_encoder_model {model!r} is not one, "
                           f"so every cross_encoder search would fail: set the backend to torch for this model, "
                           f"or pick {', '.join(sorted(_ONNX_RERANKERS))}")
    except ValueError as e:
        refusal = str(e)
    if refusal is not None:
        return JSONResponse({"ok": False, "error": refusal}, status_code=400)

    # A new vault root AND a new chunks file open another vault by hand. The files of the other
    # lanes are not editable here: left alone they stayed the first vault's, and an ingest of the
    # second one replaced them. They go beside the new chunks file, as the vault switch puts them.
    # A vault root changed alone is a vault folder that moved, and keeps its files.
    vault, chunks = changes.get("parser.vault_path"), changes.get("paths.chunks_file")
    if (vault and chunks and _norm_vault(vault) != _norm_vault(disk_cfg.get("parser.vault_path") or "")
            and _file_key(chunks) != _file_key(disk_cfg.get("paths.chunks_file") or "")):
        own = Path(chunks).parent
        if (owner := _data_folder_owner(own, vault, disk_cfg)):
            return JSONResponse(
                {"ok": False, "error": f"paths.chunks_file: {own.as_posix()} is where the vault {owner} keeps its "
                                       f"chunk files, and another vault needs a folder of its own. Settings > "
                                       f"Vaults sets one up with every file it needs."}, status_code=400)
        lanes = _lane_vault_paths()
        changes |= {**{k: f"{own.as_posix()}/{base}" for k, base in _VAULT_OWN_FILES.items()},
                    **dict.fromkeys(lanes, vault)}
        notes.append(f"another vault, so its other files go beside {chunks}: {', '.join(_VAULT_OWN_FILES)}")
        notes += [f"{k} named {v} and now names this vault" for k, v in lanes.items()]
        shared = [k for k in ("paths.chroma_dir", "paths.bm25_index")
                  if _file_key(changes.get(k) or disk_cfg.get(k) or "") == _file_key(disk_cfg.get(k) or "")]
        if shared:
            notes.append(f"WARNING: {' and '.join(shared)} still name the index of the vault you left: give this "
                         f"vault its own before you ingest, or both end up in one index")

    if not changes:
        return {"ok": True, "written": [], "note": "nothing changed", "notes": notes}
    try:
        written = _persist_section_keys(ROOT / "config.yaml", changes)
    except ValueError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    note = ("Saved to config.yaml. Restart to apply: "
            + "; ".join(sorted(restarts))
            + ". Changing the embedding model REQUIRES a full re-embed "
              "of the corpus (main.py index) before search works again.")
    if notes:
        note += "  |  " + "  |  ".join(notes)
    return {"ok": True, "written": written, "note": note, "notes": notes}


# ---- provider API keys (.env writer) ----

class ProviderKeyIn(BaseModel):
    env: str                       # the env-var NAME, e.g. MINIMAX_API_KEY
    value: str = ""                # "" clears it


def _env_file() -> Path:
    return ROOT / ".env"


# Credentials that are not generation providers but that this system genuinely
# needs to be able to set. Kept as an explicit allowlist for the same reason
# the provider names are: the .env writer must never become a way to set
# arbitrary environment variables for every job the worker spawns.
#
# HF_TOKEN earns its place because a WRONG one is actively harmful and almost
# undiagnosable from outside: the hub answers 401 for an unauthorized request,
# huggingface_hub reports that as "repository not found", and every public
# embedding or reranker model then looks like it does not exist. Being able to
# clear it from the console is as important as being able to set it.
_EXTRA_KEY_ENVS = {
    "HF_TOKEN": "Hugging Face token — only needed for GATED or PRIVATE models. "
                "Public embedding and reranker models need none, and an "
                "invalid one makes them all fail as 'not found'.",
    "HUGGING_FACE_HUB_TOKEN": "Legacy name for HF_TOKEN; set only if a tool "
                              "you use still reads this one.",
}


# What a key variable named in config.yaml (or by a caller) must look like: a credential
# name, never one of the variables that steer an interpreter, a package manager, TLS or a
# proxy. config.yaml is itself writable through POST /api/providers/add, so a name it
# declares is not trusted on that alone: without this, a provider added with
# api_key_env: PYTHONPATH (or LD_PRELOAD, HTTPS_PROXY, RAG_API_TOKEN ...) would let the .env
# writer set that variable for every job the worker spawns.
_KEY_ENV_SHAPE = re.compile(r"[A-Z][A-Z0-9_]{0,58}_(API_KEY|KEY|TOKEN|SECRET|PAT)")
_UNSAFE_ENV_PREFIX = re.compile(
    r"(PYTHON|LD_|DYLD_|PIP_|UV_|CONDA|VIRTUAL_ENV|SSL_|REQUESTS_|CURL_|GIT_|SSH_|NODE_|NPM_|"
    r"PLAYWRIGHT|RAG_|NOETRIX|HF_|HUGGING|TRANSFORMERS|TORCH|AWS_|AZURE_|GOOGLE_APPLICATION|"
    r"GCLOUD|KUBE|DOCKER)")


def _key_env_ok(name: str) -> bool:
    """True for a name that can hold a provider credential and nothing else (see above)."""
    return bool(_KEY_ENV_SHAPE.fullmatch(name)) and not _UNSAFE_ENV_PREFIX.match(name)


def _builtin_key_envs() -> set[str]:
    """The key names the code itself declares: trusted as they are."""
    from src.llm.provider_catalog import CATALOG
    names = {"OPENAI_API_KEY", "ANTHROPIC_API_KEY"}   # the reserved lanes
    names |= set(_EXTRA_KEY_ENVS)
    # The built-in catalog's names too, so a key can be saved before its provider is added.
    names |= {e["api_key_env"] for e in CATALOG if e.get("api_key_env")}
    return names


def _known_key_envs(disk_cfg) -> set[str]:
    """Env-var names this config actually reads a key from.

    The writer accepts ONLY these. A console endpoint that writes arbitrary
    NAME=VALUE pairs into .env is a way to set PATH or PYTHONPATH for every
    job the worker spawns; restricting it to names the provider registry
    already declares keeps it to what it is for. A name only config.yaml declares
    must also pass _key_env_ok: the config is writable through this API.
    """
    names = _builtin_key_envs()
    declared = [(spec or {}).get("api_key_env")
                for spec in (disk_cfg.get("providers", {}) or {}).values()]
    declared += [disk_cfg.get(dotted) for dotted in ("pdf.vlm_ocr.api_key_env",)]
    for env in declared:
        if env and _key_env_ok(str(env)):
            names.add(str(env))
    return names


def _write_env_var(path: Path, name: str, value: str) -> str:
    """Set or remove NAME=value in .env, preserving every other line.

    Returns "set" | "cleared". The file is rewritten whole (it is a handful of
    lines), and an existing assignment is replaced IN PLACE rather than
    appended, so the file cannot accumulate duplicate names where the last one
    silently wins.
    """
    lines = (path.read_text(encoding="utf-8").split("\n")
             if path.exists() else [])
    pattern = re.compile(rf"^\s*(?:export\s+)?{re.escape(name)}\s*=")
    kept, replaced = [], False
    for line in lines:
        if pattern.match(line):
            if value and not replaced:
                kept.append(f"{name}={value}")
                replaced = True
            continue                      # drop old/duplicate assignments
        kept.append(line)
    if value and not replaced:
        if kept and kept[-1].strip():
            kept.append("")
        kept.append(f"{name}={value}")
        kept.append("")
    # Whole or not at all (a half-written .env loses every key), and owner-only on POSIX.
    atomic_write_text(path, "\n".join(kept), mode=0o600)
    return "set" if value else "cleared"


def _store_key(disk_cfg, name: str, value: str, *, custom: bool = False) -> str:
    """Check `value` for the key variable `name`, then write it into .env and this process: the
    one writer of provider keys (POST /api/providers/key, and POST /api/providers/add when the key
    is typed again to move a provider). `custom`: `name` is a new custom endpoint's variable,
    already checked by _provider_spec (no provider declares it yet). Returns "set" | "cleared";
    ValueError for a refusal, OSError when .env cannot be written."""
    if not custom and name not in _known_key_envs(disk_cfg):
        raise ValueError(f"{name!r} is not an api_key_env named by this config's providers")
    # Any control character, not only CR and LF: none is part of a key (a tab or a DEL is a paste
    # gone wrong), and a NUL is worse than wrong. It went into .env, and only after that did
    # os.environ[name] = value raise ("embedded null character"), so the route answered a tidy 400
    # with the NUL on disk and every process started later died in load_dotenv. Checked before
    # anything is written; the answer names the character, never the key around it.
    bad = next((c for c in value if ord(c) < 32 or ord(c) == 0x7f), None)
    if bad is not None:
        raise ValueError(f"{name}: the key contains a control character (U+{ord(bad):04X}), which "
                         f"no key holds; type it again")
    # python-dotenv expands ${NAME} inside .env values, so GROQ_API_KEY=${OPENAI_API_KEY} holds the
    # OpenAI key from the next load on: a key "typed again" must not be a way to name another one.
    if "${" in value:
        raise ValueError(f"{name}: a key containing '${{' is refused: .env expands ${{NAME}}, so it "
                         f"would hold another variable's value, not this key")
    expected_prefix = None
    for spec in (disk_cfg.get("providers", {}) or {}).values():
        spec = spec or {}
        if spec.get("api_key_env") == name and spec.get("api_key_prefix"):
            expected_prefix = str(spec["api_key_prefix"])
            break
    if value and expected_prefix and not value.startswith(expected_prefix):
        raise ValueError(f"{name} has the wrong key type; this provider expects "
                         f"a key beginning with {expected_prefix!r}")
    action = _write_env_var(_env_file(), name, value)
    if value:
        os.environ[name] = value
    else:
        os.environ.pop(name, None)
    log.info("provider key %s %s (value not logged)", name, action)
    return action


@app.post("/api/providers/key")
def provider_key(body: ProviderKeyIn) -> dict:
    """Store a provider API key in .env (gitignored) and apply it in-process.

    The value is never read back by any endpoint — /api/settings reports only
    whether the variable is SET. Jobs inherit os.environ, so setting it here
    also fixes the currently-running console without a restart; :8051 is a
    separate process and still needs one.
    """
    from src.utils.config_loader import load_config as _load
    name = body.env.strip()
    try:
        action = _store_key(_load(), name, body.value.strip())
    except ValueError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    except OSError as e:
        return JSONResponse({"ok": False, "error": f"cannot write .env: {e}"},
                            status_code=500)
    return {"ok": True, "env": name, "action": action,
            "note": f"{name} {action} in .env. Restart :8051 for the query API "
                    f"to pick it up (this console already has it)."}


# ---- the provider catalog (0.35): Settings' provider cards and the live model list ----

_PROVIDER_ID = re.compile(r"[a-z][a-z0-9_]{1,30}")
_ENV_NAME = re.compile(r"[A-Z][A-Z0-9_]{2,63}")


def _key_state(env: str | None) -> dict | None:
    """Whether `env` holds a key, and its last four characters: never more of it."""
    if not env:
        return None
    value = os.environ.get(env, "")
    return {"env": env, "present": bool(value), "tail": value[-4:] if len(value) >= 8 else ""}


def _model_ids(spec: dict) -> list[str]:
    out = []
    for m in spec.get("models") or []:
        mid = m.get("id") if isinstance(m, dict) else m
        if isinstance(mid, str) and mid:
            out.append(mid)
    return out


def _catalog_view(cfg) -> list[dict]:
    """Every catalog provider with this install's state (configured? key set?), then each
    configured provider the catalog does not know, as group "custom"."""
    from src.llm.provider_catalog import CATALOG
    registry = cfg.get("providers", {}) or {}
    rows = []
    for e in CATALOG:
        spec = registry.get(e["id"])
        rows.append({
            "id": e["id"], "group": e["group"], "label": e["label"], "kind": e["kind"],
            "description": e["description"], "base_url": e["base_url"],
            "docs_url": e.get("docs_url"), "api_key_optional": bool(e.get("api_key_optional")),
            "reasoning_efforts": list(e.get("reasoning_efforts") or ()),
            "configured": spec is not None,
            "config": ({"model": spec.get("model"), "base_url": spec.get("base_url"),
                        "models": _model_ids(spec)} if spec is not None else None),
            "key": _key_state((spec or {}).get("api_key_env") or e.get("api_key_env")),
        })
    known = {e["id"] for e in CATALOG}
    for name, spec in registry.items():
        if name in known or name in ("openai", "anthropic", "local"):
            continue
        spec = spec or {}
        rows.append({
            "id": name, "group": "custom", "label": spec.get("label") or name,
            "kind": spec.get("kind", "openai"), "description": spec.get("description") or "",
            "base_url": spec.get("base_url"), "docs_url": None,
            "api_key_optional": bool(spec.get("api_key_optional")),
            "reasoning_efforts": list(spec.get("reasoning_efforts") or []), "configured": True,
            "config": {"model": spec.get("model"), "base_url": spec.get("base_url"),
                       "models": _model_ids(spec)},
            "key": _key_state(spec.get("api_key_env")),
        })
    return rows


def _yaml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_yaml_value(x) for x in v) + "]"
    return _yaml_scalar(str(v))


def _providers_span(lines: list[str]) -> tuple[int, int]:
    """(index of the `providers:` line, index to insert a new entry at): after the block's
    last indented line, before the blank lines and column-0 comments that lead the next
    section."""
    starts = [i for i, ln in enumerate(lines) if re.fullmatch(r"providers:\s*(#.*)?", ln)]
    if len(starts) != 1:
        raise ValueError("config.yaml has no single block-style `providers:` section")
    i = starts[0]
    j = next((k for k in range(i + 1, len(lines)) if re.match(r"[A-Za-z_]", lines[k])), len(lines))
    k = j
    while k > i + 1 and (not lines[k - 1].strip() or lines[k - 1].startswith("#")):
        k -= 1
    return i, k


def _entry_span(lines: list[str], provider_id: str) -> tuple[int, int]:
    """(header line, end) of `providers.<id>`: end is just past its last indented line."""
    i, k = _providers_span(lines)
    heads = [n for n in range(i + 1, k) if re.fullmatch(rf"  {re.escape(provider_id)}:\s*(#.*)?", lines[n])]
    if len(heads) != 1:
        raise ValueError(f"providers.{provider_id} is not a block entry in config.yaml")
    h = heads[0]
    end = h + 1
    for n in range(h + 1, k):
        ln = lines[n]
        if ln.strip() and not ln.lstrip().startswith("#") and len(ln) - len(ln.lstrip()) <= 2:
            break
        if ln.strip() and not ln.lstrip().startswith("#"):
            end = n + 1
    return h, end


def _write_checked(path: Path, lines: list[str], check) -> None:
    """Write `lines` only when YAML reads them back and `check(data)` holds."""
    text = "\n".join(lines)
    data = yaml.safe_load(text)
    if not check(data):
        raise ValueError("the edit did not read back as intended; config.yaml was not changed")
    atomic_write_text(path, text)


def _add_provider_block(path: Path, provider_id: str, block: dict) -> None:
    """Append `providers.<provider_id>` to config.yaml, keeping every other line as it is."""
    if not _PROVIDER_ID.fullmatch(provider_id) or provider_id in ("openai", "anthropic", "local"):
        raise ValueError(f"{provider_id!r} is not a usable provider id (a-z, 0-9, _)")
    with _CONFIG_WRITE_LOCK:
        lines = path.read_text(encoding="utf-8").split("\n")
        before = yaml.safe_load("\n".join(lines)) or {}
        if provider_id in (before.get("providers") or {}):
            raise ValueError(f"providers.{provider_id} is already in config.yaml")
        _, k = _providers_span(lines)
        new = [f"  {provider_id}:"] + [f"    {key}: {_yaml_value(v)}" for key, v in block.items()]
        lines[k:k] = new
        want = {key: (list(v) if isinstance(v, tuple) else v) for key, v in block.items()}
        _write_checked(path, lines, lambda d: (d.get("providers") or {}).get(provider_id) == want
                       and all(d["providers"].get(n) == s for n, s in (before.get("providers") or {}).items()))


def _add_provider_keys(path: Path, provider_id: str, keys: dict) -> list[str]:
    """Add the keys `providers.<provider_id>` lacks, right under its header line."""
    with _CONFIG_WRITE_LOCK:
        lines = path.read_text(encoding="utf-8").split("\n")
        before = yaml.safe_load("\n".join(lines)) or {}
        spec = (before.get("providers") or {}).get(provider_id) or {}
        missing = {k: v for k, v in keys.items() if k not in spec}
        if not missing:
            return []
        h, _ = _entry_span(lines, provider_id)
        lines[h + 1:h + 1] = [f"    {key}: {_yaml_value(v)}" for key, v in missing.items()]
        want = {**spec, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in missing.items()}}
        _write_checked(path, lines, lambda d: d["providers"].get(provider_id) == want)
        return list(missing)


def _pin_provider_model(path: Path, provider_id: str, model: str) -> bool:
    """Add `{id: model}` to `providers.<provider_id>.models` (the Query picker's and Compare's
    list). False when it is already there."""
    with _CONFIG_WRITE_LOCK:
        lines = path.read_text(encoding="utf-8").split("\n")
        before = yaml.safe_load("\n".join(lines)) or {}
        spec = (before.get("providers") or {}).get(provider_id)
        if spec is None:
            raise ValueError(f"providers.{provider_id} is not in config.yaml")
        if model in _model_ids(spec):
            return False
        h, end = _entry_span(lines, provider_id)
        heads = [n for n in range(h + 1, end) if re.match(r"    models:", lines[n])]
        item = f"- {{id: {_yaml_scalar(model)}}}"
        if not heads:
            lines[end:end] = ["    models:", "      " + item]
        else:
            m = heads[0]
            if lines[m].split(":", 1)[1].split("#")[0].strip():
                raise ValueError(f"providers.{provider_id}.models is written inline; add the model by hand")
            items = [n for n in range(m + 1, end) if lines[n].lstrip().startswith("- ")]
            indent = (lines[items[0]][:len(lines[items[0]]) - len(lines[items[0]].lstrip())]
                      if items else "      ")
            at = (items[-1] + 1) if items else m + 1
            lines[at:at] = [indent + item]
        old = list(spec.get("models") or [])
        _write_checked(path, lines, lambda d: d["providers"][provider_id].get("models") == old + [{"id": model}])
        return True


def _sdk_model_ids(kind: str, base_url: str, api_key: str | None) -> list[str]:
    """GET {base_url}/models through the protocol's own SDK (its auth headers and version)."""
    if kind == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=api_key or "not-needed", base_url=base_url,
                                     timeout=15, max_retries=0)
        return [m.id for m in client.models.list(limit=1000)]
    import openai
    client = openai.OpenAI(api_key=api_key or "not-needed", base_url=base_url, timeout=15, max_retries=0)
    return [m.id for m in client.models.list()]


def _live_models(kind: str, base_url: str, api_key: str | None) -> dict:
    """The provider's live model ids. An OpenAI-compatible root that 404s is tried once more
    with /v1, since chat calls go to {base_url}/chat/completions as written: the base_url
    that answered is returned, for the entry to keep."""
    t0 = time.time()
    url = base_url.rstrip("/")
    try:
        ids = _sdk_model_ids(kind, url, api_key)
    except Exception as e:
        if kind != "openai" or getattr(e, "status_code", None) != 404 or url.endswith("/v1"):
            raise
        url += "/v1"
        ids = _sdk_model_ids(kind, url, api_key)
    return {"models": sorted(set(ids)), "base_url": url, "ms": int((time.time() - t0) * 1000)}


class ProviderModelsIn(BaseModel):
    id: str
    base_url: str | None = None       # an Advanced override, or a custom endpoint's URL
    kind: Literal["openai", "anthropic"] | None = None      # a custom endpoint's protocol
    api_key_env: str | None = None    # a custom endpoint's key variable


def _same_url(a: str | None, b: str | None) -> bool:
    return (a or "").strip().rstrip("/").lower() == (b or "").strip().rstrip("/").lower()


def _provider_spec(cfg, body) -> dict:
    """What a provider call should use: config.yaml's entry, else the catalog's, else the
    custom endpoint the body describes; the body's base_url overrides either.

    The result's "send_key" says whether the stored key may go with the call. A key is
    only ever sent to the base_url it is stored for (config.yaml's, else the catalog's):
    a caller-supplied URL is a way to hand OPENAI_API_KEY to any server, and this route
    is reachable by agents. A custom endpoint's key variable must be a credential name
    that no known provider uses, for the same reason."""
    from src.llm.provider_catalog import entry
    stored = dict(((cfg.get("providers", {}) or {}).get(body.id)) or entry(body.id) or {})
    spec = dict(stored)
    custom = not spec
    if custom:
        if not (body.base_url and body.kind):
            raise ValueError(f"{body.id!r} is neither configured nor in the catalog: give its "
                             f"base_url and kind")
        spec = {"kind": body.kind}
        if body.api_key_env:
            env = body.api_key_env.strip()
            if not _key_env_ok(env):
                raise ValueError(f"api_key_env {env!r} must be a credential name such as "
                                 f"MYHOST_API_KEY (not an interpreter, proxy or TLS variable)")
            if env in _builtin_key_envs() or env in _known_key_envs(cfg):
                raise ValueError(f"api_key_env {env!r} already holds another provider's key: "
                                 f"a custom endpoint needs its own variable")
            # One set in this environment for something else (GH_TOKEN, another tool's key) is a
            # stored credential all the same: it would go to this caller's URL on Test, and on
            # every call after Add. A key typed into the request (Add's api_key) is no way round
            # that: _store_key would overwrite the variable in .env and in this process, which
            # every job inherits, so the other tool would get this endpoint's key.
            if os.environ.get(env):
                raise ValueError(f"api_key_env {env!r} already holds a value in this environment "
                                 f"(another tool's credential, perhaps), which would go to "
                                 f"{body.base_url!r}: a custom endpoint needs a variable of its own, "
                                 f"so name a new one such as MYHOST_API_KEY")
            spec["api_key_env"] = env
    if body.base_url:
        if not re.match(r"https?://", body.base_url):
            raise ValueError("base_url must start with http:// or https://")
        spec["base_url"] = body.base_url.strip()
    if spec.get("api_key_env") and not _ENV_NAME.fullmatch(str(spec["api_key_env"])):
        raise ValueError(f"api_key_env {spec['api_key_env']!r} must look like NAME_API_KEY")
    spec["send_key"] = custom or _same_url(spec.get("base_url"), stored.get("base_url"))
    return spec


@app.get("/api/providers/catalog")
def providers_catalog() -> dict:
    """The built-in provider catalog with this install's state: configured? key set (last
    four characters only)? Settings' provider cards and the Query picker's setup links read it."""
    from src.llm.provider_catalog import GROUPS
    from src.utils.config_loader import load_config as _load
    return {"ok": True, "groups": {**GROUPS, "custom": "Custom endpoints"},
            "providers": _catalog_view(_load())}


@app.post("/api/providers/models")
def providers_models(body: ProviderModelsIn) -> dict:
    """The provider's live model list (GET {base_url}/models with its key), for picking a model
    before adding it or for refreshing one. Nothing is written."""
    from src.utils.config_loader import load_config as _load
    try:
        spec = _provider_spec(_load(), body)
    except ValueError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    env = spec.get("api_key_env")
    if env and not spec["send_key"]:
        if not spec.get("api_key_optional"):
            return JSONResponse(
                {"ok": False, "error": f"{body.id}'s key ({env}) is only sent to its saved base_url, "
                                       f"not to {spec.get('base_url')!r}. To move the provider there, "
                                       f"Add it with this base_url and its key typed again (api_key), "
                                       f"then list its models"},
                status_code=400)
        env = None                       # keyless is allowed here: ask without the key
    key = os.environ.get(env, "") if env else ""
    if env and not key and not spec.get("api_key_optional"):
        return JSONResponse({"ok": False, "error": f"set {env} first (the key box on this card)"},
                            status_code=400)
    try:
        out = _live_models(spec.get("kind", "openai"), str(spec.get("base_url") or ""), key or None)
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"},
                            status_code=502)
    return {"ok": True, "id": body.id, **out}


class ProviderAddIn(ProviderModelsIn):
    model: str
    label: str | None = None          # a custom endpoint's display name
    # The provider's key, typed again: what moves a provider whose key is set to another
    # base_url. Written to .env as POST /api/providers/key writes it.
    api_key: str | None = None


@app.post("/api/providers/add")
def providers_add(body: ProviderAddIn) -> dict:
    """Add a provider to config.yaml's `providers:` (or, for one already there, set its model
    and base_url and add the catalog fields it lacks). Comments are kept and the result is
    read back before it is written. :8051 reads providers at boot: restart it to use this."""
    from src.llm.provider_catalog import entry, provider_block
    from src.utils.config_loader import load_config as _load
    path = ROOT / "config.yaml"
    cfg = _load()
    model = body.model.strip()
    if not model or any(c in model for c in "\r\n"):
        return JSONResponse({"ok": False, "error": "pick a model"}, status_code=400)
    for field, value in (("model", body.model), ("base_url", body.base_url), ("label", body.label)):
        if value and "${" in value and value.strip() != cfg.raw_get(f"providers.{body.id}.{field}"):
            return JSONResponse({"ok": False, "error": f"{field}: {_ENV_REF_REFUSAL}"}, status_code=400)
    providers = cfg.get("providers", {}) or {}
    # (variable, its .env value, its os.environ value) from before a typed key replaced them: put
    # back when the config write then fails, or the provider keeps its OLD base_url with the NEW key
    # in its variable, and the next call sends that key to the old host. Cleared once a config write
    # has landed: base_url may have moved by then, and the old key must not follow it there.
    put_back = None
    try:
        # A stored key is only ever sent to the base_url it is stored for (_provider_spec), and
        # this route is what WRITES base_url: the next Test, and :8051 after its restart, read
        # the moved entry with the key attached. So a provider whose key variable HOLDS a value
        # moves only when the same request carries the key, typed again, and that key is written
        # FIRST: a failed .env write leaves the URL where it was, never moved with the old key.
        # A keyless provider, or one whose variable holds nothing yet, has no credential to
        # follow it. A custom endpoint's variable gets the same rule inside _provider_spec.
        known = (providers.get(body.id) or {}) if body.id in providers else entry(body.id)
        spec = _provider_spec(cfg, body) if known is None else None
        env = (known if known is not None else spec).get("api_key_env")
        if (known is not None and body.base_url and env and os.environ.get(env) and not body.api_key
                and not _same_url(body.base_url, known.get("base_url"))
                and body.base_url.strip() != cfg.raw_get(f"providers.{body.id}.base_url")):
            raise ValueError(f"{body.id}'s key ({env}) is set, and it would follow this entry to "
                             f"{body.base_url.strip()!r}: a stored key only goes to the base_url it "
                             f"was saved for. To move the provider, send its key again in the same "
                             f"request (api_key)")
        if body.api_key:
            if not env:
                raise ValueError(f"{body.id} names no api_key_env, so there is no key to store")
            from dotenv import dotenv_values
            try:
                held = (dotenv_values(_env_file(), interpolate=False).get(env), os.environ.get(env))
                _store_key(cfg, env, body.api_key.strip(), custom=spec is not None)
            except OSError as e:         # .env not written, so nothing moved either
                return JSONResponse({"ok": False, "error": f"cannot write .env: {e}"}, status_code=500)
            put_back = (env, *held)
        if body.id in providers:
            changes = {f"providers.{body.id}.model": model}
            if body.base_url:
                if not re.match(r"https?://", body.base_url):
                    raise ValueError("base_url must start with http:// or https://")
                changes[f"providers.{body.id}.base_url"] = body.base_url.strip()
            written = _persist_section_keys(path, changes)
            put_back = None              # base_url is on disk: the typed key goes with it now
            e = entry(body.id)
            if e:
                extra = {k: v for k, v in provider_block(body.id, model).items()
                         if k in ("max_tokens_param", "reasoning_efforts", "thinking_headroom")}
                try:
                    written += [f"providers.{body.id}.{k}" for k in _add_provider_keys(path, body.id, extra)]
                except (ValueError, OSError) as fields_error:
                    # The first write has landed: model, and base_url when the provider moved, with a
                    # typed key stored before it, which stays, as it goes with the new base_url. The
                    # answer below said "config.yaml was not changed" or "cannot write config.yaml",
                    # so a move that had happened read as one that had not. Say what is on disk; only
                    # the catalog fields the entry lacks are missing.
                    moved = f", so {body.id} now points at {body.base_url.strip()}" if body.base_url else ""
                    key = f"; the typed key is stored in {env} and stays" if body.api_key else ""
                    return JSONResponse({"ok": False, "written": written, "error": (
                        f"saved in part: {', '.join(written)} written to config.yaml and kept{moved}{key}. "
                        f"Only the second edit, adding the catalog fields the entry lacks, failed "
                        f"({fields_error}). Restart :8051 to use the change.")},
                        status_code=400 if isinstance(fields_error, ValueError) else 500)
            action = "updated"
        else:
            if entry(body.id):
                block = provider_block(body.id, model, body.base_url)
            else:
                block = {"label": (body.label or body.id).strip(), "kind": spec["kind"],
                         "base_url": spec["base_url"], "model": model}
                if spec.get("api_key_env"):
                    block["api_key_env"] = spec["api_key_env"]
            _add_provider_block(path, body.id, block)
            written = [f"providers.{body.id}"]
            action = "added"
    except Exception as e:
        kept = ""
        if put_back:
            name, env_value, os_value = put_back
            if os_value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = os_value
            try:
                _write_env_var(_env_file(), name, env_value or "")     # "" removes it: it was not there
            except OSError as put_error:
                # A full disk fails both writes. os.environ holds the old value again (above), but
                # .env keeps the typed key though config.yaml did not change, and the next start
                # loads it: a provider that was moving then sends that key to its old host. Only a
                # hand edit fixes that now, so the answer names the variable and says so, where the
                # put-back's OSError escaped as a bare 500 that said nothing of it.
                fix = (f"put {name}'s previous key back in .env" if env_value
                       else f"remove {name} from .env")
                return JSONResponse({"ok": False, "error": (
                    f"config.yaml was not written ({e}), and the typed key could not be taken back out "
                    f"of .env ({put_error}): {name} there still holds the key you typed. Before the "
                    f"next restart, {fix} by hand (this console's environment is already as it "
                    f"was).")}, status_code=500)
            kept = f"; the typed key was not kept: {name} holds what it held before"
        if isinstance(e, ValueError):
            return JSONResponse({"ok": False, "error": f"{e}{kept}"}, status_code=400)
        if isinstance(e, OSError):
            return JSONResponse({"ok": False, "error": f"config.yaml was not written ({e}){kept}" if put_back
                                 else f"cannot write config.yaml: {e}"}, status_code=500)
        raise
    log.info("provider %s %s (model %s)", body.id, action, model)
    return {"ok": True, "id": body.id, "action": action, "written": written, "restart": ":8051",
            "note": f"{body.id} {action} in config.yaml. Restart :8051 to use it."}


class ProviderPinIn(BaseModel):
    id: str
    model: str


@app.post("/api/providers/pin")
def providers_pin(body: ProviderPinIn) -> dict:
    """Add a model to `providers.<id>.models`, the list the Query picker and Compare's Models
    dimension offer. :8051 reads it at boot."""
    model = body.model.strip()
    if not model or any(c in model for c in "\r\n"):
        return JSONResponse({"ok": False, "error": "no model"}, status_code=400)
    if "${" in model:                    # a model id never needs one: _ENV_REF_REFUSAL
        return JSONResponse({"ok": False, "error": f"model: {_ENV_REF_REFUSAL}"}, status_code=400)
    try:
        added = _pin_provider_model(ROOT / "config.yaml", body.id, model)
    except ValueError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    return {"ok": True, "id": body.id, "model": model, "added": added, "restart": ":8051" if added else None}


# ---- reranker preflight ----

def _model_cache_roots() -> list[Path]:
    """Every directory a cached model could actually be sitting in.

    There is no single answer, which is the whole reason this exists. The
    reranker is loaded by sentence-transformers, which honours
    SENTENCE_TRANSFORMERS_HOME **over** HF_HOME; meanwhile HF_HUB_CACHE can be
    set machine-wide to a third location that overrides HF_HOME for
    huggingface_hub itself. On this project's own machine those really are three
    different drives, so probing only the hub's idea of the cache reports a
    model as absent while the pipeline loads it fine from elsewhere.
    """
    roots: list[Path] = []

    def add(p: str | None, *suffix: str) -> None:
        if not p:
            return
        cand = Path(p).joinpath(*suffix)
        if cand not in roots:
            roots.append(cand)

    add(os.environ.get("SENTENCE_TRANSFORMERS_HOME"))
    add(os.environ.get("HF_HUB_CACHE"))
    add(os.environ.get("HUGGINGFACE_HUB_CACHE"))
    add(os.environ.get("HF_HOME"), "hub")
    add(os.environ.get("HF_HOME"), "st")
    try:
        from huggingface_hub import constants
        add(constants.HF_HUB_CACHE)
    except Exception:                            # hub layout changed
        pass
    add(str(Path.home() / ".cache" / "huggingface"), "hub")
    return roots


def _model_is_cached(model: str) -> tuple[bool, str | None]:
    """(is_cached, where). `where` is None when nothing could be inspected.

    Matches the `models--org--name` directory layout both caches share, and
    requires an actual weights file — a metadata-only directory (a previous
    failed download, or hub's `.no_exist` bookkeeping) is not a cached model.
    """
    slug = "models--" + model.replace("/", "--")
    looked = False
    for root in _model_cache_roots():
        try:
            if not root.is_dir():
                continue
            looked = True
            snaps = root / slug / "snapshots"
            if not snaps.is_dir():
                continue
            for snap in snaps.iterdir():
                for name in ("model.safetensors", "pytorch_model.bin",
                             "model.onnx"):
                    if (snap / name).exists():
                        return True, str(snap)
        except OSError:                          # unreadable drive, permissions
            continue
    return False, (str(len(_model_cache_roots())) + " roots" if looked else None)


class RerankCheckIn(BaseModel):
    model: Optional[str] = None          # default: whatever config.yaml holds
    max_length: Optional[int] = None


# huggingface_hub.model_info passes timeout=None to httpx, which means no
# timeout at all: an unreachable hub would hang this preflight (and
# POST /api/engines/set, which runs it) indefinitely.
_HUB_TIMEOUT_S = 10


@app.post("/api/rerank/check")
def rerank_check(body: RerankCheckIn) -> dict:
    """Can this cross-encoder actually be used here, and what will it cost?

    Switching reranker is a config write plus a :8051 restart, and until now
    every way it could go wrong looked identical from the console: the restart
    just never reported ready. The two real causes are boring and both
    detectable BEFORE the restart —

      * the id does not exist / the host cannot reach the hub (typo, offline,
        a container with no egress);
      * the weights are not in the local cache yet, so the next :8051 boot
        spends several minutes downloading before it can answer anything.

    No weights are downloaded here: this asks the hub for metadata and looks in
    the cache. A model that is unreachable AND uncached is reported as not
    usable, because that restart WILL fail.
    """
    from src.utils.config_loader import load_config as _load
    from src.retrieval.reranker import KNOWN_RERANKERS

    disk_cfg = _load()
    model = (body.model or disk_cfg.get("retrieval.cross_encoder_model") or "").strip()
    if not model:
        return JSONResponse({"ok": False, "error": "no cross-encoder configured"},
                            status_code=400)
    raw_len = body.max_length if body.max_length is not None \
        else disk_cfg.get("retrieval.cross_encoder_max_length")
    warnings: list[str] = []

    known = KNOWN_RERANKERS.get(model)
    try:
        max_length = int(raw_len)
    except (TypeError, ValueError):
        max_length = None
        warnings.append("retrieval.cross_encoder_max_length is not an integer")
    if known and max_length and max_length > int(known["context_length"]):
        warnings.append(
            f"max_length={max_length} exceeds {model}'s "
            f"{known['context_length']}-token limit — the model raises an "
            f"opaque position-embedding error at query time")

    cached, cache_hit = _model_is_cached(model)
    if cache_hit is None:
        warnings.append("could not inspect the local model cache")

    reachable, detail = None, None
    try:
        from huggingface_hub import model_info
        info = model_info(model, timeout=_HUB_TIMEOUT_S)
        reachable = True
        detail = f"{info.id} ({info.pipeline_tag or 'no pipeline tag'})"
    except Exception as e:                       # offline, 404, auth, timeout
        reachable = False
        detail = f"{type(e).__name__}: {e}"
        # A STALE CREDENTIAL LOOKS EXACTLY LIKE A MISSING MODEL. The hub answers
        # 401 for an unauthorized request and huggingface_hub surfaces that as
        # RepositoryNotFoundError, so an expired token makes every public
        # cross-encoder report "does not exist" — and the download :8051
        # attempts at boot fails the same way, with the same misleading message.
        #
        # Retry anonymously to find out which it actually is. The credential can
        # come from an environment variable OR from a stored login file, so this
        # does not condition on the env vars alone; it asks where the token
        # actually came from only to name it in the warning.
        try:
            info = model_info(model, token=False, timeout=_HUB_TIMEOUT_S)
        except Exception as e2:
            detail = (f"{type(e).__name__}: {e} "
                      f"(anonymous retry also failed: {type(e2).__name__})")
        else:
            reachable = True
            detail = f"{info.id} (reachable anonymously)"
            where = ", ".join(
                v for v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
                            "HUGGINGFACEHUB_API_TOKEN")
                if os.environ.get(v))
            if not where:
                try:
                    from huggingface_hub import constants
                    where = f"the stored login at {constants.HF_TOKEN_PATH}"
                except Exception:
                    where = "a stored Hugging Face login"
            warnings.append(
                f"the Hugging Face hub REJECTED the credential from {where}, "
                f"but this model is public and reachable without one. Fix or "
                f"remove that credential — otherwise :8051 hits the same 401 "
                f"downloading the weights, and reports it as 'model not found'")

    usable = bool(cached or reachable)
    if not usable:
        warnings.append(
            "not in the local cache and the hub is not reachable — restarting "
            ":8051 with this model would fail to build the pipeline")
    elif not cached:
        warnings.append(
            "not cached yet: the next :8051 start downloads the weights first, "
            "so 'ready' can take several minutes on a slow link")

    return {"ok": True, "model": model, "usable": usable, "cached": cached,
            "cache_path": cache_hit if cached else None,
            "reachable": reachable, "hub": detail,
            "max_length": max_length,
            "context_length": known["context_length"] if known else None,
            "known": bool(known), "warnings": warnings}


# ---- engines map (GET /api/engines) ----
#
# Facts only; src/engines_map.py decides what they mean. FAST probes: no model
# load, no internet, no /api/ocr/status (it runs Tesseract twice). The only
# network calls are OCR Studio's local sidecar health checks, which already run
# side by side with 3-5 s timeouts; everything else is a file stat or a
# find_spec, measured in milliseconds, so nothing here needs its own thread.

def _probe_generation(cfg) -> dict:
    from src.llm.llm_client import LLMClient
    _, details = _provider_choices(cfg)
    return {"active": str(cfg.get("generation.provider") or ""),
            "model": cfg.get("generation.model"),
            "providers": details, "reserved": list(LLMClient.RESERVED_PROVIDERS)}


def _probe_reranker(cfg, model: str | None = None) -> dict:
    """`model`: the cross-encoder to check the cache for (default: configured)."""
    from importlib.util import find_spec
    from src.retrieval.reranker import RERANK_MODES
    model = (model or str(cfg.get("retrieval.cross_encoder_model") or "")).strip()
    laya_dir = cfg.path("retrieval.laya.model_dir", "models/laya-noetrix")
    return {"active": str(cfg.get("retrieval.rerank_mode", "cross_encoder")).lower(),
            "model": model, "modes": list(RERANK_MODES),
            "cached": _model_is_cached(model)[0],
            "laya": {"enabled": bool(cfg.get("retrieval.laya.enabled", False)),
                     "package": find_spec("laya") is not None,
                     "checkpoint": laya_dir.is_dir(), "model_dir": str(laya_dir)}}


def _probe_embeddings(cfg) -> dict:
    """Every chunk collection with a fingerprint sidecar, compared with the
    configured embedder. Reads the JSON sidecars only: Chroma is never opened."""
    from src.embeddings.registry import resolve_embedding_spec
    from src.embeddings.sidecar import SIDECAR_SUFFIX, fingerprint_diff, read_sidecar
    spec = resolve_embedding_spec(cfg)
    chroma_dir = cfg.path("paths.chroma_dir")
    collections = []
    for f in sorted(chroma_dir.glob(f"*{SIDECAR_SUFFIX}")):
        name = f.name[:-len(SIDECAR_SUFFIX)]
        try:
            sc = read_sidecar(chroma_dir, name)
        except ValueError as e:              # an untrustworthy file is listed, with why
            collections.append({"name": name, "error": str(e)})
            continue
        if sc["role"] != "chunks":           # HyPE question collections are not switchable
            continue
        collections.append({"name": name, "provider": sc["provider"], "model": sc["model"],
                            "status": sc["status"], "query_prefix": sc["query_prefix"],
                            "doc_prefix": sc["doc_prefix"],
                            "diff": fingerprint_diff(spec, spec.dimensions, sc, role="chunks")})
    return {"active": str(cfg.get("paths.collection_name", "obsidian_vault")),
            "model": spec.label(), "provider": spec.provider,
            "providers": ["local", *(cfg.get("embedding.providers") or {})],
            "collections": collections}


def _probe_sparse(cfg) -> dict:
    from importlib.util import find_spec
    from src.retrieval import sparse_tantivy
    # The retriever's own build-time test (src/retrieval/retriever.py): the
    # index is present when its meta file is. check_backend only checks the name.
    d = sparse_tantivy.index_dir(cfg.path("paths.bm25_index"))
    return {"active": str(cfg.get("retrieval.sparse_backend", "bm25s")),
            "backends": list(sparse_tantivy.SPARSE_BACKENDS),
            "tantivy_package": find_spec("tantivy") is not None,
            "tantivy_index": (d / "noetrix_meta.json").is_file(), "tantivy_dir": str(d)}


def _probe_ocr(cfg) -> dict:
    from src.ocr_studio import engines
    return {"active": str(cfg.get("pdf.ocr_engine", "auto")),
            "model": cfg.get("pdf.vlm_ocr.preset"),
            "engines": list(EDITABLE_SETTINGS["pdf.ocr_engine"]["values"]),
            "pipeline": cfg.get("pdf.paddle_ocr.pipeline"),
            "status": engines.status(cfg)}


def _probe_fetch(cfg) -> dict:
    from importlib.util import find_spec
    from src.ingestion.web_import import FETCH_BACKENDS
    return {"active": "auto", "backends": list(FETCH_BACKENDS),
            "installed": {name: find_spec(name) is not None
                          for name in ("crawl4ai", "scrapling", "crawlee")}}


def _probe_chunking(cfg) -> dict:
    return {"active": str(cfg.get("parser.chunking", "heading")),
            "values": list(EDITABLE_SETTINGS["parser.chunking"]["values"])}


_ENGINE_PROBES = {
    "generation": _probe_generation, "reranker": _probe_reranker,
    "embeddings": _probe_embeddings, "sparse": _probe_sparse, "ocr": _probe_ocr,
    "fetch": _probe_fetch, "chunking": _probe_chunking,
}


@app.get("/api/engines")
def engines_list() -> dict:
    """Every component's engines: the active one, each option's availability,
    whether POST /api/engines/set accepts it, and what a switch costs."""
    from src.engines_map import build_engines
    from src.utils.config_loader import load_config as _load
    cfg = _load()                            # fresh: a Settings save shows at once
    return build_engines({name: probe(cfg) for name, probe in _ENGINE_PROBES.items()})


class EngineSetIn(BaseModel):
    component: str
    engine: str
    model: Optional[str] = None


def _engine_effect(keys: list[str]) -> tuple[str, str | None, list[str]]:
    """(takes_effect, next_op, warnings) from the written keys' `restart` strings.
    next_op is restart-all whenever the console must restart too, else the
    :8051-only restart."""
    services = sorted({part.strip()
                       for key in keys
                       for part in EDITABLE_SETTINGS[key]["restart"].split("+")
                       if part.strip().startswith(":")})
    if not services:
        return "the next job: it is read per job, no restart", None, []
    warnings = (["until :8052 restarts the console still uses the old value. "
                 "POST /api/service/restart-all restarts it (and :8051) when it was "
                 "started by `rag console` or the container entrypoint; otherwise "
                 "restart it by hand"] if ":8052" in services else [])
    next_op = ("POST /api/service/restart-all" if ":8052" in services
               else "POST /api/service/restart" if ":8051" in services else None)
    return f"after a restart of {' and '.join(services)}", next_op, warnings


def _refused(message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=400)


@app.post("/api/engines/set")
def engines_set(body: EngineSetIn):
    """Persistently switch one component's engine, after its preflight.

    Writes ONLY through settings_update (the Settings tab's Save), so the
    validation and the comment-preserving write are shared, not copied. A
    failed preflight writes nothing, and nothing is ever restarted here:
    `next_op` names the restart, which stays a separate, explicit call."""
    from src.engines_map import build_engines, switch_changes, switch_option
    from src.utils.config_loader import load_config as _load
    probe = _ENGINE_PROBES.get(body.component)
    if probe is None:
        return _refused(f"unknown component {body.component!r}; expected one of "
                        f"{list(_ENGINE_PROBES)}")
    cfg = _load()
    facts = (_probe_reranker(cfg, body.model) if body.component == "reranker"
             else probe(cfg))
    cross_encoder = (body.component, body.engine) == ("reranker", "cross_encoder")
    try:
        option = switch_option(build_engines({body.component: facts}),
                               body.component, body.engine)
        # A cross_encoder switch always writes its model too, so settings_update
        # applies its context-limit check to the pair that will actually load.
        changes = switch_changes(body.component, body.engine,
                                 facts["model"] if cross_encoder else body.model)
    except ValueError as e:
        return _refused(str(e))

    warnings: list[str] = []
    if cross_encoder:
        check = rerank_check(RerankCheckIn(model=facts["model"]))
        if isinstance(check, JSONResponse):
            return _refused(json.loads(check.body)["error"])
        if not check["usable"]:
            return _refused(f"{facts['model']} cannot be used: " + "; ".join(check["warnings"]))
        warnings = check["warnings"]
    elif not option["available"]:
        return _refused(f"{body.component} engine {body.engine!r} is not available: "
                        f"{option['reason']}")

    # The config lock (see _persist_section_keys) is held across the read-back too, so
    # `written` is what THIS call wrote. ponytail: :8051's POST /config persist=true is
    # another process and does not take it.
    with _CONFIG_WRITE_LOCK:
        result = settings_update(SettingsIn(changes=changes))
        if isinstance(result, JSONResponse):
            return _refused(json.loads(result.body)["error"])
        disk = _load()
    takes_effect, next_op, restart_warnings = _engine_effect(result["written"])
    return {"written": {key: disk.get(key) for key in result["written"]},
            "takes_effect": takes_effect, "next_op": next_op,
            "warnings": warnings + result["notes"] + restart_warnings}


# ---- fetch-engine packages: versions, upgrade preview (Settings > Fetch engines) ----
# The upgrade itself is the engine_update job, so it runs on the serial queue and is logged.

@app.get("/api/fetch-engines")
def fetch_engines_list() -> dict:
    """Installed vs requirements.txt pin per package, and where an update would land.
    Never contacts PyPI: `latest` comes from POST /api/fetch-engines/{name}/check."""
    from src import fetch_engines
    return {"engines": fetch_engines.rows(), "environment": fetch_engines.environment()}


@app.post("/api/fetch-engines/{name}/check")
def fetch_engines_check(name: str):
    """Latest on PyPI plus a dry run of the upgrade: every package it would change."""
    from src import fetch_engines
    if name not in fetch_engines.ENGINES:
        return _refused(f"unknown fetch engine {name!r}; expected one of "
                        f"{list(fetch_engines.ENGINES)}")
    return fetch_engines.check(name)


# ---- OCR engines (status + warm-up) ----

@app.get("/api/ocr/status")
def ocr_status() -> dict:
    """What OCR this install can actually do, right now.

    Two engines with completely different shapes, and the console kept
    conflating them:
      * tesseract — a BINARY in this image/machine. Either present or not.
      * vlm       — a vision model served OVER HTTP somewhere else. Nothing to
                    install; it is up or it is down, and it needs warming.

    Read-only and never raises: every probe is wrapped, because "the OCR panel
    500s" is a worse failure than "the endpoint is down".
    """
    from src.utils.config_loader import load_config as _load
    disk_cfg = _load()

    # --- tesseract ---
    # Ask the ingest path's OWN resolver rather than reimplementing it: it also
    # locates and sets TESSDATA_PREFIX, which is the difference between "the
    # binary is on PATH" and "OCR will actually run". A panel that disagreed
    # with what ingestion does would be worse than no panel.
    from src.ingestion.pdf_loader import detect_ocr_engine
    detected = detect_ocr_engine()
    exe = shutil.which("tesseract")
    tess: dict = {"available": detected == "tesseract", "path": exe,
                  "version": None, "languages": [],
                  "tessdata": os.environ.get("TESSDATA_PREFIX"),
                  "detected": detected}
    if exe:
        try:
            out = subprocess.run([exe, "--version"], capture_output=True,
                                 text=True, timeout=10).stdout
            tess["version"] = (out.splitlines() or [""])[0].strip()
        except Exception as e:
            tess["version"] = f"(version probe failed: {e})"
        try:
            out = subprocess.run([exe, "--list-langs"], capture_output=True,
                                 text=True, timeout=10).stdout
            tess["languages"] = [ln.strip() for ln in out.splitlines()[1:]
                                 if ln.strip()]
        except Exception:
            pass

    # --- vlm endpoint ---
    presets = disk_cfg.get("pdf.vlm_ocr_presets") or {}
    vlm: dict = {"configured": False, "reachable": False, "base_url": None,
                 "model": None, "preset": disk_cfg.get("pdf.vlm_ocr.preset"),
                 "presets": sorted(presets), "models_served": [], "error": None}
    try:
        from src.ingestion.ocr_vlm import VLMOCR
        client = VLMOCR.from_config(disk_cfg)
        vlm.update({"configured": True, "base_url": client.base_url,
                    "model": client.model})
        import requests
        r = requests.get(f"{client.base_url}/models",
                         headers=client._headers(), timeout=5)
        vlm["reachable"] = r.status_code < 500
        if r.ok:
            data = r.json()
            vlm["models_served"] = [m.get("id") for m in (data.get("data") or [])
                                    if isinstance(m, dict)][:20]
    except Exception as e:
        vlm["error"] = f"{type(e).__name__}: {e}"

    # --- paddle sidecar ---
    # A separate container by design, so "configured" and "reachable" are two
    # genuinely different states here: the config can name a sidecar that is
    # simply stopped, which is the normal way to give its RAM back between
    # ingests. The panel says which one it is instead of "OCR is broken".
    #
    # There is a THIRD state, and it is the one that used to be invisible: a
    # container that is up and answering while its engine cannot import at all
    # (a missing system library, a base image that moved under the wheels). The
    # sidecar now answers 503 with `engine_importable: false` for that, so this
    # reports readiness separately rather than folding it into "reachable".
    paddle: dict = {"configured": False, "reachable": False, "base_url": None,
                    "lang": None, "langs": [], "engine_importable": None,
                    "engine_error": None, "error": None,
                    # CPU sidecar or GPU one, which engine it defaults to, and
                    # the models behind it. All None on a sidecar predating
                    # those fields — unknown, not broken.
                    "device": None, "paddleocr_version": None,
                    "pipeline": None, "pipelines": {}}
    if disk_cfg.get("pdf.paddle_ocr") or {}:
        try:
            from src.ingestion.ocr_paddle import PaddleOCRClient
            client = PaddleOCRClient.from_config(disk_cfg)
            paddle.update({"configured": True, "base_url": client.base_url,
                           "lang": client.lang})
            import requests
            r = requests.get(f"{client.base_url}/health", timeout=5)
            # An answer of ANY status means the container is up. Deriving this
            # from the status code would file the 503 above under "container
            # stopped" — the exact conflation this panel exists to avoid.
            paddle["reachable"] = True
            try:
                body = r.json()
            except Exception:
                body = None
            if isinstance(body, dict):
                paddle["langs"] = body.get("langs") or []
                # Absent on a sidecar older than this field: unknown, not
                # broken. Only a literal false means "up but cannot OCR".
                imp = body.get("engine_importable")
                paddle["engine_importable"] = (None if imp is None else bool(imp))
                paddle["engine_error"] = body.get("engine_import_error")
                # The sidecar has reported these since the GPU lane landed, but
                # nothing read them, so "is the fast sidecar actually running?"
                # still meant reading `docker ps`. They are the difference
                # between a 3s page and a 5s one (device), between PP-OCRv4 and
                # PP-OCRv6 (version), and between plain text and markdown with
                # LaTeX (pipeline) — none of which is visible in a transcript
                # until you already suspect it.
                paddle["device"] = body.get("device")
                paddle["paddleocr_version"] = body.get("paddleocr_version")
                paddle["pipeline"] = body.get("pipeline")
                paddle["pipelines"] = body.get("pipelines") or {}
            elif not r.ok:
                paddle["engine_error"] = f"HTTP {r.status_code}"
        except Exception as e:
            paddle["error"] = f"{type(e).__name__}: {e}"

    engine = str(disk_cfg.get("pdf.ocr_engine", "auto"))
    # What the ingest path would ACTUALLY resolve to, which is not always what
    # ocr_engine says: an off-process engine with no config block falls back to
    # auto-detection, and "auto"/"tesseract" without tessdata resolves to no
    # OCR at all.
    if engine == "none" or not disk_cfg.get("pdf.ocr_enabled", True):
        effective = "none"
    elif engine == "vlm":
        effective = "vlm" if vlm["configured"] else (detected or "none")
    elif engine == "paddle":
        effective = "paddle" if paddle["configured"] else (detected or "none")
    else:
        effective = detected or "none"

    return {"engine": engine, "effective": effective,
            "ocr_enabled": bool(disk_cfg.get("pdf.ocr_enabled", True)),
            "language": disk_cfg.get("pdf.ocr_language", "eng"),
            "tesseract": tess, "vlm": vlm, "paddle": paddle,
            "launch_hint": disk_cfg.get("pdf.vlm_ocr.launch_hint")}


@app.post("/api/ocr/warm")
def ocr_warm() -> dict:
    """Load the vision model by sending it one tiny real page.

    A GET /models answers "is the server up", not "is the model loaded" — a
    llama.cpp server answers /models instantly while the first real image
    request still pays the full weight-load. This sends a 64x64 white PNG
    through the exact ocr_image() path, so a success here means the next
    ingest page will be fast rather than a cold-start timeout.
    """
    from src.utils.config_loader import load_config as _load
    try:
        from src.ingestion.ocr_vlm import VLMOCR
        client = VLMOCR.from_config(_load())
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"{type(e).__name__}: {e}"},
                            status_code=400)
    import base64
    # 64x64 white PNG, inline so warming needs no scratch file and no Pillow.
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAAPElEQVR4nO3BMQEAAADC"
        "oPVPbQwfoAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAOA3AAABAAAB"
        "5Vd8AAAAAElFTkSuQmCC")
    t0 = time.time()
    try:
        text = client.ocr_image(png)
    except Exception as e:
        return JSONResponse(
            {"ok": False, "base_url": client.base_url, "model": client.model,
             "error": f"{type(e).__name__}: {e}"}, status_code=502)
    dt = round(time.time() - t0, 1)
    return {"ok": True, "base_url": client.base_url, "model": client.model,
            "seconds": dt, "returned_chars": len(text),
            "note": f"Model answered in {dt}s and is now warm. A blank page "
                    f"returning no text is expected and fine."}


# ---- OCR Studio (the OCR tab) ----
#
# Hand-guided OCR of ONE document: draw regions, pick an engine and language
# per region, clean the page up, OCR, correct, ingest. Design:
# docs/superpowers/specs/2026-10-05-ocr-studio-design.md; code in src/ocr_studio/.
#
# Region OCR runs IN this process, synchronously: one Tesseract call or one
# HTTP call to the sidecar / VLM per region, which the tab needs to answer
# interactively. The ingest that WRITES chunks is a queued job like every other
# lane (ocrstudio_ingest -> index_append), so it leaves a job record.
#
# Only the import route writes into the vault: whole files, into
# ocr_studio.upload_dir, never overwriting. Page state (and each document's
# working page set) lives in <data>/ocr_studio/, figure crops in
# pdf.figures_dir, chunks in data/ocrstudio_*_chunks.jsonl.


class StudioPageIn(BaseModel):
    path: str
    page: int = Field(ge=1)
    data: dict[str, Any]


class StudioMaskIn(BaseModel):
    path: str
    page: int = Field(ge=1)
    png_b64: Optional[str] = None            # None clears the mask


class StudioProposeIn(BaseModel):
    path: str
    page: int = Field(ge=1)
    source: str = "layout"                   # layout | paddle
    lang: str = ""


class StudioOcrIn(BaseModel):
    path: str
    page: int = Field(ge=1)
    region: dict[str, Any]


class StudioIngestIn(BaseModel):
    path: str
    mode: str = "append"                     # append | replace
    pages: str = "done"                      # done | all
    dry_run: bool = False


class StudioPageSetIn(BaseModel):
    path: str
    pages: str = ""                          # a typed range, "" = every page


class StudioExportIn(BaseModel):
    paths: list[str]
    pages: str = "done"                      # done | all


class StudioRemoveIn(BaseModel):
    path: str                                # vault-relative, as GET /api/ocrstudio/files lists it


def _studio_opt(key: str, default):
    return CFG.get(f"ocr_studio.{key}", default)


def _studio_store():
    from src.ocr_studio.pages import Store, store_root
    return Store(store_root(CFG))


def _studio_doc(path: str) -> tuple[Path, str]:
    """(absolute file, vault-relative posix path) of a studio document.
    Read-only use; anything outside the vault or not a PDF/image is refused."""
    from src.ocr_studio.render import DOC_EXTS
    vault = _vault_root().resolve()
    rel = _vault_rel(path)
    if not rel:
        raise ValueError("no document path given")
    p = (vault / rel).resolve()
    if p == vault or not _vault_contains(vault, p):
        raise ValueError("path escapes the vault")
    if p.suffix.lower() not in DOC_EXTS:
        raise ValueError(f"OCR Studio opens PDFs and images ({', '.join(sorted(DOC_EXTS))}), "
                         f"not {p.suffix or 'this file'}")
    if not p.is_file():
        raise FileNotFoundError(f"no such file in the vault: {rel}")
    return p, p.relative_to(vault).as_posix()


def _refuse(e: Exception) -> JSONResponse:
    return JSONResponse({"ok": False, "error": str(e)},
                        status_code=404 if isinstance(e, FileNotFoundError) else 400)


def _studio_upload_dir() -> tuple[Path, str]:
    """(absolute folder, vault-relative posix) where OCR imports land. Refused
    as the vault root, outside it, or inside the inbox: "Ingest inbox now"
    scopes by path SUBSTRING and filename (PDFLoader include_path /
    include_files) and archives what it ingests, so it would run a raw scan
    through the PDF lane and move the file out from under its studio state."""
    vault = _vault_root().resolve()
    rel = _vault_rel(_studio_opt("upload_dir", "OCR Studio"))
    if not rel or ".." in rel.split("/"):
        raise ValueError(f"ocr_studio.upload_dir must be a vault-relative folder, got {rel!r}")
    d = (vault / rel).resolve()
    if d == vault or not _vault_contains(vault, d):
        raise ValueError(f"ocr_studio.upload_dir escapes the vault: {rel!r}")
    inbox_rel = _vault_rel(CFG.get("webui.inbox_dir")) or "Inbox"
    if _vault_contains((vault / inbox_rel).resolve(), d):
        raise ValueError(f"ocr_studio.upload_dir ({rel}) is inside the inbox ({inbox_rel}): "
                         f"'Ingest inbox now' would ingest and archive these files. "
                         f"Point it at a folder outside the inbox.")
    return d, d.relative_to(vault).as_posix()


def _studio_parse_set(spec: str, count: int) -> list[int] | None:
    """A typed page range -> the working page set (1-based), None = every page.
    A page past the end is an error, not quietly dropped."""
    from src.ingestion.pdf_loader import parse_page_spec
    pages = [i + 1 for i in parse_page_spec(spec)]      # ValueError on a malformed token
    past = [n for n in pages if n > count]
    if past:
        raise ValueError(f"page {past[0]} is past the end: the document has {count} page(s)")
    return None if not pages or len(pages) == count else pages


def _studio_spec(pages) -> str | None:
    from src.ingestion.ocr_scan import _ranges
    return _ranges(list(pages)) if pages else None


def _studio_check_page(store, rel: str, page: int) -> None:
    """Work happens only on the document's working pages."""
    working = store.page_set(rel)
    if working and page not in working:
        raise ValueError(f"page {page} is outside the working pages {_studio_spec(working)} "
                         f"of {rel}; widen them first (working pages: edit)")


def _indexed_as(rel: str) -> dict[str, dict]:
    """Manifest entries for this vault file, whatever separators its lane wrote
    (the PDF lane writes OS paths, the canvas lane posix ones)."""
    want = rel.replace("\\", "/").lower()
    return {sf: d for sf, d in build_manifest().items()
            if sf.replace("\\", "/").lower() == want}


def _studio_page_image(p: Path, rel: str, page: int, dpi: int, ops: list[dict]):
    from PIL import Image
    from src.ocr_studio import render
    img, scale = render.render(p, page, dpi, _studio_opt("max_edge_px", 6000))
    mask_file = _studio_store().mask_file(rel, page)
    mask = Image.open(mask_file) if mask_file.is_file() else None
    return render.apply_ops(img, ops, mask), scale


@app.get("/api/ocrstudio/engines")
def ocrstudio_engines() -> dict:
    """Each engine's availability and the languages it actually has (what the
    region language picker offers). Read fresh, so Settings edits apply."""
    from src.ocr_studio import engines
    return {"ok": True, "engines": engines.status(load_config()),
            "proposal_sources": list(engines.PROPOSAL_SOURCES),
            "defaults": {"preview_dpi": _studio_opt("preview_dpi", 110),
                         "dpi": _studio_opt("dpi", 300), "pad_px": _studio_opt("pad_px", 12),
                         "engine": _studio_opt("default_engine", "tesseract"),
                         "lang": CFG.get("pdf.ocr_language", "eng")}}


@app.get("/api/ocrstudio/files")
def ocrstudio_files(q: str = "", limit: int = 60) -> dict:
    """Documents to open: imports (ocr_studio.upload_dir), the inbox's
    PDFs/images, documents with studio state, and (q >= 2 chars) a filename
    search of the whole vault. Every row carries its studio state (modified or
    not) and working page set. Never creates the inbox or the import folder."""
    from src.ocr_studio.pages import doc_state
    from src.ocr_studio.render import DOC_EXTS
    vault = _vault_root()
    if not vault.is_dir():
        return JSONResponse({"ok": False, "error": f"the vault folder does not exist: {vault}"},
                            status_code=404)
    inbox = vault / (_vault_rel(CFG.get("webui.inbox_dir")) or "Inbox")
    store = _studio_store()
    row = lambda f: {"path": f.relative_to(vault).as_posix(), "name": f.name,
                     "bytes": f.stat().st_size}
    inbox_rows = ([row(f) for f in sorted(inbox.iterdir())
                   if f.is_file() and f.suffix.lower() in DOC_EXTS] if inbox.is_dir() else [])
    uploads, uploads_error, up_rel = [], None, _vault_rel(_studio_opt("upload_dir", "OCR Studio"))
    try:
        _, up_rel = _studio_upload_dir()
        up = vault / up_rel
        if up.is_dir():
            uploads = [row(f) for f in sorted(up.iterdir()) if f.is_file()
                       and not f.name.startswith(".") and f.suffix.lower() in DOC_EXTS]
    except ValueError as e:
        uploads_error = str(e)
    shown = {r["path"] for r in uploads}
    studied = [{"path": r, "name": Path(r).name} for r in store.docs()
               if (vault / r).is_file() and r not in shown]
    rows, truncated = [], False
    ql = q.strip().lower()
    if len(ql) >= 2:
        limit = max(1, min(limit, 200))
        skip = _TREE_SKIP - {"_ingested"}
        for dirpath, dirnames, filenames in os.walk(vault):
            dirnames[:] = [d for d in dirnames if d not in skip and not d.startswith(".")]
            for name in filenames:
                if ql in name.lower() and Path(name).suffix.lower() in DOC_EXTS:
                    rows.append(row(Path(dirpath) / name))
            if len(rows) >= limit:
                rows, truncated = rows[:limit], True
                break
    for r in (*uploads, *inbox_rows, *studied, *rows):
        r["state"] = doc_state(store, r["path"])
        r["page_set"] = _studio_spec(store.page_set(r["path"]))
    return {"ok": True, "uploads": uploads, "upload_dir": up_rel, "uploads_error": uploads_error,
            "inbox": inbox_rows, "studied": studied, "rows": rows, "truncated": truncated}


@app.get("/api/ocrstudio/doc")
def ocrstudio_doc(path: str) -> dict:
    """One document: page sizes, the scanner's per-page verdict (same threshold
    as ingest), each page's studio progress, and whether it is indexed."""
    import pymupdf
    from src.ingestion.ocr_scan import scan_pdf
    from src.ocr_studio.ingest import output_name
    from src.ocr_studio.pages import doc_state, page_worked
    try:
        p, rel = _studio_doc(path)
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    threshold = int(CFG.get("pdf.skip_scanned_threshold", 50))
    with pymupdf.open(str(p)) as doc:
        sizes = [[round(pg.rect.width, 2), round(pg.rect.height, 2)] for pg in doc]
    if p.suffix.lower() == ".pdf":
        verdicts = {r["page"]: r for r in scan_pdf(p, threshold=threshold)["pages"]}
    else:
        verdicts = {1: {"page": 1, "chars": 0, "has_images": True, "verdict": "needs_ocr"}}
    store = _studio_store()
    saved = store.pages(rel)
    page_set = store.page_set(rel)
    working = set(page_set or range(1, len(sizes) + 1))
    masks = store.mask_pages(rel)
    pages = []
    for n, size in enumerate(sizes, 1):
        v = verdicts.get(n, {})
        s = saved.get(n) or {}
        regs = s.get("regions") or []
        pages.append({"page": n, "size": size, "verdict": v.get("verdict"),
                      "chars": v.get("chars"), "regions": len(regs),
                      "ocr_done": sum(r.get("status") == "done" for r in regs),
                      "status": s.get("status") if s else None,
                      "in_set": n in working, "worked": page_worked(s) or n in masks})
    indexed = _indexed_as(rel)
    return {"ok": True, "path": rel, "name": p.name,
            "kind": "pdf" if p.suffix.lower() == ".pdf" else "image",
            "page_count": len(sizes), "threshold": threshold, "pages": pages,
            "page_set": _studio_spec(page_set), "state": doc_state(store, rel),
            "indexed": [{"source_file": sf, "chunks": d["chunks"], "jsonls": d["jsonls"]}
                        for sf, d in indexed.items()],
            "output": "data/" + output_name(rel)}


@app.get("/api/ocrstudio/page")
def ocrstudio_page(path: str, page: int) -> dict:
    from src.ocr_studio import render
    from src.ocr_studio.pages import assemble_page
    try:
        p, rel = _studio_doc(path)
        w, h = render.page_size(p, page)
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    store = _studio_store()
    data = store.load(rel, page)
    return {"ok": True, "path": rel, "page_no": page, "size": [w, h], "page": data,
            "has_mask": store.mask_file(rel, page).is_file(),
            "markdown": assemble_page(data)}


@app.get("/api/ocrstudio/page.png")
def ocrstudio_page_png(path: str, page: int, dpi: int = 0, ops: str = "", raw: int = 0):
    """The page as the engines will see it: rendered, then the page's clean-up
    ops (or the `ops` JSON given here, to preview unsaved ones) and the heal
    mask applied. raw=1 skips both."""
    from src.ocr_studio import render
    try:
        p, rel = _studio_doc(path)
        dpi = max(36, min(int(dpi or _studio_opt("preview_dpi", 110)), 300))
        if raw:
            op_list = []
        elif ops:
            op_list = render.validate_ops(json.loads(ops))
        else:
            op_list = render.validate_ops(_studio_store().load(rel, page).get("ops"))
        img, _ = _studio_page_image(p, rel, page, dpi, op_list)
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    return Response(content=render.to_png(img), media_type="image/png",
                    headers={"Cache-Control": "no-store"})


# ponytail: one lock for every page; per page if saves ever wait on each other. An engine call is
# never made under it.
_studio_lock = threading.Lock()


@app.post("/api/ocrstudio/page")
def ocrstudio_page_save(body: StudioPageIn) -> dict:
    """Save one page's regions, ops, status and OCR DPI. A deskew op with no
    angle is measured now and stored as a number, so the page renders the same
    way every time after."""
    from src.ocr_studio import render
    from src.ocr_studio.pages import assemble_page, check_figures, figures_root
    try:
        p, rel = _studio_doc(body.path)
        _studio_check_page(_studio_store(), rel, body.page)
        data = dict(body.data)
        check_figures(data, figures_root(CFG))   # a figure path is the client's: export zips it
        ops = render.validate_ops(data.get("ops"))
        if any(o["op"] == "deskew" and o.get("angle") is None for o in ops):
            img, _ = render.render(p, body.page, _studio_opt("preview_dpi", 110))
            ops = render.resolve_deskew(img, ops)
        data["ops"] = ops
        with _studio_lock:
            saved = _studio_store().save(rel, body.page, data)
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    return {"ok": True, "page": saved, "markdown": assemble_page(saved)}


@app.post("/api/ocrstudio/mask")
def ocrstudio_mask(body: StudioMaskIn) -> dict:
    """Store (or clear, png_b64=null) the healing-brush mask. White = heal."""
    import base64
    import io
    from PIL import Image
    try:
        _, rel = _studio_doc(body.path)
        _studio_check_page(_studio_store(), rel, body.page)
        png = None
        if body.png_b64:
            b64 = body.png_b64.split(",", 1)[1] if body.png_b64.startswith("data:") else body.png_b64
            png = base64.b64decode(b64, validate=True)
            if len(png) > 20 * 1024 * 1024:
                raise ValueError("mask is larger than 20 MB")
            Image.open(io.BytesIO(png)).verify()
        _studio_store().save_mask(rel, body.page, png)
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    except Exception as e:                       # PIL: not an image
        return _refuse(ValueError(f"mask is not a PNG: {type(e).__name__}"))
    return {"ok": True, "has_mask": png is not None}


@app.get("/api/ocrstudio/mask.png")
def ocrstudio_mask_png(path: str, page: int):
    try:
        _, rel = _studio_doc(path)
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    f = _studio_store().mask_file(rel, page)
    if not f.is_file():
        return JSONResponse({"ok": False, "error": "no mask on this page"}, status_code=404)
    return FileResponse(f, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.post("/api/ocrstudio/propose")
def ocrstudio_propose(body: StudioProposeIn) -> dict:
    """Layout proposals for one page as plain boxes; nothing is saved. They are
    found on the raw page and moved by the SAVED deskew, so they line up with
    the cleaned page the regions are drawn and cropped on."""
    import pymupdf
    from src.ocr_studio import engines, render
    try:
        p, rel = _studio_doc(body.path)
        with pymupdf.open(str(p)) as doc:
            if body.page > doc.page_count:
                raise ValueError(f"page {body.page} is out of range 1..{doc.page_count}")
            chars = len((doc[body.page - 1].get_text("text") or "").strip())
            size = (doc[body.page - 1].rect.width, doc[body.page - 1].rect.height)
        scanned = chars < int(CFG.get("pdf.skip_scanned_threshold", 50))
        # pdf.ocr_language is a Tesseract code. With no language the sidecar keeps pdf.paddle_ocr.lang.
        lang = body.lang or (CFG.get("pdf.ocr_language", "eng") if body.source == "layout" else "")
        regions = engines.propose(load_config(), p, body.page, body.source, scanned, lang)
        ops = render.validate_ops(_studio_store().load(rel, body.page).get("ops"))
        for r in regions:
            r["bbox"] = render.deskew_bbox(r["bbox"], ops, size)
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    except engines.EngineError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=502)
    return {"ok": True, "source": body.source, "scanned": scanned, "regions": regions}


@app.post("/api/ocrstudio/ocr")
def ocrstudio_ocr(body: StudioOcrIn) -> dict:
    """OCR one region with ITS engine and language, against the page as its
    saved ops leave it, and store the result on the saved page. An engine
    failure is the region's status ("error" + the reason), never a quiet switch
    to another engine. Figure regions are saved as PNG, not OCR'd.

    A run can take minutes, so the region goes into the page as it is saved when
    the run ends. One that was on the page at the start and is gone by then was
    deleted meanwhile: it stays deleted and its result is not kept (`dropped`)."""
    from src.ocr_studio import engines, render
    from src.ocr_studio.pages import assemble_page, doc_key, figures_root, validate_region
    try:
        p, rel = _studio_doc(body.path)
        _studio_check_page(_studio_store(), rel, body.page)
        region = validate_region(body.region)
        if region["type"] == "ignore":
            raise ValueError("ignore regions are left out, not OCR'd")
        if region["type"] != "figure" and not region["engine"]:
            raise ValueError("pick an engine for this region first")
        store = _studio_store()
        saved = store.load(rel, body.page)
        dpi = int(saved.get("dpi") or _studio_opt("dpi", 300))
        img, scale = _studio_page_image(p, rel, body.page, dpi,
                                        render.validate_ops(saved.get("ops")))
        crop, (cx, cy) = render.crop(img, scale, region["bbox"], int(_studio_opt("pad_px", 12)))
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)

    if region["type"] == "figure":
        out = figures_root(CFG) / doc_key(rel) / f"p{body.page:04d}_r{region['id']}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        crop.save(out, format="PNG")
        region.update(figure=str(out), status="done", format="image", error=None,
                      engine_used=None)
    else:
        try:
            res = engines.run(load_config(), region["engine"], render.to_png(crop), region["lang"])
        except engines.EngineError as e:
            region.update(status="error", error=str(e))
        else:
            fmt = "latex" if region["type"] == "formula" and res["format"] == "markdown" \
                else res["format"]
            region.update(
                text=res["text"], raw=res["text"], format=fmt, status="done", error=None,
                confidence=res["confidence"], engine_used=region["engine"], ms=res["ms"],
                lines=[{"text": ln["text"], "conf": ln["conf"],
                        "bbox": [round((ln["bbox"][0] + cx) / scale, 2),
                                 round((ln["bbox"][1] + cy) / scale, 2),
                                 round((ln["bbox"][2] + cx) / scale, 2),
                                 round((ln["bbox"][3] + cy) / scale, 2)]}
                       for ln in res["lines"]])
    def mine(page: dict) -> dict | None:
        return next((r for r in page.get("regions") or [] if r.get("id") == region["id"]), None)

    before = mine(saved)
    try:
        with _studio_lock:
            saved = store.load(rel, body.page)
            now = mine(saved)
            dropped = before is not None and now is None
            if not dropped:
                if before and now and now["order"] != before["order"]:
                    region["order"] = now["order"]       # moved in the reading order meanwhile
                saved["regions"] = [r for r in saved.get("regions") or [] if r is not now] + [region]
                saved = store.save(rel, body.page, saved)
    except ValueError as e:
        return _refuse(e)
    return {"ok": True, "region": region, "dropped": dropped, "markdown": assemble_page(saved)}


@app.post("/api/ocrstudio/ingest")
def ocrstudio_ingest(body: StudioIngestIn) -> dict:
    """Assembled pages -> chunks -> data/ocrstudio_<doc>_chunks.jsonl -> index.

    append   only for a document with NO chunks in the index yet. Corrected
             text gets new doc_ids (they hash the text), so appending over an
             indexed document would leave its old chunks beside the new ones.
    replace  queues the same ingest, and an append that REPLACES (index --append
             --replace): once the new chunks are in the dense index it removes the
             document's other ones, pages not in this ingest included, from Chroma
             and from every JSONL that holds them. A failed ingest changes nothing.
    dry_run  reports what would be written and what is indexed now; nothing
             is queued or removed.
    """
    from src.ocr_studio.ingest import PAGE_SETS, build_chunks, output_name
    if body.mode not in ("append", "replace"):
        return _refuse(ValueError("mode must be append|replace"))
    if body.pages not in PAGE_SETS:
        return _refuse(ValueError(f"pages must be one of {PAGE_SETS}"))
    try:
        _, rel = _studio_doc(body.path)
        chunks, info = build_chunks(CFG, _vault_root(), rel, body.pages, _studio_store())
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    out = "data/" + output_name(rel)
    indexed = _indexed_as(rel)
    existing = _will_replace(indexed)
    if body.dry_run:
        return {"ok": True, "dry_run": True, "info": info, "indexed": existing, "output": out}
    if not chunks:
        return _refuse(ValueError(
            f"nothing to ingest: {info['pages_selected']} page(s) selected ({body.pages}), "
            f"{info['pages_with_text']} with text, 0 chunks (pages shorter than "
            f"pdf.min_chunk_size are dropped, as in the PDF lane)"))
    if indexed and body.mode == "append":
        return JSONResponse(
            {"ok": False, "indexed": existing,
             "error": f"{rel} already has {sum(d['chunks'] for d in indexed.values())} "
                      f"chunk(s) in the index ({', '.join(sorted({j for d in indexed.values() for j in d['jsonls']}))}). "
                      f"Appending would keep them beside the corrected ones; use replace."},
            status_code=409)
    if indexed and (building := _store_building()):
        return building
    try:
        j1 = enqueue("ocrstudio_ingest", {"doc": rel, "output": out, "pages": body.pages})
    except ValueError as e:
        return _refuse(e)
    j2 = enqueue("index_append", {"file": out, "replace": bool(indexed)}, after=j1.id)
    return {"ok": True, "info": info, "output": out, "will_replace": existing,
            "jobs": [j1.public(), j2.public()],
            "note": "index --append rebuilds the sparse index itself; restart serve_api "
                    "(:8051) once the append job finishes."}


@app.get("/api/ocrstudio/quality")
def ocrstudio_quality() -> dict:
    """Character error rate per engine: each region's raw engine output against
    the text kept for it, over pages marked done (the hand-checked set)."""
    from src.ocr_studio.pages import quality
    return {"ok": True, **quality(_studio_store())}


@app.post("/api/ocrstudio/upload")
def ocrstudio_upload(file: UploadFile, pages: str = _Form("")):
    """ONE PDF or image INTO ocr_studio.upload_dir, whole and byte-for-byte.
    `pages` (a typed range) becomes its working page set, so every page keeps
    its real number. Never overwrites: a taken name, or one with studio state
    left from a deleted file, gets " (2)". Plain def, so the copy and the
    PyMuPDF check run in the threadpool, not on the event loop."""
    import pymupdf
    from src.ocr_studio.render import DOC_EXTS
    name = re.sub(r"[^\w.\- ()\[\]]", "_", Path(file.filename or "").name).strip()
    ext = Path(name).suffix.lower()
    if ext not in DOC_EXTS:
        return _refuse(ValueError(f"OCR Studio imports PDFs and images ({', '.join(sorted(DOC_EXTS))}), "
                                  f"not {Path(name).suffix or repr(name)}"))
    try:
        up, up_rel = _studio_upload_dir()
    except ValueError as e:
        return _refuse(e)
    cap_mb = _studio_opt("upload_max_mb", 500)
    created = not up.exists()
    up.mkdir(parents=True, exist_ok=True)
    tmp = up / f".{uuid.uuid4().hex[:8]}.part{ext}"     # dot = hidden; ext = PyMuPDF's type hint
    try:
        size = 0
        with open(tmp, "wb") as out:
            while blob := file.file.read(1 << 20):
                size += len(blob)
                if size > float(cap_mb) * 1024 * 1024:
                    return JSONResponse({"ok": False, "error": f"{name} is larger than "
                                         f"ocr_studio.upload_max_mb ({cap_mb} MB)"}, status_code=413)
                out.write(blob)
        try:
            with pymupdf.open(str(tmp)) as doc:
                locked, count = doc.needs_pass, doc.page_count
        except Exception as e:                   # PyMuPDF: not a document it can read
            raise ValueError(f"{name} is not a readable PDF or image ({type(e).__name__}: {e})")
        if locked:
            raise ValueError(f"{name} is password-protected; remove the password first")
        if not count:
            raise ValueError(f"{name} has no pages")
        page_set = _studio_parse_set(pages, count)
        store = _studio_store()
        dest = up / name
        for i in itertools.count(2):
            rel = f"{up_rel}/{dest.name}"
            if not dest.exists() and not store.doc_dir(rel).exists():
                break
            dest = up / f"{Path(name).stem} ({i}){ext}"
        store.set_page_set(rel, page_set)
        os.replace(tmp, dest)
    except ValueError as e:
        return _refuse(e)
    finally:
        tmp.unlink(missing_ok=True)
        if created and up.is_dir() and not any(up.iterdir()):
            up.rmdir()                           # a failed first import leaves no folder
    return {"ok": True, "path": rel, "name": dest.name, "page_count": count,
            "page_set": _studio_spec(page_set), "bytes": size, "renamed": dest.name != name}


# Obsidian's own vault trash folder (where its "Move to Obsidian trash" option
# puts deleted files): a fixed Obsidian convention, not a setting. Every loader
# and the vault tree already skip it.
_OBSIDIAN_TRASH = ".trash"


@app.post("/api/ocrstudio/remove")
def ocrstudio_remove(body: StudioRemoveIn) -> dict:
    """Take ONE document out of the OCR queue, an import (ocr_studio.upload_dir)
    or a PDF/image in the inbox (webui.inbox_dir): MOVE it (never delete) into
    <vault>/.trash, keeping its vault-relative sub-path, " (n)" on a taken
    name. Refused (409) while it is indexed, so no chunk cites a missing
    source. Studio state and figure crops stay: moving the file back to its
    path re-attaches its work."""
    from src.ingestion.web_import import _unique
    from src.ocr_studio.pages import doc_state
    from src.ocr_studio.render import DOC_EXTS
    try:
        up, up_rel = _studio_upload_dir()
        vault = _vault_root().resolve()
        inbox = (vault / (_vault_rel(CFG.get("webui.inbox_dir")) or "Inbox")).resolve()
        p = (vault / _vault_rel(body.path)).resolve()
        # Exactly what GET /api/ocrstudio/files lists in those two groups: a
        # top-level document, and for an import a non-hidden one (a hidden
        # ".part" is an upload still in flight).
        listed = p.parent == inbox or (p.parent == up and not p.name.startswith("."))
        if not listed or p.is_dir() or p.suffix.lower() not in DOC_EXTS:
            raise ValueError(f"{body.path!r} is not a document in {up_rel}/ or the inbox: only "
                             f"OCR Studio imports and inbox documents can be removed")
        if not p.is_file():
            raise FileNotFoundError(f"no such document: {body.path}")
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    rel = p.relative_to(vault).as_posix()
    indexed = _indexed_as(rel)
    if indexed:
        return JSONResponse({"ok": False, "indexed": sorted(indexed), "error":
                             f"{rel} is indexed; remove it from the index first "
                             f"(Documents tab, or POST /api/documents/delete)"}, status_code=409)
    state = doc_state(_studio_store(), rel)
    trash = (vault / _OBSIDIAN_TRASH / rel).parent
    try:
        trash.mkdir(parents=True, exist_ok=True)
        dest = _unique(trash, p.stem, p.suffix)
        os.replace(p, dest)
    except OSError as e:                     # e.g. the file is open in another program
        return JSONResponse({"ok": False, "error": f"could not move {rel} to the vault's "
                             f"{_OBSIDIAN_TRASH}: {type(e).__name__}: {e}"}, status_code=500)
    return {"ok": True, "path": rel, "moved_to": dest.relative_to(vault).as_posix(), "state": state,
            "note": "Moved to the vault's .trash; move it back to restore it "
                    "(its OCR Studio work re-attaches)."}


@app.post("/api/ocrstudio/pageset")
def ocrstudio_pageset(body: StudioPageSetIn) -> dict:
    """Set (pages = a typed range) or clear (pages = "") a document's working
    pages. Refused when pages with saved work would fall outside the new set:
    that work would drop out of the page strip, the export and the ingest."""
    from src.ocr_studio import render
    from src.ocr_studio.pages import page_worked
    try:
        p, rel = _studio_doc(body.path)
        count = render.page_count(p)
        new = _studio_parse_set(body.pages, count)
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    store = _studio_store()
    if new:
        worked = {n for n, pg in store.pages(rel).items() if page_worked(pg)} | store.mask_pages(rel)
        outside = sorted(worked - set(new))
        if outside:
            return JSONResponse({"ok": False, "worked_outside": outside, "error":
                                 f"page(s) {_studio_spec(outside)} of {rel} have saved work and "
                                 f"would fall outside {_studio_spec(new)}: include them, or clear "
                                 f"their regions, clean-up and mask first"}, status_code=409)
    store.set_page_set(rel, new)
    return {"ok": True, "path": rel, "page_count": count, "page_set": _studio_spec(new),
            "pages_in_set": len(new) if new else count}


@app.post("/api/ocrstudio/export")
def ocrstudio_export(body: StudioExportIn):
    """A zip of the studio's text, one <stem>.md per document: its working
    pages ('done' or every saved page) in page order, each after a
    `<!-- page N -->` marker carrying the REAL page number, with its figure
    crops in <stem>_figures/ linked relatively. Reads studio state only (never
    the PDF's own text layer) and writes nothing. A document with nothing to
    export, or a figure crop gone missing, refuses the whole export by name."""
    import io
    import zipfile
    from src.ocr_studio.ingest import PAGE_SETS
    from src.ocr_studio.pages import assemble_page, check_figures, figures_root
    if body.pages not in PAGE_SETS:
        return _refuse(ValueError(f"pages must be one of {PAGE_SETS}"))
    if not body.paths:
        return _refuse(ValueError("no documents to export"))
    store = _studio_store()
    docs, used, empty = [], set(), []
    try:
        for path in body.paths:
            _, rel = _studio_doc(path)
            working = store.page_set(rel)
            stem = base = Path(rel).stem
            for i in itertools.count(2):         # two "notes.pdf" in different folders
                if base.lower() not in used:
                    break
                base = f"{stem} ({i})"
            used.add(base.lower())
            figs: dict[str, str] = {}            # zip name -> figure crop on disk

            def link(f, base=base, figs=figs):
                arc = f"{base}_figures/{Path(f).name}"
                figs[arc] = f
                return arc
            parts = []
            for n, pg in store.pages(rel).items():
                if (working and n not in working) or (body.pages == "done" and pg.get("status") != "done"):
                    continue
                # again here: a page stored before figures were checked on save
                check_figures(pg, figures_root(CFG))
                for r in pg.get("regions") or []:
                    if r.get("type") == "figure" and r.get("figure") and not Path(r["figure"]).is_file():
                        raise ValueError(f"{rel} page {n}: the figure crop of region {r['id']} is "
                                         f"missing ({r['figure']}); OCR that region again")
                text = assemble_page(pg, link).strip()
                if text:
                    parts.append(f"<!-- page {n} -->\n\n{text}")
            if not parts:
                empty.append(rel)
            head = (f"<!-- source: {rel} · pages: {body.pages}"
                    + (f" · working pages: {_studio_spec(working)}" if working else "") + " -->")
            docs.append((base, head, parts, figs))
    except (ValueError, FileNotFoundError) as e:
        return _refuse(e)
    if empty:
        return _refuse(ValueError(
            f"nothing to export from {', '.join(empty)}: no text on its "
            f"{'pages marked done' if body.pages == 'done' else 'saved pages'} (working pages only)"))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for base, head, parts, figs in docs:
            z.writestr(f"{base}.md", head + "\n\n" + "\n\n".join(parts) + "\n")
            for arc, f in figs.items():
                z.write(f, arc)
    return Response(content=buf.getvalue(), media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="ocr_export_{time.strftime("%Y%m%d_%H%M%S")}.zip"'})


# ---- folder browser (Settings path pickers) ----

def _browse_roots(windows: bool | None = None) -> list[dict]:
    """The '' listing: where a path picker starts.

    `windows` is injectable so the POSIX branch is testable from Windows.
    Patching os.name globally is not an option — pathlib reads it, and a
    Windows process then builds PosixPath objects and dies.

    Windows gets drive letters. POSIX (the Docker/Mac deployment) has none, so
    it gets the places a vault can actually live — '/' plus the home dir, the
    current vault, and /Volumes for external disks. Returning drive letters on
    Linux is what made the vault switcher a dead end in the container: every
    'A:/'..'Z:/' probe failed, the list came back empty, and "Use this folder"
    stayed disabled with nothing to click.
    """
    if windows is None:
        windows = os.name == "nt"
    if windows:
        import string
        return [{"name": f"{d}:", "path": f"{d}:/"}
                for d in string.ascii_uppercase if Path(f"{d}:/").exists()]
    roots: list[dict] = []
    seen: set[str] = set()

    def add(label: str, p: str | Path | None) -> None:
        if not p:
            return
        q = Path(p)
        if not q.is_dir():
            return
        key = str(q)
        if key in seen:
            return
        seen.add(key)
        roots.append({"name": f"{label} — {key}" if label else key, "path": key})

    add("home", os.environ.get("HOME"))
    add("vault", CFG.get("parser.vault_path"))
    add("external drives", "/Volumes")          # macOS mounts live here
    add("", "/")
    return roots


@app.get("/api/browse")
def browse(path: str = "") -> dict:
    """
    One level of the LOCAL filesystem, folders only — powers the Settings
    tab's path pickers and the vault switcher (a browser page can't open a
    native folder dialog for a SERVER-side path, and in Docker the server only
    sees what is bind-mounted). '' lists the roots. Read-only.

    Every entry carries its FULL path, joined server-side. The client used to
    join with a literal '\\', which produced '/vault\\Foo' on Linux — a path
    that is never a directory, so the first click 404'd.
    """
    if not path:
        return {"path": "", "parent": None, "sep": os.sep,
                "dirs": _browse_roots()}
    if refused := _remote_path_refusal(path):          # read tier, a GET: no Origin check
        return JSONResponse({"error": refused}, status_code=400)
    p = Path(path)
    if not p.is_dir():
        return JSONResponse({"error": f"not a folder: {path}"}, status_code=404)
    dirs = []
    try:
        for entry in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            if entry.is_dir() and not entry.name.startswith((".", "$")):
                dirs.append({"name": entry.name, "path": str(entry)})
    except PermissionError:
        return JSONResponse({"error": f"no permission: {path}"}, status_code=403)
    parent = str(p.parent) if p.parent != p else ""
    return {"path": str(p), "parent": parent, "sep": os.sep, "dirs": dirs}


# ---- vault switcher (every vault ever opened stays listed,
#      and each vault remembers its own index/path settings) ----

# The per-vault settings snapshot: everything that must travel WITH a vault.
# Each corpus needs its own index trio — reusing another vault's indexes
# retrieves nonsense (same warning the Settings tab shows).
#
# vault_tree_root and manifest_cache are here because they are per-CORPUS, not
# per-install: the tree root is a folder inside one particular vault, and the
# manifest cache is keyed by that vault's source_files. Leaving them global
# meant vault B was browsed at vault A's root and served vault A's cached
# in-RAG status.
VAULT_KEYS = ["parser.vault_path", "paths.chunks_file", "paths.chroma_dir",
              "paths.bm25_index", "paths.collection_name", "webui.inbox_dir",
              "webui.vault_tree_root", "webui.manifest_cache",
              # The small-to-big parent sidecar is built FROM one corpus's
              # markdown; pointing vault B at vault A's parents swaps in text
              # from the wrong vault whenever parent_context is on.
              "retrieval.parents_file",
              # The route sidecar is keyed by one corpus's doc_ids: vault B reading
              # vault A's map would boot past the missing-sidecar refusal and route
              # nothing, and B's route_pointers job would overwrite A's file.
              "retrieval.route.pointers_file",
              # Each lane's canonical chunk file. A run with no --output writes
              # the configured one, so left global, a pdf ingest in vault B
              # truncated vault A's pdf_chunks.jsonl.
              *(key for key, _ in lane_guard.LANE_CHUNK_FILES.values()
                if key != "paths.chunks_file"),
              # Files extracted from, or backed up out of, one vault's sources.
              "pdf.figures_dir", "notebooks.figures_dir", "canvas.backup_dir",
              # The embedder that built THIS vault's collections: :8051 refuses a
              # collection whose fingerprint sidecar names another one, so a
              # global embedder broke every vault but the one it was set for.
              # (embedding.device is the machine's, embedding.providers the
              # install's: neither moves.)
              "embedding.provider", "embedding.local_model",
              "embedding.query_prefix", "embedding.doc_prefix",
              "embedding.dimensions", "graph.embedding_provider",
              # Vault-relative (upload_dir) or one corpus's maps (staging_dir).
              "ocr_studio.upload_dir", "knowledge_map.staging_dir",
              # Labelled questions about ONE corpus: left global, every vault's
              # Eval tab showed (and reviewed) another vault's questions.
              "eval.sets_dir",
              # The monitored folders, vault-relative: left global, every scheduled scan
              # after a switch failed with "not a folder". (Every other versioning.* key
              # is a policy, and the versions themselves live in the vault's data dir.)
              "versioning.scopes"]

# What a key holds in a FRESH vault, and in a vault registered before the key
# joined VAULT_KEYS (backfill), relative to that vault's own data dir. Keys
# absent here and from _VAULT_FRESH_VALUES take the current vault's value: the
# embedder, which a new vault inherits until it is changed in Settings.
_VAULT_OWN_FILES = {
    **{key: base for key, base in lane_guard.LANE_CHUNK_FILES.values()
       if key != "paths.chunks_file"},
    "webui.manifest_cache": ".manifest_cache.json",
    "retrieval.parents_file": "parents_md.jsonl",
    "retrieval.route.pointers_file": "route_pointers.json",
    "pdf.figures_dir": "figures",
    "notebooks.figures_dir": "notebook_figures",
    "canvas.backup_dir": "canvas_backups",
    "knowledge_map.staging_dir": "canvas_maps/staging",
    "eval.sets_dir": "eval_sets",
}
# Vault-relative values: another vault's folder names mean nothing here.
_VAULT_FRESH_VALUES = {
    # Empty = browse from the vault root: any other default names a folder
    # that exists in one specific vault and nowhere else.
    "webui.vault_tree_root": "",
    "webui.inbox_dir": "Inbox",
    "ocr_studio.upload_dir": "OCR Studio",
    "graph.embedding_provider": "null",
    "versioning.scopes": [],
}

# Registry lives at a vault-INDEPENDENT path (DATA_DIR follows the per-vault
# chunks_file, so it moves on switch — the registry must not move with it).
_VAULT_REGISTRY = ROOT / "data" / ".vault_registry.json"
_vault_lock = threading.Lock()


def _load_vaults() -> list[dict]:
    # Only a missing file means "no vaults yet". Anything else raises: the GET and
    # switch routes save what they load, so [] would wipe every other vault.
    try:
        return json.loads(_VAULT_REGISTRY.read_text(encoding="utf-8"))["vaults"]
    except FileNotFoundError:
        return []


def _save_vaults(vaults: list[dict]) -> None:
    from src.ocr_studio.pages import atomic_write
    # Temp file, then replace: a save cut short leaves the old registry whole.
    # It also makes data/, which a fresh clone lacks until something ingests.
    atomic_write(_VAULT_REGISTRY, json.dumps(
        {"vaults": vaults}, indent=2, ensure_ascii=False).encode("utf-8"))


def _fresh_settings_snapshot() -> dict[str, Any]:
    from src.utils.config_loader import load_config as _load
    disk = _load()
    # None stays "null" (written back unquoted): as "" it would come back as an
    # empty STRING, and graph.embedding_provider: "" is not "unset". A list
    # (versioning.scopes) stays a list: its str() would be written back as one string. An ABSENT
    # versioning.scopes (no versioning: block before 0.35.2) is [], the whole vault, never null:
    # versioning refuses a null once the config has the block (see vaults_switch).
    return {k: "null" if (v := disk.get(k, [] if k == "versioning.scopes" else None)) is None
            else v if isinstance(v, list) else str(v)
            for k in VAULT_KEYS}


def _merge_into(src: Path, dest: Path, *, check: bool = False) -> None:
    """Move src's contents into dest, folder by folder. A file present on both
    sides is a conflict: raise, never overwrite. `check` only looks for one,
    over the whole tree, and moves nothing."""
    if not check:
        dest.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dest / item.name
        if item.is_dir() and target.is_dir():
            _merge_into(item, target, check=check)
            if not check:
                item.rmdir()
        elif target.exists():
            raise ValueError(f"inbox merge: {target} already exists; move {item} by hand")
        elif not check:
            shutil.move(str(item), str(target))


def _settle_inbox(vault: Path, stored: str) -> tuple[str, str]:
    """(the inbox a vault should use, the stray chain to move into it or ""),
    so a vault keeps exactly one. Changes nothing: the caller saves the setting
    first, then calls _move_stray_inbox. ValueError when a file in the chain
    already exists in the inbox.

    A stored path is kept when its top folder holds anything outside the inbox
    (it is part of this vault), and when it is a single folder or lies outside
    the vault ("../Drop", "D:/Drop"): the user's own choice. A NESTED path whose top folder
    holds nothing but that inbox is a chain another vault's inbox setting made
    here (`_inbox()` creates whatever it is given): what landed in it belongs in
    this vault's own inbox. Otherwise an existing top-level inbox folder (any
    case) is used, else "Inbox"."""
    own = next((c.name for c in (vault.iterdir() if vault.is_dir() else ())
                if c.is_dir() and c.name.lower() == "inbox"), None)
    parts = [p for p in _vault_rel(stored).split("/") if p not in ("", ".")]
    rel = "/".join(parts)
    if ".." in parts or Path(rel).drive:    # below, `top` would not be a folder inside this vault
        return rel, ""
    top = vault / parts[0] if parts else None
    if top is not None and top.is_dir():
        inbox = vault / rel
        outside = any(p.is_file() and inbox not in p.parents for p in top.rglob("*"))
        if outside or len(parts) == 1 or parts[0].lower() == "inbox":
            # Spelled as on disk: "Inbox" and "inbox" are one folder on Windows.
            return own if own and rel.lower() == own.lower() else rel, ""
        own = own or "Inbox"
        if inbox.is_dir():
            _merge_into(inbox, vault / own, check=True)
        return own, rel
    return own or "Inbox", ""


def _move_stray_inbox(vault: Path, stray: str, own: str) -> None:
    """Move what landed in the stray chain into the vault's own inbox and remove
    the chain's folders (see _settle_inbox)."""
    inbox, top = vault / stray, vault / stray.split("/")[0]
    if inbox.is_dir():
        _merge_into(inbox, vault / own)
    # Deepest first; rmdir refuses anything not empty, so nothing else goes.
    for d in sorted((p for p in top.rglob("*") if p.is_dir()),
                    key=lambda p: len(p.parts), reverse=True) + [top]:
        d.rmdir()
    log.info("vault %s: moved the stray inbox %s into %s", vault, stray, own)


def _embedding_from_sidecar(settings: dict) -> dict[str, str]:
    """The embedding keys of the embedder that built this vault's collection,
    read from its fingerprint sidecar; {} when there is none to read. Only the
    keys the sidecar decides: an endpoint entry keeps its model in
    embedding.providers, so local_model and the prefixes are left alone."""
    from src.embeddings.sidecar import read_sidecar
    chroma, coll = settings.get("paths.chroma_dir"), settings.get("paths.collection_name")
    if not chroma or not coll:
        return {}
    try:
        sc = read_sidecar(Path(chroma), coll)
    except ValueError as e:           # untrustworthy: say so, and decide nothing
        log.warning("vault backfill: %s", e)
        return {}
    if not sc:
        return {}
    if sc["provider"] != "local":
        return {"embedding.provider": str(sc["provider"])}
    return {"embedding.provider": "local", "embedding.local_model": str(sc["model"]),
            "embedding.query_prefix": str(sc["query_prefix"]),
            "embedding.doc_prefix": str(sc["doc_prefix"])}


def _norm_vault(p: str) -> str:
    return str(p).replace("\\", "/").rstrip("/").lower()


def _file_key(p) -> str:
    """A config path as the services resolve it (against ROOT), in one spelling to compare by."""
    return _norm_vault(os.path.normpath(ROOT / p))


def _data_folder_owner(folder: Path, vault: str, cfg) -> str | None:
    """The vault, other than `vault`, that keeps its chunk files in `folder`: the one config.yaml
    names or any registered one. One whose folder is gone and that has no chunk file there owns
    nothing: the example config's placeholder, on a first setup."""
    keys = [key for key, _ in lane_guard.LANE_CHUNK_FILES.values()]
    known = [(cfg.get("parser.vault_path"), {k: cfg.get(k) for k in keys}),
             *((v["path"], v.get("settings") or {}) for v in _load_vaults())]
    for root, settings in known:
        files = [f for k in keys if (f := settings.get(k)) and _file_key(Path(f).parent) == _file_key(folder)]
        if files and _norm_vault(root or "") != _norm_vault(vault) and (
                root and Path(root).is_dir() or any((ROOT / f).is_file() for f in files)):
            return root or "config.yaml names now"
    return None


def _lane_vault_paths() -> dict[str, str]:
    """The lanes' own vault_path keys that config.yaml sets, with what they hold. Optional, written by
    hand, and they win over parser.vault_path: left alone when another vault is opened, that lane goes
    on reading the old vault into the new one's files."""
    on_disk = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")) or {}
    return {f"{lane}.vault_path": v for lane in ("pdf", "notebooks", "code", "canvas")
            if (v := (on_disk.get(lane) or {}).get("vault_path"))}


def _shared_chroma_root(chroma_dir: str) -> Path:
    """Return the install-wide parent used for per-vault index directories.

    When the current vault already uses ``.../vault_animus/chroma_db``, taking
    one parent would put the next vault at
    ``.../vault_animus/vault_next/chroma_db``.  Peel an existing ``vault_*``
    layer so every vault remains a sibling under the shared index root.
    """
    root = Path(chroma_dir).parent
    if root.name.lower().startswith("vault_"):
        root = root.parent
    return root


def _vault_slug(target: Path, chroma_root: Path, vaults: list[dict]) -> str:
    """The name a new vault's data and index folders get: its own folder's name.

    When another registered vault keeps files under that name (Work/Notes and
    Home/Notes), a hash of the vault's path is added, so the two never share a
    chunk file or an index. The plain name stays whenever it is free, and a vault
    that was given the longer one gets it again: only a name that can be worked
    out leads a forgotten vault back to its files."""
    slug = re.sub(r"[^\w\-]+", "_", target.name).strip("_").lower() or "vault"
    key = _norm_vault(str(target))
    longer = f"{slug}_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:8]}"
    homes = (_file_key(f"data/vaults/{slug}") + "/", _file_key(chroma_root / f"vault_{slug}") + "/")
    held = any(_file_key(f).startswith(homes)
               for v in vaults if _norm_vault(v["path"]) != key
               for k in ("paths.chunks_file", "paths.chroma_dir", "paths.bm25_index", *_VAULT_OWN_FILES)
               if (f := (v.get("settings") or {}).get(k)))
    return longer if held or (ROOT / "data" / "vaults" / longer).is_dir() else slug


class VaultSwitchIn(BaseModel):
    path: str                       # vault root folder (absolute)
    label: Optional[str] = None     # display name; defaults to the folder name


class VaultForgetIn(BaseModel):
    path: str                       # registry entry to drop (files untouched)


@app.get("/api/vaults")
def vaults_list() -> dict:
    snap = _fresh_settings_snapshot()
    cur = _norm_vault(snap["parser.vault_path"])
    with _vault_lock:
        vaults = _load_vaults()
        known = {_norm_vault(v["path"]) for v in vaults}
        if cur and cur not in known:      # current vault self-registers
            vaults.append({"path": snap["parser.vault_path"],
                           "label": Path(snap["parser.vault_path"]).name,
                           "last_used": time.strftime("%Y-%m-%d %H:%M"),
                           "settings": snap})
            _save_vaults(vaults)
    rows = [{**{k: v for k, v in v.items() if k != "settings"},
             "current": _norm_vault(v["path"]) == cur} for v in vaults]
    return {"vaults": rows, "current": snap["parser.vault_path"]}


@app.post("/api/vaults/switch")
def vaults_switch(body: VaultSwitchIn) -> dict:
    """
    Switch the console (and, after restarts, the whole RAG) to another vault.
    The CURRENT vault's settings are snapshotted into the
    registry first, then the target's last-known settings are restored — or,
    for a never-seen vault, a fresh per-vault index trio is scaffolded next to
    the current one (empty corpus is a valid state; ingest fills it).
    Nothing hot-applies: restart :8051 + :8052 after switching.
    """
    # The path becomes parser.vault_path, which load_config expands like every string: a folder
    # named ${OPENAI_API_KEY} (an inbox dest_dir can make one) would put the key into GET
    # /api/vaults and /api/settings (_ENV_REF_REFUSAL).
    refused = _remote_path_refusal(body.path) or (
        f"{body.path!r}: {_ENV_REF_REFUSAL}" if "${" in body.path else None)
    if refused:
        return JSONResponse({"ok": False, "error": refused}, status_code=400)
    target = Path(body.path)
    if not target.is_dir():
        return JSONResponse({"ok": False,
                             "error": f"vault folder does not exist: {body.path}"},
                            status_code=400)
    snap = _fresh_settings_snapshot()
    cur_key = _norm_vault(snap["parser.vault_path"])
    tgt_key = _norm_vault(str(target))

    with _vault_lock:
        vaults = _load_vaults()
        by_key = {_norm_vault(v["path"]): v for v in vaults}
        # 1. snapshot the current vault's state (its "last session")
        if cur_key:
            cur = by_key.get(cur_key)
            if cur is None:
                cur = {"path": snap["parser.vault_path"],
                       "label": Path(snap["parser.vault_path"]).name}
                vaults.append(cur)
                by_key[cur_key] = cur
            cur["settings"] = snap
            cur["last_used"] = time.strftime("%Y-%m-%d %H:%M")
        # 2. restore (or scaffold) the target's state
        tgt = by_key.get(tgt_key)
        scaffolded, leftover = False, []
        chroma_root = _shared_chroma_root(snap["paths.chroma_dir"])
        slug = _vault_slug(target, chroma_root, vaults)
        if tgt is None or not tgt.get("settings"):
            own = f"data/vaults/{slug}"
            settings = {
                **{k: snap[k] for k in VAULT_KEYS},     # the embedder, inherited
                **{k: f"{own}/{base}" for k, base in _VAULT_OWN_FILES.items()},
                **_VAULT_FRESH_VALUES,
                "parser.vault_path": str(target).replace("\\", "/"),
                "paths.chunks_file": f"{own}/chunks.jsonl",
                "paths.chroma_dir": (chroma_root / f"vault_{slug}" / "chroma_db"
                                     ).as_posix(),
                "paths.bm25_index": (chroma_root / f"vault_{slug}" / "bm25_index.pkl"
                                     ).as_posix(),
                "paths.collection_name": snap["paths.collection_name"] or "obsidian_vault",
            }
            scaffolded = True
            # Files under a free name: a vault dropped from the registry left them.
            leftover = [d.as_posix() for d in (Path(own), chroma_root / f"vault_{slug}")
                        if any(f.is_file() for f in (ROOT / d).rglob("*"))]
            if tgt is None:
                tgt = {"path": str(target), "label": body.label or target.name}
                vaults.append(tgt)
            tgt["settings"] = settings
        else:
            # BACKFILL. A snapshot taken before a key joined VAULT_KEYS does not
            # contain it, and _persist_section_keys only writes what it is
            # given — so restoring that vault would silently LEAVE the previous
            # vault's value in config.yaml. That is how a returning vault ends
            # up reading another vault's manifest cache or parents sidecar.
            # Derive from THIS vault's own chunks_file rather than the slug:
            # both files have always lived beside chunks.jsonl, so a vault
            # registered before these keys existed gets its real paths back
            # ("data/chunks.jsonl" -> "data/parents_md.jsonl"), not an empty
            # new sidecar that would make parent_context silently find nothing.
            own = Path(tgt["settings"].get("paths.chunks_file")
                       or f"data/vaults/{slug}/chunks.jsonl").parent.as_posix()
            missing = [k for k in VAULT_KEYS if k not in tgt["settings"]]
            # The embedder: whatever built this vault's collection, when its
            # sidecar says; the current one is only a guess.
            defaults = {
                **{k: f"{own}/{base}" for k, base in _VAULT_OWN_FILES.items()},
                **_VAULT_FRESH_VALUES,
                **(_embedding_from_sidecar(tgt["settings"])
                   if any(k.startswith("embedding.") for k in missing) else {}),
            }
            for key in missing:
                tgt["settings"][key] = defaults.get(key, snap.get(key, ""))
            if missing:
                log.info("vault %s: backfilled %s", tgt.get("label"), missing)
        # Vault-relative settings must name folders of THIS vault: a stale tree
        # root browses nothing, and a stale inbox was created here as a chain of
        # another vault's folder names.
        ts = tgt["settings"]
        try:
            ts["webui.inbox_dir"], stray = _settle_inbox(target, ts.get("webui.inbox_dir", ""))
            inbox = target / ts["webui.inbox_dir"]
            if inbox.exists() and not inbox.is_dir():
                raise ValueError(f"inbox: {inbox} is a file, not a folder; rename it")
        except ValueError as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
        tree = _vault_rel(ts.get("webui.vault_tree_root", ""))
        # The stray chain is still there, and goes once the switch is saved.
        if tree and (not (target / tree).is_dir()
                     or stray and tree.split("/")[0].lower() == stray.split("/")[0].lower()):
            ts["webui.vault_tree_root"] = ""
        if body.label:
            tgt["label"] = body.label
        tgt["last_used"] = time.strftime("%Y-%m-%d %H:%M")
        # versioning.scopes absent from config.yaml (one from before 0.35.2 has no versioning:
        # block) means [], the whole vault: it is not written, where a missing key fails the switch.
        # The registry keeps the vault's own value, for when the config gains the block. Every other
        # key stays strict: a missing one would leave the previous vault's value in place.
        cfg_path, changes = ROOT / "config.yaml", tgt["settings"]
        if "scopes" not in ((yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}).get("versioning") or {}):
            changes = {k: v for k, v in changes.items() if k != "versioning.scopes"}
        # Written, not registered: every key of a registry entry must be in config.yaml, and these may
        # be gone at the next switch.
        lanes = _lane_vault_paths()
        changes = {**changes, **dict.fromkeys(lanes, changes["parser.vault_path"])}
        try:
            written = _persist_section_keys(cfg_path, changes)
        except ValueError as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
        extra = "".join(f"{k} named {v} and now names this vault. " for k, v in lanes.items()
                        if _norm_vault(v) != _norm_vault(changes["parser.vault_path"]))
        if leftover:
            extra += (f"{' and '.join(leftover)} already held files, probably of a vault that was forgotten: this "
                      f"vault now uses them. If they are another vault's, move them away before you ingest. ")
        if stray:           # only now: nothing in the vault moves for a switch that is refused
            try:
                _move_stray_inbox(target, stray, ts["webui.inbox_dir"])
            except (OSError, ValueError) as e:      # the switch is saved: say what is left to do
                log.warning("vault %s: stray inbox %s: %s", target, stray, e)
                extra += (f"The old inbox {stray} could not be cleared ({e}): move anything still in it into "
                          f"{ts['webui.inbox_dir']} and delete it. ")
        _save_vaults(vaults)

    if scaffolded:
        Path(tgt["settings"]["paths.chunks_file"]).parent.mkdir(
            parents=True, exist_ok=True)
    (target / tgt["settings"]["webui.inbox_dir"]).mkdir(parents=True, exist_ok=True)
    return {"ok": True, "written": written, "scaffolded": scaffolded,
            "note": ("New vault: empty per-vault indexes were scaffolded — "
                     "ingest to fill them. " if scaffolded and not leftover else
                     "" if scaffolded else
                     "Restored this vault's last-known settings. ")
                    + extra + "Restart :8051 + :8052 to apply (POST /api/service/restart-all)."}


@app.post("/api/vaults/forget")
def vaults_forget(body: VaultForgetIn) -> dict:
    """Drop a vault from the registry (files/indexes on disk untouched).
    The currently active vault cannot be forgotten."""
    snap = _fresh_settings_snapshot()
    if _norm_vault(body.path) == _norm_vault(snap["parser.vault_path"]):
        return JSONResponse({"ok": False,
                             "error": "that vault is currently active"},
                            status_code=400)
    with _vault_lock:
        vaults = _load_vaults()
        kept = [v for v in vaults if _norm_vault(v["path"]) != _norm_vault(body.path)]
        if len(kept) == len(vaults):
            return JSONResponse({"ok": False, "error": "not in the registry"},
                                status_code=404)
        _save_vaults(kept)
    return {"ok": True, "forgotten": body.path}


# ---- service restart lane (:8051) ----

def _rag_port() -> int:
    from urllib.parse import urlparse
    return urlparse(RAG_API).port or 8051


def _query_api_routes() -> dict[str, str]:
    """serve_api.py's ROUTE_PERMISSIONS as the file has it now: the next :8051 goes by that. Read, not
    imported, which would load the whole pipeline into this process."""
    tree = ast.parse((ROOT / "serve_api.py").read_bytes())
    return next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "ROUTE_PERMISSIONS")


def _pid_on_port(port: int) -> int | None:
    out = subprocess.run(["netstat", "-ano", "-p", "TCP"],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[3] == "LISTENING" \
                and parts[1].endswith(f":{port}"):
            return int(parts[4])
    return None


_RESTART_LOCK = threading.Lock()

# Where the POSIX lane looks for serve_api's pid. docker-entrypoint.sh runs
# serve_api under a supervisor loop and writes its pid here, so signalling that
# pid restarts the query API without restarting the whole container.
_SERVE_PID_FILE = Path(os.environ.get("RAG_SERVE_PID_FILE")
                       or (ROOT / "logs" / "serve_api.pid"))
# The supervisor bumps this counter on every launch. It is the only reliable
# proof that a relaunch HAPPENED: pids can repeat, and "the pid file changed"
# is not the same statement as "a new process started".
_SERVE_GEN_FILE = Path(str(_SERVE_PID_FILE) + ".generation")


def _serve_api_log_path() -> Path:
    """Where the query API's startup output lands, on either platform.

    The console needs this because a failed :8051 boot is invisible otherwise:
    in the container the traceback goes to the supervisor's stdout, which the
    browser cannot see.
    """
    log_dir = Path(os.environ.get("RAG_LOG_DIR") or (ROOT / "logs"))
    return log_dir / f"serve_api_{_rag_port()}.out.log"


def _read_generation() -> int | None:
    try:
        return int(_SERVE_GEN_FILE.read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        return None


def _restart_rag_api_posix() -> dict:
    """Signal the supervised serve_api process; its supervisor relaunches it.

    Deliberately NOT a "find the process and hope" heuristic: without the
    pid-file contract this raises and says what to do instead. A silent no-op
    here would be worse than the old hard error — the console would report a
    restart that never happened, and every setting saved afterwards would look
    applied while :8051 kept serving the old config.
    """
    import signal

    port = _rag_port()
    if not _SERVE_PID_FILE.exists():
        raise RuntimeError(
            f"no serve_api pid file at {_SERVE_PID_FILE} — this lane needs the "
            f"supervised entrypoint (docker-entrypoint.sh). Restart the "
            f"container instead: docker compose restart rag")
    try:
        pid = int(_SERVE_PID_FILE.read_text(encoding="utf-8").strip())
    except (ValueError, OSError) as e:
        raise RuntimeError(f"unreadable pid file {_SERVE_PID_FILE}: {e}")
    old_gen = _read_generation()
    with _RESTART_LOCK:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            raise RuntimeError(
                f"serve_api pid {pid} is not running — the supervisor should "
                f"have restarted it already; check the container logs")
        except PermissionError as e:
            raise RuntimeError(f"cannot signal pid {pid}: {e}")
        # Wait for the supervisor to record a NEW launch. The old pid dying is
        # not enough — the relaunch is what makes :8051 come back. 30s, not the
        # old 10s: a crashed serve_api takes the supervisor's 5s crash penalty
        # first, and giving up before that reported a failure that had not
        # happened yet.
        new_pid, new_gen, relaunched = pid, old_gen, False
        for _ in range(60):
            time.sleep(0.5)
            gen = _read_generation()
            try:
                new_pid = int(_SERVE_PID_FILE.read_text(encoding="utf-8").strip())
            except (ValueError, OSError):
                continue
            # Either signal is enough; a supervisor without the counter file
            # (an older bundle) still works off the pid change alone.
            if (gen is not None and old_gen is not None and gen != old_gen) \
                    or new_pid != pid:
                new_gen, relaunched = gen, True
                break
    if not relaunched:
        raise RuntimeError(
            f"signalled serve_api (pid {pid}) but the supervisor did not "
            f"relaunch it within 30s. The container's entrypoint is what "
            f"relaunches it — if this bundle predates the supervised "
            f"entrypoint, restart the service instead: "
            f"docker compose restart rag")
    log.info("restarted :%d via SIGTERM (old pid %s -> new pid %s, gen %s)",
             port, pid, new_pid, new_gen)
    return {"port": port, "killed_pid": pid, "new_pid": new_pid,
            "generation": new_gen}


def _restart_rag_api() -> dict:
    """Kill whatever listens on the query-API port and relaunch serve_api
    detached, inheriting THIS console's environment (rag.bat sets the HF
    cache vars — a console started bare would hand :8051 a broken env, which
    is exactly the failure the launcher comments warn about).

    Two lanes: Windows kills by port and relaunches itself; POSIX (the
    Docker/Mac deployment) signals the supervised process — see above. Without
    the POSIX lane nothing saved in Settings or the vault switcher could ever
    be applied from the console in the container."""
    if os.name != "nt":
        return _restart_rag_api_posix()
    port = _rag_port()
    with _RESTART_LOCK:
        old_pid = _pid_on_port(port)
        if old_pid:
            subprocess.run(["taskkill", "/PID", str(old_pid), "/F"],
                           capture_output=True)
            for _ in range(20):                      # wait for the port to free
                if _pid_on_port(port) is None:
                    break
                time.sleep(0.5)
        log_path = _serve_api_log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        lf = open(log_path, "ab")
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "serve_api:app",
             "--host", "127.0.0.1", "--port", str(port)],
            cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            creationflags=flags)
    log.info("restarted :%d (old pid %s -> new pid %d)", port, old_pid, proc.pid)
    return {"port": port, "killed_pid": old_pid, "new_pid": proc.pid}


@app.post("/api/service/restart")
def service_restart() -> dict:
    """Restart the warm query API. The pipeline reloads indexes + models from
    scratch, so /health flips ready after ~1–3 minutes."""
    try:
        info = _restart_rag_api()
    except (RuntimeError, OSError) as e:
        return JSONResponse({"ok": False, "error": str(e),
                             "log": str(_serve_api_log_path())},
                            status_code=400)
    return {"ok": True, **info,
            "log": str(_serve_api_log_path()),
            "note": "Warm pipeline reloading — poll /health until ready "
                    "(~1–3 min; models + both indexes load from scratch). "
                    "If it does not come back, GET /api/service/log says why."}


@app.get("/api/service/log")
def service_log(lines: int = 80) -> dict:
    """Tail the query API's startup log.

    This is the missing half of the restart lane. A :8051 that never comes back
    is almost always a pipeline that cannot build — a cross-encoder that could
    not be downloaded, a model id with a typo, an index path that moved — and
    that traceback lives in a file (Windows) or the supervisor's stdout
    (container) which the browser cannot reach. Without it the console could
    only report "still not ready", which is a symptom, not a cause.
    """
    path = _serve_api_log_path()
    lines = max(1, min(int(lines), 500))
    if not path.exists():
        return {"ok": True, "path": str(path), "exists": False, "lines": [],
                "note": "no log yet — :8051 has not been started by this "
                        "console (or by the container entrypoint) since boot"}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return JSONResponse({"ok": False, "error": f"cannot read {path}: {e}"},
                            status_code=500)
    tail = text.splitlines()[-lines:]
    return {"ok": True, "path": str(path), "exists": True, "lines": tail}


# ---- whole-install restart lane (:8051 + :8052) ----
#
# The console cannot relaunch itself: on Windows a detached relauncher leaves an
# orphaned, windowless console nobody can stop with Ctrl+C, and in the container
# the console is the main process, so anything it spawns dies with it. Instead
# the console EXITS with a reserved code and whatever launched it relaunches it
# — `rag.bat console` (a loop in the same window) and docker-entrypoint.sh
# (supervise_console). Both set CONSOLE_SUPERVISOR_ENV, which is how the console
# knows that exiting will bring it back rather than just stop it.

CONSOLE_RESTART_EXIT = 75          # EX_TEMPFAIL; rag.bat and the entrypoint relaunch on exactly this
CONSOLE_SUPERVISOR_ENV = "NOETRIX_CONSOLE_SUPERVISOR"
# Changes on every launch, so the page can tell the NEW console from the old one
# still answering (or from any process that happens to answer on the port).
_BOOT = {"boot_id": uuid.uuid4().hex, "pid": os.getpid(), "started": time.time()}
_CONSOLE_EXIT_LOCK = threading.Lock()
_console_exiting = False
# Why the last restart-all did not restart the console, for the page that is
# waiting on a new boot_id (None: nothing was called off).
_restart_aborted: str | None = None


def _console_supervisor() -> str | None:
    return os.environ.get(CONSOLE_SUPERVISOR_ENV, "").strip() or None


def _exit_for_relaunch(delay: float = 1.0, _exit=os._exit) -> None:
    """Exit with CONSOLE_RESTART_EXIT once no console write is in flight.

    The delay lets the restart-all response reach the browser. The locks that
    guard config.yaml, the vault registry, an eval set, the manifest cache and
    a delete's or retag's writes to the stores are then held, so the exit cannot land between one of those writes' open
    and its replace. _jobs_lock is held too, for one more check: a job queued
    after restart-all looked (its :8051 restart takes seconds, and nothing
    stops a job being posted meanwhile) would be orphaned by the exit, so the
    exit is called off instead and the reason left for GET
    /api/service/console. `_exit` is a parameter only so a test can observe
    the call; os._exit skips the interpreter's shutdown, which is the point:
    uvicorn's graceful shutdown would end in exit code 0, and the launcher
    must see 75."""
    import contextlib
    global _console_exiting, _restart_aborted
    time.sleep(delay)
    with contextlib.ExitStack() as held:
        # The order other code nests them in: a vault switch holds _vault_lock
        # while it writes config.yaml under _CONFIG_WRITE_LOCK. Taking them the
        # other way round could deadlock against a switch in flight.
        for lock in (_store_claim, _vault_lock, _CONFIG_WRITE_LOCK, _eval_lock, _manifest_lock,
                     _jobs_lock):
            held.enter_context(lock)
        busy = [f"{j.kind} {j.id}" for j in _JOBS.values()
                if j.status in ("queued", "running")]
        if busy:
            _restart_aborted = (
                f"the console was not restarted: {', '.join(busy)} was queued after "
                "the restart began, and exiting would orphan it. :8051 was "
                "restarted. Restart both again when the Jobs tab is idle.")
            log.warning("restart-all called off: %s", _restart_aborted)
            with _CONSOLE_EXIT_LOCK:
                _console_exiting = False
            return
        log.info("console exiting with %d for its launcher (%s) to relaunch it",
                 CONSOLE_RESTART_EXIT, _console_supervisor())
        import logging
        for h in logging.getLogger().handlers:       # os._exit flushes nothing
            h.flush()
        _exit(CONSOLE_RESTART_EXIT)


def _schedule_console_exit() -> None:
    threading.Thread(target=_exit_for_relaunch, daemon=True,
                     name="console-relaunch").start()


@app.get("/api/service/console")
def service_console() -> dict:
    """This console process: its boot id (new on every launch), pid, start
    time and the launcher that relaunches it (null: nothing does, so
    POST /api/service/restart-all refuses), and restart_aborted: why the
    last restart-all left this console running, else null."""
    return {"ok": True, **_BOOT, "supervisor": _console_supervisor(),
            "restart_exit_code": CONSOLE_RESTART_EXIT,
            "restart_aborted": _restart_aborted}


@app.post("/api/service/restart-all")
def service_restart_all() -> dict:
    """Restart the query API (:8051), then this console (:8052).

    Refuses, restarting nothing, when the console has no launcher that would
    relaunch it, while a job is queued or running (exiting would orphan its
    subprocess), while a delete or retag runs, when config.yaml cannot be read or has an error under
    security: (the new processes would only meet that error), or while a
    restart-all is already under way. A failed :8051 restart also leaves the
    console running. Otherwise :8051 is relaunched exactly as
    POST /api/service/restart does, the response is sent, and the
    console exits ~1 s later for its launcher to start it again. With
    security.serve_only switched on that new console refuses to start, so the
    answer says restarting: false and nobody waits for it."""
    global _console_exiting, _restart_aborted
    supervisor = _console_supervisor()
    if not supervisor:
        return JSONResponse({"ok": False, "error": (
            "this console was not started by a launcher that relaunches it "
            f"({CONSOLE_SUPERVISOR_ENV} is unset: start it with `rag console` "
            "or the container's docker-entrypoint.sh), so restarting it would only "
            "stop it. Nothing was restarted — restart :8051 here and the console "
            "by hand.")}, status_code=400)
    with _jobs_lock:
        busy = [{"id": j.id, "kind": j.kind, "status": j.status}
                for j in _JOBS.values() if j.status in ("queued", "running")]
    if busy:
        return JSONResponse({"ok": False, "jobs": busy, "error": (
            f"{len(busy)} job(s) queued or running — restarting the console would "
            "orphan them. Nothing was restarted; try again when the Jobs tab is idle.")},
            status_code=409)
    if not _store_claim.acquire(timeout=1):          # the exit would wait for it, perhaps for minutes
        return JSONResponse({"ok": False, "error": (
            "a delete or retag is running. Nothing was restarted; try again when it has finished.")},
            status_code=409)
    _store_claim.release()
    try:                                             # config.yaml as the new processes will read it
        cfg = load_config()
        closes = guard_settings(cfg, own_port=_rag_port()).serve_only
        if closes:                                   # over a wrong name :8051 would refuse every request
            check_serve_only_routes(cfg, _query_api_routes())
    except (OSError, ValueError, yaml.YAMLError) as e:
        return JSONResponse({"ok": False, "error":
                             f"nothing was restarted: config.yaml has an error: {e}"},
                            status_code=400)
    with _CONSOLE_EXIT_LOCK:
        if _console_exiting:
            return JSONResponse({"ok": False, "error":
                                 "a restart of both services is already under way"},
                                status_code=409)
        _console_exiting = True
        _restart_aborted = None
    try:
        info = _restart_rag_api()
    except (RuntimeError, OSError) as e:
        with _CONSOLE_EXIT_LOCK:
            _console_exiting = False
        return JSONResponse({"ok": False, "error": str(e),
                             "log": str(_serve_api_log_path()),
                             "console": "not restarted"}, status_code=400)
    _schedule_console_exit()
    return {"ok": True, **info,
            "log": str(_serve_api_log_path()),
            "console": {"restarting": not closes, "boot_id": _BOOT["boot_id"],
                        "supervisor": supervisor},
            "note": ("The console closes and does not start again: "
                     "security.serve_only is on in config.yaml. An MCP server that "
                     "runs keeps its old settings until it is restarted too. "
                     if closes else
                     "The console relaunches in a few seconds: poll "
                     "GET /api/service/console until boot_id changes. ") +
                    ":8051 reloads models + indexes: poll its /health until ready "
                    "(~1–3 min)."}


# ---- eval review queue (Eval tab: verify / reject / edit drafted questions) ----
#
# eval/sets/*.yaml holds the labelled questions (local data about the vault). The
# schema, the loader and the writer live in eval.bench.questions; this section only
# decides when a write may happen and keeps two console tabs from tearing a file.

EVAL_SETS_DIR = CFG.path("eval.sets_dir", "eval/sets")
_eval_lock = threading.Lock()    # a review write is load -> change -> replace: one at a time
_EVAL_ACTIONS = {"verify": "verified", "reject": "rejected", "edit": "edited"}


class EvalReviewIn(BaseModel):
    action: str                           # verify | reject | edit
    record: Optional[dict] = None         # edit only: the whole replacement record


@app.exception_handler(SchemaError)
def _eval_schema_error(_request, exc: SchemaError):
    # A sets file the loader rejects (a hand edit with a typo): its SchemaError names
    # the file, the question and the problem, so say that instead of a bare 500.
    return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


# Parsed sets, keyed on the directory and every file's name, mtime and size. Every
# review request reads them, and re-parsing ~400 questions cost ~2 s per call.
_eval_memo: tuple | None = None


def _eval_questions() -> list:
    # include_rejected: a rejected question still lives in its file, and a rewrite
    # that left it out would delete it for good.
    global _eval_memo
    files = sorted(EVAL_SETS_DIR.glob("*.yaml")) if EVAL_SETS_DIR.exists() else []
    sig = (str(EVAL_SETS_DIR),
           tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in files))
    if _eval_memo is None or _eval_memo[0] != sig:
        _eval_memo = (sig, load_sets(EVAL_SETS_DIR, include_rejected=True))
    # Copies: the review path mutates provenance before it writes, and a write that
    # fails must not leave the memo holding a status that never reached disk.
    return copy.deepcopy(_eval_memo[1])


def _eval_cache() -> dict:
    """`bench validate --write-cache` output, {qid: {gold_texts, findings}}: read
    only here, and as old as the last validate run. {} if it was never written; a
    corrupt file raises instead of passing for "no findings"."""
    path = EVAL_SETS_DIR / ".review_cache.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _eval_save(new, questions: list) -> None:
    """Write `new` over its namesake and rewrite that WHOLE sets file, atomically.

    The file is found by the id inside it, not assumed to be <suite>.yaml: a suite
    may span several files, and rewriting the wrong one would duplicate ids.
    (load_sets has already validated every file, so each is a list of records.)
    """
    for path in sorted(EVAL_SETS_DIR.glob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        ids = {d["id"] for d in yaml.safe_load(text)} if new.id in text else set()
        if new.id in ids:
            break
    else:
        raise LookupError(f"{new.id} is in no *.yaml under {EVAL_SETS_DIR}")
    # save_suite is atomic itself (temp file, then an os.replace retried while a
    # Windows scanner holds the file), so a reader sees the old file or the new one.
    save_suite(path, [new if q.id == new.id else q for q in questions if q.id in ids])


@app.get("/api/eval/progress")
def eval_progress() -> dict:
    """Per suite: its quota and how many questions sit in each review status
    (`total` counts all four), plus a `totals` row summing the suites."""
    rows = {s: {"quota": n, "total": 0, **dict.fromkeys(STATUSES, 0)}
            for s, n in SUITES.items()}
    for q in _eval_questions():
        rows[q.suite]["total"] += 1
        rows[q.suite][q.provenance["status"]] += 1
    return {**rows, "totals": {k: sum(r[k] for r in rows.values())
                               for k in ("quota", "total", *STATUSES)}}


@app.get("/api/eval/questions")
def eval_questions(suite: str = "", status: str = "", split: str = "") -> list[dict]:
    """The review queue, one row per question; an empty filter matches everything.
    n_errors / n_warnings count the question's cached validator findings."""
    cache = _eval_cache()
    rows = []
    for q in _eval_questions():
        st = q.provenance["status"]
        if (suite and q.suite != suite) or (status and st != status) \
                or (split and q.split != split):
            continue
        levels = [f["level"] for f in cache.get(q.id, {}).get("findings", [])]
        rows.append({"id": q.id, "suite": q.suite, "tier": q.tier, "split": q.split,
                     "status": st, "author": q.provenance["author"],
                     "question": q.question, "n_errors": levels.count("error"),
                     "n_warnings": levels.count("warn")})
    return rows


@app.get("/api/eval/questions/{qid}")
def eval_question(qid: str) -> dict:
    """One question as stored, with its gold chunk texts and validator findings
    from the cache (empty lists when the cache does not cover it)."""
    q = next((q for q in _eval_questions() if q.id == qid), None)
    if q is None:
        return JSONResponse({"error": f"no such question: {qid}"}, status_code=404)
    cached = _eval_cache().get(qid, {})
    return {"record": question_to_dict(q), "gold_texts": cached.get("gold_texts", []),
            "findings": cached.get("findings", [])}


@app.post("/api/eval/questions/{qid}")
def eval_review(qid: str, body: EvalReviewIn) -> dict:
    """Verify, reject or edit one question and write its sets file back.

    An edit goes through the same validator the loader uses: a record that breaks
    the schema is a 400 carrying the SchemaError text, and nothing is written. The
    server sets only provenance.status and reviewed_at; the record keeps its author,
    so an edited draft is still a draft (`owner` marks the operator's own).
    """
    status = _EVAL_ACTIONS.get(body.action)
    if status is None:
        return JSONResponse(
            {"ok": False, "error": f"action must be one of {', '.join(_EVAL_ACTIONS)}, "
                                   f"got {body.action!r}"}, status_code=400)
    if (body.action == "edit") != (body.record is not None):
        return JSONResponse(
            {"ok": False, "error": "send `record` with edit, and only with edit"},
            status_code=400)
    # The load is inside both locks: two tabs (the thread lock) or a `bench draft`
    # appending meanwhile (the cross-process sets lock) must never be overwritten
    # by a stale copy.
    with _eval_lock, sets_lock(EVAL_SETS_DIR):
        questions = _eval_questions()
        old = next((q for q in questions if q.id == qid), None)
        if old is None:
            return JSONResponse({"ok": False, "error": f"no such question: {qid}"},
                                status_code=404)
        new = old
        if body.action == "edit":
            try:
                new = question_from_dict(body.record, "edit")
            except SchemaError as e:
                return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
            if new.split is None:
                new.split = old.split    # a form that omits the split keeps the stored one
            # The split is locked like the id: it is assigned once by `bench split`,
            # and moving a question between dev and test would leak the sealed set.
            if (new.id, new.suite, new.split) != (old.id, old.suite, old.split):
                return JSONResponse(
                    {"ok": False, "error": f"an edit cannot change id, suite or split "
                                           f"({old.id}, {old.suite}, {old.split})"},
                    status_code=400)
        new.provenance["status"] = status
        new.provenance["reviewed_at"] = time.strftime("%Y-%m-%d")
        _eval_save(new, questions)
    return {"ok": True, "record": question_to_dict(new)}


# The config keys the Info tab's pipeline diagrams display and judge "is this
# stage on" from. /api/settings only reports its EDITABLE_SETTINGS whitelist,
# which leaves out most pipeline flags (use_hyde, hype.enabled, the gate, ...), so
# the diagrams read this explicit list instead. An allowlist rather than "any
# key": the diagrams need no secret, and an endpoint that echoed arbitrary
# config would grow into one. tests/test_info_tab_markup.py asserts every key the
# page names is in this tuple and in the shipped config.
PIPELINE_STATE_KEYS: tuple[str, ...] = (
    # query side
    "retrieval.presets", "retrieval.hyde_skip_signals",
    "retrieval.use_hyde", "retrieval.hyde_cache.enabled", "retrieval.hyde_cache.path",
    "embedding.provider", "embedding.local_model", "paths.collection_name",
    "retrieval.dense_top_k", "retrieval.sparse_top_k",
    "retrieval.code_file_types",
    "retrieval.scope_lanes", "retrieval.domain_signals", "retrieval.content_signals",
    "retrieval.max_per_file",
    "retrieval.decompose.enabled", "retrieval.decompose.max_subqueries",
    "retrieval.hype.enabled", "retrieval.hype.collection", "retrieval.hype.top_k",
    "retrieval.omnisearch.enabled", "retrieval.omnisearch.base_url",
    "retrieval.omnisearch.top_k",
    "retrieval.lane_weights", "retrieval.rrf_k", "retrieval.metadata_boost",
    "retrieval.generated_mode", "retrieval.route.pointers_file", "retrieval.route.router_k",
    "retrieval.route.per_target", "retrieval.route.max_targets", "retrieval.route.max_new",
    "retrieval.rerank_mode", "retrieval.rerank_top_k", "retrieval.cross_encoder_model",
    "retrieval.cross_encoder_device", "retrieval.rerank_instruction",
    "retrieval.rerank_http.base_url", "retrieval.rerank_pool",
    "retrieval.laya.enabled", "retrieval.laya.model_dir", "retrieval.laya.device",
    "retrieval.relevance_gate.enabled", "retrieval.relevance_gate.scorer",
    "retrieval.relevance_gate.threshold",
    "retrieval.parent_context", "retrieval.neighbor_context", "retrieval.parents_file",
    "retrieval.neighbor_max_per_doc", "retrieval.neighbor_max_total",
    "generation.provider", "generation.model", "generation.max_tokens",
    "generation.temperature", "generation.verify_citations", "generation.audit_mode",
    "graph.enabled", "graph.file_type", "graph.max_depth", "graph.max_per_hop",
    "graph.max_total", "graph.seed_top_k", "graph.bridges", "graph.cross_canvas",
    "graph.wikilinks", "graph.direction", "graph.edge_types",
    # ingestion side
    "parser.vault_path", "parser.skip_dirs", "webui.inbox_dir",
    "webui.auto_restart_rag",
    "parser.chunking", "parser.max_chunk_size", "parser.min_chunk_size",
    "parser.overlap_size", "paths.chunks_file",
    "pdf.output_file", "pdf.max_chunk_size", "pdf.skip_scanned_threshold",
    "pdf.extract_images", "pdf.ocr_enabled", "pdf.ocr_engine", "pdf.ocr_language",
    "pdf.only_book_folders", "pdf.skip_folders", "pdf.skip_list_file",
    "pdf.max_pages_per_pdf",
    "pdf.paddle_ocr.base_url", "pdf.paddle_ocr.pipeline", "pdf.paddle_ocr.dpi",
    "pdf.vlm_ocr.preset", "pdf.vlm_ocr.base_url", "pdf.vlm_ocr.dpi",
    "notebooks.output_file", "notebooks.extensions", "notebooks.include_outputs",
    "notebooks.save_figures",
    "code.output_file", "code.extensions", "code.skip_roots", "code.max_file_bytes",
    "canvas.output_file", "canvas.chunking", "canvas.max_chunk_size",
    "canvas.context_depth", "canvas.context_chars",
    "paths.chroma_dir", "paths.bm25_index",
    "embedding.query_prefix", "embedding.doc_prefix", "embedding.batch_size",
    "embedding.verify.sample_size", "embedding.verify.min_cosine",
)


@app.get("/api/pipeline-state")
def pipeline_state() -> dict:
    """What the Info tab's diagrams need to say which stages are on: the value of
    each PIPELINE_STATE_KEYS entry as it stands in config.yaml ON DISK (the same
    fresh read /api/settings does), plus the experimental-feature registry's ids
    so the page can mark those stages. A key absent from the file is listed under
    `unset`, not reported as null: YAML null is a real value (pdf.paddle_ocr.
    pipeline: null) and the two mean different things."""
    from src.utils.config_loader import load_config as _load
    disk_cfg = _load()
    missing = object()
    values, unset = {}, []
    for key in PIPELINE_STATE_KEYS:
        got = disk_cfg.get(key, missing)
        if got is missing:
            unset.append(key)
        else:
            values[key] = got
    return {
        "values": values,
        "unset": unset,
        "experimental": [{"id": f["id"], "key": f["key"], "label": f["label"],
                          "on": bool(disk_cfg.get(f["key"]))}
                         for f in EXPERIMENTAL_FEATURES],
    }


@app.get("/api/schema")
def api_schema() -> dict:
    """
    Machine-readable capability map of the MANAGEMENT console, so an agent
    (the local agent / Claude Code) can drive corpus operations over JSON the same way
    it drives the query API (:8051) — no browser, no page snapshots.

    Every operation carries a `permission` tier the calling agent MUST honor:
      * read       — safe, no confirmation needed (stats, search, status, logs)
      * mutating   — changes local state or invokes a potentially billed
                     external action; ask the operator first
                     (config/secrets/ingest/append/retag/OCR warm)
      * destructive— removes content; ALWAYS confirm with the operator, echo
                     what will be deleted, and never run unprompted.
    This is a POLICY the agent enforces (the local API has no auth) — the tiers
    exist so a toolkit/skill can gate calls. See the rag-ops skill.
    """
    return {
        "service": CONSOLE_SERVICE,
        "version": app.version,
        "base_url": f"http://127.0.0.1:{CFG.get('webui.port', 8052)}",
        "query_api": RAG_API,
        "permission_tiers": {
            "read": "safe; no confirmation",
            "mutating": "changes local state or invokes an external action; "
                        "ask the operator before running",
            "destructive": "removes content; ALWAYS confirm, echo the exact "
                           "targets, never run unprompted",
        },
        "worker": "single serial queue; index-changing jobs run one at a time. "
                  "Restart serve_api (:8051) after any index change so the warm "
                  "pipeline reloads.",
        "endpoints": {
            "GET /api/schema": {
                "permission": "read",
                "purpose": "this machine-readable management capability map"},
            "GET /api/overview": {
                "permission": "read",
                "purpose": "corpus summary: chunk/doc counts, per-domain + "
                           "per-jsonl breakdown, chroma vector count, disk use, "
                           "rag_api health, last 6 jobs"},
            "GET /api/facets": {
                "permission": "read",
                "purpose": "domain + course + jsonl facet lists for filtering"},
            "GET /api/documents": {
                "permission": "read",
                "purpose": "per-source-file rows (filename, course, domain, tags, "
                           "chunk count, which JSONLs). This is the 'is X indexed "
                           "/ what's its metadata' lookup.",
                "query": {"q": "filename/path substring", "domain": "str?",
                          "course": "str?", "jsonl": "str?", "tag": "str?",
                          "limit": "<=500", "offset": "int"}},
            "GET /api/documents/preview": {
                "permission": "read",
                "purpose": "first n chunk texts of one document",
                "query": {"source_file": "str (exact key from /api/documents)",
                          "n": "1-10"}},
            "GET /api/vault/tree": {
                "permission": "read",
                "purpose": "one folder level of the vault with per-file in-RAG "
                           "status and the ingest `lane` that reads each file "
                           "(browse from webui.vault_tree_root)",
                "query": {"path": "vault-relative posix ('' = root)"}},
            "POST /api/ingest/from_vault/plan": {
                "permission": "read",
                "purpose": "what sending these vault files to Ingest would queue, queuing nothing: "
                           "{new, refresh, skipped}. New files: one scoped ingest + index_append per "
                           "group into its own data/vault_<lane>_*_chunks.jsonl (a group whose filter "
                           "would also catch an unpicked file is skipped, named). Indexed: canvases re-index, "
                           "notes/notebooks/code refresh through versioning, PDFs are not refreshable yet",
                "body": {"paths": "list[str] vault-relative", "allow_unknown": "bool"}},
            "POST /api/ingest/from_vault/queue": {
                "permission": "mutating",
                "purpose": "builds the same plan again on the server and queues exactly it (a client's "
                           "plan is never trusted): {jobs, queued_paths, skipped}. Index-changing; 400 if "
                           "nothing is queueable; a group refused at queue time stops the run with ok:false, "
                           "its status, the jobs and queued_paths so far, and `refused`",
                "body": {"paths": "list[str]", "allow_unknown": "bool", "confirm_embeds": "bool"}},
            "GET /api/vault/search": {
                "permission": "read",
                "purpose": "whole-vault filename search + in-RAG membership check",
                "query": {"q": "filename substring (>=2 chars)", "limit": "<=200"}},
            "GET /api/canvas/folders": {
                "permission": "read",
                "purpose": "which vault trees hold .canvas files, with counts "
                           "— the scope picker for the Graph ingest lane"},
            "POST /api/canvas/preview": {
                "permission": "read",
                "purpose": "dry-run the canvas loader into a scratch file and "
                           "report node/edge counts, the share of chunks that "
                           "carry edges, the context-inflation cost and one "
                           "composed sample. Indexes nothing",
                "body": {"include_path": "substr?",
                         "min_chunk_size": "int?", "max_chunk_size": "int?",
                         "chunking": "heading|fixed|document|none",
                         "context_depth": "0|1|2"}},
            "GET /api/canvas/files": {
                "permission": "read",
                "purpose": "every .canvas in the vault (cached vault walk; "
                           "refresh=1 rescans) — the Graph tab's file list. status=1 adds "
                           "`status`: {path: {chunks, changed, missing?, excluded?}}, changed = edited after "
                           "its newest chunk file was written; excluded = under parser/canvas skip_roots"},
            "GET /api/canvas/staged": {
                "permission": "read",
                "purpose": "canvases dropped into <inbox>/_canvas (the canvas lane skips that folder), "
                           "newest first: {dir, files: [{name, bytes, mtime}]}"},
            "POST /api/canvas/place": {
                "permission": "mutating",
                "purpose": "WRITES INTO THE VAULT: moves a staged canvas (source=inbox) or copies a "
                           "knowledge-map canvas (source=map) into an existing vault folder, then queues "
                           "the canvas re-index chain (+ route_pointers for a generated canvas in route "
                           "mode). Never overwrites (409); a staged canvas already indexed is refused "
                           "(409); an absolute path or one outside the vault is refused (400), a missing "
                           "folder is 404. Every refusal the chain can know about is checked before the "
                           "move; one met after it answers ok:false with `placed`",
                "body": {"source": "inbox | map", "name": "staged file name (inbox)",
                         "map_path": "<book>/<chapter> (map)", "dest_dir": "vault-relative folder"}},
            "GET /api/index/freshness": {
                "permission": "read",
                "purpose": "whether :8051 started before the last finished index-changing job "
                           "(stale: true = restart it to serve that job's chunks; null = :8051 down)"},
            "GET /api/canvas/file": {
                "permission": "read",
                "purpose": "one canvas parsed, plus the sha256 of its bytes that "
                           "a save must send back, and its indexed chunks",
                "query": {"path": "vault-relative .canvas path"}},
            "GET /api/km/inspect": {
                "permission": "read",
                "purpose": "what mapping a fetched (or inbox) PDF would do: page count, the vault file "
                           "with the same bytes it would map instead, whether that is indexed, maps of "
                           "the same bytes, a running map job",
                "query": {"name": "plain file name", "where": "converted | inbox"}},
            "POST /api/km/escalate": {
                "permission": "mutating",
                "purpose": "queue a knowledge map of a fetched PDF (the vault copy when one has the "
                           "same bytes), after its ingest -> index_append (which restarts :8051) when "
                           "index is true and the vault copy is not indexed; 409 when the same pages "
                           "are already mapped (replace:true rebuilds) or a map job for it is running",
                "body": {"name": "str", "where": "converted | inbox", "pages": "A-B? (default all)",
                         "title": "str?", "index": "bool (default true)", "replace": "bool"}},
            "GET /api/km/maps": {
                "permission": "read",
                "purpose": "the active vault's staged knowledge maps (knowledge_map.staging_dir), "
                           "newest first: label, source file, pages, node / link counts"},
            "GET /api/km/maps/canvas": {
                "permission": "read",
                "purpose": "one staged map's JSON Canvas, read-only (the Graph tab's Knowledge maps)",
                "query": {"path": "<book>/<chapter> from GET /api/km/maps"}},
            "POST /api/km/maps/delete": {
                "permission": "destructive",
                "purpose": "remove one staged map folder and its checkpoints (never the vault or "
                           "the index: a map is in neither)",
                "body": {"path": "<book>/<chapter>"}},
            "GET /api/canvas/embedder": {
                "permission": "read",
                "purpose": "graph mode's seed embedder: graph.embedding_provider, the <collection>__graph "
                           "collection's fingerprint and freshness against the main collection's graph-lane "
                           "chunks (a verdict and why), and the embedders it can be built with"},
            "POST /api/canvas/file": {
                "permission": "mutating",
                "purpose": "WRITES INTO THE VAULT: save edits to one existing "
                           ".canvas. Refused (409) if the file changed since it "
                           "was loaded; merged onto the file on disk so only "
                           "node text/position, edge labels and added/deleted "
                           "text nodes and edges change; the old bytes are "
                           "backed up outside the vault (canvas.backup_dir) "
                           "first; written atomically",
                "body": {"path": "vault-relative .canvas path",
                         "base_sha256": "sha256 from GET /api/canvas/file",
                         "data": "{nodes, edges} as edited"}},
            "POST /api/canvas/reindex": {
                "permission": "mutating",
                "purpose": "re-index ONE canvas: queues a scoped ingest_canvas "
                           "into its own data/canvas_edit_*_chunks.jsonl + an "
                           "index_append (replace: true when it is indexed), which "
                           "removes its old chunks once the new ones are indexed "
                           "(a failed ingest changes nothing). will_replace: "
                           "what is indexed now and will go",
                "body": {"path": "vault-relative .canvas path"}},
            "POST /api/canvas/suggest_label": {
                "permission": "mutating",
                "purpose": "ask a language model (a providers: entry marked vision: true "
                           "also sees image nodes) for one edge's label, relation, tags, "
                           "alternatives, confidence and reason, from both endpoint nodes "
                           "of the posted canvas (file nodes read from the vault, "
                           "read-only; long ones summarised by the same model first), the "
                           "arrow, the canvas title, the groups and the neighbouring "
                           "labels. One call plus one per long node; may bill. Writes "
                           "nothing: the label reaches the file only on Save",
                "body": {"path": "vault-relative .canvas path (must exist)",
                         "edge_id": "an edge id in data.edges",
                         "data": "{nodes, edges} as the editor holds them (unsaved edits "
                                 "included)",
                         "provider": "providers: name or openai|anthropic|local? (default "
                                     "canvas.augment.provider, else generation.provider)",
                         "model": "model id? (default canvas.augment.model, else the "
                                  "backend's own)",
                         "guidance": "free text? appended to the prompt (<= 2000 chars)"}},
            "GET /api/canvas/suggest_options": {
                "permission": "read",
                "purpose": "the Graph tab's suggest-label picker: the default backend and "
                           "model, every providers: entry with its key status and vision "
                           "flag, the relation vocabulary, the long-node settings and "
                           "whether label #tags are indexed"},
            "GET /api/ocrstudio/engines": {
                "permission": "read",
                "purpose": "OCR Studio: each engine's availability and the "
                           "languages it actually has, plus the tab defaults"},
            "GET /api/ocrstudio/files": {
                "permission": "read",
                "purpose": "OCR Studio documents: imports (ocr_studio.upload_dir), "
                           "inbox PDFs/images, documents with studio state, and a "
                           "vault filename search; every row carries its state "
                           "(modified or not) and working page set",
                "query": {"q": "filename substring (>=2 chars)?"}},
            "GET /api/ocrstudio/doc": {
                "permission": "read",
                "purpose": "one document: page sizes, the scanner's per-page "
                           "verdict, per-page studio progress, its working page "
                           "set (in_set per page), indexed chunks",
                "query": {"path": "vault-relative PDF or image"}},
            "GET /api/ocrstudio/page": {
                "permission": "read",
                "purpose": "one page's regions, ops, status and assembled markdown",
                "query": {"path": "str", "page": "1-based int"}},
            "GET /api/ocrstudio/page.png": {
                "permission": "read",
                "purpose": "the page rendered with its clean-up ops and heal "
                           "mask (or `ops` JSON to preview unsaved ones; raw=1 "
                           "for none)",
                "query": {"path": "str", "page": "int", "dpi": "int?",
                          "ops": "json?", "raw": "0|1"}},
            "POST /api/ocrstudio/page": {
                "permission": "mutating",
                "purpose": "save one page's regions/ops/status/dpi (studio "
                           "state outside the vault)",
                "body": {"path": "str", "page": "int",
                         "data": "{regions, ops, status, dpi}"}},
            "POST /api/ocrstudio/mask": {
                "permission": "mutating",
                "purpose": "store or clear (png_b64=null) a page's healing mask",
                "body": {"path": "str", "page": "int", "png_b64": "str|null"}},
            "GET /api/ocrstudio/mask.png": {
                "permission": "read", "purpose": "a page's stored healing mask"},
            "POST /api/ocrstudio/propose": {
                "permission": "read",
                "purpose": "layout proposals for a page (pymupdf-layout, or "
                           "the Paddle sidecar's line boxes); saves nothing",
                "body": {"path": "str", "page": "int", "source": "layout|paddle",
                         "lang": "str?"}},
            "POST /api/ocrstudio/ocr": {
                "permission": "mutating",
                "purpose": "OCR one region with its own engine + language (no "
                           "fallback: a failing engine is the region's error) and "
                           "store the result; figure regions are saved as PNG "
                           "under pdf.figures_dir. May call the sidecar/VLM",
                "body": {"path": "str", "page": "int", "region": "region object"}},
            "POST /api/ocrstudio/ingest": {
                "permission": "mutating",
                "purpose": "chunk the document's done pages into its own "
                           "data/ocrstudio_*_chunks.jsonl and queue "
                           "ocrstudio_ingest + index_append. append is refused "
                           "for an already-indexed document; with replace the "
                           "append REMOVES the document's old chunks (every page) "
                           "from Chroma and every JSONL once the new ones are "
                           "indexed (confirm with the operator; will_replace names "
                           "them; a failed ingest changes nothing); dry_run reports only",
                "body": {"path": "str", "mode": "append|replace",
                         "pages": "done|all", "dry_run": "bool"}},
            "GET /api/ocrstudio/quality": {
                "permission": "read",
                "purpose": "character error rate per engine over the regions of "
                           "pages marked done (raw engine output vs kept text)"},
            "POST /api/ocrstudio/upload": {
                "permission": "mutating",
                "purpose": "import ONE PDF/image INTO the vault's "
                           "ocr_studio.upload_dir, whole (multipart 'file'); "
                           "'pages' (typed range) becomes its working page set, "
                           "pages keep their real numbers. Never overwrites, never "
                           "indexes; refused over ocr_studio.upload_max_mb (413)",
                "body": {"file": "multipart file", "pages": "range e.g. 12-18,30 (\"\" = all)"}},
            "POST /api/ocrstudio/remove": {
                "permission": "destructive",
                "purpose": "take ONE document out of the OCR queue (an import in "
                           "ocr_studio.upload_dir, or a PDF/image in webui.inbox_dir): MOVES "
                           "the vault file to <vault>/.trash (studio state stays, so moving "
                           "it back re-attaches its work); 409 while it is indexed",
                "body": {"path": "vault-relative path of an upload or inbox row "
                                 "(from /api/ocrstudio/files)"}},
            "POST /api/ocrstudio/pageset": {
                "permission": "mutating",
                "purpose": "set or clear a document's working pages (studio "
                           "state outside the vault); 409 when saved work would "
                           "fall outside. Page saves, masks and OCR outside the "
                           "set are refused; export and ingest use only the set",
                "body": {"path": "str", "pages": "range (\"\" = all pages)"}},
            "POST /api/ocrstudio/export": {
                "permission": "read",
                "purpose": "zip of the studio's markdown per document (real page "
                           "numbers as <!-- page N --> markers) + figure crops; "
                           "working pages only, writes nothing",
                "body": {"paths": "list[str]", "pages": "done|all"}},
            "GET /api/inbox": {
                "permission": "read",
                "purpose": "files currently staged in the upload inbox"},
            "GET /api/jobs": {"permission": "read",
                              "purpose": "all jobs newest-first with status"},
            "GET /api/jobs/{id}": {"permission": "read",
                                   "purpose": "one job's full record, plus elapsed_s, "
                                              "queue_position (1 = next), progress "
                                              "({done, total, line} of the CURRENT "
                                              "phase, read from the log), typical "
                                              "({median_s, runs} of this kind's past "
                                              "successful runs) and eta_s (null with "
                                              "no history or once past the usual time)"},
            "GET /api/jobs/{id}/log": {
                "permission": "read",
                "purpose": "a job's log: bytes from offset, or the last `tail` "
                           "lines; with `wait` it long-polls until the log grows "
                           "or the status changes. Carries the job record (with "
                           "progress and ETA) as `job`",
                "query": {"offset": "int (resume point from the last read)",
                          "tail": "int 0-500 (last N lines as a terminal shows "
                                  "them; returns offset = log size to resume from)",
                          "wait": "float 0-60 seconds (long poll; returns at once "
                                  "for a job that is no longer queued or running)"}},
            "POST /api/upload": {
                "permission": "mutating",
                "purpose": "save PDF(s) INTO the vault inbox (multipart 'files'). "
                           "Does not index — follow with /api/ingest_inbox. A file over "
                           "webui.upload_max_mb is refused (413; the files before it stay, "
                           "listed in `saved`). Form field subdir=_canvas stages .canvas files "
                           "in <inbox>/_canvas instead (anything else in that call is refused first)."},
            "POST /api/ingest_inbox": {
                "permission": "mutating",
                "purpose": "the sanctioned inbox lane: dup-check -> ingest -> "
                           "append (archives processed PDFs). Chains two jobs.",
                "body": {"force": "bool (past the 409 dup guard)",
                         "ocr_engine": "auto|tesseract|paddle|vlm|none?",
                         "chunking": "heading|fixed|document|none?",
                         "domain": "str? (stamped on the batch)",
                         "tags": "list[str]?",
                         "files": "list[str]? (restrict to these inbox PDFs; "
                                  "unset = whole inbox)",
                         "dest_dir": "str? vault-relative folder — files MOVE "
                                     "there BEFORE ingest (doc_ids carry the "
                                     "final path); unset = stay in inbox, "
                                     "archive to _ingested"}},
            "POST /api/ingest_custom": {
                "permission": "mutating",
                "purpose": "custom-jobs designer lane: per-group file-scoped "
                           "ingest (pdf/code/md kinds, each with its own "
                           "params) + an append per group. Same 409 dup guard "
                           "as the inbox lane.",
                "body": {"groups": "[{kind: pdf|code|md|nb, files: [names], "
                                   "chunking?, ocr_engine?, pages?, domain?, "
                                   "tags?, exts?, output?, dest_dir? "
                                   "(vault-relative; move-then-ingest)}]. "
                                   "nb = .ipynb/.py/.R/.Rmd via ingest_notebooks; "
                                   "domain/tags now stamp every kind, not just "
                                   "pdf.",
                         "force": "bool"}},
            "POST /api/inbox/delete": {
                "permission": "destructive",
                "purpose": "PERMANENTLY delete staged files from the inbox / "
                           "_converted folder on disk (no .trash; index untouched — "
                           "that's /api/documents/delete)",
                "body": {"names": "list[str] (plain filenames)",
                         "folder": "inbox|converted? (needed when both hold a name)"}},
            "GET /api/import/converted": {
                "permission": "read",
                "purpose": "list staged .md conversions in <inbox>/_converted"},
            "POST /api/import/fetch": {
                "permission": "mutating",
                "purpose": "queue fetch_web: pull http(s) URLs into _converted "
                           "as markdown (markitdown) or as a printed PDF of "
                           "the rendered page (headless Chromium — keeps "
                           "LaTeX/tables/code as the site shows them). "
                           "Nothing indexed.",
                "body": {"urls": "list[str]",
                         "backend": "auto|requests|crawl4ai|scrapling|crawlee",
                         "format": "md|pdf"}},
            "GET /api/import/file": {
                "permission": "read",
                "purpose": "serve one staged/inbox .md or .pdf for preview "
                           "(pdf shows page numbers -> pick OCR page ranges)",
                "query": {"name": "plain filename", "where": "converted|inbox"}},
            "GET /api/import/ocr_scan": {
                "permission": "read",
                "purpose": "inspect a staged PDF and report which pages appear "
                           "to need OCR before conversion or ingest",
                "query": {"name": "plain PDF filename",
                          "where": "converted|inbox",
                          "limit": "<=400 pages"}},
            "GET /api/browse": {
                "permission": "read",
                "purpose": "one level of the local filesystem, folders only "
                           "('' = drives) — powers the Settings path pickers"},
            "GET /api/vaults": {
                "permission": "read",
                "purpose": "vault registry: every vault ever "
                           "opened, with labels + which one is active"},
            "POST /api/vaults/switch": {
                "permission": "mutating",
                "purpose": "snapshot the current vault's settings, restore the "
                           "target's last-known ones (or scaffold a fresh "
                           "per-vault index trio for a new vault), persist to "
                           "config.yaml. Restart :8051 + :8052 after.",
                "body": {"path": "vault root folder", "label": "str?"}},
            "POST /api/vaults/forget": {
                "permission": "mutating",
                "purpose": "drop a non-active vault from the registry "
                           "(nothing on disk is touched)",
                "body": {"path": "registry entry"}},
            "POST /api/import/convert": {
                "permission": "mutating",
                "purpose": "queue convert_files: markitdown inbox files to .md "
                           "in _converted; optional PDF-page OCR",
                "body": {"files": "list[str]", "ocr_pages": '"1-4,9"?'}},
            "POST /api/import/promote": {
                "permission": "mutating",
                "purpose": "move _converted .md files into the inbox root so "
                           "the ingest lanes can pick them up",
                "body": {"names": "list[str]"}},
            "GET /api/releases": {
                "permission": "read",
                "purpose": "the version on disk, each part of the install "
                           "(console, query API, installed skills, packaged "
                           "bundle) as current | behind | missing | not "
                           "running | invalid with what to do, and the "
                           "release notes from CHANGELOG.md"},
            "GET /api/jobs/provenance": {
                "permission": "read",
                "purpose": "which command produced each chunk file, and which "
                           "files nothing records. A file under `unrecorded` "
                           "is NOT regenerable — the flags it was ingested "
                           "with are gone, so the JSONL is the only surviving "
                           "copy of that decision and must be treated as "
                           "primary data. `config_changed_since` warns that a "
                           "recorded command would no longer reproduce the "
                           "same chunks, because chunk sizes and the splitter "
                           "come from config.yaml rather than from argv."},
            "GET /api/settings": {
                "permission": "read",
                "purpose": "runtime info + the editable config surface (paths, "
                           "models, defaults) with current values, plus "
                           "`experimental`: the features that are built but "
                           "not part of the default workflow, each with its "
                           "config flag and whether it is on; each provider's "
                           "`models` list (the Settings model picker) and "
                           "`footer`: the Info tab's webui.footer_links"},
            "GET /api/pipeline-state": {
                "permission": "read",
                "purpose": "the config.yaml values (read fresh from disk) that "
                           "say which pipeline stages are on, for the Info "
                           "tab's diagrams: `values` per key, `unset` for keys "
                           "absent from the file, and the experimental "
                           "registry with each flag's state"},
            "POST /api/settings": {
                "permission": "mutating",
                "purpose": "persist whitelisted config values into config.yaml "
                           "(comment-preserving). NOTHING hot-applies — the "
                           "response says which services to restart. Changing "
                           "the embedding model needs a FULL RE-EMBED (ask "
                           "the operator).",
                "body": {"changes": "{dotted.key: value} from GET editable"}},
            "POST /api/providers/key": {
                "permission": "mutating",
                "purpose": "set or clear one api_key_env named by the provider "
                           "registry or the built-in provider catalog. Writes .env, "
                           "never returns the secret, and rejects declared "
                           "credential-prefix mismatches.",
                "body": {"env": "configured environment-variable name",
                         "value": "secret value, or blank to clear"}},
            "GET /api/providers/catalog": {
                "permission": "read",
                "purpose": "the built-in LM provider catalog with this install's state: "
                           "configured or not, key set or not (last four characters "
                           "only), its effort levels and docs link."},
            "POST /api/providers/models": {
                # mutating, not read: it sends a stored credential over the network, and an
                # agent must not do that unprompted. The key only ever goes to the base_url it
                # is saved for; an override that differs is a 400 unless the call is keyless.
                "permission": "mutating",
                "purpose": "a provider's live model list (GET {base_url}/models with "
                           "its key). Contacts the provider; writes nothing. The key is "
                           "sent only to the provider's saved base_url.",
                "body": {"id": "catalog or configured provider id",
                         "base_url": "optional override", "kind": "custom only",
                         "api_key_env": "custom only"}},
            "POST /api/providers/add": {
                "permission": "mutating",
                "purpose": "add a provider to config.yaml providers: (or set a "
                           "configured one's model and add the catalog fields it "
                           "lacks). Needs a :8051 restart.",
                "body": {"id": "provider id", "model": "a model id from the live list",
                         "base_url": "optional", "kind": "custom only",
                         "api_key_env": "custom only", "label": "custom only",
                         "api_key": "optional: the provider's key typed again, written to .env; "
                                    "required (else 400) to move a provider whose key is set "
                                    "to another base_url"}},
            "POST /api/providers/pin": {
                "permission": "mutating",
                "purpose": "add a model to providers.<id>.models, the list the Query "
                           "picker and Compare's Models offer. Needs a :8051 restart.",
                "body": {"id": "provider id", "model": "model id"}},
            "POST /api/rerank/check": {
                "permission": "read",
                "purpose": "preflight a cross-encoder id before switching to "
                           "it: is it reachable, is it already in the local "
                           "model cache, and is max_length within its context "
                           "limit. Downloads nothing. Call this before writing "
                           "retrieval.cross_encoder_model — an unreachable, "
                           "uncached model makes the next :8051 start fail.",
                "body": {"model": "cross-encoder id (default: the configured one)",
                         "max_length": "int? (default: the configured one)"}},
            "GET /api/engines": {
                "permission": "read",
                "purpose": "every engine per component (generation, reranker, "
                           "embeddings, sparse, ocr, fetch, chunking): the active "
                           "one, the setting it is written to, and each option's "
                           "`available`, `reason`, `swappable` (POST "
                           "/api/engines/set accepts it) and `switch`, the cheapest "
                           "way to use it (per_call | per_job | restart | build | "
                           "reembed). Fast probes only: no model load, no "
                           "internet; local OCR sidecars get short health checks"},
            "POST /api/engines/set": {
                "permission": "mutating",
                "purpose": "persistently switch one component's engine after its "
                           "preflight (reranker: local cache, then the hub with a "
                           "timeout, and the context limit; embeddings: only to an "
                           "already-built collection whose fingerprint matches the "
                           "configured embedder; sparse: the tantivy index exists; "
                           "ocr: the engine answers now). Writes through POST "
                           "/api/settings's validator; a refused switch writes "
                           "nothing. Never restarts anything: returns `written`, "
                           "`takes_effect`, `next_op` (the restart to run, or null) "
                           "and `warnings`",
                "body": {"component": "str (a GET /api/engines component with a setting)",
                         "engine": "str (one of its swappable options)",
                         "model": "str? (generation: the model id; reranker "
                                  "cross_encoder: the cross-encoder id)"}},
            "GET /api/fetch-engines": {
                "permission": "read",
                "purpose": "each web-fetch package (crawl4ai, scrapling, crawlee, "
                           "playwright, patchright, markitdown): installed version, "
                           "requirements.txt pin, status, post-install commands, and "
                           "the environment an update lands in (python, venv, "
                           "container + note). No internet: latest comes from check"},
            "POST /api/fetch-engines/{name}/check": {
                # runs uv/pip as a subprocess against PyPI: not a plain read
                "permission": "mutating",
                "purpose": "latest version on PyPI plus a DRY RUN of the upgrade "
                           "(uv or pip): `changes` lists every package it would move, "
                           "so an upgrade that drags numpy/torch is seen first. "
                           "Installs nothing; failures come back in `error`. Upgrade "
                           "with the engine_update job"},
            "GET /api/ocr/status": {
                "permission": "read",
                "purpose": "resolved Tesseract/VLM OCR capability, model "
                           "reachability, and active OCR configuration"},
            "POST /api/ocr/warm": {
                "permission": "mutating",
                "purpose": "send one tiny image request to the configured VLM "
                           "OCR endpoint so readiness can be verified before a "
                           "large ingest job; may allocate or bill the model"},
            "POST /api/service/restart": {
                "permission": "mutating",
                "purpose": "kill + relaunch the warm query API (:8051) so it "
                           "serves the current indexes. /health flips ready "
                           "after model/index loading. Native Windows and POSIX "
                           "hosts are supported; the container's supervised "
                           "entrypoint makes this work without restarting the "
                           "container. Returns the relaunch generation counter; "
                           "if the supervisor does not relaunch within 30s this "
                           "fails loudly instead of reporting a restart that "
                           "did not happen. "
                           "webui.auto_restart_rag=true does this automatically "
                           "after index-changing jobs."},
            "POST /api/service/restart-all": {
                "permission": "mutating",
                "purpose": "restart :8051 (as POST /api/service/restart), then "
                           "this console: it exits with code 75 and its "
                           "launcher (rag console, or the container's "
                           "docker-entrypoint.sh) relaunches it. Run it after a "
                           "vault switch or a setting marked ':8051 + :8052'. "
                           "Refuses, restarting nothing: 400 when no such "
                           "launcher started the console "
                           "(NOETRIX_CONSOLE_SUPERVISOR unset), or config.yaml "
                           "cannot be read or has an error under security:, "
                           "409 while a job "
                           "is queued or running or a restart-all is under way. "
                           "Then poll GET /api/service/console until boot_id "
                           "changes, and :8051 /health until ready. "
                           "console.restarting false: security.serve_only is on, "
                           "so the console closes and no new one comes."},
            "GET /api/service/console": {
                "permission": "read",
                "purpose": "this console process: boot_id (new on every "
                           "launch), pid, started, and supervisor — the "
                           "launcher that relaunches it, or null when "
                           "restart-all would refuse — and restart_aborted, "
                           "why the last restart-all left the console running "
                           "(a job queued meanwhile), else null."},
            "GET /api/service/log?lines=": {
                "permission": "read",
                "purpose": "tail the query API's startup log. This is how you "
                           "diagnose a :8051 that restarts but never reports "
                           "ready — the pipeline build error (bad model id, "
                           "undownloadable reranker, moved index path) is "
                           "here, and GET /health on :8051 carries the same "
                           "reason as {state: failed, error}."},
            "POST /api/jobs": {
                "permission": "mutating",
                "purpose": "queue a job. Kinds + params under `job_kinds` below.",
                "body": {"kind": "str", "params": "dict"}},
            "POST /api/jobs/preview": {
                "permission": "read",
                "purpose": "the exact command line POST /api/jobs would run for {kind, params}, "
                           "or its 400 refusal; queues nothing",
                "body": {"kind": "str", "params": "dict"}},
            "POST /api/jobs/{id}/retry": {
                "permission": "mutating",
                "purpose": "re-queue a failed/cancelled job (idempotent)"},
            "POST /api/jobs/{id}/cancel": {
                "permission": "mutating",
                "purpose": "terminate a running/queued job"},
            "POST /api/documents/retag": {
                "permission": "mutating",
                "purpose": "metadata-only: set domain and/or course and/or "
                           "add/remove tags on whole documents. doc_ids + "
                           "embeddings UNCHANGED; queues one BM25 rebuild. Refused "
                           "(409) while an index-writing job is queued or running.",
                "body": {"source_files": "list[str] (from /api/documents)",
                         "domain": "str?",
                         "course": "str? (sets course_name+course_code)",
                         "add_tags": "list[str]?",
                         "remove_tags": "list[str]?", "rebuild": "bool"}},
            "POST /api/documents/delete": {
                "permission": "destructive",
                "purpose": "remove documents from the INDEX (paged Chroma delete + "
                           "JSONL row removal + queued rebuild). Vault files are "
                           "NEVER touched. Confirm the exact source_files first.",
                "body": {"source_files": "list[str]", "rebuild": "bool"}},
            "GET /api/versions/status": {
                "permission": "read",
                "purpose": "document versioning: its settings (enabled, keep_history, scopes, keep_scans, "
                           "scan_every_min, max_embed_chunks, carry_labels), the newest scan (last_scan: file, "
                           "created, label, scope, indexed_only, counts, by_folder), every saved scan and the "
                           "staged knowledge maps whose PDF changed (maps_outdated). Works when off "
                           "(enabled false); every other versions call then refuses naming versioning.enabled"},
            "POST /api/versions/scan": {
                "permission": "mutating",
                "purpose": "queue a versions_scan job: every vault file in scope gets a state against the "
                           "index and the records (unchanged | modified | unknown | new | missing | moved) "
                           "in a saved snapshot. Reads the vault, writes only its snapshot",
                "body": {"scope": "all | monitored (versioning.scopes) | a vault-relative folder",
                         "indexed_only": "bool (leave new files out)", "label": "str?"}},
            "GET /api/versions/changes": {
                "permission": "read",
                "purpose": "one snapshot's rows: source_file, path, state, current and indexed size/mtime, "
                           "basis, touched_since_ingest, moved_to, lane, chunks, keep_history, history, "
                           "updatable and why_not",
                "query": {"scan": "latest | a snapshot file", "state": "changed (all but unchanged) | a state",
                          "path": "folder prefix"}},
            "GET /api/versions/compare": {
                "permission": "read",
                "purpose": "the files whose state, size or mtime differ between two snapshots",
                "query": {"a": "snapshot file | latest", "b": "snapshot file | latest"}},
            "POST /api/versions/adopt": {
                "permission": "mutating",
                "purpose": "queue a versions_adopt job: unknown documents (indexed, no record) get a record "
                           "of their current bytes, verified when a re-parse equals the indexed (id, text) "
                           "rows (md, canvas, code, notebooks; never pdf), else adopted (unverified)",
                "body": {"source_files": "list[str]", "all_unknown": "bool (instead of source_files)",
                         "verify": "bool (default true)"}},
            "POST /api/versions/plan": {
                "permission": "read",
                "purpose": "what an update would do, per document: keep / meta_only / reembed / new / "
                           "vanished chunk counts, label_changes and why_not (pdf, new, missing, moved, "
                           "unknown without allow_unknown); totals, embeds, over_cap. Loads no model",
                "body": {"source_files": "list[str]", "all_modified": "bool (instead of source_files)",
                         "allow_unknown": "bool"}},
            "POST /api/versions/update": {
                "permission": "mutating",
                "purpose": "queue a versions_update job: re-embeds only the chunks whose text changed, "
                           "keeps each document's previous version (history), drops the old text from every "
                           "other collection and the HyPE sidecar, rewrites the chunk JSONLs (with .bak) and "
                           "rebuilds BM25 once. Refused past versioning.max_embed_chunks without "
                           "confirm_embeds; index-changing (restarts :8051 like index_append). Run plan first",
                "body": {"source_files": "list[str]", "all_modified": "bool", "allow_unknown": "bool",
                         "confirm_embeds": "bool"}},
            "POST /api/versions/keep": {
                "permission": "destructive",
                "purpose": "set documents' own history depth (null = versioning.keep_history) and prune "
                           "their saved versions beyond it at once. Returns {ok, updated, pruned}",
                "body": {"source_files": "list[str]", "keep": "int >= 0 | null"}},
            "GET /api/versions/history": {
                "permission": "read",
                "purpose": "one document's saved previous versions: n, sha256, size, mtime, indexed_at, "
                           "replaced_at, chunks",
                "query": {"source_file": "str"}},
            "GET /api/versions/history/version": {
                "permission": "read",
                "purpose": "the chunks (id, text, metadata) of one saved version",
                "query": {"source_file": "str", "n": "int"}},
            "GET /api/eval/progress": {
                "permission": "read",
                "purpose": "eval review-queue progress: per suite {quota, total, "
                           "draft, verified, edited, rejected}, plus a `totals` "
                           "row summing the suites"},
            "GET /api/eval/questions": {
                "permission": "read",
                "purpose": "the eval question review queue, one row per question "
                           "with its status and the validator's error/warning "
                           "counts (empty filter = no filter)",
                "query": {"suite": "str?",
                          "status": "draft|verified|edited|rejected?",
                          "split": "dev|test?"}},
            "GET /api/eval/questions/{qid}": {
                "permission": "read",
                "purpose": "one eval question as stored, plus its gold chunk "
                           "texts and validator findings from the review cache "
                           "(empty lists when the cache does not cover it)"},
            "POST /api/eval/questions/{qid}": {
                "permission": "mutating",
                "purpose": "verify, reject or edit one eval question: sets "
                           "provenance.status + reviewed_at and rewrites its "
                           "sets file atomically. An invalid edit is a 400 "
                           "carrying the schema error and writes nothing; an "
                           "edit may not change id, suite or split.",
                "body": {"action": "verify|reject|edit",
                         "record": "dict (edit only: the whole replacement "
                                   "record)"}},
        },
        "job_kinds": {
            "ingest_pdfs": {
                "permission": "mutating",
                "params": {"include_path": "substr", "exclude_path": "substr",
                           "include_files": "list[str] (exact filenames)",
                           "output": "data/*.jsonl", "max_pages": "int",
                           "pages": '"1-50,60,70-80" (1-based subset)',
                           "ocr_engine": "auto|tesseract|paddle|vlm|none",
                           "chunking": "heading|fixed|document|none (how "
                                       "oversized sections split; fixed = "
                                       "sliding window for OCR walls, document "
                                       "= element-aware [code/tables/lists "
                                       "never cut], none = no splitting)",
                           "only_books": "bool", "skip_books": "bool",
                           "no_images": "bool", "force_domain": "str",
                           "force_tags": "csv or list"},
                "note": "ocr_engine=vlm needs the DeepSeek-OCR server on :8100 up "
                        "(that's 'rag ocr'). VLM is ~12s/page on one GPU."},
            "ingest_notebooks": {
                "permission": "mutating",
                "params": {"output": "data/*.jsonl", "no_outputs": "bool",
                           "save_figures": "bool", "exts": ".ipynb,.py,...",
                           "include_path": "substr (file-scoped custom jobs)",
                           "include_files": "list[str] (exact filenames)",
                           "force_domain": "str", "force_tags": "csv or list"},
                "note": "owns .ipynb + .py + .R + .Rmd — it has the Python "
                        "ast/`# %%` cell splitter, which raw code ingestion "
                        "lacks (that is WHY .py/.R live here, not in "
                        "ingest_code). File-scopable since session 15."},
            "ingest_code": {
                "permission": "mutating",
                "params": {"output": "data/*.jsonl", "include_path": "substr",
                           "exclude_path": "substr",
                           "include_files": "list[str] (exact filenames)",
                           "exts": ".js,.ts,.sql,...",
                           "force_domain": "str", "force_tags": "csv or list"},
                "note": "every language ingest_notebooks doesn't cover "
                        "(.js/.ts/.sql/.go/.java/.c/.cpp/.rs/… — NOT "
                        ".py/.R/.ipynb/.Rmd); agent-project roots need an "
                        "include_path to be scoped in"},
            "ingest_canvas": {
                "permission": "mutating",
                "params": {"output": "data/*.jsonl", "include_path": "substr",
                           "max_chunk_size": "int? (split oversized node "
                                             "bodies; omit = no splitting)",
                           "chunking": "heading|fixed|document|none",
                           "context_depth": "0|1|2 (how much of a NEIGHBOUR is "
                                            "inlined; >0 duplicates text and "
                                            "inflates the index)",
                           "force_domain": "str", "force_tags": "csv or list"},
                "note": ".canvas files only — one chunk per text node, with "
                        "that node's edges flattened into the chunk as a "
                        "Connections footer plus aligned edge metadata. "
                        "GET /api/canvas/folders lists where canvases live; "
                        "POST /api/canvas/preview dry-runs the loader without "
                        "indexing anything"},
            "ingest_md": {
                "permission": "mutating",
                "params": {"include_path": "substr (REQUIRED)",
                           "output": "data/*.jsonl (REQUIRED, never chunks.jsonl)",
                           "chunking": "heading|fixed|document|none",
                           "force_domain": "str", "force_tags": "csv or list"},
                "note": "SCOPED markdown parse (inbox md lane); guarded so the "
                        "vault-wide chunks.jsonl can never be clobbered"},
            "fetch_web": {
                "permission": "mutating",
                "params": {"urls": "list[str] (http/https only)",
                           "backend": "auto|requests|crawl4ai|scrapling|crawlee",
                           "format": "md|pdf (pdf = Chromium page print)"},
                "note": "writes .md/.pdf to <inbox>/_converted; indexes nothing"},
            "convert_files": {
                "permission": "mutating",
                "params": {"files": "list[str] (inbox filenames)",
                           "ocr_pages": '"1-4,9"? (Tesseract, PDFs only)'},
                "note": "markitdown any-file -> .md into <inbox>/_converted"},
            "ocrstudio_ingest": {
                "permission": "mutating",
                "params": {"doc": "vault-relative PDF/image path",
                           "output": "data/ocrstudio_*_chunks.jsonl (only)",
                           "pages": "done|all"},
                "note": "OCR Studio pages -> PDF-lane chunks in the document's "
                        "own file. Queue it through POST /api/ocrstudio/ingest, "
                        "which owns the append/replace guards"},
            "index_append": {"permission": "mutating",
                             "params": {"file": "data/<name>_chunks.jsonl",
                                        "replace": "bool (default false): the file is the WHOLE "
                                                   "of every document it holds, so their other "
                                                   "chunks are removed everywhere once its own "
                                                   "are indexed"},
                             "note": "idempotent upsert; also rebuilds sparse. With "
                                     "replace: true it is destructive: name the documents "
                                     "and their chunk counts to the operator first"},
            "index_rebuild": {"permission": "destructive", "params": {},
                              "note": "DELETES the dense collection and rebuilds "
                                      "both indexes from chunks.jsonl ALONE — "
                                      "every appended lane (pdf / notebook / "
                                      "code / canvas / inbox files) drops out "
                                      "until its JSONL is re-appended, a fresh "
                                      "re-embed each. Heavy; disaster recovery "
                                      "or an embedding-model change only"},
            "rebuild_bm25": {"permission": "mutating", "params": {},
                             "note": "sync sparse after ingest/delete/retag"},
            "route_pointers": {"permission": "mutating", "params": {},
                               "note": "rebuilds retrieval.route.pointers_file, the map from each "
                                       "generated chunk to the primary pages it cites, which "
                                       "generated_mode: route reads. Reads the chunk JSONLs and the "
                                       "vault; never writes a store. Run after an ingest that adds "
                                       "or changes generated content, then restart :8051"},
            "engine_update": {"permission": "mutating",
                              "params": {"name": "crawl4ai|scrapling|crawlee|playwright|"
                                                 "patchright|markitdown"},
                              "note": "upgrades one fetch package in the console's own "
                                      "Python (uv or pip), then its browser installs. Can "
                                      "move transitive packages: run POST "
                                      "/api/fetch-engines/{name}/check first. Refused in "
                                      "a container: bump the pin in requirements.txt "
                                      "and rebuild the image"},
            "build_tantivy": {"permission": "mutating", "params": {},
                              "note": "EXPERIMENTAL: build the tantivy index beside "
                                      "the BM25 pickle (needs the optional tantivy "
                                      "package). Run before setting "
                                      "retrieval.sparse_backend: tantivy, then restart "
                                      ":8051; while that is set, rebuild_bm25 and "
                                      "appends rebuild it too"},
            "build_hype": {"permission": "mutating",
                           "params": {"include_path": "substr",
                                      "file_types": "csv", "questions": "int",
                                      "max_chunks": "int", "dry_run": "bool"},
                           "note": "ONE LLM call per chunk — always scope + "
                                   "--dry-run first"},
            "recalibrate": {"permission": "mutating",
                            "params": {"dry_run": "bool"},
                            "note": "metadata-only course recalibration"},
            "graph_embed": {"permission": "mutating",
                            "params": {"limit": "int? (smoke run: left 'building', never served)"},
                            "note": "drops and rebuilds <paths.collection_name>__graph from scratch: the graph.file_type "
                                    "chunks of the main collection embedded by graph.embedding_provider (refused while that "
                                    "is null or names the main embedder). Never writes the main collection or a chunk file. "
                                    "POST /api/canvas/reindex queues it after its append when the key is set. Restart :8051 afterwards"},
            "map": {"permission": "mutating",
                    "params": {"pdf": "str (required; absolute, or relative to parser.vault_path)",
                               "chapter": "str? (outline title)",
                               "pages": "a-b? (exactly one of chapter / pages)",
                               "template": "str?", "title": "str? (short book title for the folder and canvas name)",
                               "dry_run": "bool"},
                    "note": "Builds a knowledge map into the staging folder (knowledge_map.staging_dir); "
                            "never writes the vault or the index. The Graph tab shows it read-only "
                            "(GET /api/km/maps); placing the canvas in the vault and ingesting it stay manual"},
            "versions_scan": {"permission": "mutating",
                              "params": {"scope": "all | monitored | vault-relative folder",
                                         "indexed_only": "bool", "label": "str?"},
                              "note": "document versioning (versioning.enabled): snapshot every file's state; "
                                      "POST /api/versions/scan queues it"},
            "versions_adopt": {"permission": "mutating",
                               "params": {"source_files": "list[str] (no commas)", "all_unknown": "bool",
                                          "verify": "bool (default true)"},
                               "note": "records unknown documents' current bytes (verified or adopted); "
                                       "POST /api/versions/adopt queues it"},
            "versions_update": {"permission": "mutating",
                                "params": {"source_files": "list[str] (no commas)", "all_modified": "bool",
                                           "allow_unknown": "bool", "confirm_embeds": "bool"},
                                "note": "chunk-level update keeping previous versions; index-changing, so "
                                        "it restarts :8051 like index_append. POST /api/versions/plan first"},
        },
        "restart_after_index_change": "python -m uvicorn serve_api:app --host "
                                      "127.0.0.1 --port 8051",
    }
