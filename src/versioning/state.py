"""The versioning record: settings, the norm key, state.json under its lock, history files.

<data dir>/versions/ (the active vault's paths.chunks_file folder):
  state.json             {"version": 1, "files": {<norm key>: record}}, written atomically
  state.json.lock        O_EXCL, held while a writer reads, edits and writes state.json
  history/<sha1(key)[:16]>/<n>.jsonl, meta.json   a document's previous versions
A record whose basis is None only carries a document's own keep_history (set_keep on a
document with no record yet), or the history an interrupted update of an unknown document
saved: every reader treats it as "no record". A record's pending_n names the history version
an update saved in its step 1, until its step 7 writes the record without it: the re-run of an
interrupted update reads it, and neither saves that version again nor loses it.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

STATE_VERSION = 1
DEFAULTS = {"enabled": False, "keep_history": 1, "scopes": [], "keep_scans": 30,
            "scan_every_min": None, "max_embed_chunks": 2000, "carry_labels": True}
LOCK_TRIES, LOCK_WAIT_S = 100, 0.1          # ~10 s, then the lock is named as stale


class VersioningError(RuntimeError):
    """A versions operation cannot run as asked; the message names why and the fix."""


class VersioningDisabled(VersioningError):
    """versioning.enabled is off."""


def settings(cfg) -> dict:
    """The versioning block with the spec's defaults, each value checked: a bad one raises
    VersioningError naming its key."""
    out = {k: cfg.get(f"versioning.{k}", v) for k, v in DEFAULTS.items()}

    def bad(key, want):
        raise VersioningError(f"versioning.{key} must be {want}, got {out[key]!r} (config.yaml)")

    for k in ("enabled", "carry_labels"):
        if not isinstance(out[k], bool):
            bad(k, "true or false")
    for k, lo in (("keep_history", 0), ("keep_scans", 1), ("max_embed_chunks", 1)):
        if isinstance(out[k], bool) or not isinstance(out[k], int) or out[k] < lo:
            bad(k, f"a whole number >= {lo}")
    every = out["scan_every_min"]
    if every is not None and (isinstance(every, bool) or not isinstance(every, (int, float)) or every <= 0):
        bad("scan_every_min", "null or a number of minutes > 0")
    if not isinstance(out["scopes"], list) or not all(isinstance(s, str) for s in out["scopes"]):
        bad("scopes", "a list of vault-relative folders")
    return out


def require_enabled(cfg) -> dict:
    s = settings(cfg)
    if not s["enabled"]:
        raise VersioningDisabled("versioning.enabled is false: document versioning is off. Turn it on "
                                 "(Settings, or versioning.enabled: true in config.yaml), then retry")
    return s


def norm_key(sf) -> str:
    """One file however a loader spelled it: NFC, '\\' -> '/', no leading '/', lower-cased.

    lower(), not casefold(): casefold also folds ß to ss and the Armenian ligature և to եւ, so
    Straße.md and Strasse.md, distinct files on NTFS and on every case-sensitive disk, shared one
    key, one record and one history. A name whose casefold() and lower() differ (ß, և, a final
    ς, the ﬁ ligatures...) therefore has a new key: a record written under its old key is no
    longer found (the scan skips it; it stays in state.json, and its history folder, named by
    the old key, with it), and the document reads unknown until it is adopted or updated. Every
    other name keeps the key it had, so its record, history folder and snapshot rows match."""
    return unicodedata.normalize("NFC", str(sf)).replace("\\", "/").lstrip("/").lower()


def iso(ns: int | None = None) -> str:
    """UTC ISO seconds from epoch nanoseconds (now when omitted)."""
    return datetime.fromtimestamp((time.time_ns() if ns is None else ns) / 1e9,
                                  timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso_or_none(ns) -> str | None:
    return None if ns is None else iso(ns)


def versions_dir(cfg) -> Path:
    return cfg.path("paths.chunks_file").parent / "versions"


def _atomic_write(path: Path, data: bytes) -> None:
    from src.ocr_studio.pages import atomic_write      # temp + replace, retried while Windows holds it
    atomic_write(path, data)


def load_state(cfg) -> dict:
    p = versions_dir(cfg) / "state.json"
    if not p.exists():
        return {"version": STATE_VERSION, "files": {}}
    try:
        st = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise VersioningError(f"{p} is not readable JSON ({e}): restore it or delete it (every "
                              f"document then reads as unknown until it is adopted or updated)") from e
    if not isinstance(st, dict) or st.get("version") != STATE_VERSION or not isinstance(st.get("files"), dict):
        raise VersioningError(f"{p} is not a version-{STATE_VERSION} versioning record")
    return st


def recorded(rec) -> bool:
    """A real record (not a keep-only stub)."""
    return bool(rec) and rec.get("basis") is not None


@contextlib.contextmanager
def locked_state(cfg):
    """Yield state.json's content under its lock; written back atomically when the block ends
    without an exception (an exception writes nothing and propagates)."""
    d = versions_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    lock = d / "state.json.lock"
    for _ in range(LOCK_TRIES):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            time.sleep(LOCK_WAIT_S)
    else:
        raise VersioningError(f"{lock} is held by another writer (waited {LOCK_TRIES * LOCK_WAIT_S:.0f} s). "
                              f"If no versions job is running, delete that file and retry")
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        st = load_state(cfg)
        yield st
        _atomic_write(d / "state.json", json.dumps(st, ensure_ascii=False, indent=1).encode("utf-8"))
    finally:
        lock.unlink(missing_ok=True)


# ---- history -------------------------------------------------------------------------

def history_dir(cfg, key: str) -> Path:
    return versions_dir(cfg) / "history" / hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def keep_of(rec: dict | None, default: int) -> int:
    k = (rec or {}).get("keep_history")
    return default if k is None else k


def write_meta(cfg, key: str, rec: dict) -> list[str]:
    """Write the document's meta.json; with no version left, delete it and the folder. The folder
    goes only when nothing else is in it: a file no version lists (a version an interrupted
    update wrote before its entry was recorded, a temp file) stays, and its path is returned for
    the caller to report. rmdir() on such a folder raised, and failed every later update and
    keep of the document."""
    d = history_dir(cfg, key)
    if rec.get("history"):
        _atomic_write(d / "meta.json", json.dumps({"source_file": rec["source_file"], "versions": rec["history"]},
                                                  ensure_ascii=False, indent=1).encode("utf-8"))
        return []
    if not d.is_dir():
        return []
    (d / "meta.json").unlink(missing_ok=True)
    left = sorted(str(p) for p in d.iterdir())
    if not left:
        d.rmdir()
    return left


def prune(cfg, key: str, rec: dict, keep: int) -> tuple[int, list[str]]:
    """Keep the newest `keep` versions of rec["history"]; delete the others' files. Returns how
    many went, and the files left in a folder that has no version (write_meta)."""
    hist = sorted(rec.get("history") or [], key=lambda h: h["n"])
    drop = hist[:-keep] if keep else hist
    d = history_dir(cfg, key)
    for h in drop:
        (d / f"{h['n']}.jsonl").unlink(missing_ok=True)
    rec["history"] = hist[len(drop):]
    return len(drop), write_meta(cfg, key, rec)
