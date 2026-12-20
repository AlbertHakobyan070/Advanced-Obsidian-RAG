"""Staged knowledge maps, read by the console: list them, open one, remove one, and find
the vault file a fetched PDF duplicates.

A map lives in `<staging>/<book-slug>/<chapter-slug>/` (run.py). Paths given to these
functions are that two-part folder, relative to staging; anything else is refused.
Nothing here writes the vault or the index.
"""
import hashlib
import json
import os
import shutil
from pathlib import Path

from src.utils.logger import get_logger

from .graph import slug

log = get_logger(__name__)


def folder_for(title: str, first: int, last: int) -> str:
    """The folder a `--pages first-last --title title` run writes (run.py: slug(book)/slug(chapter))."""
    return f"{slug(title)}/{slug(f'Pages {first}-{last}')}"


def _iso(ts: str | None) -> str | None:
    """run.json's started_utc '20261209T051556123456Z' -> '2026-12-09T05:15:56Z'."""
    if not ts or len(ts) < 15:
        return None
    return f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]}T{ts[9:11]}:{ts[11:13]}:{ts[13:15]}Z"


def _summary(staging: Path, d: Path) -> dict:
    m = json.loads((d / "map.json").read_text(encoding="utf-8"))
    run = {}
    if (d / "run.json").is_file():
        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
    src, chap = m.get("source") or {}, m.get("chapter") or {}
    title, chapter = src.get("title") or d.parent.name, chap.get("title") or d.name
    return {
        "path": d.relative_to(staging).as_posix(),
        "title": title, "chapter": chapter, "label": f"{title} · {chapter}",
        "source_file": src.get("file"), "sha256": src.get("sha256"), "pages": src.get("pages"),
        "nodes": sum(1 for n in m.get("nodes", []) if n.get("kind") != "hub"),
        "edges": sum(1 for e in m.get("edges", []) if e.get("status") != "structural"),
        "canvas": m.get("canvas"),
        "created": _iso(run.get("started_utc")),
        "gate_ratio": (run.get("gate") or {}).get("ratio"),
        "template": chap.get("template"),
    }


def list_maps(staging: Path, skipped: list[dict] | None = None) -> list[dict]:
    """Every finished map (a folder with map.json), newest first. One whose map.json or run.json
    cannot be read is left out: logged, and {map, reason} goes on `skipped`, as in walk.load_maps."""
    staging = Path(staging)
    if not staging.is_dir():
        return []
    out = []
    for f in sorted(staging.glob("*/*/map.json")):
        try:
            out.append(_summary(staging, f.parent))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            reason = f"{type(e).__name__}: {e}"
            log.warning("knowledge map %s left out of the list: %s", f.parent, reason)
            if skipped is not None:
                skipped.append({"map": f.parent.relative_to(staging).as_posix(), "reason": reason})
    return sorted(out, key=lambda s: (s["created"] or "", s["path"]), reverse=True)


def mapped(staging: Path, sha256: str) -> list[dict]:
    """The finished maps of these exact bytes (any page range)."""
    return [s for s in list_maps(staging) if s["sha256"] == sha256]


def map_dir(staging: Path, rel: str, *, finished: bool = True) -> Path:
    """The map folder `rel` (`<book>/<chapter>`) under staging. ValueError for any other
    shape or a path that leaves staging; FileNotFoundError when there is no map there
    (finished=False also accepts a failed run's folder: runs/ or .work/ only)."""
    parts = str(rel or "").replace("\\", "/").strip("/").split("/")
    if len(parts) != 2 or any(p in ("", ".", "..") or ":" in p for p in parts):
        raise ValueError(f"not a map path (expected <book>/<chapter>): {rel!r}")
    root = Path(staging).resolve()
    d = (root / parts[0] / parts[1]).resolve()
    if d.parent.parent != root:
        raise ValueError(f"map path leaves the knowledge-map folder: {rel!r}")
    marks = ("map.json",) if finished else ("map.json", "runs", ".work")
    if not d.is_dir() or not any((d / m).exists() for m in marks):
        raise FileNotFoundError(f"no knowledge map at {rel}")
    return d


def read_canvas(staging: Path, rel: str) -> tuple[dict, dict]:
    """(the map's JSON Canvas, its summary)."""
    d = map_dir(staging, rel)
    s = _summary(Path(staging).resolve(), d)
    canvas = d / str(s["canvas"] or "")
    if not s["canvas"] or canvas.parent != d or not canvas.is_file():
        raise FileNotFoundError(f"the map at {rel} has no canvas file")
    return json.loads(canvas.read_text(encoding="utf-8")), s


def remove_map(staging: Path, rel: str) -> None:
    """Delete one map folder (its checkpoints too, so a new run starts fresh), and its
    book folder once that is empty."""
    d = map_dir(staging, rel, finished=False)
    shutil.rmtree(d)
    if not any(d.parent.iterdir()):
        d.parent.rmdir()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_twin(pdf: Path, vault: Path, *, skip_dirs: set[str], exclude: list[Path]) -> Path | None:
    """A PDF inside `vault` with exactly the bytes of `pdf` (never `pdf` itself), or None.
    Folders named in skip_dirs and the trees in `exclude` (the inbox) are not searched.
    Sizes are compared first, so only same-size files are hashed."""
    pdf = Path(pdf).resolve()
    size, want = pdf.stat().st_size, None
    skip = {s.casefold() for s in skip_dirs}
    ex = [Path(e).resolve() for e in exclude]
    hits = []
    for root, dirs, files in os.walk(vault):
        r = Path(root).resolve()
        dirs[:] = sorted(d for d in dirs
                         if d.casefold() not in skip and (r / d).resolve() not in ex)
        for name in sorted(files):
            if not name.casefold().endswith(".pdf"):
                continue
            p = r / name
            try:
                if p == pdf or p.stat().st_size != size:
                    continue
            except OSError:
                continue
            want = want or sha256_of(pdf)
            if sha256_of(p) == want:
                hits.append(p)
    return hits[0] if hits else None
