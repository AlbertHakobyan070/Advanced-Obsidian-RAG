"""Staged knowledge maps as walkable graphs (GraphExpander.walk_maps).

A map stays where the `map` job wrote it (knowledge_map.staging_dir, outside the vault and
the index). This module only reads map.json: its nodes, and the edges a walk follows.
Structural edges (part-of a section or chapter hub) are left out, or every walk would run
through the hubs into the whole chapter. Evidence never comes from here: GraphExpander
bridges each reached node to the PDF's own indexed page chunks.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

from src.utils.logger import get_logger

log = get_logger(__name__)

KM_PREFIX = "km:"


class UnknownMapNodeError(ValueError):
    """A 'km:<map>#<node>' seed id that names no node of a loaded map: the caller's
    mistake. A ValueError, so a route that answers a bad request's ValueError with a 400
    keeps doing so; its own class, so a route can tell it from every other ValueError."""


@dataclass
class StagedMap:
    rel: str                                 # "<book>/<chapter>" under the staging folder
    title: str
    source_file: str                         # vault-relative path of the mapped PDF
    nodes: dict[str, dict]                   # id -> map.json node (hubs included)
    edges: list[dict]                        # non-structural edges only
    stamp: tuple[int, int]                   # map.json (mtime_ns, size): the vector cache key
    adj: dict[str, list[tuple[str, str, str]]] = field(default_factory=dict)

    def __post_init__(self):
        # (neighbour, edge type, direction as seen from this node), in map.json order.
        for e in self.edges:
            s, t = e["source"], e["target"]
            if s in self.nodes and t in self.nodes:
                self.adj.setdefault(s, []).append((t, e["type"], "->"))
                self.adj.setdefault(t, []).append((s, e["type"], "<-"))


def load_maps(staging: Path, skipped: list[dict] | None = None) -> list[StagedMap]:
    """Every finished map under `staging` (the folders staged.list_maps lists), by path.

    A map.json that cannot be read or is malformed (gone since the glob, not JSON, a node
    without an id, a quote page that is not a number, ...) is left out: a warning names
    the file and the reason, and {map, reason} goes on `skipped` for the walk to report.
    Every walk reads every map, before its seeds are looked at, so one bad file raising
    here would take the other maps, and the canvas walk beside them, down with it.
    node_pages runs on each node, so a bad page is refused here rather than mid-walk."""
    staging = Path(staging)
    if not staging.is_dir():
        return []
    out = []
    for f in sorted(staging.glob("*/*/map.json")):
        rel = f.parent.relative_to(staging).as_posix()
        try:
            st = f.stat()
            m = json.loads(f.read_text(encoding="utf-8"))
            src = m.get("source") or {}
            sm = StagedMap(
                rel=rel,
                title=str(src.get("title") or f.parent.parent.name),
                source_file=str(src.get("file") or ""),
                nodes={n["id"]: n for n in m.get("nodes", [])},
                edges=[e for e in m.get("edges", []) if e.get("status") != "structural"],
                stamp=(st.st_mtime_ns, st.st_size))
            for n in sm.nodes.values():
                node_pages(n)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            # ValueError covers JSONDecodeError and UnicodeDecodeError; KeyError, TypeError
            # and AttributeError are the shapes map.json can be wrong in (a node or edge
            # without its keys, or not an object at all).
            reason = f"{type(e).__name__}: {e}"
            log.warning("knowledge map %s skipped, the walk goes on without it: %s", f, reason)
            if skipped is not None:
                skipped.append({"map": rel, "reason": reason})
            continue
        out.append(sm)
    return out


def node_id(m: StagedMap, nid: str) -> str:
    return f"{KM_PREFIX}{m.rel}#{nid}"


def parse_node_id(s: str) -> tuple[str, str] | None:
    """'km:<book>/<chapter>#<node>' -> (rel, node); None for any other id (a chunk's)."""
    if not str(s).startswith(KM_PREFIX) or "#" not in s:
        return None
    rel, _, nid = str(s)[len(KM_PREFIX):].partition("#")
    return (rel, nid) if rel and nid else None


def node_pages(node: dict) -> list[int]:
    """The PDF pages a node rests on: its quotes' pages in quote order (each quote was
    located verbatim on them), else its source_pages ranges."""
    pages = [p for q in node.get("quotes") or [] for p in q.get("pages") or []]
    if not pages:
        pages = [p for a, b in node.get("source_pages") or [] for p in range(int(a), int(b) + 1)]
    return list(dict.fromkeys(int(p) for p in pages))


def seed_text(node: dict) -> str:
    """What a node is embedded as for seeding: its title and summary."""
    return f"{node.get('title') or ''}\n{node.get('summary') or ''}".strip()
