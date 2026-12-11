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

KM_PREFIX = "km:"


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


def load_maps(staging: Path) -> list[StagedMap]:
    """Every finished map under `staging` (the folders staged.list_maps lists), by path."""
    staging = Path(staging)
    if not staging.is_dir():
        return []
    out = []
    for f in sorted(staging.glob("*/*/map.json")):
        st = f.stat()
        m = json.loads(f.read_text(encoding="utf-8"))
        src = m.get("source") or {}
        out.append(StagedMap(
            rel=f.parent.relative_to(staging).as_posix(),
            title=str(src.get("title") or f.parent.parent.name),
            source_file=str(src.get("file") or ""),
            nodes={n["id"]: n for n in m.get("nodes", [])},
            edges=[e for e in m.get("edges", []) if e.get("status") != "structural"],
            stamp=(st.st_mtime_ns, st.st_size)))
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
