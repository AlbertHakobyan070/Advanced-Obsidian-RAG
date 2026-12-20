"""
fingerprint.py — what a run actually measured.

A run record that only says "nDCG 0.71" can be neither compared nor explained:
was the working tree dirty, did the config change, was the index rebuilt in
between? These helpers capture exactly the inputs that move a retrieval number
— git state, the effective config, the index (collection count, BM25 sidecar,
embedding and reranker models, chunk-file names/sizes/mtimes, the loaded route
pointer sidecar) — as small
values two runs can be diffed on. Nothing is guessed: when git or the index
cannot be read these RAISE, because a run stamped with an invented sha is worse
than no run at all.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from src.embeddings.registry import resolve_embedding_spec


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=str(repo), capture_output=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {repo} (exit {r.returncode}): "
                           f"{r.stderr.strip() or 'no output'}")
    return r.stdout


def git_state(repo: Path) -> dict:
    """{"sha": HEAD commit, "dirty": bool} for the checkout at `repo`. Dirty is
    ANY `git status --porcelain` output, untracked files included: an untracked
    helper can change what a run does as surely as an edit to a tracked one."""
    sha = _git(repo, "rev-parse", "HEAD").strip()
    dirty = bool(_git(repo, "status", "--porcelain").strip())
    return {"sha": sha, "dirty": dirty}


def config_digest(cfg) -> str:
    """Short digest of the effective config tree; key order does not matter."""
    blob = json.dumps(cfg.as_dict(), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def chunk_files_digest(data_dir: Path) -> str:
    """Short digest of the sorted (name, size, mtime_ns) of every *chunks.jsonl
    in `data_dir`: the cheap way to see that the corpus changed between runs
    without hashing hundreds of MB of text."""
    entries = []
    for p in sorted(Path(data_dir).glob("*chunks.jsonl")):
        st = p.stat()
        entries.append([p.name, st.st_size, st.st_mtime_ns])
    return hashlib.sha256(json.dumps(entries).encode("utf-8")).hexdigest()[:16]


def knowledge_maps_digest(rag) -> str | None:
    """Short digest of the staged map.json files a walk can follow (None: none staged or
    maps off), so two runs over different maps do not look comparable."""
    graph = getattr(rag, "graph", None)
    staging = getattr(graph, "km_staging", None)
    if graph is None or not getattr(graph, "knowledge_maps", False) or staging is None:
        return None
    h, n = hashlib.sha256(), 0
    for f in sorted(Path(staging).glob("*/*/map.json")):      # the files walk.load_maps reads
        try:
            body = f.read_bytes()
        except OSError:
            continue                                          # the walk goes on without it too
        h.update(f.relative_to(staging).as_posix().encode("utf-8"))
        h.update(hashlib.sha256(body).digest())
        n += 1
    return h.hexdigest()[:16] if n else None


def index_fingerprint(cfg, rag) -> dict:
    """The index and models a run measured, from the live pipeline `rag`."""
    # The BM25 count and build time come from the sidecar written at build time,
    # never from unpickling the payload (a multi-GB RAM spike on a 16 GB box).
    meta_path = Path(str(cfg.path("paths.bm25_index")) + ".meta.json")
    bm25 = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    # The EFFECTIVE embedder (a providers: entry's own model and cap), not
    # embedding.local_model, which a hosted provider never reads.
    spec = resolve_embedding_spec(cfg)
    embedding = {"provider": spec.provider, "model": spec.model}
    if spec.max_seq_length is not None:
        embedding["max_seq_length"] = spec.max_seq_length
    out = {
        "dense_count": rag.retriever._get_collection().count(),
        "collection": cfg.get("paths.collection_name", "obsidian_vault"),
        "bm25": bm25,
        "embedding": embedding,
        "reranker": cfg.get("retrieval.cross_encoder_model"),
        "chunk_files": chunk_files_digest(cfg.path("paths.chunks_file").parent),
    }
    # A route arm measures the pointer sidecar too: name the loaded one (route_coverage's
    # sidecar is its path; None, or no coverage at all, means none was loaded).
    coverage = rag.route_coverage
    if coverage is not None and coverage["sidecar"] is not None:
        raw = Path(coverage["sidecar"]).read_bytes()
        out["route"] = {**coverage, "built_at": json.loads(raw)["built_at"],
                        "sha256": hashlib.sha256(raw).hexdigest()}
    return out
