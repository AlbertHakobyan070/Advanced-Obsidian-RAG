"""A running query service whose Chroma store another process has changed.

Run:  python -m pytest tests/ -q

The console deletes and appends while :8051 keeps the vector index it loaded. A row
deleted meanwhile still ranks, with no text and no metadata; a row added meanwhile can
make a filtered query fail inside Chroma. Real stores under tmp_path, fixed vectors;
clearing chromadb's client cache gives the next client a second process's view.
"""
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

pytest.importorskip("chromadb")

from chromadb.api.shared_system_client import SharedSystemClient
from chromadb.errors import InternalError

from src.embeddings.embedder import BM25Index
from src.retrieval.retriever import HybridRetriever
from src.utils.chroma_client import persistent_client

Q = [1, 0, 0]


def _warm(tmp_path) -> HybridRetriever:
    """A retriever over three notes that has already answered one search."""
    ids, texts = ["a", "b", "c"], ["alpha note", "beta note", "gamma note"]
    metas = [{"source_file": f"{i}.md", "file_type": "md"} for i in ids]
    persistent_client(tmp_path / "db").create_collection("active", metadata={"hnsw:space": "cosine"}).add(
        ids=ids, embeddings=[[1, 0, 0], [.9, .1, 0], [0, 1, 0]], documents=texts, metadatas=metas)
    with open(tmp_path / "bm25.pkl", "wb") as f:
        pickle.dump({"bm25": BM25Index.from_texts(texts), "ids": ids, "documents": texts, "metadatas": metas}, f)
    warm = HybridRetriever(embedder=SimpleNamespace(embed_query=lambda _t: Q), chroma_dir=tmp_path / "db",
                           bm25_index=tmp_path / "bm25.pkl", collection_name="active", metadata_boost=False)
    assert len(warm.retrieve("beta")) == 3
    SharedSystemClient.clear_system_cache()
    return warm


def _other_process(tmp_path):
    return persistent_client(tmp_path / "db").get_collection("active")


def test_a_warm_search_survives_a_delete_made_by_the_console(tmp_path):
    warm = _warm(tmp_path)
    _other_process(tmp_path).delete(ids=["a"])
    assert [d.id for d in warm.retrieve("beta") if d.text is None] == []    # every reranker dies on None
    # ... and the lane is still top_k long: the deleted nearest row is made up for
    assert [i for i, _, _ in warm._dense_search(Q, 2)] == ["b", "c"]
    assert [i for i, _, _ in warm._dense_search(Q, 2, drop_generated=True)] == ["b", "c"]


def test_a_filtered_search_after_an_append_says_to_restart(tmp_path):
    warm = _warm(tmp_path)
    where = {"file_type": "md"}
    assert len(warm._dense_search(Q, 3, where=where)) == 3
    _other_process(tmp_path).add(ids=["d"], embeddings=[[.95, .05, 0]], documents=["delta note"],
                                 metadatas=[{"source_file": "d.md", "file_type": "md"}])
    with pytest.raises(RuntimeError, match="index changed.*restart :8051") as e:
        warm._dense_search(Q, 3, where=where)
    assert isinstance(e.value.__cause__, InternalError)
    assert len(warm._dense_search(Q, 3)) == 3               # unfiltered still answers, without the new row


def test_another_chroma_fault_is_not_called_a_changed_index(tmp_path):
    def fail(**_kw):
        raise InternalError("disk I/O error")

    warm = _warm(tmp_path)
    warm._collection = SimpleNamespace(query=fail)
    with pytest.raises(InternalError, match="disk I/O error"):
        warm._dense_search(Q, 3)
