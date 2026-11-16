"""The bm25s sparse lanes rank in numpy and stop at top_k: same rows, same order.

_old_sparse_rows keeps the pre-0.33 three steps (sort every row in Python,
filter, cut at top_k, then drop rows scoring <= 0) as the oracle. Fully offline:
a HybridRetriever.__new__ stand-in over a small payload, the scores passed in
the way route passes them.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.retrieval.retriever import HybridRetriever
from src.utils.provenance import ProvenanceRule

N = 5000


def _old_sparse_rows(r, scores, top_k, predicate=None, drop_generated=False):
    """The bm25s branch of _sparse_search before 0.33, verbatim."""
    payload = r._get_bm25()
    gen = r._generated_rows() if drop_generated else frozenset()
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    if predicate is not None:
        ranked = [i for i in ranked if predicate(payload["metadatas"][i])]
    if drop_generated:
        ranked = [i for i in ranked if i not in gen]
    top = ranked[:top_k]
    return [
        (payload["ids"][i], payload["documents"][i], payload["metadatas"][i])
        for i in top
        if scores[i] > 0
    ]


def _retriever(n):
    """n payload rows, each meta carrying its index; every fifth is stored-generated."""
    r = HybridRetriever.__new__(HybridRetriever)
    r.provenance_rule = ProvenanceRule()
    r._bm25_payload = {
        "ids": [f"c{i}" for i in range(n)],
        "documents": [f"text {i}" for i in range(n)],
        "metadatas": [{"row": i, "provenance": "generated"} if i % 5 == 0 else {"row": i}
                      for i in range(n)],
    }
    return r


def _tied_scores():
    """N float32 scores: 60% zeros, the rest rounded to 2 decimals (so they tie a lot)."""
    rng = np.random.default_rng(33)
    s = np.round(rng.uniform(0.01, 1.0, N), 2).astype(np.float32)
    s[rng.permutation(N)[:N * 6 // 10]] = 0
    return s


def test_numpy_ranking_matches_python_sort_with_ties():
    scores, r = _tied_scores(), _retriever(N)
    top = [m["row"] for _, _, m in _old_sparse_rows(r, scores, 200)]
    assert len(set(scores[top].tolist())) < len(top)             # the top 200 hold ties
    for top_k in (1, 20, 200):
        assert r._sparse_search("q", top_k, scores=scores) == _old_sparse_rows(r, scores, top_k), top_k


def test_predicate_and_generated_drop_refill_identically():
    scores, r = _tied_scores(), _retriever(N)
    assert r._generated_rows() == frozenset(range(0, N, 5))
    third = lambda m: m["row"] % 3 == 0
    for top_k in (1, 20, 200):
        for predicate, drop in ((third, False), (None, True), (third, True)):
            got = r._sparse_search("q", top_k, predicate=predicate, drop_generated=drop, scores=scores)
            assert got == _old_sparse_rows(r, scores, top_k, predicate, drop), (top_k, predicate, drop)
            assert len(got) == top_k                              # refilled past what they removed


def test_rows_scoring_zero_are_never_returned():
    r = _retriever(8)
    # All zeros (float64: what BM25Index.get_scores returns for a query with no tokens).
    assert r._sparse_search("q", 20, scores=np.zeros(8)) == []
    # Fewer positives than top_k: exactly those, best first, the 0.5 tie in index order.
    # bm25s's lucene idf is never negative; -0.5 pins that the cut is > 0, as it was.
    scores = np.array([0, 0.5, 0, 2.0, 0.5, -0.5, 1.0, 0], dtype=np.float32)
    got = r._sparse_search("q", 20, scores=scores)
    assert [cid for cid, _, _ in got] == ["c3", "c6", "c1", "c4"]
    assert got == _old_sparse_rows(r, scores, 20)


def test_fewer_survivors_than_top_k():
    scores, r = _tied_scores(), _retriever(N)
    scores[[7, 1234, 4321]] = [0.3, 0.9, 0.3]
    keep = lambda m: m["row"] in (7, 1234, 4321)
    got = r._sparse_search("q", 20, predicate=keep, scores=scores)
    assert [cid for cid, _, _ in got] == ["c1234", "c7", "c4321"]
    assert got == _old_sparse_rows(r, scores, 20, keep)
