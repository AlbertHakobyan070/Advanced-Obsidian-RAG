"""ParentContext's lazy sidecar load under :8051's thread pool.

Offline: _iter_jsonl is a stand-in that yields one parent record and then blocks, so a
second request arrives while the first load is half done. No sleeps: every wait is on an
event the other thread sets, with a long timeout only so a bug cannot hang pytest.
"""
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.retrieval.context_expand as CE
from src.retrieval.context_expand import ParentContext


class _SpyLock:
    """A real Lock that sets `second` when a second caller arrives at it, before it waits.
    (A copy of tests/test_lane_selection.py's: private test helpers are not imported
    across files.)"""

    def __init__(self, second):
        self._lock, self._arrivals, self._second = threading.Lock(), 0, second

    def __enter__(self):
        self._arrivals += 1
        if self._arrivals == 2:
            self._second.set()
        return self._lock.__enter__()

    def __exit__(self, *exc):
        return self._lock.__exit__(*exc)


def test_a_second_request_never_sees_a_half_loaded_parents_map(monkeypatch, tmp_path):
    """REGRESSION: _load published an empty dict before filling it, so a request that
    arrived mid-load took the dict another thread was still filling, and swapped no
    parent that had not been read yet."""
    parents = tmp_path / "parents_md.jsonl"
    parents.write_text("", encoding="utf-8")         # it exists; the records come from the stand-in
    mid, second, release, reads = threading.Event(), threading.Event(), threading.Event(), []

    def slow_iter(path):
        reads.append(path)
        yield json.dumps({"parent_id": "P1", "text": "one"}).encode()
        mid.set()
        release.wait(30)
        yield json.dumps({"parent_id": "P2", "text": "two"}).encode()

    monkeypatch.setattr(CE, "_iter_jsonl", slow_iter)
    pc = ParentContext(parents, enabled=True)
    pc._lock = _SpyLock(second)
    seen = []

    def late_request():
        # The size at return: the old code handed back the very dict the first load
        # was still filling, so by the joins below it would look complete.
        seen.append(len(pc._load()))
        second.set()

    first = threading.Thread(target=pc._load, daemon=True)
    first.start()
    assert mid.wait(30), "the first load never started"
    late = threading.Thread(target=late_request, daemon=True)
    late.start()
    assert second.wait(30), "the second request neither returned nor queued at the lock"
    release.set()
    first.join(30)
    late.join(30)
    assert seen == [2] and len(reads) == 1
