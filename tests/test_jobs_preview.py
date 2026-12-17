"""POST /api/jobs/preview: the exact command a job would run, without queueing it (0.37.0)."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def api(management_module):
    m = management_module
    return SimpleNamespace(m=m, http=TestClient(m.app, base_url="http://127.0.0.1"))


def test_preview_returns_the_argv_and_queues_nothing(api):
    before = len(api.m._JOBS)
    r = api.http.post("/api/jobs/preview", json={"kind": "rebuild_bm25", "params": {}})
    assert r.status_code == 200, r.text
    assert r.json()["argv"][1:] == ["rebuild_bm25.py"]
    assert len(api.m._JOBS) == before


def test_preview_refuses_exactly_as_queueing_does(api):
    bad = {"kind": "ingest_pdfs", "params": {"ocr_engine": "nope"}}
    p = api.http.post("/api/jobs/preview", json=bad)
    q = api.http.post("/api/jobs", json=bad)
    assert p.status_code == q.status_code == 400
    assert p.json()["error"] == q.json()["error"]


def test_preview_of_an_unknown_kind_is_a_400(api):
    r = api.http.post("/api/jobs/preview", json={"kind": "nope", "params": {}})
    assert r.status_code == 400 and "unknown job kind" in r.json()["error"]
