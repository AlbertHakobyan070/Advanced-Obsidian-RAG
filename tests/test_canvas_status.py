"""Canvas status chips and the index-freshness banner (0.37.0)."""
import os
import time
from types import SimpleNamespace

import pytest
import requests
from fastapi.testclient import TestClient

from src.utils.config_loader import Config


@pytest.fixture
def cs(management_module, monkeypatch, tmp_path):
    m = management_module
    vault, data = tmp_path / "vault", tmp_path / "data"
    (vault / "Sub").mkdir(parents=True)
    data.mkdir()
    monkeypatch.setattr(m, "CFG", Config({"pdf": {"vault_path": str(vault)},
                                          "parser": {"vault_path": str(vault)}}, tmp_path))
    manifest = {}
    monkeypatch.setattr(m, "build_manifest", lambda force=False: manifest)
    monkeypatch.setattr(m, "chunk_files", lambda: sorted(data.glob("*.jsonl")))
    monkeypatch.setattr(m, "_JOBS", {})
    m._CANVAS_SCAN.clear()
    canvas = vault / "Sub" / "A.canvas"
    canvas.write_text('{"nodes":[],"edges":[]}', encoding="utf-8")
    return SimpleNamespace(m=m, data=data, manifest=manifest, canvas=canvas,
                           http=TestClient(m.app, base_url="http://127.0.0.1"))


def _status(cs):
    r = cs.http.get("/api/canvas/files?refresh=1&status=1")
    assert r.status_code == 200, r.text
    assert r.json()["files"] == ["Sub/A.canvas"]          # still plain paths for the Graph tab
    return r.json()["status"]["Sub/A.canvas"]


def test_an_unindexed_canvas_has_no_chunks_and_is_not_changed(cs):
    assert _status(cs) == {"chunks": 0, "changed": False}


def test_a_canvas_edited_after_its_chunk_file_is_changed(cs):
    jsonl = cs.data / "canvas_chunks.jsonl"
    jsonl.write_text("{}\n", encoding="utf-8")
    cs.manifest["sub/a.canvas"] = {"chunks": 3, "jsonls": ["canvas_chunks.jsonl"]}   # case differs on purpose
    t = time.time() - 1000
    os.utime(jsonl, (t, t))
    os.utime(cs.canvas, (t + 10, t + 10))
    assert _status(cs) == {"chunks": 3, "changed": True}
    os.utime(cs.canvas, (t - 10, t - 10))
    assert _status(cs) == {"chunks": 3, "changed": False}


def test_a_canvas_deleted_since_the_cached_scan_does_not_break_the_list(cs):
    (cs.data / "canvas_chunks.jsonl").write_text("{}\n", encoding="utf-8")
    cs.manifest["sub/a.canvas"] = {"chunks": 3, "jsonls": ["canvas_chunks.jsonl"]}
    assert cs.http.get("/api/canvas/files?refresh=1&status=1").status_code == 200   # scan cached with A.canvas
    cs.canvas.unlink()
    r = cs.http.get("/api/canvas/files?status=1")                                   # served from the cache
    assert r.status_code == 200
    assert r.json()["status"]["Sub/A.canvas"] == {"chunks": 3, "changed": False, "missing": True}


def _job(cs, kind, status, ago):
    j = cs.m.Job(id=f"{kind}-{status}", kind=kind, argv=[], params={}, status=status,
                 ended=time.time() - ago)
    cs.m._JOBS[j.id] = j


def _health(monkeypatch, uptime=None, down=False):
    def fake(url, timeout=None, **kw):
        if down:
            raise requests.ConnectionError("refused")
        return SimpleNamespace(json=lambda: {"uptime_s": uptime})
    monkeypatch.setattr(requests, "get", fake)


def test_freshness_is_stale_when_an_index_job_ended_after_the_query_api_started(cs, monkeypatch):
    _health(monkeypatch, uptime=100)
    _job(cs, "index_append", "done", 10)
    f = cs.http.get("/api/index/freshness").json()
    assert f["ok"] and f["stale"] is True and f["error"] is None
    cs.m._JOBS.clear()
    _job(cs, "index_append", "done", 200)
    assert cs.http.get("/api/index/freshness").json()["stale"] is False


def test_freshness_never_guesses_when_the_query_api_is_down(cs, monkeypatch):
    _health(monkeypatch, down=True)
    _job(cs, "index_append", "done", 10)
    f = cs.http.get("/api/index/freshness").json()
    assert f["stale"] is None and f["rag_started_at"] is None
    assert f["error"].startswith("query API down")


def test_freshness_names_the_failure_without_the_connection_traceback(cs, monkeypatch):
    # The banner shows this text: a urllib3 retry message is unreadable there.
    def fake(url, timeout=None, **kw):
        raise requests.ConnectTimeout("HTTPConnectionPool(host='127.0.0.1', port=8051): Max retries "
                                      "exceeded with url: /health (Caused by ConnectTimeoutError(...))")
    monkeypatch.setattr(requests, "get", fake)
    err = cs.http.get("/api/index/freshness").json()["error"]
    assert err.endswith("/health failed (ConnectTimeout)") and "Max retries" not in err


def test_only_finished_index_changing_jobs_count(cs, monkeypatch):
    _health(monkeypatch, uptime=100)
    _job(cs, "index_append", "failed", 10)
    _job(cs, "ingest_pdfs", "done", 10)
    f = cs.http.get("/api/index/freshness").json()
    assert f["stale"] is False and f["last_index_job_at"] is None


def test_a_canvas_under_parser_skip_roots_is_marked_excluded(cs, monkeypatch, tmp_path):
    vault = cs.canvas.parents[1]
    (vault / "Workspace1").mkdir()
    (vault / "Workspace1" / "B.canvas").write_text('{"nodes":[],"edges":[]}', encoding="utf-8")
    monkeypatch.setattr(cs.m, "CFG", Config({"pdf": {"vault_path": str(vault)},
                                             "parser": {"vault_path": str(vault), "skip_roots": ["Workspace1"]}},
                                            tmp_path))
    st = cs.http.get("/api/canvas/files?refresh=1&status=1").json()["status"]
    assert st["Workspace1/B.canvas"] == {"chunks": 0, "changed": False, "excluded": True}
    assert "excluded" not in st["Sub/A.canvas"]
