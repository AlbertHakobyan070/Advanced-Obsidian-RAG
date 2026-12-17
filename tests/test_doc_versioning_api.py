"""The console's document-versioning surface (manage_api): /api/versions/*, the job kinds and
their argv, the version blocks /api/vault/tree and /api/documents gain, the Settings keys and
/api/schema. Offline: manage_api points at tmp_path; Chroma is test_doc_versioning's refusing
fake; enqueue builds the argv (as the real one does) and queues nothing.
"""
import inspect
import os
import time
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient

from src.utils.config_loader import Config
from src.versioning import scan as vscan
from src.versioning import update as vup
from test_doc_versioning import ACTIVE, FakeClient, ingest, note, put

ROW_KEYS = {"source_file", "path", "state", "current", "indexed", "touched_since_ingest", "moved_to", "lane",
            "chunks", "keep_history", "history", "updatable", "why_not"}


@pytest.fixture
def api(management_module, tmp_path, monkeypatch):
    m = management_module
    vault, data = tmp_path / "vault", tmp_path / "data"
    vault.mkdir()
    data.mkdir()
    cfg = Config({"parser": {"vault_path": str(vault)},
                  "paths": {"chunks_file": str(data / "chunks.jsonl"), "chroma_dir": str(tmp_path / "chroma"),
                            "bm25_index": str(data / "bm25.pkl"), "collection_name": ACTIVE},
                  "retrieval": {"parents_file": str(data / "parents_md.jsonl")},
                  "versioning": {"enabled": True}}, tmp_path)
    monkeypatch.setattr(m, "CFG", cfg)
    conf = tmp_path / "versioning_config.yaml"   # the console reads versioning.* from its config file per request
    conf.write_text(yaml.safe_dump({"versioning": cfg.as_dict()["versioning"]}), encoding="utf-8")
    monkeypatch.setattr(m, "_CONFIG_FILE", conf)
    monkeypatch.setattr(m, "COLLECTION", ACTIVE)
    monkeypatch.setattr(m, "DATA_DIR", data)
    monkeypatch.setattr(m, "MANIFEST_CACHE", tmp_path / "manifest.json")
    client = FakeClient(ACTIVE)
    monkeypatch.setattr(vup, "_client", lambda _cfg, _c: client)
    queued = []

    def enqueue(kind, params, after=""):
        queued.append((kind, m._build_argv(kind, params)))
        return SimpleNamespace(public=lambda: {"id": "j1", "kind": kind})

    monkeypatch.setattr(m, "enqueue", enqueue)
    w = SimpleNamespace(cfg=cfg, vault=vault, data=data, client=client)
    return SimpleNamespace(m=m, http=TestClient(m.app, base_url="http://127.0.0.1"), w=w, queued=queued)


def _set(api, **kw):
    """Write versioning.* to the console's config file, as a Settings save does."""
    conf = api.m._CONFIG_FILE
    data = yaml.safe_load(conf.read_text(encoding="utf-8"))
    data["versioning"].update(kw)
    conf.write_text(yaml.safe_dump(data), encoding="utf-8")
    st = conf.stat()
    os.utime(conf, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))   # a new mtime even within one tick


def _off(api):
    _set(api, enabled=False)


def test_a_saved_versioning_setting_applies_without_a_restart(api):
    """The Vault tab's default depth (and the Settings toggle) write config.yaml; the console
    reads versioning.* per request, so the next status shows it, as the jobs already do."""
    assert api.http.get("/api/versions/status").json()["keep_history"] == 1
    _set(api, keep_history=4)
    assert api.http.get("/api/versions/status").json()["keep_history"] == 4
    _off(api)
    assert api.http.post("/api/versions/scan", json={}).status_code == 400


def test_every_versions_call_refuses_naming_the_key_when_off(api):
    _off(api)
    st = api.http.get("/api/versions/status")
    assert st.status_code == 200 and st.json()["enabled"] is False
    posts = {"/api/versions/scan": {}, "/api/versions/adopt": {"all_unknown": True},
             "/api/versions/plan": {"all_modified": True}, "/api/versions/update": {"all_modified": True},
             "/api/versions/keep": {"source_files": ["a.md"], "keep": 1}}
    gets = ["/api/versions/changes", "/api/versions/compare?a=latest&b=latest",
            "/api/versions/history?source_file=a.md", "/api/versions/history/version?source_file=a.md&n=1"]
    for url, body in posts.items():
        r = api.http.post(url, json=body)
        assert r.status_code == 400 and "versioning.enabled" in r.json()["error"], url
    for url in gets:
        r = api.http.get(url)
        assert r.status_code == 400 and "versioning.enabled" in r.json()["error"], url
    assert api.queued == []


def test_status_scan_changes_and_compare(api):
    w = api.w
    put(w, "Notes/a.md", note())
    put(w, "Notes/b.md", note(one="b " + note()))
    ingest(w, "Notes/a.md")
    ingest(w, "Notes/b.md", record=False)
    r = api.http.post("/api/versions/scan", json={"scope": "Notes", "indexed_only": True, "label": "first"})
    assert r.json() == {"ok": True, "job": {"id": "j1", "kind": "versions_scan"}}
    assert api.queued[-1][1][2:] == ["versions", "scan", "--scope", "Notes", "--indexed-only", "--label", "first"]
    first, _ = vscan.scan(w.cfg, label="first")              # what the job runs
    put(w, "Notes/a.md", note(two="edited"), age=10)
    time.sleep(1.05)
    second, _ = vscan.scan(w.cfg)

    st = api.http.get("/api/versions/status").json()
    assert st["enabled"] is True and st["keep_history"] == 1 and st["scopes"] == []
    assert st["last_scan"]["file"] == second and st["last_scan"]["counts"] == {"modified": 1, "unknown": 1}
    assert [s["file"] for s in st["scans"]] == [second, first] and st["scans"][1]["label"] == "first"
    assert st["maps_outdated"] == []

    ch = api.http.get("/api/versions/changes").json()
    assert ch["scan"] == second and len(ch["rows"]) == 2
    assert all(set(r) == ROW_KEYS for r in ch["rows"])
    a = next(r for r in ch["rows"] if r["path"] == "Notes/a.md")
    assert a["state"] == "modified" and a["updatable"] is True and a["why_not"] is None
    assert a["indexed"]["basis"] == "recorded" and a["indexed"]["mtime"].endswith("Z")
    b = next(r for r in ch["rows"] if r["path"] == "Notes/b.md")
    assert b["indexed"] is None and b["updatable"] is False and b["why_not"].startswith("unknown")
    assert api.http.get("/api/versions/changes?state=unknown").json()["rows"][0]["path"] == "Notes/b.md"
    assert api.http.get("/api/versions/changes?path=Other").json()["rows"] == []
    assert api.http.get("/api/versions/changes?state=bogus").status_code == 400
    assert api.http.get("/api/versions/changes?scan=nope.json").status_code == 404

    cmp_ = api.http.get(f"/api/versions/compare?a={first}&b={second}").json()
    assert (cmp_["a"], cmp_["b"]) == (first, second)
    assert [r["a"]["state"] + ">" + r["b"]["state"] for r in cmp_["rows"]] == ["unchanged>modified"]
    assert cmp_["counts"] == {"only_a": 0, "only_b": 0, "changed": 1}


def test_plan_keep_and_history_routes(api):
    w = api.w
    put(w, "n.md", note())
    ingest(w, "n.md")
    put(w, "n.md", note(two="A different second section, long enough to be a chunk of its own. " * 4), age=10)
    vscan.scan(w.cfg)
    p = api.http.post("/api/versions/plan", json={"all_modified": True}).json()
    assert set(p) == {"files", "totals", "embeds", "over_cap"}
    assert set(p["files"][0]) == {"source_file", "keep", "meta_only", "reembed", "new", "vanished",
                                  "label_changes", "why_not"}
    assert p["files"][0]["why_not"] is None and p["embeds"] == 1
    r = api.http.post("/api/versions/update", json={"source_files": ["n.md"], "confirm_embeds": True})
    assert r.json()["ok"] and api.queued[-1][1][2:] == ["versions", "update", "--files", "n.md", "--confirm-embeds"]
    assert api.http.post("/api/versions/keep", json={"source_files": ["n.md"], "keep": 3}).json() == \
        {"ok": True, "updated": 1, "pruned": 0}
    h = api.http.get("/api/versions/history?source_file=n.md").json()
    assert h == {"source_file": h["source_file"], "keep_history": 3, "versions": []}
    assert api.http.get("/api/versions/history/version?source_file=n.md&n=1").status_code == 404
    assert api.http.post("/api/versions/keep", json={"source_files": ["n.md"], "keep": -1}).status_code == 400


def test_job_kinds_build_their_argv(api):
    m = api.m
    put(api.w, "Inbox/x.md", note())
    argv = lambda kind, prm: m._build_argv(kind, prm)[2:]        # after python + main.py
    assert argv("versions_scan", {}) == ["versions", "scan", "--scope", "all"]
    assert argv("versions_scan", {"scope": "monitored"})[-1] == "monitored"
    assert argv("versions_scan", {"scope": "/Inbox/"})[-1] == "Inbox"
    assert argv("versions_adopt", {"all_unknown": True}) == ["versions", "adopt", "--all-unknown", "--verify"]
    assert argv("versions_adopt", {"source_files": ["a.md"], "verify": False}) == ["versions", "adopt", "--files", "a.md"]
    assert argv("versions_update", {"all_modified": True, "allow_unknown": True}) == \
        ["versions", "update", "--all-modified", "--allow-unknown"]
    for kind, prm, why in (("versions_scan", {"scope": "../x"}, "scope"), ("versions_scan", {"scope": "Nope"}, "scope"),
                           ("versions_update", {}, "exactly one"),
                           ("versions_update", {"source_files": ["a.md"], "all_modified": True}, "exactly one"),
                           ("versions_adopt", {"source_files": ["a, b.md"]}, "comma"),
                           ("versions_scan", {"label": "two\nlines"}, "label")):
        with pytest.raises(ValueError, match=why):
            m._build_argv(kind, prm)
    # index-changing: a done update restarts :8051 like index_append
    assert "versions_update" in m._INDEX_CHANGING_KINDS
    assert "_INDEX_CHANGING_KINDS" in inspect.getsource(m._worker)


def test_tree_and_documents_rows_gain_a_version_block(api):
    w = api.w
    put(w, "Notes/a.md", note())
    ingest(w, "Notes/a.md")
    put(w, "Notes/new.md", note())
    vscan.scan(w.cfg)
    tree = api.http.get("/api/vault/tree?path=Notes").json()["files"]
    by = {f["name"]: f["version"] for f in tree}
    assert by["a.md"]["state"] == "unchanged" and by["a.md"]["basis"] == "recorded"
    assert set(by["a.md"]) == {"state", "basis", "indexed_at", "mtime", "touched_since_ingest"}
    assert by["new.md"]["state"] == "new" and by["new.md"]["basis"] is None
    (doc,) = api.http.get("/api/documents").json()["rows"]
    assert doc["version"] == {"state": "unchanged", "basis": "recorded", "indexed_at": doc["version"]["indexed_at"],
                              "keep_history": None, "history": 0}
    _off(api)
    assert "version" not in api.http.get("/api/vault/tree?path=Notes").json()["files"][0]
    assert "version" not in api.http.get("/api/documents").json()["rows"][0]


def test_settings_write_the_versioning_keys(api, monkeypatch, tmp_path):
    m = api.m
    monkeypatch.setattr(m, "ROOT", tmp_path)                 # the fixture's config.yaml, a copy of the example
    monkeypatch.setattr(m, "_CONFIG_FILE", tmp_path / "config.yaml")
    ed = api.http.get("/api/settings").json()["editable"]
    assert {k for k in ed if k.startswith("versioning.")} == {
        "versioning.enabled", "versioning.keep_history", "versioning.scopes", "versioning.scan_every_min",
        "versioning.max_embed_chunks", "versioning.carry_labels"}
    assert ed["versioning.scopes"]["kind"] == "list" and ed["versioning.scopes"]["value"] == []
    r = api.http.post("/api/settings", json={"changes": {
        "versioning.enabled": "true", "versioning.keep_history": "2", "versioning.scopes": "Courses/TSF, /Inbox/",
        "versioning.scan_every_min": "", "versioning.max_embed_chunks": "500", "versioning.carry_labels": "false"}})
    assert r.json()["ok"], r.json()
    v = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))["versioning"]
    assert v == {"enabled": True, "keep_history": 2, "scopes": ["Courses/TSF", "Inbox"], "keep_scans": 30,
                 "scan_every_min": None, "max_embed_chunks": 500, "carry_labels": False}
    assert api.http.post("/api/settings", json={"changes": {"versioning.scopes": ["Ա/Բ", "Notes"]}}).json()["ok"]
    assert yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))["versioning"]["scopes"] == ["Ա/Բ", "Notes"]
    for key, bad in (("versioning.keep_history", "-1"), ("versioning.max_embed_chunks", "0"),
                     ("versioning.scan_every_min", "soon"), ("versioning.scopes", "../up"),
                     ("versioning.enabled", "maybe")):
        r = api.http.post("/api/settings", json={"changes": {key: bad}})
        assert r.status_code == 400 and key in r.json()["error"], key


def test_schema_documents_every_versions_route_and_kind(api):
    from fastapi.routing import APIRoute
    m = api.m
    schema = m.api_schema()
    routes = {f"{meth} {r.path}" for r in m.app.routes if isinstance(r, APIRoute)
              and r.path.startswith("/api/versions") for meth in r.methods}
    documented = {k for k in schema["endpoints"] if " /api/versions" in k}
    assert routes == documented and len(routes) == 10
    assert all(schema["endpoints"][k]["permission"] in ("read", "mutating", "destructive") for k in documented)
    for kind in ("versions_scan", "versions_adopt", "versions_update"):
        assert schema["job_kinds"][kind]["permission"] == "mutating"
    assert "restarts :8051" in schema["job_kinds"]["versions_update"]["note"]


# ---- review 0.36, item 9 ----

class _Stop(BaseException):
    """Ends the timer's loop in the test thread (BaseException: the loop now catches Exception)."""


def test_the_versions_timer_survives_any_error_and_scans_on(api, monkeypatch):
    """It caught only VersioningError: a locked or torn config.yaml (OSError, YAMLError from
    _vcfg) or a ValueError from enqueue ended the daemon thread, and every scheduled scan
    stopped with no sign. Each round's failure is logged and the next round runs."""
    import json
    import threading
    m, main, real = api.m, threading.current_thread(), time
    _set(api, scan_every_min=1)
    rounds = []

    class Clock:
        """One sleep() is one timer round, and an hour passes per round, in this thread only:
        the real timer thread, if it wakes meanwhile, gets the real time module."""
        def __getattr__(self, name):
            return getattr(real, name)

        def sleep(self, s):
            if threading.current_thread() is not main:
                return real.sleep(s)
            rounds.append(s)
            if len(rounds) > 4:
                raise _Stop

        def monotonic(self):
            return real.monotonic() + (3600 * len(rounds) if threading.current_thread() is main else 0)
    monkeypatch.setattr(m, "time", Clock())
    failures = [OSError("config.yaml is locked"), yaml.YAMLError("config.yaml is torn")]
    real_vcfg = m._vcfg

    def vcfg():
        if failures and threading.current_thread() is main:
            raise failures.pop(0)
        return real_vcfg()
    monkeypatch.setattr(m, "_vcfg", vcfg)
    queued = []

    def enqueue(kind, params, after=""):
        queued.append(kind)
        if len(queued) == 1:
            raise ValueError("enqueue refused this one")
        return SimpleNamespace(public=lambda: {})
    monkeypatch.setattr(m, "enqueue", enqueue)
    monkeypatch.setattr(m, "_JOBS", {})
    logged = []
    monkeypatch.setattr(m, "log", SimpleNamespace(
        warning=lambda *a, **k: logged.append(a[0] % a[1:]),
        exception=lambda *a, **k: logged.append(a[0] % a[1:]), info=lambda *a, **k: None))

    with pytest.raises(_Stop):
        m._versions_timer()

    assert queued == ["versions_scan", "versions_scan"]       # the refused round, then the next
    assert len(logged) == 3, json.dumps(logged)


def test_a_versions_call_that_cannot_read_its_files_is_a_readable_error(api, monkeypatch):
    """An OSError (a scan file held open, a permission refused) was a bare 500 traceback."""
    import json

    def locked(*a, **k):
        raise PermissionError(13, "Access is denied", "scan-x.json")
    monkeypatch.setattr(vscan, "status", locked)

    r = api.m.versions_status()

    assert getattr(r, "status_code", None) == 500
    body = json.loads(r.body)
    assert body["ok"] is False and "PermissionError" in body["error"] and "Access is denied" in body["error"]
