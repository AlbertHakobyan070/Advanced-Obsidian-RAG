"""Vault → Ingest (0.37.0): the tree and search list every lane's files; plan + queue endpoints."""
import os
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.utils.config_loader import Config

FILES = ["Notes/a.md", "Notes/n.ipynb", "Notes/x.txt", "Code/app.js", "Maps/m.canvas",
         "Books/b.pdf", "_ingested/old.pdf", ".obsidian/w.md"]


@pytest.fixture
def vt(management_module, monkeypatch, tmp_path):
    m = management_module
    vault = tmp_path / "vault"
    for rel in FILES:
        (vault / rel).parent.mkdir(parents=True, exist_ok=True)
        (vault / rel).write_text("x", encoding="utf-8")

    def cfg(**extra):
        c = Config({"pdf": {"vault_path": str(vault)}, "parser": {"vault_path": str(vault)}, **extra}, tmp_path)
        monkeypatch.setattr(m, "CFG", c)
        monkeypatch.setattr(m, "load_config", lambda *a, **k: c)
    cfg()
    indexed = {}
    monkeypatch.setattr(m, "build_manifest", lambda force=False: indexed)
    return SimpleNamespace(m=m, vault=vault, cfg=cfg, indexed=indexed,
                           http=TestClient(m.app, base_url="http://127.0.0.1"))


def _tree(vt, path):
    r = vt.http.get("/api/vault/tree", params={"path": path})
    assert r.status_code == 200, r.text
    return {f["name"]: f["lane"] for f in r.json()["files"]}


def test_the_tree_lists_canvases_and_code_with_their_lane(vt):
    assert _tree(vt, "Maps") == {"m.canvas": "canvas"}
    assert _tree(vt, "Code") == {"app.js": "code"}
    assert _tree(vt, "Notes") == {"a.md": "markdown", "n.ipynb": "notebook"}
    assert _tree(vt, "Books") == {"b.pdf": "pdf"}


def test_a_configured_code_extension_replaces_the_default_list(vt):
    (vt.vault / "Code" / "f.zz").write_text("x", encoding="utf-8")
    vt.cfg(code={"extensions": [".ZZ"]})
    assert _tree(vt, "Code") == {"f.zz": "code"}


def test_search_walks_the_vault_once(vt, monkeypatch):
    calls, real = [], os.walk

    def counting(*a, **k):
        calls.append(a[0])
        return real(*a, **k)
    monkeypatch.setattr(os, "walk", counting)
    rows = vt.http.get("/api/vault/search", params={"q": "m.canvas"}).json()["rows"]
    assert [r["path"] for r in rows] == ["Maps/m.canvas"] and rows[0]["lane"] == "canvas"
    assert len(calls) == 1


def test_search_still_finds_archived_inbox_files_but_not_hidden_ones(vt):
    assert [r["path"] for r in vt.http.get("/api/vault/search", params={"q": "old"}).json()["rows"]] \
        == ["_ingested/old.pdf"]
    assert vt.http.get("/api/vault/search", params={"q": "w.md"}).json()["rows"] == []


def test_search_keeps_its_cap(vt):
    r = vt.http.get("/api/vault/search", params={"q": ".p", "limit": 1}).json()   # b.pdf and old.pdf
    assert len(r["rows"]) == 1 and r["truncated"] is True


# ---- plan + queue (POST /api/ingest/from_vault/plan|queue) -------------------------

@pytest.fixture
def fv(vt, monkeypatch):
    from src.versioning.state import VersioningDisabled
    queued, canv = [], []

    def enqueue(kind, prm, after=""):
        jid = f"{kind}#{len(queued)}"
        queued.append((kind, prm, after))
        return SimpleNamespace(id=jid, public=lambda: {"id": jid, "kind": kind})
    monkeypatch.setattr(vt.m, "enqueue", enqueue)
    vplan = {"enabled": False, "why": {}}

    def versions_plan(files, allow_unknown):
        if not vplan["enabled"]:
            raise VersioningDisabled("versioning.enabled is false")
        return {"files": [{"source_file": f, "why_not": None if allow_unknown else vplan["why"].get(f)}
                          for f in files], "embeds": 3, "over_cap": False}
    monkeypatch.setattr(vt.m, "_versions_plan_for", versions_plan)
    monkeypatch.setattr(vt.m, "_canvas_reindex_jobs",
                        lambda p, rel, checked=None: canv.append(rel) or {"ok": True, "jobs": [{"id": f"cv:{rel}"}]})
    monkeypatch.setattr(vt.m, "_canvas_reindex_check", lambda rel, src, walked=None: (1, False))
    post = lambda route: lambda paths, **k: vt.http.post(route, json={"paths": paths, **k})  # noqa: E731
    return SimpleNamespace(vt=vt, queued=queued, vplan=vplan, canv=canv,
                           plan=post("/api/ingest/from_vault/plan"), queue=post("/api/ingest/from_vault/queue"))


def _add(vt, *rels):
    for rel in rels:
        (vt.vault / rel).parent.mkdir(parents=True, exist_ok=True)
        (vt.vault / rel).write_text("x", encoding="utf-8")


def _plan(fv, paths, **k):
    r = fv.plan(paths, **k)
    assert r.status_code == 200, r.text
    return r.json()


def test_new_pdfs_in_one_folder_become_one_scoped_ingest_and_one_append(fv):
    _add(fv.vt, "Books/c.pdf", "Books/d.pdf")
    p = _plan(fv, ["Books/b.pdf", "Books/c.pdf", "Books/d.pdf"])
    assert len(p["new"]) == 1 and p["refresh"] == [] and p["skipped"] == []
    ingest, append = p["new"][0]["jobs"]
    assert ingest["kind"] == "ingest_pdfs"
    assert ingest["params"]["include_path"] == "books/"
    assert sorted(ingest["params"]["include_files"]) == ["b.pdf", "c.pdf", "d.pdf"]
    out = ingest["params"]["output"]
    assert out.startswith("data/vault_pdf_") and out.endswith("_chunks.jsonl")
    assert append == {"kind": "index_append", "params": {"file": out}}
    r = fv.queue(["Books/b.pdf", "Books/c.pdf", "Books/d.pdf"])
    assert r.status_code == 200, r.text
    assert [(k, a) for k, _, a in fv.queued] == [("ingest_pdfs", ""), ("index_append", "ingest_pdfs#0")]


def test_a_new_note_is_its_own_scoped_md_ingest(fv):
    (job, _), = [g["jobs"] for g in _plan(fv, ["Notes/a.md"])["new"]]
    assert job["kind"] == "ingest_md" and job["params"]["include_path"] == "notes/a.md"
    assert job["params"]["output"].startswith("data/vault_markdown_")


def test_a_filter_that_would_catch_another_file_is_skipped(fv):
    _add(fv.vt, "a/n.md", "xa/n.md")
    p = _plan(fv, ["a/n.md"])
    assert p["new"] == []
    (s,) = p["skipped"]
    assert s["path"] == "a/n.md" and "would also match" in s["reason"] and "xa/n.md" in s["reason"]


def test_an_indexed_note_refreshes_only_through_versioning(fv):
    fv.vt.indexed["Notes/a.md"] = {"chunks": 1, "jsonls": ["chunks.jsonl"]}
    (s,) = _plan(fv, ["Notes/a.md"])["skipped"]
    assert "turn on document versioning" in s["reason"]
    fv.vplan.update(enabled=True, why={"Notes/a.md": "unknown: indexed with no record"})
    (s,) = _plan(fv, ["Notes/a.md"])["skipped"]
    assert s["reason"].startswith("unknown")
    (g,) = _plan(fv, ["Notes/a.md"], allow_unknown=True)["refresh"]
    assert g["action"] == "versions_update" and g["estimate"] == {"embeds": 3, "over_cap": False}
    assert g["jobs"][0]["params"]["source_files"] == ["Notes/a.md"]
    assert g["jobs"][0]["params"]["allow_unknown"] is True


def test_an_indexed_pdf_is_not_refreshable_yet(fv):
    fv.vt.indexed["Books/b.pdf"] = {"chunks": 9, "jsonls": ["pdf_chunks.jsonl"]}
    (s,) = _plan(fv, ["Books/b.pdf"])["skipped"]
    assert s["reason"].startswith("not refreshable yet")


def test_canvases_new_or_indexed_go_through_the_reindex_chain(fv):
    _add(fv.vt, "Maps/n.canvas")
    fv.vt.indexed["Maps/m.canvas"] = {"chunks": 2, "jsonls": ["canvas_chunks.jsonl"]}
    p = _plan(fv, ["Maps/m.canvas", "Maps/n.canvas"])
    assert [g["action"] for g in p["refresh"]] == ["canvas_reindex"]
    assert [g["action"] for g in p["new"]] == ["canvas_reindex"]
    assert fv.queue(["Maps/m.canvas", "Maps/n.canvas"]).status_code == 200
    assert sorted(fv.canv) == ["Maps/m.canvas", "Maps/n.canvas"]


def test_non_ascii_paths_queue_with_an_ascii_output_name(fv):
    rel = "00 – AUA_DS/Курс/note.md"
    _add(fv.vt, rel)
    (g,) = _plan(fv, [rel])["new"]
    assert g["paths"] == [rel] and g["jobs"][0]["params"]["output"].isascii()
    assert fv.queue([rel]).status_code == 200


def test_the_same_path_twice_is_planned_once(fv):
    (g,) = _plan(fv, ["Notes/a.md", "Notes/a.md", "notes\\a.md"])["new"]
    assert g["paths"] == ["Notes/a.md"]


def test_paths_no_lane_can_take_are_skipped_with_reasons(fv):
    p = _plan(fv, ["../x.md", "Notes/missing.md", "Notes/x.txt"])
    assert p["new"] == [] and p["refresh"] == []
    assert sorted(s["path"] for s in p["skipped"]) == ["../x.md", "Notes/missing.md", "Notes/x.txt"]
    assert all(s["reason"] for s in p["skipped"])


def test_queue_replans_on_the_server_and_refuses_an_empty_plan(fv):
    r = fv.queue(["Notes/x.txt"], new=[{"lane": "pdf", "jobs": [{"kind": "index_rebuild", "params": {}}]}])
    assert r.status_code == 400 and r.json()["error"].startswith("nothing to queue")
    assert fv.queued == []


# ---- review fixes: canvas refusals are planned or reported, never swallowed --------------

CANVAS = ('{"nodes":[{"id":"n1","type":"text","text":"A node with enough words to become one chunk of text, '
          'well past the canvas lane minimum chunk size.","x":0,"y":0,"width":100,"height":60}],"edges":[]}')


def test_the_plan_skips_a_canvas_the_reindex_chain_would_refuse(vt):
    for rel in ("Maps/x.canvas", "Old Maps/x.canvas"):
        (vt.vault / rel).parent.mkdir(parents=True, exist_ok=True)
        (vt.vault / rel).write_text(CANVAS, encoding="utf-8")
    r = vt.http.post("/api/ingest/from_vault/plan", json={"paths": ["Maps/x.canvas"]})
    assert r.status_code == 200, r.text
    p = r.json()
    assert p["new"] == [] and p["refresh"] == []
    (s,) = p["skipped"]
    assert s["path"] == "Maps/x.canvas" and "Old Maps/x.canvas" in s["reason"]


def test_a_skipped_canvas_reason_does_not_repeat_its_path(vt):
    # The page prints "<path> — <reason>": a reason that starts with the path says it twice.
    (vt.vault / "Boards").mkdir(parents=True, exist_ok=True)
    (vt.vault / "Boards/files.canvas").write_text(
        '{"nodes":[{"id":"f","type":"file","file":"a.md","x":0,"y":0,"width":9,"height":9}],"edges":[]}',
        encoding="utf-8")
    (s,) = vt.http.post("/api/ingest/from_vault/plan", json={"paths": ["Boards/files.canvas"]}).json()["skipped"]
    assert s["path"] == "Boards/files.canvas" and s["reason"].startswith("has no text node")


def test_a_canvas_refused_at_queue_time_is_reported_with_what_was_queued(fv, monkeypatch):
    from fastapi.responses import JSONResponse
    fv.vt.indexed["Maps/m.canvas"] = {"chunks": 2, "jsonls": ["canvas_chunks.jsonl"]}
    monkeypatch.setattr(fv.vt.m, "_canvas_reindex_jobs", lambda p, rel, checked=None:
                        JSONResponse({"ok": False, "error": "the index is busy"}, status_code=409))
    r = fv.queue(["Notes/a.md", "Maps/m.canvas"])
    assert r.status_code == 409, r.text
    b = r.json()
    assert b["ok"] is False and "the index is busy" in b["error"] and "Maps/m.canvas" in b["error"]
    assert b["queued_paths"] == ["Notes/a.md"]
    assert [x["path"] for x in b["refused"]] == ["Maps/m.canvas"]
    assert [k for k, _, _ in fv.queued] == ["ingest_md", "index_append"]


def test_a_successful_queue_names_the_paths_it_queued(fv):
    r = fv.queue(["Notes/a.md", "Notes/x.txt"])
    assert r.status_code == 200, r.text
    assert r.json()["queued_paths"] == ["Notes/a.md"]


def test_a_pdf_folder_group_whose_filter_reaches_another_folder_is_skipped(fv):
    _add(fv.vt, "Tech Books/b.pdf")                   # 'books/' + 'b.pdf' also matches this one
    p = _plan(fv, ["Books/b.pdf"])
    assert p["new"] == []
    (s,) = p["skipped"]
    assert "Tech Books/b.pdf" in s["reason"]


def test_the_queue_stops_at_the_first_refused_group(fv, monkeypatch):
    from fastapi.responses import JSONResponse
    fv.vt.indexed.update({"Maps/m.canvas": {"chunks": 2, "jsonls": ["c.jsonl"]},
                          "Maps/k.canvas": {"chunks": 1, "jsonls": ["c.jsonl"]}})
    _add(fv.vt, "Maps/k.canvas")
    seen = []
    monkeypatch.setattr(fv.vt.m, "_canvas_reindex_jobs", lambda p, rel, checked=None: seen.append(rel)
                        or JSONResponse({"ok": False, "error": "busy"}, status_code=409))
    r = fv.queue(["Maps/m.canvas", "Maps/k.canvas"])
    assert r.status_code == 409 and len(seen) == 1
    assert r.json()["queued_paths"] == [] and [x["path"] for x in r.json()["refused"]] == seen


def test_a_comma_in_one_notes_path_does_not_stop_the_others(fv):
    """The update job takes its files as one comma-separated list. The note with a comma was planned
    with the rest, and queueing then refused the whole group."""
    _add(fv.vt, "Notes/Ng, notes.md")
    for sf in ("Notes/a.md", "Notes/Ng, notes.md"):
        fv.vt.indexed[sf] = {"chunks": 1, "jsonls": ["chunks.jsonl"]}
    fv.vplan.update(enabled=True)
    p = _plan(fv, ["Notes/a.md", "Notes/Ng, notes.md"])
    (g,) = p["refresh"]
    assert g["paths"] == ["Notes/a.md"] == g["jobs"][0]["params"]["source_files"]
    (s,) = p["skipped"]
    assert s["path"] == "Notes/Ng, notes.md" and "comma" in s["reason"] and s["path"] not in s["reason"]
    assert fv.queue(["Notes/a.md", "Notes/Ng, notes.md"]).json()["queued_paths"] == ["Notes/a.md"]
