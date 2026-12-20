"""Console knowledge-map escalation: /api/km/inspect, /api/km/escalate, /api/km/maps*
(manage_api.py), and the restart an escalation's index_append asks for."""
import json
from types import SimpleNamespace

import fitz
import pytest

from src.utils.config_loader import Config


def _pdf(path, pages=2, text="Law on banks and custom"):
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"{text} page {i + 1}")
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def km(management_module, monkeypatch, tmp_path):
    """A vault with Custom's layout: the inbox lives OUTSIDE the vault."""
    m = management_module
    vault, inbox, staging = tmp_path / "vault", tmp_path / "inbox", tmp_path / "staging"
    (inbox / "_converted").mkdir(parents=True)
    vault.mkdir()
    monkeypatch.setattr(m, "CFG", Config({"parser": {"vault_path": str(vault), "skip_dirs": [".obsidian"]},
                                          "knowledge_map": {"staging_dir": str(staging)}}, tmp_path))
    monkeypatch.setattr(m, "_inbox", lambda: inbox)
    monkeypatch.setattr(m, "_converted_dir", lambda: inbox / "_converted")
    manifest: dict = {}
    monkeypatch.setattr(m, "build_manifest", lambda force=False: manifest)
    queued = []

    def enqueue(kind, params, after=""):
        job = m.Job(id=f"j{len(queued)}", kind=kind, argv=[], params=params, after=after)
        queued.append(job)
        return job
    monkeypatch.setattr(m, "enqueue", enqueue)
    monkeypatch.setattr(m, "_JOBS", {})
    monkeypatch.setattr(m, "_ORDER", [])
    return SimpleNamespace(m=m, vault=vault, inbox=inbox, staging=staging, manifest=manifest, queued=queued)


def _body(r):
    return json.loads(r.body) if hasattr(r, "body") else r


def _twin(km):
    fetched = _pdf(km.inbox / "_converted" / "old.cba.am__custom.pdf")
    twin = km.vault / "CBA Law On Custom.pdf"
    twin.write_bytes(fetched.read_bytes())
    return fetched, twin


def test_inspect_finds_the_vault_twin(km):
    _twin(km)
    r = km.m.km_inspect("old.cba.am__custom.pdf")
    assert r["ok"] and r["pages"] == 2
    assert r["source"]["kind"] == "twin" and r["source"]["rel"] == "CBA Law On Custom.pdf"
    assert r["can_index"] and not r["indexed"] and r["title"] == "CBA Law On Custom"
    assert r["mapped"] == [] and r["busy"] is None
    assert "vault copy" in r["source_note"]


def test_inspect_without_a_twin_outside_the_vault_cannot_map(km):
    _pdf(km.inbox / "_converted" / "x.pdf")
    r = km.m.km_inspect("x.pdf")
    assert r["ok"] and r["source"] is None and not r["can_index"]
    assert "outside the vault" in r["source_note"]
    r = _body(km.m.km_escalate(km.m.KmEscalateIn(name="x.pdf")))
    assert r["ok"] is False and "outside the vault" in r["error"] and km.queued == []


@pytest.mark.parametrize("name", ["../x.pdf", "a/b.pdf", "missing.pdf"])
def test_inspect_refuses_bad_names(km, name):
    r = km.m.km_inspect(name)
    assert r.status_code in (400, 404)


def test_escalate_indexes_the_vault_copy_then_maps_it(km):
    _, twin = _twin(km)
    r = km.m.km_escalate(km.m.KmEscalateIn(name="old.cba.am__custom.pdf"))
    assert r["ok"] and r["pages"] == "1-2" and r["folder"] == "cba-law-on-custom/pages-1-2"
    kinds = [j.kind for j in km.queued]
    assert kinds == ["ingest_pdfs", "index_append", "map"]
    ingest, append, mp = km.queued
    assert ingest.params["include_path"] == "CBA Law On Custom.pdf"
    assert ingest.params["include_files"] == ["CBA Law On Custom.pdf"]
    assert not ingest.params.get("archive_processed")          # never move a vault file
    assert append.after == ingest.id and append.params["restart_rag"] is True
    assert append.params["file"] == ingest.params["output"]
    from src.knowledge_map.staged import sha256_of
    assert mp.params == {"pdf": str(twin), "pages": "1-2", "title": "CBA Law On Custom",
                         "sha256": sha256_of(twin)}
    assert not mp.after                                         # a failed ingest must not block the map
    assert r["index"]["queued"] and any("Graph tab" in s for s in r["view"])


def test_escalate_map_only_or_already_indexed_queues_just_the_map(km):
    _twin(km)
    r = km.m.km_escalate(km.m.KmEscalateIn(name="old.cba.am__custom.pdf", index=False))
    assert [j.kind for j in km.queued] == ["map"] and not r["index"]["queued"]
    km.queued.clear()
    km.manifest["CBA Law On Custom.pdf"] = {}
    r = km.m.km_escalate(km.m.KmEscalateIn(name="old.cba.am__custom.pdf", pages="2-2", title="Law"))
    assert [j.kind for j in km.queued] == ["map"] and "already in the index" in r["index"]["note"]
    assert km.queued[0].params["pages"] == "2-2"


@pytest.mark.parametrize("pages", ["0-1", "2-1", "1-3", "x"])
def test_escalate_refuses_bad_pages(km, pages):
    _twin(km)
    r = km.m.km_escalate(km.m.KmEscalateIn(name="old.cba.am__custom.pdf", pages=pages))
    assert r.status_code == 400 and km.queued == []


def _staged_map(km, sha, pages=(1, 2), folder="cba-law-on-custom/pages-1-2"):
    d = km.staging / folder
    d.mkdir(parents=True)
    (d / "map.json").write_text(json.dumps({
        "source": {"file": "CBA Law On Custom.pdf", "sha256": sha, "pages": list(pages),
                   "title": "CBA Law On Custom"},
        "chapter": {"title": "Pages 1-2"}, "nodes": [], "edges": [], "canvas": "m (generated).canvas"}))
    (d / "m (generated).canvas").write_text(json.dumps({"nodes": [], "edges": []}))
    (d / ".work").mkdir()
    return d


def test_a_second_escalation_of_the_same_pages_is_refused_until_replace(km):
    fetched, _ = _twin(km)
    from src.knowledge_map.staged import sha256_of
    d = _staged_map(km, sha256_of(fetched))
    r = km.m.km_escalate(km.m.KmEscalateIn(name="old.cba.am__custom.pdf"))
    assert r.status_code == 409 and _body(r)["already_mapped"]["path"] == "cba-law-on-custom/pages-1-2"
    assert km.queued == []
    assert km.m.km_inspect("old.cba.am__custom.pdf")["mapped"][0]["path"] == "cba-law-on-custom/pages-1-2"
    r = km.m.km_escalate(km.m.KmEscalateIn(name="old.cba.am__custom.pdf", replace=True))
    assert r["ok"] and not d.exists()                          # old map AND its checkpoints gone
    assert [j.kind for j in km.queued][-1] == "map"


def test_a_running_map_of_the_same_document_is_a_409(km):
    _, twin = _twin(km)
    m = km.m
    job = m.Job(id="busy1", kind="map", argv=[], params={"pdf": str(twin), "pages": "1-2"}, status="running")
    m._JOBS["busy1"] = job
    m._ORDER.append("busy1")
    r = m.km_escalate(m.KmEscalateIn(name="old.cba.am__custom.pdf"))
    assert r.status_code == 409 and _body(r)["busy"]["job_id"] == "busy1" and km.queued == []


def test_rebuild_never_overwrites_another_documents_map(km):
    """Review finding: Rebuild under another book's title used to delete that book's map."""
    _twin(km)
    other = _staged_map(km, "ef" * 32, folder="other-book/pages-1-2")
    for replace in (False, True):
        r = km.m.km_escalate(km.m.KmEscalateIn(name="old.cba.am__custom.pdf", title="Other Book",
                                               replace=replace))
        assert r.status_code == 409 and "another document" in _body(r)["error"]
    assert (other / "map.json").is_file() and km.queued == []


def test_a_running_map_queued_with_a_relative_path_or_same_bytes_is_busy(km):
    """Review finding: the map form sends vault-relative paths; an escalation of a byte-identical
    file must still see the running job."""
    fetched, _ = _twin(km)
    m = km.m
    m._JOBS["rel1"] = m.Job(id="rel1", kind="map", argv=[], params={"pdf": "CBA Law On Custom.pdf"},
                            status="queued")
    m._ORDER.append("rel1")
    r = m.km_escalate(m.KmEscalateIn(name="old.cba.am__custom.pdf"))
    assert r.status_code == 409 and _body(r)["busy"]["job_id"] == "rel1"
    m._JOBS["rel1"].status = "done"
    from src.knowledge_map.staged import sha256_of
    m._JOBS["sha1"] = m.Job(id="sha1", kind="map", argv=[], params={"pdf": "/elsewhere/x.pdf",
                            "sha256": sha256_of(fetched)}, status="running")
    m._ORDER.append("sha1")
    assert m.km_escalate(m.KmEscalateIn(name="old.cba.am__custom.pdf")).status_code == 409
    assert km.queued == []


def test_no_index_when_the_scoped_ingest_would_take_other_vault_pdfs(km):
    """Review finding: include_path is a substring and include_files a name, so a root-level
    twin's scope also matches same-named PDFs in subfolders: map only, and say why."""
    _, twin = _twin(km)
    (km.vault / "Archive").mkdir()
    (km.vault / "Archive" / twin.name).write_bytes(b"%PDF-1.4 an older edition")
    r = km.m.km_escalate(km.m.KmEscalateIn(name="old.cba.am__custom.pdf"))
    assert [j.kind for j in km.queued] == ["map"] and "share the name" in r["index"]["note"]


def test_maps_list_open_and_remove(km):
    _staged_map(km, "ab" * 32)
    r = km.m.km_maps()
    assert [x["path"] for x in r["maps"]] == ["cba-law-on-custom/pages-1-2"]
    r = km.m.km_map_canvas("cba-law-on-custom/pages-1-2")
    assert r["ok"] and r["data"] == {"nodes": [], "edges": []}
    for bad in ("../x/y", "cba-law-on-custom", "a/b/c"):
        assert km.m.km_map_canvas(bad).status_code == 400
        assert km.m.km_map_delete(km.m.KmMapPathIn(path=bad)).status_code == 400
    assert km.m.km_map_delete(km.m.KmMapPathIn(path="cba-law-on-custom/pages-1-2"))["ok"]
    assert km.m.km_maps()["maps"] == [] and km.staging.exists()
    assert km.m.km_map_delete(km.m.KmMapPathIn(path="cba-law-on-custom/pages-1-2")).status_code == 404


def test_main_vault_layout_maps_the_fetched_copy_inside_the_vault(management_module, monkeypatch, tmp_path):
    """Inbox INSIDE the vault (the main vault): no twin -> the fetched copy itself, never indexed;
    the fetched copy is never its own twin."""
    m = management_module
    vault = tmp_path / "vault"
    inbox = vault / "Inbox"
    fetched = _pdf(inbox / "_converted" / "a.pdf")
    monkeypatch.setattr(m, "CFG", Config({"parser": {"vault_path": str(vault), "skip_dirs": []},
                                          "knowledge_map": {"staging_dir": str(tmp_path / "st")}}, tmp_path))
    monkeypatch.setattr(m, "_inbox", lambda: inbox)
    monkeypatch.setattr(m, "_converted_dir", lambda: inbox / "_converted")
    monkeypatch.setattr(m, "build_manifest", lambda force=False: {})
    r = m.km_inspect("a.pdf")
    assert r["source"] == {"kind": "fetched", "rel": "Inbox/_converted/a.pdf", "path": str(fetched)}
    assert not r["can_index"]


def test_only_a_successful_append_that_asks_restarts_the_query_api(management_module):
    m = management_module
    job = m.Job(id="a", kind="index_append", argv=[], params={"file": "x", "restart_rag": True})
    assert m._wants_rag_restart(job, False)
    assert not m._wants_rag_restart(m.Job(id="b", kind="index_append", argv=[], params={"file": "x"}), False)
    assert m._wants_rag_restart(m.Job(id="c", kind="index_append", argv=[], params={}), "true")


def test_km_routes_are_tiered(management_module):
    eps = management_module.api_schema()["endpoints"]
    assert eps["POST /api/km/escalate"]["permission"] == "mutating"
    assert eps["POST /api/km/maps/delete"]["permission"] == "destructive"
    assert eps["GET /api/km/maps"]["permission"] == "read"


def test_one_unreadable_map_is_named_beside_the_others(km):
    """The map list and the versioning scan read every staged map."""
    from src.versioning.scan import maps_outdated
    _staged_map(km, "ab" * 32)
    torn = km.staging / "torn" / "pages-1-2"
    torn.mkdir(parents=True)
    (torn / "map.json").write_text('{"sou', encoding="utf-8")
    r = km.m.km_maps()
    assert [x["path"] for x in r["maps"]] == ["cba-law-on-custom/pages-1-2"]
    assert [x["map"] for x in r["maps_skipped"]] == ["torn/pages-1-2"]
    assert [x["path"] for x in maps_outdated(km.m.CFG, km.vault)] == ["cba-law-on-custom/pages-1-2"]
