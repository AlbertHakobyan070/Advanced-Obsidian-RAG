"""The console's delete reaches every store a chunk lives in (slice B, task 4).

Run:  python -m pytest tests/test_delete_all_collections.py -q

A document delete used to leave the chunk in every collection but the active one
(eg2 re-embeds, the HyPE questions, the graph twin), in the HyPE sidecar and in the
parents sidecar, and it rewrote the JSONLs with no backup. Real Chroma stores and
JSONLs under tmp_path; manage_api is pointed at them with monkeypatched globals.
"""
import ast
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from eval.bench.questions import question_from_dict, save_suite
from src import index_ops
from src.embeddings.registry import EmbeddingSpec
from src.embeddings.sidecar import make_sidecar, write_sidecar
from src.utils.chroma_client import persistent_client
from src.utils.config_loader import Config

pytest.importorskip("chromadb")

ACTIVE, EG2, HYPE = "obsidian_vault", "obsidian_vault_eg2_l1024", "hype_questions"


@pytest.fixture(autouse=True)
def _release_chroma_stores():
    """A store's loaded collections hold C-runtime file streams (4 per HNSW
    segment, of 512 per process) until its System stops, and nothing here closes
    them. Stop the stores this test opened, so later fopen users in the same run
    (PyMuPDF in test_web_import_ocr.py) are not starved."""
    from chromadb.api.shared_system_client import SharedSystemClient
    before = set(SharedSystemClient._identifier_to_system)
    yield
    for key in set(SharedSystemClient._identifier_to_system) - before:
        SharedSystemClient._identifier_to_refcount.pop(key, None)
        SharedSystemClient._identifier_to_system.pop(key).stop()


def _lines(*records):
    return "".join(json.dumps(r) + "\n" for r in records).encode("utf-8")


def _chunk(doc_id, source):
    return {"doc_id": doc_id, "text": "text " + doc_id, "metadata": {"source_file": source}}


@pytest.fixture
def world(management_module, tmp_path, monkeypatch):
    """Three collections and four JSONLs, each holding rows for a.md and b.md, with
    manage_api pointed at them."""
    m = management_module
    data = tmp_path / "data"
    data.mkdir()
    cfg = Config({"paths": {"chunks_file": str(data / "chunks.jsonl"),
                            "chroma_dir": str(tmp_path / "chroma"), "collection_name": ACTIVE},
                  "retrieval": {"parents_file": str(data / "parents_md.jsonl")}}, tmp_path)
    files = {
        "chunks.jsonl": _lines(_chunk("a1", "a.md"), _chunk("a2", "a.md"), _chunk("b1", "b.md")),
        "pdf_chunks.jsonl": _lines(_chunk("p1", "b.md")),
        "hype_questions.jsonl": _lines({"doc_id": "a1", "source_file": "a.md", "questions": ["q?"]},
                                       {"doc_id": "b1", "source_file": "b.md", "questions": ["q?"]}),
        "parents_md.jsonl": _lines({"parent_id": "pa", "source_file": "a.md", "text": "A"},
                                   {"parent_id": "pb", "source_file": "b.md", "text": "B"},
                                   {"parent_id": "pb2", "source_file": "b.md", "text": "B2"}),
    }
    for name, raw in files.items():
        (data / name).write_bytes(raw)

    client = persistent_client(cfg.path("paths.chroma_dir"))

    def fill(name, dim, rows):
        col = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
        col.add(ids=[i for i, _ in rows], embeddings=[[1.0] + [0.0] * (dim - 1)] * len(rows),
                documents=[i for i, _ in rows], metadatas=[{"source_file": s} for _, s in rows])
        return col

    main = fill(ACTIVE, 3, [("a1", "a.md"), ("a2", "a.md"), ("b1", "b.md")])
    eg2 = fill(EG2, 4, [("a1", "a.md"), ("a2", "a.md"), ("b1", "b.md")])
    hype = fill(HYPE, 3, [("a1::q0", "a.md"), ("a1::q1", "a.md"), ("b1::q0", "b.md")])

    monkeypatch.setattr(m, "CFG", cfg)
    monkeypatch.setattr(m, "COLLECTION", ACTIVE)
    monkeypatch.setattr(m, "DATA_DIR", data)
    monkeypatch.setattr(m, "MANIFEST_CACHE", tmp_path / "manifest.json")
    monkeypatch.setattr(m, "EVAL_SETS_DIR", tmp_path / "sets")    # never the real eval/sets
    return SimpleNamespace(m=m, cfg=cfg, client=client, data=data, files=files,
                           main=main, eg2=eg2, hype=hype, chroma=cfg.path("paths.chroma_dir"))


def _ids(col, source):
    return sorted(col.get(where={"source_file": source}, include=[])["ids"])


def _bak(data, name, tag="delete"):
    (found,) = data.glob(f"{name}.{tag}-*.bak")
    return found


def test_delete_reaches_every_collection(world):
    deleted = world.m._chroma_delete_by_source({"a.md"})

    assert deleted == 2                                            # the ACTIVE count
    for col, kept in ((world.main, ["b1"]), (world.eg2, ["b1"]), (world.hype, ["b1::q0"])):
        assert _ids(col, "a.md") == [], col.name                   # gone from ALL three
        assert _ids(col, "b.md") == kept, col.name                 # the other file is intact


def test_delete_drops_hype_sidecar_rows(world):
    removed = world.m._jsonl_remove_sources({"a.md"}, {"chunks.jsonl"})

    assert removed["chunks.jsonl"] == 2 and removed["hype_questions.jsonl"] == 1
    assert world.data.joinpath("hype_questions.jsonl").read_bytes() == _lines(
        {"doc_id": "b1", "source_file": "b.md", "questions": ["q?"]})
    # every rewrite keeps its original beside it
    assert _bak(world.data, "hype_questions.jsonl").read_bytes() == world.files["hype_questions.jsonl"]
    assert _bak(world.data, "chunks.jsonl").read_bytes() == world.files["chunks.jsonl"]
    assert world.data.joinpath("pdf_chunks.jsonl").read_bytes() == world.files["pdf_chunks.jsonl"]
    assert not list(world.data.glob("pdf_chunks.jsonl.*"))         # a file with no match is not touched


def test_delete_drops_parents_rows(world):
    removed = world.m._jsonl_remove_sources({"a.md"}, {"chunks.jsonl"})

    assert removed["parents_md.jsonl"] == 1
    assert world.data.joinpath("parents_md.jsonl").read_bytes() == _lines(
        {"parent_id": "pb", "source_file": "b.md", "text": "B"},
        {"parent_id": "pb2", "source_file": "b.md", "text": "B2"})
    assert _bak(world.data, "parents_md.jsonl").read_bytes() == world.files["parents_md.jsonl"]


def test_delete_refuses_while_a_collection_is_building(world):
    write_sidecar(world.chroma, EG2, make_sidecar(
        EmbeddingSpec("local", "local", "fake/m"), collection=EG2, role="chunks",
        status="building", dimension=4, count=1, written_by="rebuild-into"))
    client = TestClient(world.m.app, base_url="http://127.0.0.1")

    r = client.post("/api/documents/delete", json={"source_files": ["a.md"], "rebuild": False})

    assert r.status_code == 409
    assert "building" in r.json()["error"] and EG2 in r.json()["error"]
    assert (world.main.count(), world.eg2.count(), world.hype.count()) == (3, 3, 3)
    for name, raw in world.files.items():
        assert world.data.joinpath(name).read_bytes() == raw       # not a byte moved
    assert not list(world.data.glob("*.bak"))


def test_delete_endpoint_end_to_end(world):
    client = TestClient(world.m.app, base_url="http://127.0.0.1")

    r = client.post("/api/documents/delete", json={"source_files": ["a.md"], "rebuild": False})

    body = r.json()
    assert r.status_code == 200 and body["ok"] is True
    assert body["chroma_deleted"] == 2
    assert body["jsonl_removed"] == {"chunks.jsonl": 2, "hype_questions.jsonl": 1,
                                     "parents_md.jsonl": 1}
    assert _ids(world.eg2, "a.md") == [] and _ids(world.hype, "a.md") == []
    assert world.main.count() == 1


def _question(qid, gold_file, status="draft"):
    return question_from_dict({
        "id": qid, "question": f"Question text for {qid}?", "suite": "lexical", "tier": "T1",
        "split": "dev", "answerable": True, "gold": [{"file": gold_file}],
        "nuggets": ["n"], "expect_course": None,
        "provenance": {"author": "draft", "drafted_by": "test", "seed_chunks": ["x"],
                       "status": status, "reviewed_at": None}, "notes": ""}, "test")


def test_delete_names_the_eval_questions_whose_gold_cites_a_deleted_source(world):
    """A warning, not a refusal: the rows go, and the response lists the gold to fix.
    'A.MD' vs 'a.md' proves the match goes through norm_file, not a raw substring;
    a rejected question citing it is not listed (its gold is not going to be fixed)."""
    world.m.EVAL_SETS_DIR.mkdir()
    save_suite(world.m.EVAL_SETS_DIR / "lexical.yaml",
               [_question("lex-0001", "A.MD"), _question("lex-0002", "b.md"),
                _question("lex-0003", "A.MD", status="rejected")])
    client = TestClient(world.m.app, base_url="http://127.0.0.1")

    r = client.post("/api/documents/delete", json={"source_files": ["a.md"], "rebuild": False})

    assert r.status_code == 200 and r.json()["ok"] is True
    assert r.json()["eval_gold"] == ["lex-0001"]
    assert world.main.count() == 1


def test_a_broken_sets_file_fails_the_delete_before_anything_is_deleted(world):
    world.m.EVAL_SETS_DIR.mkdir()
    world.m.EVAL_SETS_DIR.joinpath("lexical.yaml").write_text("{}\n", encoding="utf-8")
    client = TestClient(world.m.app, base_url="http://127.0.0.1")

    r = client.post("/api/documents/delete", json={"source_files": ["a.md"], "rebuild": False})

    assert r.status_code == 500 and "lexical.yaml" in r.json()["error"]
    assert (world.main.count(), world.eg2.count(), world.hype.count()) == (3, 3, 3)
    for name, raw in world.files.items():
        assert world.data.joinpath(name).read_bytes() == raw


def test_delete_spares_the_chunk_files_named_in_keep_jsonls(world):
    """The append refusal's REPLACE recipe (review B2-1): the file waiting to be appended is
    a *_chunks.jsonl like any other, so the delete must be told to leave it alone."""
    client = TestClient(world.m.app, base_url="http://127.0.0.1")
    world.data.joinpath("inbox_new_chunks.jsonl").write_bytes(_lines(_chunk("a9", "a.md")))

    r = client.post("/api/documents/delete", json={"source_files": ["a.md"], "rebuild": False,
                                                   "keep_jsonls": ["INBOX_NEW_CHUNKS.JSONL"]})

    assert r.status_code == 200 and r.json()["jsonl_removed"]["chunks.jsonl"] == 2
    assert "inbox_new_chunks.jsonl" not in r.json()["jsonl_removed"]
    assert world.data.joinpath("inbox_new_chunks.jsonl").read_bytes() == _lines(_chunk("a9", "a.md"))
    assert not list(world.data.glob("inbox_new_chunks.jsonl.*"))


def test_keep_jsonls_naming_no_chunk_file_is_refused_before_anything_is_deleted(world):
    """A typo would silently leave the incoming file unprotected."""
    client = TestClient(world.m.app, base_url="http://127.0.0.1")

    r = client.post("/api/documents/delete", json={"source_files": ["a.md"], "rebuild": False,
                                                   "keep_jsonls": ["inbox_typo_chunks.jsonl"]})

    assert r.status_code == 400 and "inbox_typo_chunks.jsonl" in r.json()["error"]
    assert (world.main.count(), world.eg2.count(), world.hype.count()) == (3, 3, 3)
    for name, raw in world.files.items():
        assert world.data.joinpath(name).read_bytes() == raw


def test_a_failure_in_another_collection_leaves_the_active_one_untouched(world, monkeypatch):
    """The active collection is deleted LAST (review T9): a failure before it leaves the
    served collection whole, and a retry heals."""
    from chromadb.api.models.Collection import Collection
    real = Collection.delete

    def delete(self, *a, **kw):
        if self.name == EG2:
            raise RuntimeError("injected eg2 failure")
        return real(self, *a, **kw)
    monkeypatch.setattr(Collection, "delete", delete)

    with pytest.raises(RuntimeError, match="injected eg2 failure"):
        world.m._chroma_delete_by_source({"a.md"})

    assert world.main.count() == 3 and _ids(world.main, "a.md") == ["a1", "a2"]
    monkeypatch.setattr(Collection, "delete", real)
    assert world.m._chroma_delete_by_source({"a.md"}) == 2           # the retry finishes it
    assert _ids(world.eg2, "a.md") == [] and _ids(world.main, "a.md") == []


def test_a_delete_of_more_than_a_hundred_sources_reaches_them_all(world):
    """Sources are looked up 100 at a time (review T9): B-ops deletes 160+ in one request."""
    names = [f"bulk/{n:03d}.md" for n in range(150)]
    for col, dim in ((world.main, 3), (world.eg2, 4), (world.hype, 3)):
        col.add(ids=[f"{col.name}-{n}" for n in names], embeddings=[[1.0] + [0.0] * (dim - 1)] * 150,
                documents=names, metadatas=[{"source_file": n} for n in names])

    assert world.m._chroma_delete_by_source(set(names)) == 150

    for col in (world.main, world.eg2, world.hype):
        assert col.get(where={"source_file": {"$in": names}}, include=[])["ids"] == [], col.name
        assert col.count() == 3                                      # a.md and b.md untouched


def _delete(world):
    client = TestClient(world.m.app, base_url="http://127.0.0.1")
    return client.post("/api/documents/delete", json={"source_files": ["a.md"], "rebuild": False})


def _assert_chroma_gone_jsonl_kept(world, r):
    """The delete is NOT atomic across stores: Chroma went first, so a chunk file that
    cannot be rewritten leaves the rows in the JSONL (and the next BM25 rebuild would
    resurrect them in the sparse index only). The answer must say that, not "nothing
    changed", and a repeat of the same request must finish the job."""
    body = r.json()
    assert r.status_code == 409 and body["ok"] is False
    assert body["chroma_deleted"] == 2
    assert "ALREADY deleted" in body["error"] and "repeat" in body["error"]
    assert "nothing changed" not in body["error"] and "nothing was changed" not in body["error"]
    assert _ids(world.main, "a.md") == [] and _ids(world.eg2, "a.md") == []
    assert world.data.joinpath("chunks.jsonl").read_bytes() == world.files["chunks.jsonl"]


def test_delete_says_so_when_a_chunk_file_cannot_be_rewritten(world, monkeypatch):
    real = world.m.rewrite_jsonl

    def locked(path, fix, **kw):
        if Path(path).name == "chunks.jsonl":
            raise PermissionError(13, "Access is denied")          # os.replace onto an open file
        return real(path, fix, **kw)
    monkeypatch.setattr(world.m, "rewrite_jsonl", locked)

    _assert_chroma_gone_jsonl_kept(world, _delete(world))

    monkeypatch.setattr(world.m, "rewrite_jsonl", real)            # the lock is gone: a repeat heals
    r = _delete(world)
    assert r.status_code == 200 and r.json()["chroma_deleted"] == 0
    assert r.json()["jsonl_removed"]["chunks.jsonl"] == 2


@pytest.mark.skipif(sys.platform != "win32",
                    reason="only Windows refuses os.replace onto a file another handle holds open")
def test_delete_with_a_chunk_file_really_held_open(world):
    """The real lock: a running index --append streams chunks.jsonl while the user deletes."""
    with open(world.data / "chunks.jsonl", "rb"):
        r = _delete(world)

    _assert_chroma_gone_jsonl_kept(world, r)


# ---- retag: the same reach as delete --------------------------------------------------

def _retag(world):
    client = TestClient(world.m.app, base_url="http://127.0.0.1")
    return client.post("/api/documents/retag", json={"source_files": ["a.md"], "domain": "db",
                                                     "add_tags": ["x"], "rebuild": False})


def test_retag_reaches_every_chunk_collection(world):
    """A console retag used to update the active collection only: the eg2 re-embeds kept
    the old metadata until the next --rebuild-into synced it."""
    r = _retag(world)

    body = r.json()
    assert r.status_code == 200 and body["ok"] is True
    assert body["rows_changed"] == 2 and body["chroma_updated"] == 2       # the ACTIVE count
    assert body["chroma_updated_by_collection"] == {EG2: 2, ACTIVE: 2}     # HyPE is not a chunk store
    assert list(body["chroma_updated_by_collection"])[-1] == ACTIVE        # the active one goes last
    for col in (world.main, world.eg2):
        got = col.get(ids=["a1", "a2", "b1"], include=["metadatas"])
        meta = dict(zip(got["ids"], got["metadatas"]))
        assert meta["a1"]["domain"] == meta["a2"]["domain"] == "db", col.name
        assert meta["a1"]["tags"] == "x", col.name
        assert "domain" not in meta["b1"], col.name                        # the other file is intact
    assert all(m == {"source_file": "a.md"} for m in
               world.hype.get(where={"source_file": "a.md"}, include=["metadatas"])["metadatas"])


def test_retag_keeps_a_bak_of_every_rewritten_jsonl(world):
    _retag(world)

    assert _bak(world.data, "chunks.jsonl", tag="retag").read_bytes() == world.files["chunks.jsonl"]
    rows = [json.loads(l) for l in world.data.joinpath("chunks.jsonl").read_text().splitlines()]
    assert [r["metadata"].get("domain") for r in rows] == ["db", "db", None]
    assert not list(world.data.glob("pdf_chunks.jsonl.*"))         # b.md only: not touched


@pytest.mark.parametrize("route", ["delete", "retag"])
def test_an_unreadable_fingerprint_is_a_refusal_that_says_nothing_was_changed(world, route):
    """A damaged <collection>.embedding.json answered a delete with "the other collections may
    already have lost the rows, repeat the request": nothing was deleted, and the repeat failed
    the same way. A retag was a bare 500."""
    (world.chroma / f"{EG2}.embedding.json").write_text("{not json", encoding="utf-8")

    r = _delete(world) if route == "delete" else _retag(world)

    err = r.json()["error"]
    assert r.status_code == 409 and f"{EG2}.embedding.json" in err and "nothing was changed" in err
    assert "may already have lost" not in err
    assert (world.main.count(), world.eg2.count(), world.hype.count()) == (3, 3, 3)
    for name, raw in world.files.items():
        assert world.data.joinpath(name).read_bytes() == raw


def test_a_retag_waits_for_an_index_writer_as_a_delete_does(world, monkeypatch):
    """An append running or queued writes the old labels back: 409 naming the job, nothing changed."""
    monkeypatch.setitem(world.m._JOBS, "busy1", world.m.Job(id="busy1", kind="index_append", argv=[],
                                                            params={}, status="queued"))
    r = _retag(world)
    assert r.status_code == 409 and "job busy1 (index_append, queued)" in r.json()["error"]
    assert "Nothing was changed" in r.json()["error"]
    for name, raw in world.files.items():
        assert world.data.joinpath(name).read_bytes() == raw
    assert "domain" not in world.main.get(ids=["a1"], include=["metadatas"])["metadatas"][0]


def test_a_retag_does_not_wait_for_a_keyword_rebuild(world, monkeypatch):
    """A retag queues that rebuild itself, so the next one was refused for minutes. The rebuild only
    reads: a retag during it queues another, which reads the new labels."""
    monkeypatch.setitem(world.m._JOBS, "busy1", world.m.Job(id="busy1", kind="rebuild_bm25", argv=[],
                                                            params={}, status="running"))
    assert _retag(world).status_code == 200
    assert world.main.get(ids=["a1"], include=["metadatas"])["metadatas"][0]["domain"] == "db"


def test_a_retag_that_meets_an_open_chunk_file_says_what_to_do(world, monkeypatch):
    """Windows refuses to replace a file the rebuild is reading: 409, the served index untouched."""
    def held(path, fix, **kw):
        raise PermissionError(13, "Access is denied", str(path))
    monkeypatch.setattr(world.m, "rewrite_jsonl", held)
    r = _retag(world)
    assert r.status_code == 409 and "retag again" in r.json()["error"]
    assert "domain" not in world.main.get(ids=["a1"], include=["metadatas"])["metadatas"][0]


def test_retag_refuses_while_a_collection_is_building(world):
    write_sidecar(world.chroma, EG2, make_sidecar(
        EmbeddingSpec("local", "local", "fake/m"), collection=EG2, role="chunks",
        status="building", dimension=4, count=1, written_by="rebuild-into"))

    r = _retag(world)

    assert r.status_code == 409 and EG2 in r.json()["error"]
    for name, raw in world.files.items():
        assert world.data.joinpath(name).read_bytes() == raw       # not a byte moved
    assert not list(world.data.glob("*.bak"))
    assert "domain" not in world.main.get(ids=["a1"], include=["metadatas"])["metadatas"][0]


# ---- review 0.36, item 8 ----

@pytest.mark.parametrize("kind, status", [("index_append", "running"), ("ingest_pdfs", "queued"),
                                          ("ingest_md", "running"), ("rebuild_bm25", "running"),
                                          # review 0.36.x: the jobs the first list missed
                                          ("versions_update", "running"), ("versions_update", "queued"),
                                          ("index_rebuild", "queued"), ("build_hype", "running"),
                                          ("graph_embed", "queued"), ("ocrstudio_ingest", "running"),
                                          ("build_tantivy", "running")])
def test_a_delete_waits_for_a_queued_or_running_index_writer(world, monkeypatch, kind, status):
    """Only a re-embed (status building) was checked: a delete during an `index --append` or an
    ingest was undone by the job's later batches (dense re-upserted, sparse rebuilt from the
    cleaned JSONL: drift). 409 naming the job, before anything is deleted. The list missed the
    other jobs that write what a delete rewrites: a versions update (chunk JSONLs, parents
    sidecar), a full index, HyPE, the graph twin and an OCR Studio ingest."""
    job = world.m.Job(id="busy1", kind=kind, argv=[], params={}, status=status)
    monkeypatch.setitem(world.m._JOBS, job.id, job)

    r = _delete(world)

    assert r.status_code == 409, "the delete ran beside an index-writing job"
    assert "busy1" in r.json()["error"] and kind in r.json()["error"]
    assert (world.main.count(), world.eg2.count(), world.hype.count()) == (3, 3, 3)
    for name, raw in world.files.items():
        assert world.data.joinpath(name).read_bytes() == raw


def test_finished_jobs_and_other_kinds_leave_a_delete_alone(world, monkeypatch):
    for jid, kind, status in (("j1", "index_append", "done"), ("j2", "ingest_pdfs", "failed"),
                              ("j3", "fetch_web", "running"), ("j4", "rebuild_bm25", "interrupted")):
        monkeypatch.setitem(world.m._JOBS, jid, world.m.Job(id=jid, kind=kind, argv=[], params={},
                                                            status=status))
    assert _delete(world).status_code == 200


@pytest.mark.parametrize("kind", ["rebuild_bm25", "build_tantivy"])
def test_a_queued_sparse_rebuild_does_not_block_a_delete(world, monkeypatch, kind):
    """A rebuild still waiting in the queue (behind a job that does not block deletes) only reads
    what the delete leaves, when it runs, so it does not block. In practice an idle worker starts
    the rebuild a delete queues within milliseconds, and a running one does block (the parametrized
    test above, and the running-rebuild test below): delete several documents in one request."""
    monkeypatch.setitem(world.m._JOBS, "q1", world.m.Job(id="q1", kind=kind, argv=[], params={},
                                                         status="queued"))
    r = _delete(world)
    assert r.status_code == 200, f"a queued {kind} blocked the delete: {r.json()}"
    assert _ids(world.main, "a.md") == []


def test_a_rebuild_still_waiting_behind_another_job_does_not_block_a_second_delete(world, monkeypatch):
    """A rebuild still waiting behind another job does not block. The stand-in queue is a worker
    busy with a job that does not block a delete (a web fetch, an eval run): the first delete's
    rebuild_bm25 waits in it (and never runs here, so no real rebuild_bm25.py starts), the second
    delete goes ahead, and the waiting rebuild reads what both left. With an idle worker the rebuild
    is running by then, and the second delete is a 409 (the next test)."""
    queued = []
    monkeypatch.setattr(world.m, "_JOBS", {})
    monkeypatch.setattr(world.m, "_ORDER", [])
    monkeypatch.setattr(world.m, "_QUEUE", SimpleNamespace(put=queued.append))
    monkeypatch.setattr(world.m, "_write_job_record", lambda job: None)
    client = TestClient(world.m.app, base_url="http://127.0.0.1")

    first = client.post("/api/documents/delete", json={"source_files": ["a.md"], "rebuild": True})
    second = client.post("/api/documents/delete", json={"source_files": ["b.md"], "rebuild": True})

    assert first.status_code == 200 and first.json()["rebuild_job"]
    assert second.status_code == 200, f"the first delete's queued rebuild blocked it: {second.json()}"
    assert [world.m._JOBS[j].kind for j in queued] == ["rebuild_bm25", "rebuild_bm25"]
    assert all(world.m._JOBS[j].status == "queued" for j in queued)
    assert world.main.count() == 0


def test_a_delete_meets_the_first_ones_rebuild_running_and_is_refused_naming_it(world, monkeypatch):
    """What the console really meets. Its Delete always sends rebuild: true, and an idle worker
    starts that rebuild_bm25 within milliseconds, so the next delete finds it RUNNING: a reader of
    the JSONLs the delete would rewrite (on Windows it holds one open, and the replace would fail
    after Chroma had already lost the rows). A 409 naming it, nothing of b.md touched, until it ends."""
    queued = []
    monkeypatch.setattr(world.m, "_JOBS", {})
    monkeypatch.setattr(world.m, "_ORDER", [])
    monkeypatch.setattr(world.m, "_QUEUE", SimpleNamespace(put=queued.append))
    monkeypatch.setattr(world.m, "_write_job_record", lambda job: None)
    client = TestClient(world.m.app, base_url="http://127.0.0.1")

    first = client.post("/api/documents/delete", json={"source_files": ["a.md"], "rebuild": True})
    job = world.m._JOBS[first.json()["rebuild_job"]]
    job.status = "running"                       # what _worker sets as it takes the job off the queue
    second = client.post("/api/documents/delete", json={"source_files": ["b.md"], "rebuild": True})

    assert second.status_code == 409, "a delete ran beside the first one's running rebuild"
    assert f"job {job.id} (rebuild_bm25, running)" in second.json()["error"]
    assert _ids(world.main, "b.md") == ["b1"] and _ids(world.eg2, "b.md") == ["b1"]
    assert world.data.joinpath("pdf_chunks.jsonl").read_bytes() == world.files["pdf_chunks.jsonl"]
    assert queued == [job.id]                    # the refused delete queued no rebuild of its own
    job.status = "done"                          # finished: the same delete now goes ahead
    third = client.post("/api/documents/delete", json={"source_files": ["b.md"], "rebuild": True})
    assert third.status_code == 200 and _ids(world.main, "b.md") == []


def test_a_chroma_failure_part_way_is_a_500_saying_what_may_be_gone(world, monkeypatch):
    """It answered 200 with ok: false, though the other collections may already have lost the
    rows: now the answer the canvas and OCR Studio replaces give (_chroma_delete_failed)."""
    def boom(sources):
        raise RuntimeError("injected failure")
    monkeypatch.setattr(world.m, "_chroma_delete_by_source", boom)

    r = _delete(world)

    assert r.status_code == 500, "a part-way Chroma failure still answered 200"
    assert "part way" in r.json()["error"] and "injected failure" in r.json()["error"]


# ---- one writer of the stores at a time (manage_api._store_claim) ----


def _post(m, what, source, **more):
    return TestClient(m.app, base_url="http://127.0.0.1").post(
        f"/api/documents/{what}", json={"source_files": [source], "rebuild": False, **more})


def _in_file(world, source):
    return [r["doc_id"] for r in map(json.loads, world.data.joinpath("chunks.jsonl").read_text("utf-8").splitlines())
            if r["metadata"]["source_file"] == source]


@pytest.fixture
def held(world, monkeypatch):
    """Runs the first request up to its backup of chunks.jsonl (read done, replace not) and holds it there."""
    reached, go, real = threading.Event(), threading.Event(), index_ops.backup_jsonl

    def backup(path, tag):
        if not reached.is_set():
            reached.set()
            assert go.wait(30), "the test never released the first request"
        return real(path, tag)
    monkeypatch.setattr(index_ops, "backup_jsonl", backup)
    answer, threads = {}, []

    def start(*args, **more):
        t = threading.Thread(target=lambda: answer.update(r=_post(world.m, *args, **more)))
        threads.append(t)
        t.start()
        assert reached.wait(30), "the first request never reached its rewrite"

    def finish():
        go.set()
        threads[0].join(30)
        return answer["r"]
    yield SimpleNamespace(start=start, finish=finish)
    go.set()
    for t in threads:
        t.join(30)


@pytest.mark.parametrize("first, more", [("delete", {}), ("retag", {"domain": "db"})])
def test_a_delete_that_was_confirmed_stays_deleted(world, held, first, more):
    held.start(first, "b.md", **more)
    second = _post(world.m, "delete", "a.md")
    assert held.finish().status_code == 200

    if second.status_code == 200:                     # whoever is told "deleted" must find it deleted
        assert _in_file(world, "a.md") == _ids(world.main, "a.md") == [], "the other request put a.md back"
    assert second.status_code == 409 and "Nothing was changed" in second.json()["error"]
    assert _in_file(world, "a.md") == _ids(world.main, "a.md") == ["a1", "a2"]      # refused: untouched in both
    assert _post(world.m, "delete", "a.md").status_code == 200                      # the claim was given back
    assert _in_file(world, "a.md") == _ids(world.main, "a.md") == []


def test_a_retag_is_refused_while_a_delete_runs(world, held):
    held.start("delete", "a.md")
    assert _post(world.m, "retag", "b.md", domain="db").status_code == 409
    assert held.finish().status_code == 200 and _in_file(world, "a.md") == []


def test_a_job_queued_during_a_delete_starts_after_it(world, held, monkeypatch, tmp_path):
    m, started = world.m, []

    class Done:
        def __init__(self, *a, **k):
            started.append(1)
            self.pid = 424242

        def poll(self):
            return 0

        def wait(self):
            return 0
    monkeypatch.setattr(m.subprocess, "Popen", Done)
    monkeypatch.setattr(m, "_write_job_record", lambda job: None)
    job = m.Job(id="claim1", kind="ingest_md", argv=["x"], params={}, log_file=str(tmp_path / "j.log"))
    held.start("delete", "a.md")
    monkeypatch.setitem(m._JOBS, job.id, job)
    m._QUEUE.put(job.id)
    time.sleep(0.5)
    assert not started and job.status == "queued", "a writing job started inside a delete"
    assert held.finish().status_code == 200
    end = time.monotonic() + 20
    while job.ended is None and time.monotonic() < end:
        time.sleep(0.02)
    assert started and job.status == "done"


def test_a_failed_request_gives_the_claim_back(world, monkeypatch):
    monkeypatch.setattr(world.m, "build_manifest", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        _post(world.m, "delete", "a.md")
    assert not world.m._store_claim.locked()


def _unclaimed(source):
    """Routes that reach a store write through functions of this file, without @_store_writer."""
    funcs = {f.name: f for f in ast.walk(ast.parse(source)) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))}

    def name(node):
        return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")

    def writes(fn, seen):
        if fn in seen:
            return False
        calls = [c for c in ast.walk(funcs[fn]) if isinstance(c, ast.Call)]
        return any(name(c.func) in ("rewrite_jsonl", "delete_sources", "settle_other_rows")
                   or name(c.func) in ("add", "update", "upsert", "delete") and any(k.arg == "ids" for k in c.keywords)
                   or name(c.func) in funcs and writes(name(c.func), seen | {fn}) for c in calls)

    def marks(f):
        return [ast.unparse(d) for d in f.decorator_list]
    routes = [n for n, f in funcs.items() if any(d.startswith("app.") for d in marks(f)) and writes(n, frozenset())]
    # The LAST mark: above @app.post it would wrap a function that FastAPI never calls.
    return routes, [n for n in routes if marks(funcs[n])[-1] != "_store_writer"]


def test_every_route_that_writes_the_stores_takes_the_claim(world):
    routes, without = _unclaimed(Path(world.m.__file__).read_text(encoding="utf-8"))
    assert {"documents_delete", "documents_retag"} <= set(routes), "the scan no longer sees the known writers"
    assert not without, f"add @_store_writer under @app.post: {without}"
    wrong = '@_store_writer\n@app.post("/x")\ndef x(body):\n    rewrite_jsonl()\n'
    assert _unclaimed(wrong)[1] == ["x"]


# ---- a console that dies inside a delete (Chroma first, then the files) ----


class _Killed(BaseException):
    """Not an Exception: no handler of the route may answer for a process that is gone."""


DELETE_STEPS = 6                                      # three collections, then chunks, HyPE and parents


@pytest.mark.parametrize("step", range(DELETE_STEPS + 1))
def test_repeating_a_delete_heals_a_kill_at_any_step(world, monkeypatch, step):
    """A kill before each write in turn, then the same request again. A raise still runs the finally
    blocks, so a temp file that a real kill leaves behind is not covered here."""
    from chromadb.api.models.Collection import Collection
    from src.utils import atomic_io
    m, done, armed = world.m, [], [True]

    def counted(real):
        def call(*a, **k):
            if armed[0] and len(done) == step:
                raise _Killed
            done.append(1)
            return real(*a, **k)
        return call
    monkeypatch.setattr(Collection, "delete", counted(Collection.delete))
    monkeypatch.setattr(atomic_io, "_replace", counted(atomic_io._replace))
    body = m.DeleteIn(source_files=["a.md"], rebuild=False)

    if step < DELETE_STEPS:
        with pytest.raises(_Killed):
            m.documents_delete(body)
        armed[0] = False
        assert m.documents_delete(body)["ok"]
    else:                                             # no step left to kill: DELETE_STEPS counts them all
        assert m.documents_delete(body)["ok"] and len(done) == DELETE_STEPS

    assert [_ids(c, "a.md") for c in (world.main, world.eg2, world.hype)] == [[], [], []]
    for name in ("chunks.jsonl", "hype_questions.jsonl", "parents_md.jsonl"):
        assert b'"a.md"' not in (world.data / name).read_bytes(), name
    assert _in_file(world, "b.md") == ["b1"] and _ids(world.main, "b.md") == ["b1"]


# ---- index_ops.store_differences and main.py check-stores ----


def _check_stores(world, capsys, monkeypatch):
    import main
    monkeypatch.setattr(main, "load_config", lambda path: world.cfg)
    monkeypatch.setattr(main, "_bootstrap_logging", lambda cfg: None)
    args = main.build_parser().parse_args(["check-stores"])
    try:
        args.func(args)
    except SystemExit as e:
        return e.code, capsys.readouterr()
    return 0, capsys.readouterr()


def test_check_stores_names_the_documents_the_stores_disagree_on(world, capsys, monkeypatch):
    monkeypatch.setattr(index_ops, "PAGE", 2)                        # more rows than one page
    with open(world.data / "pdf_chunks.jsonl", "wb") as f:           # p1 was never embedded in this world
        f.write(_lines(_chunk("b1", "b.md"), {**_chunk("b1", "b.md"), "doc_id": None, "id": "b1"}))    # an old row's id
    before = {p.name: p.read_bytes() for p in world.data.iterdir()}
    assert _check_stores(world, capsys, monkeypatch)[0] == 0

    world.main.delete(ids=["a1", "a2"])
    world.main.add(ids=["z1"], embeddings=[[1.0, 0.0, 0.0]], documents=["z"], metadatas=[{"source_file": "z.md"}])
    assert index_ops.store_differences(world.cfg, world.client, ACTIVE) == {
        "file_ids": 3, "dense_ids": 2, "file_only": {"a.md": 2}, "dense_only": {"z.md": 1}, "unreadable": {}}
    code, said = _check_stores(world, capsys, monkeypatch)
    assert code == 1 and "a.md: 2 id(s) only in the chunk files" in said.out
    assert "z.md: 1 id(s) only in obsidian_vault" in said.out
    assert {p.name: p.read_bytes() for p in world.data.iterdir()} == before


def test_check_stores_counts_a_line_that_is_no_record(world, capsys, monkeypatch):
    with open(world.data / "pdf_chunks.jsonl", "wb") as f:
        f.write(_lines(_chunk("b1", "b.md")) + b'{"doc_id": "cut\n[1]\n{"text": "no id"}\n')
    code, said = _check_stores(world, capsys, monkeypatch)
    assert code == 1 and "pdf_chunks.jsonl: 3 line(s) that are no chunk record" in said.out


@pytest.mark.parametrize("empty_folder", [False, True])
def test_check_stores_never_creates_a_missing_store(world, capsys, monkeypatch, tmp_path, empty_folder):
    store = tmp_path / "not-there"
    if empty_folder:
        store.mkdir()
    world.cfg.as_dict()["paths"]["chroma_dir"] = str(store)
    code, said = _check_stores(world, capsys, monkeypatch)
    assert code == 2 and "no vector store" in said.err
    assert list(store.iterdir()) == [] if empty_folder else not store.exists()


def test_check_stores_says_when_the_collection_is_missing(world, capsys, monkeypatch):
    """Not exit 1: that means the stores were compared and differ."""
    world.cfg.as_dict()["paths"]["collection_name"] = "never_built"
    code, said = _check_stores(world, capsys, monkeypatch)
    assert code == 2 and "never_built" in said.err
