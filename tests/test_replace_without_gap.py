"""Replacing a document never leaves it out of the index, whatever fails or runs beside it.

Run:  python -m pytest tests/test_replace_without_gap.py -q

A canvas re-index and OCR Studio's replace used to empty the index first and queue the ingest
after: a failed, cancelled or skipped job left the document in no store. The removal is now part
of the queued `index --append --replace`, after the new rows are in the dense index.

Real Chroma stores and chunk files under tmp_path, a fake embedding backend, no job ever runs.
"""
import json
import pickle
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src import index_ops
from src.embeddings.embedder import Embedder, build_sparse_union
from src.embeddings.registry import EmbeddingSpec
from src.embeddings.sidecar import make_sidecar, write_sidecar
from src.utils.chroma_client import persistent_client
from src.utils.config_loader import Config
from test_chunk_file_losses import DIM, FakeBackend, _jsonl, _row

ACTIVE, COPY, HYPE = "active", "active_copy", "hype_questions"
TEXT = "A node with enough words to become one chunk of text, past the canvas lane's minimum size: "


@pytest.fixture(autouse=True)
def _release_chroma_stores():
    """A store holds open file streams until its System stops."""
    from chromadb.api.shared_system_client import SharedSystemClient
    before = set(SharedSystemClient._identifier_to_system)
    yield
    for key in set(SharedSystemClient._identifier_to_system) - before:
        SharedSystemClient._identifier_to_refcount.pop(key, None)
        SharedSystemClient._identifier_to_system.pop(key).stop()


# ---- the console: the routes only queue -------------------------------------------------------

def _canvas(name):
    return json.dumps({"nodes": [{"id": f"n-{name}", "type": "text", "text": TEXT + name, "x": 0, "y": 0,
                                  "width": 100, "height": 60}], "edges": []})


@pytest.fixture
def con(management_module, monkeypatch, tmp_path):
    """The console on a scratch vault, data folder, job folder and Chroma store. Jobs are queued for
    real (commands built, records written) and never run: the worker's queue is a list here."""
    m = management_module
    vault, data, jobs = tmp_path / "vault", tmp_path / "data", tmp_path / "jobs"
    for d in (vault / "Inbox", vault / "Maps", vault / "Notes", data, jobs):
        d.mkdir(parents=True)
    cfg = Config({"parser": {"vault_path": str(vault)}, "pdf": {"vault_path": str(vault), "min_chunk_size": 20},
                  "webui": {"inbox_dir": "Inbox"}, "versioning": {"enabled": True},
                  "knowledge_map": {"staging_dir": str(tmp_path / "staging")},
                  "paths": {"chunks_file": str(data / "chunks.jsonl"), "chroma_dir": str(tmp_path / "chroma"),
                            "collection_name": ACTIVE},
                  "retrieval": {"parents_file": str(data / "parents_md.jsonl")}}, tmp_path)
    for name, value in {"CFG": cfg, "DATA_DIR": data, "JOBS_DIR": jobs, "COLLECTION": ACTIVE, "_JOBS": {},
                        "_ORDER": [], "MANIFEST_CACHE": tmp_path / "manifest.json",
                        "_CONFIG_FILE": tmp_path / "absent.yaml"}.items():
        monkeypatch.setattr(m, name, value)
    monkeypatch.setattr(m, "load_config", lambda *a, **k: cfg)
    waiting = []
    monkeypatch.setattr(m._QUEUE, "put", waiting.append)

    def index(file, *sources):
        """One row per source, in the chunk file `file` and in the active collection."""
        rows = [_row(f"id-{s}", f"indexed text of {s}", s) for s in sources]
        _jsonl(data / file, *rows)
        col = persistent_client(cfg.path("paths.chroma_dir")).get_or_create_collection(ACTIVE)
        col.add(ids=[r["doc_id"] for r in rows], embeddings=[[1.0, 0.0, 0.0]] * len(rows),
                documents=[r["text"] for r in rows], metadatas=[r["metadata"] for r in rows])
        return col

    return SimpleNamespace(
        m=m, cfg=cfg, vault=vault, data=data, tmp=tmp_path, index=index,
        http=TestClient(m.app, base_url="http://127.0.0.1", raise_server_exceptions=False),
        jobs=lambda: [m._JOBS[j] for j in waiting])


def _two_canvases(con):
    for n in ("a", "b"):
        (con.vault / "Maps" / f"{n}.canvas").write_text(_canvas(n), encoding="utf-8")
    return con.index("canvas_chunks.jsonl", "Maps/a.canvas", "Maps/b.canvas")


def _studio_pdf(con, monkeypatch):
    """Notes/doc.pdf, indexed, with one corrected page in OCR Studio."""
    import fitz
    from src.ocr_studio.pages import Store
    con.index("pdf_chunks.jsonl", "Notes/doc.pdf")
    with fitz.open() as doc:
        doc.new_page()
        doc.save(con.vault / "Notes" / "doc.pdf")
    store = Store(con.tmp / "studio")
    store.save("Notes/doc.pdf", 1, {"status": "done", "regions": [
        {"id": "r1", "kind": "text", "engine": "tesseract", "bbox": [50, 60, 200, 100], "status": "done",
         "text": "Corrected text that is long enough to become one chunk here."}]})
    monkeypatch.setattr(con.m, "_studio_store", lambda: store)


def _stores(con, col):
    got = col.get(include=["metadatas"])
    return (dict(zip(got["ids"], got["metadatas"])),
            {p.name: p.read_bytes() for p in con.data.glob("*chunks.jsonl")})


def test_a_failed_canvas_ingest_keeps_the_indexed_canvas(con):
    """The re-index emptied the index first, so a failed ingest left the canvas out of it."""
    col = _two_canvases(con)
    r = con.http.post("/api/canvas/reindex", json={"path": "Maps/a.canvas"})
    assert r.status_code == 200
    ingest_job, append_job = con.jobs()[:2]
    ingest_job.status = "failed"
    assert con.m._skip_if_blocked(append_job)                    # so nothing puts the canvas back
    assert "id-Maps/a.canvas" in col.get(include=[])["ids"], "the ingest failed and the canvas left the index"
    assert r.json()["will_replace"] == [
        {"source_file": "Maps/a.canvas", "chunks": 1, "jsonls": ["canvas_chunks.jsonl"]}]


@pytest.mark.parametrize("route, body", [
    ("/api/canvas/reindex", {"path": "Maps/a.canvas"}),
    ("/api/ocrstudio/ingest", {"path": "Notes/doc.pdf", "mode": "replace"})])
def test_a_replace_only_queues_and_its_append_carries_the_removal(con, monkeypatch, route, body):
    """`replace` is in the job's params, which Retry sends again: a retried append still replaces."""
    col = _two_canvases(con)
    _studio_pdf(con, monkeypatch)
    before = _stores(con, col)
    r = con.http.post(route, json=body)
    assert r.status_code == 200 and r.json()["will_replace"][0]["chunks"] == 1
    assert _stores(con, col) == before
    append = con.jobs()[1]
    assert append.kind == "index_append" and append.after == con.jobs()[0].id
    assert append.params == {"file": r.json()["output"], "replace": True} and append.argv[-1] == "--replace"


def test_a_new_canvas_is_queued_as_a_plain_append(con):
    """Nothing to replace, so a collection left `building` for days (a re-embed, a --limit smoke
    run) refuses neither the request nor its append, which would otherwise ask."""
    _two_canvases(con)
    (con.vault / "Maps" / "new.canvas").write_text(_canvas("new"), encoding="utf-8")
    chroma = con.cfg.path("paths.chroma_dir")
    persistent_client(chroma).get_or_create_collection(COPY)
    write_sidecar(chroma, COPY, make_sidecar(
        EmbeddingSpec("local", "local", "fake/model"), collection=COPY, role="chunks", status="building",
        dimension=3, count=1, written_by="rebuild-into"))
    r = con.http.post("/api/canvas/reindex", json={"path": "Maps/new.canvas"})
    assert r.status_code == 200 and r.json()["will_replace"] == []
    assert "--replace" not in con.jobs()[1].argv
    assert con.http.post("/api/canvas/reindex", json={"path": "Maps/a.canvas"}).status_code == 409


def test_nothing_changes_the_index_under_a_running_append(con, monkeypatch):
    """A delete waits (409) for a job that would undo it, an append among them. The canvas
    re-index, OCR Studio's replace and a retag write the same stores."""
    col = _two_canvases(con)
    _studio_pdf(con, monkeypatch)
    con.index("chunks.jsonl", "Notes/n.md")
    monkeypatch.setitem(con.m._JOBS, "busy", con.m.Job(id="busy", kind="index_append", argv=[], params={},
                                                       status="running"))
    changed, was = [], _stores(con, col)
    for route, body in (("/api/canvas/reindex", {"path": "Maps/a.canvas"}),
                        ("/api/ocrstudio/ingest", {"path": "Notes/doc.pdf", "mode": "replace"}),
                        ("/api/documents/retag", {"source_files": ["Notes/n.md"], "domain": "ml"})):
        con.http.post(route, json=body)
        now = _stores(con, col)
        if now != was:
            changed.append(route)
        was = now
    assert changed == [], "these rewrote the stores while an index_append was running"


def test_two_indexed_canvases_can_be_refreshed_in_one_go(con, monkeypatch):
    """Two that share a chunk file were rewritten in one request, so within one second on a small
    vault: the second backup name was taken, after Chroma had already lost the rows."""
    col = _two_canvases(con)
    monkeypatch.setattr(index_ops, "time", SimpleNamespace(strftime=lambda fmt: "20261220-120000"))
    r = con.http.post("/api/ingest/from_vault/queue", json={"paths": ["Maps/a.canvas", "Maps/b.canvas"]})
    assert sorted(r.json()["queued_paths"]) == ["Maps/a.canvas", "Maps/b.canvas"], (
        f"left in the collection: {col.get(include=[])['ids']}; answer: {r.json()['error']}")


def test_index_append_takes_replace_as_a_boolean_only(con):
    build = con.m._build_argv
    assert "--replace" not in build("index_append", {"file": "data/a_chunks.jsonl"})
    assert "--replace" not in build("index_append", {"file": "data/a_chunks.jsonl", "replace": False})
    with pytest.raises(ValueError, match="replace"):
        build("index_append", {"file": "data/a_chunks.jsonl", "replace": "false"})


# ---- the append that replaces -----------------------------------------------------------------

@pytest.fixture
def idx(tmp_path):
    """m.canvas indexed as n1 (kept by the edit), n2 (edited) and n3 (deleted), beside b.canvas, in
    the active collection, a re-embedded copy, the HyPE questions and canvas_chunks.jsonl; and
    the file a scoped re-ingest of m.canvas writes."""
    data = tmp_path / "data"
    cfg = Config({"paths": {"chunks_file": str(data / "chunks.jsonl"), "chroma_dir": str(tmp_path / "chroma"),
                            "bm25_index": str(tmp_path / "bm25.pkl"), "collection_name": ACTIVE}}, tmp_path)
    spec = EmbeddingSpec("local", "local", "fake/model")
    emb = Embedder(backend=FakeBackend(), chunks_file=cfg.path("paths.chunks_file"),
                   chroma_dir=cfg.path("paths.chroma_dir"), bm25_index=cfg.path("paths.bm25_index"),
                   collection_name=ACTIVE, batch_size=2, spec=spec)
    old = [_row("n1", "node one", "Maps\\m.canvas"), _row("n2", "node two", "Maps\\m.canvas"),
           _row("n3", "node three", "Maps\\m.canvas"), _row("b1", "another canvas", "Maps/b.canvas")]
    lane = _jsonl(data / "canvas_chunks.jsonl", *old)
    emb.append_indexes(lane)
    client = persistent_client(emb.chroma_dir)
    for name, ids in ((COPY, [r["doc_id"] for r in old]), (HYPE, [r["doc_id"] + "::q0" for r in old])):
        client.get_or_create_collection(name).add(
            ids=ids, embeddings=emb.backend.embed([r["text"] for r in old]),
            metadatas=[r["metadata"] for r in old])
    _jsonl(data / "hype_questions.jsonl", *({"doc_id": r["doc_id"], "questions": ["q?"],
                                             "source_file": r["metadata"]["source_file"]} for r in old))
    new = _jsonl(data / "canvas_edit_m_chunks.jsonl", _row("n1", "node one", "Maps/m.canvas"),
                 _row("n2", "node two, edited", "Maps/m.canvas"), _row("n4", "a new node", "Maps/m.canvas"))
    return SimpleNamespace(emb=emb, cfg=cfg, data=data, lane=lane, new=new, client=client, spec=spec, old=old,
                           col=client.get_collection(ACTIVE))


def _dense(idx):
    got = idx.col.get(include=["documents"])
    return dict(zip(got["ids"], got["documents"]))


def _sparse(idx):
    with open(idx.emb.bm25_index, "rb") as f:
        p = pickle.load(f)
    return dict(zip(p["ids"], p["documents"]))


def _lane_rows(path):
    return [json.loads(line)["doc_id"] for line in path.read_text(encoding="utf-8").splitlines()]


def _everything(idx):
    return (_dense(idx), _sparse(idx), {p.name: p.read_bytes() for p in idx.data.iterdir()},
            {n: sorted(idx.client.get_collection(n).get(include=[])["ids"]) for n in (COPY, HYPE)})


REPLACED = {"n1": "node one", "n2": "node two, edited", "n4": "a new node", "b1": "another canvas"}


def _assert_replaced(idx):
    assert _dense(idx) == _sparse(idx) == REPLACED
    assert _lane_rows(idx.lane) == ["b1"] and _lane_rows(idx.new) == ["n1", "n2", "n4"]
    assert sorted(idx.client.get_collection(HYPE).get(include=[])["ids"]) == ["b1::q0"]
    assert idx.client.get_collection(COPY).get(include=[])["ids"] == ["b1"]
    assert _lane_rows(idx.data / "hype_questions.jsonl") == ["b1"]
    build_sparse_union(idx.emb.chunks_file, idx.emb.bm25_index)      # a later rebuild changes nothing
    assert _sparse(idx) == REPLACED


def test_a_replacing_append_leaves_the_new_rows_alone_everywhere(idx):
    was = idx.lane.read_bytes()
    with pytest.raises(index_ops.ReplaceRequired):                   # without it, refused as before
        idx.emb.append_indexes(idx.new)
    assert idx.emb.append_indexes(idx.new, replace=True) == {"appended": 3}
    _assert_replaced(idx)
    (bak,) = idx.data.glob("canvas_chunks.jsonl.append-*.bak")
    assert bak.read_bytes() == was


@pytest.mark.parametrize("dies_in", ["second batch", "other collections", "active collection",
                                     "chunk file", "questions file", "sparse"])
def test_the_document_stays_indexed_when_a_replace_dies_and_a_retry_finishes_it(idx, monkeypatch, dies_in):
    """A cancel or a crash anywhere in the append: the document is never out of the dense index,
    its rows are in a chunk file, and the same append run again ends where a clean run does."""
    class Died(Exception):
        pass

    def dies(*a, **k):
        raise Died

    with monkeypatch.context() as mp:
        cls = type(idx.col)
        if dies_in == "second batch":
            real, calls = idx.emb.backend.embed, []
            mp.setattr(idx.emb.backend, "embed",
                       lambda t: dies() if calls else (calls.append(1), real(t))[1], raising=False)
        elif dies_in in ("other collections", "active collection"):
            real_delete = cls.delete
            mp.setattr(cls, "delete", lambda self, *a, **k:
                       dies() if (self.name == ACTIVE) == (dies_in == "active collection")
                       else real_delete(self, *a, **k))
        elif dies_in in ("chunk file", "questions file"):
            name = "canvas_chunks.jsonl" if dies_in == "chunk file" else "hype_questions.jsonl"
            real_rewrite = index_ops.rewrite_jsonl
            mp.setattr(index_ops, "rewrite_jsonl", lambda path, fix, **kw:
                       dies() if path.name == name and not kw.get("dry_run") else real_rewrite(path, fix, **kw))
        else:
            mp.setattr("src.embeddings.embedder.build_sparse_union", dies)
        with pytest.raises(Died):
            idx.emb.append_indexes(idx.new, replace=True)

    assert {"n1", "n2", "b1"} <= set(_dense(idx)), "the document left the index"
    assert {"n1", "n2"} <= set(_lane_rows(idx.lane)) | set(_lane_rows(idx.new))
    idx.emb.append_indexes(idx.new, replace=True)
    _assert_replaced(idx)


def test_an_ingest_without_rows_for_the_document_removes_nothing(idx):
    """An empty file, and a file that holds only another document."""
    before = _everything(idx)
    idx.new.write_text("", encoding="utf-8")
    assert idx.emb.append_indexes(idx.new, replace=True) == {"appended": 0}
    assert _everything(idx)[:2] == before[:2] and idx.lane.read_bytes() == before[2][idx.lane.name]

    _jsonl(idx.new, _row("c1", "a third canvas", "Maps/c.canvas"))
    idx.emb.append_indexes(idx.new, replace=True)
    assert _dense(idx) == _sparse(idx) == {**before[0], "c1": "a third canvas"}
    assert idx.lane.read_bytes() == before[2][idx.lane.name]


def test_rows_kept_from_an_earlier_run_replace_nothing(idx):
    """A file that failed in this ingest keeps its old rows, marked `kept`: they say nothing new."""
    _jsonl(idx.new, {**_row("n1", "an older node one", "Maps/m.canvas"), "kept": True})
    before = _everything(idx)
    with pytest.raises(index_ops.ReplaceRequired, match="m.canvas"):
        idx.emb.append_indexes(idx.new, replace=True)
    assert _everything(idx) == before


def test_a_replace_refuses_while_another_collection_is_building(idx, monkeypatch, capsys):
    """It deletes from every collection, so it asks what the console's delete asks, and
    `index --append --replace` ends as an error line with exit 2."""
    import main
    write_sidecar(idx.emb.chroma_dir, COPY, make_sidecar(
        idx.spec, collection=COPY, role="chunks", status="building", dimension=DIM, count=1,
        written_by="rebuild-into"))
    before = _everything(idx)
    monkeypatch.setattr(main, "load_config", lambda _path=None: idx.cfg)
    monkeypatch.setattr(Embedder, "from_config", classmethod(lambda cls, c, **kw: idx.emb))
    args = main.build_parser().parse_args(["index", "--append", str(idx.new), "--replace"])
    with pytest.raises(SystemExit) as exc:
        args.func(args)
    assert exc.value.code == 2 and COPY in capsys.readouterr().err
    assert _everything(idx) == before
    args = main.build_parser().parse_args(["index", "--replace"])
    with pytest.raises(SystemExit) as exc:
        args.func(args)
    assert exc.value.code == 2 and "--append" in capsys.readouterr().err


def test_a_replace_still_refuses_an_id_indexed_under_another_document(idx):
    _jsonl(idx.new, _row("b1", "another canvas", "Maps/m.canvas"))
    with pytest.raises(index_ops.ReplaceRequired, match="indexed under Maps/b.canvas"):
        idx.emb.append_indexes(idx.new, replace=True)


# ---- one id, one text, in whatever file holds it ----------------------------------------------

def test_a_later_rebuild_keeps_the_text_the_last_append_indexed(idx):
    """A scoped re-ingest of an edited canvas: a node keeps its id when its text changes. The append
    indexed the new text, and the next sparse rebuild put the old one back: it reads the files
    in name order and keeps the first row of an id."""
    _jsonl(idx.new, _row("n1", "node one", "Maps\\m.canvas"), _row("n2", "node two, edited", "Maps\\m.canvas", tags=["t"]),
           _row("n3", "node three", "Maps\\m.canvas"))
    idx.emb.append_indexes(idx.new)
    build_sparse_union(idx.emb.chunks_file, idx.emb.bm25_index)
    assert _sparse(idx) == _dense(idx)
    assert _sparse(idx)["n2"] == "node two, edited"
    # in place: every row stays where it was, so a later run over either file loses nothing
    rows = [json.loads(line) for line in idx.lane.read_text(encoding="utf-8").splitlines()]
    assert rows == [idx.old[0], _row("n2", "node two, edited", "Maps\\m.canvas", tags=["t"]), *idx.old[2:]]
    assert len(list(idx.data.glob("canvas_chunks.jsonl.append-*.bak"))) == 1


def test_an_append_rewrites_no_file_that_already_agrees(idx):
    """Chunk files are large and primary: only one that holds another text for an id is written."""
    _jsonl(idx.data / "pdf_chunks.jsonl", _row("p1", "a page", "x.pdf"), {"text": "no id", "metadata": {}})
    _jsonl(idx.new, _row("n1", "node one", "Maps\\m.canvas"), _row("n2", "node two", "Maps\\m.canvas"),
           _row("n3", "node three", "Maps\\m.canvas"), {"text": "no id either", "metadata": {"source_file": "y.md"}})
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in idx.data.iterdir()}
    idx.emb.append_indexes(idx.new)
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in idx.data.iterdir()} == before


def test_a_kept_row_does_not_put_an_older_text_into_another_file(idx):
    _jsonl(idx.new, {**_row("n1", "an older node one", "Maps\\m.canvas"), "kept": True},
           _row("n2", "node two", "Maps\\m.canvas"), _row("n3", "node three", "Maps\\m.canvas"))
    before = idx.lane.read_bytes()
    idx.emb.append_indexes(idx.new)
    assert idx.lane.read_bytes() == before
