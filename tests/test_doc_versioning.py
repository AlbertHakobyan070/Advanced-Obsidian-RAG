"""Document versioning (src/versioning): scan states, plan, chunk-level update, history, adopt,
keep and the index-time record (docs/superpowers/specs/2026-12-11-document-versioning-design.md).

Offline. The vault, the chunk JSONLs and the sidecars are real files under tmp_path, parsed by
the real loaders; Chroma is FakeCollection, which REFUSES a where it does not implement (as
tests/test_graph_engine.py's WhereCollection does), so a filter real Chroma would refuse, or a
range filter that costs seconds on the live store, cannot pass here by matching nothing. Its
update/upsert merge metadata and delete a key set to None: chromadb 1.5.9's behaviour, probed.
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import index_ops
from src.embeddings import embedder as E
from src.utils.config_loader import Config
from src.versioning import scan as vscan
from src.versioning import update as vup
from src.versioning.state import VersioningError, history_dir, load_state, norm_key

ACTIVE = "obsidian_vault"
_KEYS = ("source_file", "doc_id", "file_type")


def _match(meta: dict, where) -> bool:
    if where is None:
        return True
    if not isinstance(where, dict) or len(where) != 1:
        raise ValueError(f"FakeCollection: a where needs exactly one key, got {where!r}")
    ((key, cond),) = where.items()
    if key not in _KEYS:
        raise ValueError(f"FakeCollection does not implement key {key!r}")
    if not isinstance(cond, dict):
        return meta.get(key) == cond
    if list(cond) != ["$in"] or not isinstance(cond["$in"], list) or not cond["$in"]:
        raise ValueError(f"FakeCollection implements equality and a non-empty $in only, got {cond!r}")
    return meta.get(key) in cond["$in"]


def _merge(old: dict, new: dict) -> dict:
    out = dict(old)
    for k, v in new.items():
        if v is None:
            out.pop(k, None)
        else:
            out[k] = v
    return out


class FakeCollection:
    def __init__(self, name):
        self.name = name
        self.rows: dict[str, list] = {}          # id -> [text, metadata, embedding]

    def get(self, ids=None, where=None, include=None, limit=None):
        _match({}, where)
        hits = [(i, r) for i, r in self.rows.items() if (ids is None or i in ids) and _match(r[1], where)]
        inc = ["documents", "metadatas"] if include is None else include
        return {"ids": [i for i, _ in hits],
                "documents": [r[0] for _, r in hits] if "documents" in inc else None,
                "metadatas": [dict(r[1]) for _, r in hits] if "metadatas" in inc else None}

    def upsert(self, ids, embeddings, documents, metadatas):
        assert len(set(ids)) == len(ids), "Chroma raises DuplicateIDError inside one upsert"
        for i, e, d, m in zip(ids, embeddings, documents, metadatas):
            self.rows[i] = [d, _merge(self.rows.get(i, [None, {}])[1], m), e]

    def add(self, ids, documents, metadatas):
        for i, d, m in zip(ids, documents, metadatas):
            self.rows[i] = [d, dict(m), [1.0]]

    def update(self, ids, metadatas):
        for i, m in zip(ids, metadatas):
            self.rows[i][1] = _merge(self.rows[i][1], m)

    def delete(self, ids):
        for i in ids:
            self.rows.pop(i, None)


class FakeClient:
    def __init__(self, *names):
        self.cols = {n: FakeCollection(n) for n in names}

    def list_collections(self):
        return [SimpleNamespace(name=n) for n in self.cols]

    def get_collection(self, name):
        return self.cols[name]


class CountingEmbedder:
    batch_size = 100

    def __init__(self):
        self.texts = []

    def embed_documents(self, texts):
        self.texts += texts
        return [[0.5, 0.5] for _ in texts]

    def _prepare_dense_write(self):
        return "stamped"


@pytest.fixture
def w(tmp_path, monkeypatch):
    vault, data = tmp_path / "vault", tmp_path / "data"
    vault.mkdir()
    data.mkdir()
    cfg = Config({"parser": {"vault_path": str(vault)},
                  "paths": {"chunks_file": str(data / "chunks.jsonl"), "chroma_dir": str(tmp_path / "chroma"),
                            "bm25_index": str(data / "bm25.pkl"), "collection_name": ACTIVE},
                  "retrieval": {"parents_file": str(data / "parents_md.jsonl")},
                  "versioning": {"enabled": True}}, tmp_path)
    sparse = []
    monkeypatch.setattr(E, "build_sparse_union", lambda *a, **k: sparse.append(k) or 0)
    return SimpleNamespace(cfg=cfg, vault=vault, data=data, client=FakeClient(ACTIVE), sparse=sparse,
                           emb=CountingEmbedder())


def _col(w):
    return w.client.cols[ACTIVE]


def put(w, rel, text, age=100):
    """Write a vault file last modified `age` seconds ago."""
    p = w.vault / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode("utf-8"))
    t = time.time() - age
    os.utime(p, (t, t))
    return p


def _jsonl_name(rel):
    return "".join(c if c.isalnum() else "_" for c in rel) + "_chunks.jsonl"


def ingest(w, rel, record=True, rows=None):
    """What an ingest job + index --append leave: the file's own chunk JSONL, the active
    collection's rows, the md parents; then the index-time record."""
    p = w.vault / rel
    parents = []
    if rows is None:
        lane = vscan.lane_of(None, rel, vscan.lane_exts(w.cfg))
        rows, parents = vup.reparse(w.cfg, lane, p)
    out = w.data / _jsonl_name(rel)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    _col(w).add(ids=[r["doc_id"] for r in rows], documents=[r["text"] for r in rows],
                metadatas=[E.Embedder._clean_meta(r["metadata"]) for r in rows])
    if parents:
        with open(w.data / "parents_md.jsonl", "a", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in parents)
    if record:
        assert vup.record_append(w.cfg, out, time.time_ns()).startswith("versioning: recorded")
    return rows


def jsonl_rows(w, rel):
    out = []
    for f in index_ops.chunk_jsonls(w.cfg):
        out += [r for r in E.iter_jsonl_records(f)
                if norm_key(r["metadata"]["source_file"]) == norm_key(rel)]
    return out


ONE = "The first section explains why a moving average smooths a series. " * 5
TWO = ("The second section is long enough that an edit at its end lies past the five hundredth "
       "character of the chunk, where the doc_id no longer looks. ") * 7


def note(one=ONE, two=TWO):
    return f"# Alpha\n\n## One\n{one}\n\n## Two\n{two}\n"


def canvas(text):
    return json.dumps({"nodes": [{"id": "n1", "type": "text", "text": text, "x": 0, "y": 0,
                                  "width": 100, "height": 100}], "edges": []})


# ---- scan --------------------------------------------------------------------------------

def test_scan_states(w):
    for name in ("same", "touch", "edit", "legacy", "gone"):
        put(w, f"Notes/{name}.md", note(one=f"{name} " + ONE))
        ingest(w, f"Notes/{name}.md", record=name != "legacy")
    put(w, "Notes/fresh.md", note())
    p = w.vault / "Notes/touch.md"
    t = time.time()
    os.utime(p, (t, t))                                     # a touch: same bytes, new mtime
    put(w, "Notes/edit.md", note(one="edit " + ONE, two=TWO + " Edited."))
    (w.vault / "Notes/gone.md").unlink()

    name, snap = vscan.scan(w.cfg)
    states = {e["path"]: e["state"] for e in snap["files"].values()}
    assert states == {"Notes/same.md": "unchanged", "Notes/touch.md": "unchanged",
                      "Notes/edit.md": "modified", "Notes/legacy.md": "unknown",
                      "Notes/fresh.md": "new", "Notes/gone.md": "missing"}
    assert snap["counts"] == {"unchanged": 2, "modified": 1, "unknown": 1, "new": 1, "missing": 1}
    assert snap["by_folder"] == {"Notes": snap["counts"]}
    # the touch refreshed the record's mtime, so the next scan does not hash it again
    rec = load_state(w.cfg)["files"][norm_key("Notes/touch.md")]
    assert rec["mtime_ns"] == p.stat().st_mtime_ns
    assert vscan.load_scan(w.cfg)[0] == name


def test_scan_indexed_only_and_scope(w):
    put(w, "A/x.md", note())
    put(w, "B/y.md", note())
    ingest(w, "A/x.md")
    _, snap = vscan.scan(w.cfg, scope="A", label="just A")
    assert {e["path"] for e in snap["files"].values()} == {"A/x.md"}     # B is out of scope, not missing
    time.sleep(1.1)                                          # one snapshot per second
    _, snap = vscan.scan(w.cfg, indexed_only=True)
    assert [e["state"] for e in snap["files"].values()] == ["unchanged"]


def test_a_folder_no_ingest_reads_adds_no_new_files(w):
    """Every ingest lane skips parser.skip_roots, so its files are not waiting to be ingested. What is
    indexed there still shows, and so does everything once a scan names the folder."""
    w.cfg.as_dict()["parser"]["skip_roots"] = ["agents"]
    for rel in ("Agents/x.md", "Agents/deep/y.py", "Agents/old.md", "Notes/n.md"):
        put(w, rel, note(one=rel + ONE))
    ingest(w, "Agents/old.md")

    def states(**kw):
        time.sleep(1.05)                                     # one snapshot per second
        return {e["path"]: e["state"] for e in vscan.scan(w.cfg, **kw)[1]["files"].values()}

    assert states() == {"Agents/old.md": "unchanged", "Notes/n.md": "new"}
    assert states(scope="Agents/deep") == {"Agents/deep/y.py": "new"}
    assert states(scope="Agents") == {"Agents/x.md": "new", "Agents/deep/y.py": "new", "Agents/old.md": "unchanged"}
    os.replace(w.vault / "Agents/old.md", w.vault / "Agents/deep/old.md")    # a move inside it is still found
    assert states() == {"Agents/old.md": "moved", "Notes/n.md": "new"}


def test_the_code_lanes_own_folder_list_wins(w):
    """code.skip_roots set: CodeLoader reads a folder parser.skip_roots names, so its files are new."""
    w.cfg.as_dict()["parser"]["skip_roots"] = ["agents"]
    w.cfg.as_dict()["code"] = {"skip_roots": []}
    for rel in ("Agents/x.md", "Agents/y.js"):
        put(w, rel, note())
    assert [e["path"] for e in vscan.scan(w.cfg)[1]["files"].values()] == ["Agents/y.js"]


def test_two_files_with_one_key_in_a_skipped_folder_do_not_stop_the_scan(w):
    w.cfg.as_dict()["parser"]["skip_roots"] = ["agents"]
    for form in ("NFC", "NFD"):
        put(w, unicodedata.normalize(form, "Agents/Café.md"), note())
    if len(os.listdir(w.vault / "Agents")) < 2:
        pytest.skip("this filesystem stores the NFC and NFD spellings as one name")
    put(w, "n.md", note())
    assert [e["path"] for e in vscan.scan(w.cfg)[1]["files"].values()] == ["n.md"]


def test_legacy_is_unknown_not_unchanged(w):
    put(w, "Notes/old.md", note())
    ingest(w, "Notes/old.md", record=False)               # indexed before versioning existed
    _, snap = vscan.scan(w.cfg)
    (e,) = snap["files"].values()
    assert e["state"] == "unknown" and e["indexed"] is None


def test_touched_since_ingest_uses_jsonl_mtime(w):
    put(w, "Notes/a.md", note())
    put(w, "Notes/b.md", note(one="b " + ONE))
    ingest(w, "Notes/a.md", record=False)
    ingest(w, "Notes/b.md", record=False)
    put(w, "Notes/b.md", note(one="b " + ONE), age=-100)    # written after its JSONL was
    _, snap = vscan.scan(w.cfg)
    touched = {e["path"]: e["touched_since_ingest"] for e in snap["files"].values()}
    assert touched == {"Notes/a.md": False, "Notes/b.md": True}


def test_moved_detected_by_sha(w):
    put(w, "Notes/m.md", note())
    ingest(w, "Notes/m.md")
    (w.vault / "Archive").mkdir()
    os.replace(w.vault / "Notes/m.md", w.vault / "Archive/m.md")
    _, snap = vscan.scan(w.cfg)
    by = {e["path"]: e for e in snap["files"].values()}
    assert by["Notes/m.md"]["state"] == "moved" and by["Notes/m.md"]["moved_to"] == "Archive/m.md"
    assert by["Archive/m.md"]["state"] == "new"


def test_inbox_alias_is_the_indexed_file(w):
    """The PDF lane archives Inbox/x.pdf to Inbox/_ingested/x.pdf after indexing it."""
    put(w, "Inbox/_ingested/x.pdf", "%PDF-1.4 bytes")
    rows = [{"doc_id": "p1", "text": "page one", "metadata": {"source_file": "Inbox\\x.pdf", "file_type": "pdf"}}]
    ingest(w, "Inbox/x.pdf", rows=rows)
    _, snap = vscan.scan(w.cfg)
    (e,) = snap["files"].values()
    assert (e["state"], e["path"], e["lane"]) == ("unchanged", "Inbox/_ingested/x.pdf", "pdf")


def test_maps_outdated_reads_the_archived_inbox_pdf(w, tmp_path):
    """A map of Inbox/x.pdf is outdated only when its bytes changed, not because the PDF lane
    archived the file to Inbox/_ingested/ after indexing it."""
    staging = tmp_path / "maps"
    (staging / "book" / "ch").mkdir(parents=True)
    pdf = put(w, "Inbox/_ingested/x.pdf", "%PDF-1.4 the mapped bytes")
    (staging / "book" / "ch" / "map.json").write_text(json.dumps(
        {"source": {"file": "Inbox/x.pdf", "sha256": vscan.sha256_of(pdf)}}), encoding="utf-8")
    w.cfg.as_dict()["knowledge_map"] = {"staging_dir": str(staging)}
    assert vscan.maps_outdated(w.cfg, w.vault) == []
    pdf.write_bytes(b"%PDF-1.4 other bytes")
    (m,) = vscan.maps_outdated(w.cfg, w.vault)
    assert m["current_sha256"] == vscan.sha256_of(pdf)


def test_scan_keeps_keep_scans(w):
    w.cfg.as_dict()["versioning"]["keep_scans"] = 2
    put(w, "n.md", note())
    names = []
    for _ in range(3):
        names.append(vscan.scan(w.cfg)[0])
        time.sleep(1.05)
    assert vscan.scan_names(w.cfg) == names[:0:-1]


# ---- plan and update -----------------------------------------------------------------------

def _update(w, **kw):
    return vup.update(w.cfg, client=w.client, embedder=w.emb, **kw)


def test_tail_edit_reembeds(w):
    put(w, "Notes/n.md", note())
    before = ingest(w, "Notes/n.md")
    put(w, "Notes/n.md", note(two=TWO + " A tail edit."), age=50)
    after, _ = vup.reparse(w.cfg, "md", w.vault / "Notes/n.md")
    assert [r["doc_id"] for r in after] == [r["doc_id"] for r in before]       # the ids did not move

    p = vup.plan(w.cfg, files=["Notes/n.md"], client=w.client)
    (f,) = p["files"]
    assert (f["keep"], f["reembed"], f["new"], f["vanished"], f["why_not"]) == (1, 1, 0, 0, None)
    out = _update(w, files=["Notes/n.md"])
    tail = after[1]
    assert _col(w).rows[tail["doc_id"]][0] == tail["text"] and tail["text"].endswith("A tail edit.")
    assert w.emb.texts == [tail["text"]]
    assert {r["doc_id"]: r["text"] for r in jsonl_rows(w, "Notes/n.md")} == {r["doc_id"]: r["text"] for r in after}
    assert out["files"][0]["history_n"] == 1


def test_canvas_text_edit_reembeds(w):
    put(w, "Maps/m.canvas", canvas("A canvas node whose text the user rewrites later on."))
    (old,) = ingest(w, "Maps/m.canvas")
    put(w, "Maps/m.canvas", canvas("A canvas node whose text the user has now rewritten."), age=50)
    (f,) = vup.plan(w.cfg, files=["Maps/m.canvas"], client=w.client)["files"]
    assert (f["reembed"], f["new"], f["vanished"]) == (1, 0, 0)
    _update(w, files=["Maps/m.canvas"])
    assert "has now rewritten" in _col(w).rows[old["doc_id"]][0]


def test_update_embeds_only_delta(w):
    put(w, "Notes/n.md", note())
    put(w, "Notes/other.md", note(one="other " + ONE))
    ingest(w, "Notes/n.md")
    ingest(w, "Notes/other.md")
    put(w, "Notes/n.md", note(two=TWO + " Changed."), age=50)
    _update(w, files=["Notes/n.md", "Notes/other.md"])      # other.md is unchanged: all keep
    assert len(w.emb.texts) == 1 and w.emb.texts[0].endswith("Changed.")


def test_update_one_sparse_rebuild(w):
    for n in ("a", "b"):
        put(w, f"{n}.md", note(one=f"{n} " + ONE))
        ingest(w, f"{n}.md")
        put(w, f"{n}.md", note(one=f"{n} " + ONE, two=TWO + f" {n} edit."), age=50)
    vscan.scan(w.cfg)
    out = _update(w, all_modified=True)
    assert len(out["files"]) == 2 and len(w.sparse) == 1


def test_update_metadata_matches_the_parse_exactly(w):
    """Chroma merges metadata: a key the new parse no longer has must be deleted, or every later
    plan would call the row meta_only again."""
    put(w, "Notes/n.md", note())
    rows = ingest(w, "Notes/n.md")
    _col(w).rows[rows[0]["doc_id"]][1]["stale_key"] = "x"
    (f,) = vup.plan(w.cfg, files=["Notes/n.md"], client=w.client)["files"]
    assert f["meta_only"] == 1
    _update(w, files=["Notes/n.md"])
    assert _col(w).rows[rows[0]["doc_id"]][1] == E.Embedder._clean_meta(rows[0]["metadata"])
    (f,) = vup.plan(w.cfg, files=["Notes/n.md"], client=w.client)["files"]
    assert (f["keep"], f["meta_only"]) == (2, 0)


def _two_updates(w, rel):
    for edit in ("first", "second"):
        put(w, rel, note(two=TWO + f" {edit} edit."), age=50 if edit == "first" else 20)
        _update(w, files=[rel])
        time.sleep(1.05)                     # rewrite_jsonl's .bak names have one-second resolution


def test_update_keeps_history_n_and_prunes(w):
    put(w, "d.md", note())
    put(w, "own.md", note(one="own " + ONE))
    put(w, "none.md", note(one="none " + ONE))
    for rel in ("d.md", "own.md", "none.md"):
        ingest(w, rel)
    assert vup.set_keep(w.cfg, ["own.md"], 2) == {"ok": True, "updated": 1, "pruned": 0}
    vup.set_keep(w.cfg, ["none.md"], 0)
    for rel in ("d.md", "own.md", "none.md"):
        _two_updates(w, rel)
    files = load_state(w.cfg)["files"]
    assert [h["n"] for h in files[norm_key("d.md")]["history"]] == [2]          # default 1
    assert [h["n"] for h in files[norm_key("own.md")]["history"]] == [1, 2]     # its own 2
    assert files[norm_key("none.md")]["history"] == []                           # 0 keeps none
    assert sorted(p.name for p in history_dir(w.cfg, norm_key("d.md")).iterdir()) == ["2.jsonl", "meta.json"]
    assert not history_dir(w.cfg, norm_key("none.md")).exists()
    # version 2 holds the rows the second update replaced: the first edit's
    v = vup.history_version(w.cfg, "own.md", 2)["chunks"]
    assert any(c["text"].endswith("first edit.") for c in v)
    # lowering the keep prunes at once
    assert vup.set_keep(w.cfg, ["own.md"], None)["pruned"] == 1
    assert [h["n"] for h in vup.history(w.cfg, "own.md")["versions"]] == [2]


def test_update_rerun_converges(w, monkeypatch):
    """An update interrupted after the active collection (before the sidecars and JSONLs) is
    finished by a re-run: the other collections and the HyPE sidecar still lose the old text."""
    w.client.cols["obsidian_vault_eg2"] = FakeCollection("obsidian_vault_eg2")
    put(w, "n.md", note())
    rows = ingest(w, "n.md")
    w.client.cols["obsidian_vault_eg2"].add([r["doc_id"] for r in rows], [r["text"] for r in rows],
                                            [{"source_file": r["metadata"]["source_file"]} for r in rows])
    (w.data / "hype_questions.jsonl").write_text("".join(
        json.dumps({"doc_id": r["doc_id"], "source_file": "n.md", "questions": ["q?"]}) + "\n" for r in rows))
    put(w, "n.md", note(two=TWO + " Edit."), age=50)
    real, real_swap = index_ops.rewrite_jsonl, vup._swap_jsonl
    crash = lambda *a, **k: (_ for _ in ()).throw(OSError("crash"))          # noqa: E731
    monkeypatch.setattr(index_ops, "rewrite_jsonl", crash)
    monkeypatch.setattr(vup, "_swap_jsonl", crash)                # the parents sidecar is the first write
    with pytest.raises(OSError):
        _update(w, files=["n.md"])
    monkeypatch.setattr(index_ops, "rewrite_jsonl", real)
    monkeypatch.setattr(vup, "_swap_jsonl", real_swap)
    tail = rows[1]["doc_id"]
    w.client.cols["obsidian_vault_eg2"].add([tail], ["old text again"], [{"source_file": "n.md"}])  # a top-up meanwhile
    out = _update(w, files=["n.md"])
    assert out["totals"]["reembed"] == 0                     # the active collection was already done
    assert tail not in w.client.cols["obsidian_vault_eg2"].rows
    assert [json.loads(x)["doc_id"] for x in (w.data / "hype_questions.jsonl").read_text().splitlines()] == [rows[0]["doc_id"]]
    assert len(jsonl_rows(w, "n.md")) == 2 and jsonl_rows(w, "n.md")[1]["text"].endswith("Edit.")
    assert [h["n"] for h in load_state(w.cfg)["files"][norm_key("n.md")]["history"]] == [1]
    # and a third run finds nothing to do
    time.sleep(1.05)
    (f,) = vup.plan(w.cfg, files=["n.md"], client=w.client)["files"]
    assert (f["keep"], f["meta_only"], f["reembed"], f["new"], f["vanished"]) == (2, 0, 0, 0, 0)


def _fail_once(monkeypatch, obj, name, when=lambda *a, **k: True):
    """obj.name raises the first time `when` holds for its arguments and works after that: a run
    killed at that point, then its re-run."""
    real = getattr(obj, name)
    armed = [True]

    def fake(*a, **k):
        if armed[0] and when(*a, **k):
            armed[0] = False
            raise OSError(f"simulated kill in {name}")
        return real(*a, **k)

    monkeypatch.setattr(obj, name, fake)


# Where an update dies after its step 1 (the history), in write order.
_KILLS = {
    "other-collections": lambda w, mp: _fail_once(mp, w.client.cols["obsidian_vault_eg2"], "delete"),
    "active-collection": lambda w, mp: _fail_once(mp, w.emb, "embed_documents"),
    "parents-sidecar": lambda w, mp: _fail_once(mp, os, "replace", lambda _s, d: Path(d).name == "parents_md.jsonl"),
    "chunk-jsonl": lambda w, mp: _fail_once(mp, os, "replace", lambda _s, d: Path(d).name == _jsonl_name("n.md")),
    "sparse-rebuild": lambda w, mp: _fail_once(mp, E, "build_sparse_union"),
    "records": lambda w, mp: _fail_once(mp, vup, "prune"),
}


@pytest.mark.parametrize("step", list(_KILLS))
def test_an_update_killed_after_its_history_finishes_on_a_rerun(w, monkeypatch, step):
    """Killed anywhere after step 1 (an OOM in the BM25 rebuild, a console cancel, a lock timeout
    in step 7), an update finishes on a re-run: the record lists exactly the version files on disk,
    the kept version holds the rows the update replaced, and no n is used twice. The history entry
    used to wait for step 7, so a re-run whose JSONLs already held the new rows saved nothing: the
    record kept the version before, and the next update overwrote the right one."""
    eg2 = w.client.cols["obsidian_vault_eg2"] = FakeCollection("obsidian_vault_eg2")
    put(w, "n.md", note())
    rows = ingest(w, "n.md")
    eg2.add([r["doc_id"] for r in rows], [r["text"] for r in rows], [{"source_file": "n.md"}] * len(rows))
    put(w, "n.md", note(two=TWO + " first edit."), age=50)
    _update(w, files=["n.md"])                                   # version 1: the original rows
    tail = rows[1]["doc_id"]
    eg2.add([tail], ["the first edit's text"], [{"source_file": "n.md"}])        # a top-up meanwhile
    time.sleep(1.05)                            # rewrite .bak names have one-second resolution
    put(w, "n.md", note(two=TWO + " second edit."), age=20)
    _KILLS[step](w, monkeypatch)
    with pytest.raises(OSError, match="simulated kill"):
        _update(w, files=["n.md"])
    time.sleep(1.05)
    out = _update(w, files=["n.md"])
    key = norm_key("n.md")
    rec = load_state(w.cfg)["files"][key]
    assert [h["n"] for h in rec["history"]] == [2] and out["files"][0]["history_n"] == 2
    assert sorted(p.name for p in history_dir(w.cfg, key).iterdir()) == ["2.jsonl", "meta.json"]
    assert any(c["text"].endswith("first edit.") for c in vup.history_version(w.cfg, "n.md", 2)["chunks"])
    assert rec["sha256"] == vscan.sha256_of(w.vault / "n.md") and "pending_n" not in rec
    new, _ = vup.reparse(w.cfg, "md", w.vault / "n.md")
    assert [r["text"] for r in jsonl_rows(w, "n.md")] == [r["text"] for r in new]
    assert tail not in eg2.rows


def test_a_first_update_killed_in_its_sparse_rebuild_keeps_its_version(w, monkeypatch):
    """As reported: no history yet, and the BM25 rebuild dies. Every re-run then failed on the
    history folder it could not remove (WinError 145), and so did POST /api/versions/keep."""
    put(w, "n.md", note())
    rows = ingest(w, "n.md")
    put(w, "n.md", note(two=TWO + " Edit."), age=50)
    _fail_once(monkeypatch, E, "build_sparse_union")
    with pytest.raises(OSError, match="simulated kill"):
        _update(w, files=["n.md"])
    time.sleep(1.05)
    assert _update(w, files=["n.md"])["files"][0]["history_n"] == 1
    assert [h["n"] for h in load_state(w.cfg)["files"][norm_key("n.md")]["history"]] == [1]
    assert [(c["id"], c["text"]) for c in vup.history_version(w.cfg, "n.md", 1)["chunks"]] == \
        [(r["doc_id"], r["text"]) for r in rows]
    assert vup.set_keep(w.cfg, ["n.md"], 3) == {"ok": True, "updated": 1, "pruned": 0}


def test_a_history_folder_holding_a_file_no_version_lists_is_kept_and_reported(w):
    """A version file no record lists (an interrupted update left one before its entry was
    recorded with it): emptying the history removes meta.json and reports the file, instead of
    failing on the folder it cannot remove, as every later update and keep of the document did."""
    put(w, "n.md", note())
    ingest(w, "n.md")
    stray = history_dir(w.cfg, norm_key("n.md")) / "1.jsonl"
    stray.parent.mkdir(parents=True)
    stray.write_text("{}\n", encoding="utf-8")
    assert vup.set_keep(w.cfg, ["n.md"], 0) == {"ok": True, "updated": 1, "pruned": 0, "leftovers": [str(stray)]}
    assert stray.is_file()


def test_an_update_killed_between_two_chunk_jsonls_finishes_on_a_rerun(w, monkeypatch):
    """Each chunk JSONL changes in one atomic step. Dropping a batch's rows from every file before
    appending to any left, when the run died between, a file with a document's rows gone and not
    re-added: the re-run found no JSONL row of it and refused for good."""
    old = {}
    for rel in ("a.md", "b.md"):                                  # each in a chunk JSONL of its own
        put(w, rel, note(one=f"{rel} " + ONE))
        old[rel] = ingest(w, rel)
        put(w, rel, note(one=f"{rel} " + ONE, two=TWO + f" {rel} edit."), age=50)
    _fail_once(monkeypatch, os, "replace", lambda _s, d: Path(d).name == _jsonl_name("b.md"))
    with pytest.raises(OSError, match="simulated kill"):
        _update(w, files=["a.md", "b.md"])
    time.sleep(1.05)
    _update(w, files=["a.md", "b.md"])
    for rel in ("a.md", "b.md"):
        new, _ = vup.reparse(w.cfg, "md", w.vault / rel)
        assert [(r["doc_id"], r["text"]) for r in jsonl_rows(w, rel)] == [(r["doc_id"], r["text"]) for r in new]
        assert [(c["id"], c["text"]) for c in vup.history_version(w.cfg, rel, 1)["chunks"]] == \
            [(r["doc_id"], r["text"]) for r in old[rel]]


def test_update_refuses_pdf_new_unknown(w):
    put(w, "b.pdf", "%PDF-1.4 one")
    ingest(w, "b.pdf", rows=[{"doc_id": "p1", "text": "page", "metadata": {"source_file": "b.pdf", "file_type": "pdf"}}])
    put(w, "b.pdf", "%PDF-1.4 two", age=50)
    put(w, "legacy.md", note())
    ingest(w, "legacy.md", record=False)
    put(w, "fresh.md", note())
    before = {i: list(r) for i, r in _col(w).rows.items()}
    p = vup.plan(w.cfg, files=["b.pdf", "fresh.md", "legacy.md"], client=w.client)
    why = {f["source_file"]: f["why_not"] for f in p["files"]}
    assert why["b.pdf"].startswith("pdf: detect-only")
    assert why["fresh.md"].startswith("new: not indexed")
    assert why["legacy.md"].startswith("unknown")
    with pytest.raises(VersioningError, match="nothing was written"):
        _update(w, files=["b.pdf", "fresh.md", "legacy.md"])
    assert _col(w).rows == before and w.emb.texts == [] and w.sparse == []
    # an unknown one goes through with allow_unknown
    (f,) = vup.plan(w.cfg, files=["legacy.md"], allow_unknown=True, client=w.client)["files"]
    assert f["why_not"] is None and f["keep"] == 2


_DRIVE_PATH = pytest.mark.skipif(sys.platform != "win32", reason="a drive path exists on Windows only: _posix "
                                 "makes a POSIX absolute path vault-relative")
OUTSIDE = "outside the vault: name a file by its path relative to the vault folder"


@pytest.mark.parametrize("spell", [
    pytest.param(lambda vault, name: str(vault.parent / "elsewhere" / name), id="absolute", marks=_DRIVE_PATH),
    pytest.param(lambda vault, name: f"../elsewhere/{name}", id="dotdot"),
    pytest.param(lambda vault, name: f"Notes/../../elsewhere/{name}", id="dotdot-past-a-folder"),
    pytest.param(lambda vault, name: f"../{vault.name}2/{name}", id="sibling-prefix"),
    pytest.param(lambda vault, name: f"{vault}2\\{name}", id="sibling-prefix-absolute", marks=_DRIVE_PATH),
])
def test_a_path_outside_the_vault_reads_alike_whether_a_file_is_there_or_not(w, spell):
    """POST /api/versions/plan is a read-tier route an agent calls unprompted: it said "new" for an
    existing file outside the vault (C:/Windows/win.ini) and "not on disk" for a missing one, so it
    probed the disk. <vault>2 is the sibling whose path string starts with the vault's."""
    for d in ("elsewhere", f"{w.vault.name}2"):
        (w.vault.parent / d).mkdir()
        (w.vault.parent / d / "there.md").write_text(note(), encoding="utf-8")
    # The folder the dotdot-past-a-folder spelling walks through. Windows resolves `Notes/..`
    # without looking; POSIX needs Notes to exist, or the path names no file at all and the
    # check below fails before the route is asked (Linux CI, 0.36.0).
    (w.vault / "Notes").mkdir(exist_ok=True)
    there, absent = spell(w.vault, "there.md"), spell(w.vault, "absent.md")
    assert (w.vault / there).is_file() and not (w.vault / absent).exists()
    why = {f["source_file"]: f["why_not"] for f in vup.plan(w.cfg, files=[there, absent], client=w.client)["files"]}
    assert why == {there: OUTSIDE, absent: OUTSIDE}
    assert vscan.resolve_file(w.vault, there) is None


@_DRIVE_PATH
def test_the_reported_probe_reads_outside_the_vault(w):
    """The probe as reported: a system file, on another drive than the vault's here."""
    win = Path(os.environ["SystemRoot"])
    there, absent = (win / "win.ini").as_posix(), (win / "no-such-file.ini").as_posix()
    assert Path(there).is_file() and not Path(absent).exists()
    why = {f["source_file"]: f["why_not"] for f in vup.plan(w.cfg, files=[there, absent], client=w.client)["files"]}
    assert why == {there: OUTSIDE, absent: OUTSIDE}
    assert vscan.resolve_file(w.vault, there) is None


def test_a_path_inside_the_vault_resolves_as_before(w, tmp_path):
    """Inside is decided on lexically normalised paths, never resolve(): a vault folder that is a
    junction (a symlink off Windows) to another drive is still the vault's, and so are a backslash
    spelling, a leading slash and a .. that stays inside."""
    put(w, "Notes/n.md", note())
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "j.md").write_text(note(), encoding="utf-8")
    if sys.platform == "win32":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(w.vault / "Linked"), str(elsewhere)],
                       check=True, capture_output=True)
    else:
        os.symlink(elsewhere, w.vault / "Linked", target_is_directory=True)
    for sf in ("Notes/n.md", "Notes\\n.md", "/Notes/n.md", "Notes/../Notes/n.md", "Linked/j.md"):
        assert vscan.resolve_file(w.vault, sf) == w.vault / sf.replace("\\", "/").lstrip("/")
    why = {f["source_file"]: f["why_not"]
           for f in vup.plan(w.cfg, files=["Notes/n.md", "Linked/j.md", "Notes/absent.md"], client=w.client)["files"]}
    assert why == {"Notes/n.md": "new: not indexed (ingest it first)",
                   "Linked/j.md": "new: not indexed (ingest it first)",
                   "Notes/absent.md": "not on disk and not indexed"}


@pytest.mark.parametrize("a, b", [("Notes/Straße.md", "Notes/Strasse.md"), ("Նշումներ/և.md", "Նշումներ/եւ.md")],
                         ids=["eszett", "armenian-ech-yiwn"])
def test_names_casefold_merges_stay_distinct_documents(w, a, b):
    """casefold() folds ß to ss and the Armenian ligature և to եւ, but NTFS and every case-sensitive
    disk keep both names apart. Updating `a` dropped `b`'s rows from the JSONLs, BM25 and the other
    collections while the active collection kept them; one record served both; the scan hid one."""
    eg2 = w.client.cols["obsidian_vault_eg2"] = FakeCollection("obsidian_vault_eg2")
    put(w, a, note(one="The first file. " + ONE, two="The first file. " + TWO))
    put(w, b, note(one="The second file. " + ONE, two="The second file. " + TWO))
    assert len(os.listdir(w.vault / Path(a).parent)) == 2                 # two files on this disk
    ra, rb = ingest(w, a), ingest(w, b)
    eg2.add([r["doc_id"] for r in ra + rb], [r["text"] for r in ra + rb],
            [{"source_file": r["metadata"]["source_file"]} for r in ra + rb])
    put(w, a, note(one="The first file. " + ONE, two="The first file. " + TWO + " Edit."), age=50)
    out = _update(w, files=[a])

    def spelled(rel):                                            # exact names, not the norm key
        return [r for f in index_ops.chunk_jsonls(w.cfg) for r in E.iter_jsonl_records(f)
                if r["metadata"]["source_file"].replace("\\", "/") == rel]

    assert [(r["doc_id"], r["text"]) for r in spelled(b)] == [(r["doc_id"], r["text"]) for r in rb]
    bids = {r["doc_id"] for r in rb}
    assert bids <= set(_col(w).rows) and bids <= set(eg2.rows)
    assert out["collections"]["obsidian_vault_eg2"]["deleted"] == 1        # a's re-embedded tail only
    files = load_state(w.cfg)["files"]
    assert files[norm_key(a)]["source_file"].replace("\\", "/") == a
    assert files[norm_key(b)]["source_file"].replace("\\", "/") == b
    assert {c["metadata"]["source_file"].replace("\\", "/") for c in vup.history_version(w.cfg, a, 1)["chunks"]} == {a}
    _, snap = vscan.scan(w.cfg)
    assert sorted(e["path"] for e in snap["files"].values()) == sorted([a, b])


def test_a_plain_name_keeps_its_key_and_a_casefold_only_name_gets_a_new_one():
    """state.json, the history folders and the snapshots are keyed by norm_key: a name whose
    lower() equals its casefold() keeps the key it had, so its record still matches."""
    def before(sf):                                              # the key as casefold() made it
        return unicodedata.normalize("NFC", sf).replace("\\", "/").lstrip("/").casefold()

    for sf in ("Notes\\Alpha.md", "/Курс/Тема 1.md", "Ֆինանսներ/Բանկ.md", "A/B C/D.canvas"):
        assert norm_key(sf) == before(sf)
    for sf in ("Notes/Straße.md", "Նշումներ/և.md"):
        assert norm_key(sf) != before(sf)


def test_a_record_under_its_old_casefold_key_shows_no_phantom_row(w):
    """A record 0.35.2 wrote under a casefold() key belongs to no current name. The scan showed it
    as the file "recorded once, no longer indexed" (new, "ingest it first") beside the same file's
    unknown row, for good: adopting or updating writes the new key and leaves the old one."""
    put(w, "Notes/Straße.md", note())
    ingest(w, "Notes/Straße.md")
    st = load_state(w.cfg)
    old_key = unicodedata.normalize("NFC", "Notes/Straße.md").casefold()
    st["files"] = {old_key: st["files"].pop(norm_key("Notes/Straße.md"))}
    (w.data / "versions" / "state.json").write_text(json.dumps(st), encoding="utf-8")
    _, snap = vscan.scan(w.cfg)
    assert [(e["path"], e["state"]) for e in snap["files"].values()] == [("Notes/Straße.md", "unknown")]
    assert old_key in load_state(w.cfg)["files"]                    # left in state.json, not deleted


def test_two_files_with_one_key_refuse_the_update_and_the_scan_names_both(w):
    """NFC and NFD spellings of one name are two files on NTFS (and ext4), and the key, NFC and
    lower-cased, cannot tell them apart: the update refuses naming both, and the scan lists both."""
    nfc, nfd = (unicodedata.normalize(form, "Notes/Café.md") for form in ("NFC", "NFD"))
    put(w, nfc, note())
    ingest(w, nfc)
    put(w, nfd, note(one="Another file. " + ONE))
    if len(os.listdir(w.vault / "Notes")) < 2:
        pytest.skip("this filesystem stores the NFC and NFD spellings as one name")
    with pytest.raises(VersioningError, match="nothing was written") as e:
        _update(w, files=[nfc])
    assert nfc in str(e.value) and nfd in str(e.value) and w.emb.texts == []
    _, snap = vscan.scan(w.cfg)
    (row,) = snap["files"].values()
    assert row["path"] == nfc and row["twins"] == sorted([nfc, nfd])
    (shown,) = vscan.changes(w.cfg)["rows"]                  # listed though its indexed twin is unchanged
    assert nfc in shown["why_not"] and nfd in shown["why_not"] and shown["updatable"] is False


def test_update_refuses_over_the_embed_cap(w):
    w.cfg.as_dict()["versioning"]["max_embed_chunks"] = 1
    put(w, "n.md", note())
    ingest(w, "n.md")
    put(w, "n.md", note(one="Rewritten first. " + ONE, two=TWO + " x"), age=50)
    p = vup.plan(w.cfg, files=["n.md"], client=w.client)
    assert p["embeds"] == 2 and p["over_cap"] is True
    with pytest.raises(VersioningError, match="versioning.max_embed_chunks"):
        _update(w, files=["n.md"])
    assert _update(w, files=["n.md"], confirm_embeds=True)["embedded"] == 2


def test_carry_labels(w):
    put(w, "n.md", note())
    rows = ingest(w, "n.md")
    for r in _col(w).rows.values():                         # a console retag
        r[1].update(domain="statistics", tags="exam, ts")
    put(w, "n.md", note(two=TWO + " Edit."), age=50)
    (f,) = vup.plan(w.cfg, files=["n.md"], client=w.client)["files"]
    assert any(c.startswith("domain:") and "'statistics'" in c for c in f["label_changes"])
    assert any(c.startswith("tags:") for c in f["label_changes"])
    _update(w, files=["n.md"])
    assert {(m["domain"], m["tags"]) for _t, m, _e in _col(w).rows.values()} == {("statistics", "exam, ts")}
    assert {tuple(r["metadata"]["tags"]) for r in jsonl_rows(w, "n.md")} == {("exam", "ts")}
    w.cfg.as_dict()["versioning"]["carry_labels"] = False
    (f,) = vup.plan(w.cfg, files=["n.md"], client=w.client)["files"]
    assert f["label_changes"] == [] and f["meta_only"] == 2


@pytest.mark.parametrize("tags", [[], None])
def test_the_first_tag_of_a_note_survives_an_update(w, tags):
    """A note indexed without tags has none to carry over, so the ones now written in it stand."""
    put(w, "Notes/n.md", note())
    rows, _ = vup.reparse(w.cfg, "md", w.vault / "Notes/n.md")
    for r in rows:
        r["metadata"]["tags"] = tags
    ingest(w, "Notes/n.md", rows=rows)
    put(w, "Notes/n.md", "---\ntags: [svm]\n---\n" + note(), age=50)
    (f,) = vup.plan(w.cfg, files=["Notes/n.md"], client=w.client)["files"]
    assert f["label_changes"] == []
    _update(w, files=["Notes/n.md"])
    assert [r["metadata"]["tags"] for r in jsonl_rows(w, "Notes/n.md")] == [["svm"], ["svm"]]


def test_other_collections_lose_reembed_and_vanished(w):
    for n in ("obsidian_vault_eg2", "hype_questions", "obsidian_vault__graph"):
        w.client.cols[n] = FakeCollection(n)
    put(w, "n.md", note())
    rows = ingest(w, "n.md")
    ids = [r["doc_id"] for r in rows]
    w.client.cols["obsidian_vault_eg2"].add(ids, ["t", "t"], [{"source_file": "n.md"}] * 2)
    w.client.cols["hype_questions"].add([f"{i}::q0" for i in ids], ["q?", "q?"],
                                        [{"doc_id": i, "source_file": "n.md"} for i in ids])
    put(w, "n.md", note(one="Rewritten first. " + ONE, two=TWO + " Tail."), age=50)
    out = _update(w, files=["n.md"])
    (f,) = out["files"]
    assert (f["new"], f["vanished"], f["reembed"]) == (1, 1, 1)
    assert set(w.client.cols["obsidian_vault_eg2"].rows) == set()            # vanished + reembed
    assert set(w.client.cols["hype_questions"].rows) == set()
    eg2 = out["collections"]["obsidian_vault_eg2"]
    assert eg2 == {"role": "chunks", "deleted": 2, "lacks": 2}
    assert out["collections"]["hype_questions"]["role"] == "hype"
    assert any("obsidian_vault_eg2" in n and "lacks 2" in n for n in out["notes"])


def test_update_rewrites_parents_and_keeps_crlf(w):
    put(w, "n.md", note())
    ingest(w, "n.md")
    f = w.data / _jsonl_name("n.md")
    f.write_bytes(f.read_bytes().replace(b"\n", b"\r\n"))    # the live JSONLs are CRLF
    put(w, "n.md", note(one="Rewritten first. " + ONE), age=50)
    out = _update(w, files=["n.md"])
    raw = f.read_bytes()
    assert raw.count(b"\r\n") == raw.count(b"\n") == 2
    parents = [json.loads(x) for x in (w.data / "parents_md.jsonl").read_text(encoding="utf-8").splitlines()]
    new_rows = jsonl_rows(w, "n.md")
    assert {p["parent_id"] for p in parents} == {r["metadata"]["parent_id"] for r in new_rows}
    assert out["sidecars"]["parents"] == {"dropped": 1, "added": 1}


# ---- adopt, keep, record -------------------------------------------------------------------

def test_adopt_verify(w):
    put(w, "same.md", note())
    put(w, "drift.md", note(one="drift " + ONE))
    put(w, "b.pdf", "%PDF")
    ingest(w, "same.md", record=False)
    ingest(w, "drift.md", record=False)
    ingest(w, "b.pdf", record=False, rows=[{"doc_id": "p", "text": "t", "metadata": {"source_file": "b.pdf", "file_type": "pdf"}}])
    put(w, "drift.md", note(one="drift " + ONE, two=TWO + " since."), age=50)
    vscan.scan(w.cfg)
    out = vup.adopt(w.cfg, all_unknown=True, verify=True, client=w.client)
    assert out["counts"] == {"verified": 1, "adopted": 0, "differs": 1, "skipped": 1}
    assert out["skipped"][0]["why"].startswith("pdf: never verified")
    files = load_state(w.cfg)["files"]
    assert files[norm_key("same.md")]["basis"] == "verified" and norm_key("drift.md") not in files
    out = vup.adopt(w.cfg, files=["b.pdf", "same.md"])
    assert out["adopted"] == ["b.pdf"] and out["skipped"][0]["why"].startswith("has a record")
    assert load_state(w.cfg)["files"][norm_key("b.pdf")]["basis"] == "adopted"


def test_keep_refuses_a_document_that_is_not_indexed(w):
    put(w, "fresh.md", note())
    vscan.scan(w.cfg)
    with pytest.raises(VersioningError, match="no record"):
        vup.set_keep(w.cfg, ["fresh.md"], 3)


def test_no_record_when_edited_mid_ingest(w):
    put(w, "early.md", note())
    put(w, "late.md", note(one="late " + ONE))
    rows = vup.reparse(w.cfg, "md", w.vault / "early.md")[0] + vup.reparse(w.cfg, "md", w.vault / "late.md")[0]
    out = w.data / "batch_chunks.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    put(w, "late.md", note(one="late " + ONE), age=-60)      # written after the ingest wrote its JSONL
    msg = vup.record_append(w.cfg, out, time.time_ns() + 10 ** 12)
    assert "recorded 1 of 2" in msg and "late.md" in msg
    assert set(load_state(w.cfg)["files"]) == {norm_key("early.md")}


def _edited_while_ingesting(w):
    """n.md as an ingest read it, its JSONL as that ingest wrote it, then an edit that landed after
    the read but before the JSONL's last write. Returns (the JSONL, when that ingest started)."""
    put(w, "n.md", note())
    started = time.time_ns() - 60 * 10 ** 9
    jsonl = w.data / "n_md_chunks.jsonl"
    jsonl.write_text("".join(json.dumps(r) + "\n" for r in vup.reparse(w.cfg, "md", w.vault / "n.md")[0]),
                     encoding="utf-8")
    put(w, "n.md", note(two=TWO + " edited while the ingest ran"))
    t = jsonl.stat().st_mtime - 0.5
    os.utime(w.vault / "n.md", (t, t))
    return jsonl, started


def test_given_the_ingests_start_an_edit_made_during_it_gets_no_record(w):
    """record_append's own contract: with the start of the ingest that wrote the JSONL, an edit made
    while that ingest ran is not recorded as indexed."""
    jsonl, started = _edited_while_ingesting(w)
    assert "recorded 0 of 1" in vup.record_append(w.cfg, jsonl, started)
    _, snap = vscan.scan(w.cfg)
    assert [e["state"] for e in snap["files"].values()] == ["unknown"]


@pytest.mark.xfail(strict=True, reason="main.py passes record_append its own start (_STARTED_NS), not the "
                   "ingest's: the console queues index_append after its ingest job but hands the child no "
                   "start time (manage_api._worker). Drop this mark when the caller passes the ingest's start")
def test_index_append_records_no_edit_made_during_the_ingest(w, monkeypatch):
    """The review's R4, end to end: the edit is recorded as indexed, so the scan reads unchanged."""
    import main
    jsonl, _started = _edited_while_ingesting(w)
    monkeypatch.setattr(main, "load_config", lambda _path=None: w.cfg)
    monkeypatch.setattr(main, "_STARTED_NS", time.time_ns())     # the index process starts after the ingest
    monkeypatch.setattr(E.Embedder, "from_config",
                        classmethod(lambda cls, cfg: SimpleNamespace(append_indexes=lambda f: {"appended": 2})))
    main.cmd_index(SimpleNamespace(config=None, append=str(jsonl), rebuild_into=None, embedding=None,
                                   limit=None, drop_appended_lanes=False))
    _, snap = vscan.scan(w.cfg)
    assert [e["state"] for e in snap["files"].values()] != ["unchanged"]


def test_disabled_refuses_naming_the_key(w):
    w.cfg.as_dict()["versioning"]["enabled"] = False
    calls = [lambda: vscan.scan(w.cfg), lambda: vup.plan(w.cfg, files=["x"], client=w.client),
             lambda: _update(w, files=["x"]), lambda: vup.adopt(w.cfg, files=["x"]),
             lambda: vup.set_keep(w.cfg, ["x"], 1), lambda: vup.history(w.cfg, "x"),
             lambda: vscan.changes(w.cfg), lambda: vscan.compare(w.cfg, "latest", "latest")]
    for call in calls:
        with pytest.raises(VersioningError, match="versioning.enabled"):
            call()
    assert vup.record_append(w.cfg, w.data / "none.jsonl", 0) is None       # off = today's append
    assert vscan.status(w.cfg)["enabled"] is False
    w.cfg.as_dict()["versioning"]["keep_history"] = "x"     # off reads nothing else: a bad key breaks no append
    assert vup.record_append(w.cfg, w.data / "none.jsonl", 0) is None and vscan.payload_view(w.cfg) is None


def test_cli_runs_every_subcommand(w, monkeypatch, capsys):
    """What the console's jobs run: main.py versions scan | adopt | plan | update | keep."""
    import main
    monkeypatch.setattr(main, "load_config", lambda _path=None: w.cfg)
    monkeypatch.setattr(vup, "_client", lambda _cfg, _c: w.client)
    monkeypatch.setattr(E.Embedder, "from_config", classmethod(lambda cls, cfg: w.emb))
    put(w, "n.md", note())
    ingest(w, "n.md", record=False)

    def run(*argv):
        args = main.build_parser().parse_args(["versions", *argv])
        args.func(args)
        return json.loads(capsys.readouterr().out.strip().splitlines()[-1])

    assert run("scan", "--label", "cli")["counts"] == {"unknown": 1}
    assert run("adopt", "--all-unknown", "--verify")["counts"]["verified"] == 1
    put(w, "n.md", note(two=TWO + " cli"), age=10)
    time.sleep(1.05)
    run("scan", "--indexed-only")
    assert run("plan", "--all-modified")["embeds"] == 1
    assert run("update", "--files", "n.md")["embedded"] == 1
    assert run("keep", "--files", "n.md", "--keep", "default") == {"ok": True, "updated": 1, "pruned": 0}
    w.cfg.as_dict()["versioning"]["enabled"] = False
    with pytest.raises(SystemExit) as e:
        run("scan")
    assert e.value.code == 2 and "versioning.enabled" in capsys.readouterr().err


def test_index_append_records_when_enabled(w, monkeypatch):
    """main.py index --append: the record follows a successful append."""
    import main
    put(w, "n.md", note())
    rows, _ = vup.reparse(w.cfg, "md", w.vault / "n.md")
    out = w.data / "n_chunks.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(main, "load_config", lambda _path=None: w.cfg)
    monkeypatch.setattr(main, "_STARTED_NS", time.time_ns())    # a job is a fresh process; this suite imported main long ago
    monkeypatch.setattr(E.Embedder, "from_config",
                        classmethod(lambda cls, cfg: SimpleNamespace(append_indexes=lambda f: {"appended": 2})))
    main.cmd_index(SimpleNamespace(config=None, append=str(out), rebuild_into=None, embedding=None,
                                   limit=None, drop_appended_lanes=False))
    assert load_state(w.cfg)["files"][norm_key("n.md")]["basis"] == "recorded"


def test_reparse_uses_the_configured_chunk_sizes(w):
    """A vault ingested with a smaller min chunk (a course vault built with --min-chunk 50
    records it as parser.min_chunk_size) re-parses to the same chunks only when the re-parse
    reads that key: with the parser's built-in 200 the short section drops out."""
    put(w, "short.md", "# Alpha\n\n## One\n" + ONE + "\n\n## Two\nA short section of ninety-odd characters, kept by a minimum of fifty.\n")
    p = w.vault / "short.md"
    assert len(vup.reparse(w.cfg, "md", p)[0]) == 1
    w.cfg._data["parser"]["min_chunk_size"] = 50
    rows = vup.reparse(w.cfg, "md", p)[0]
    assert len(rows) == 2 and "ninety-odd" in rows[1]["text"]


def test_a_converter_made_source_is_never_reparsed_by_its_lane(w):
    """A JSON a converter turned into notes is indexed with an md file_type (a study
    vault's _study/*.json); parsing the raw JSON as markdown would replace its chunks with junk."""
    put(w, "_study/M01.json", json.dumps({"title": "Module 1", "body": ONE}))
    ingest(w, "_study/M01.json", rows=[{"doc_id": "s1", "text": "Module 1 " + ONE, "metadata": {
        "source_file": "_study/M01.json", "file_type": "note"}}])
    put(w, "_study/M01.json", json.dumps({"title": "Module 1", "body": TWO}))
    vscan.scan(w.cfg)
    got = vup.plan(w.cfg, files=["_study/M01.json"], client=w.client)["files"][0]
    assert "converter" in got["why_not"] and got["reembed"] == 0


def test_rows_updated_or_adopted_since_the_scan_read_unchanged(w):
    """A snapshot is never rewritten, but a record written after it for the very bytes it saw
    (an update, an adopt) makes its row unchanged everywhere: the Changes table, the counts,
    the tree and Documents badges, and "update all modified", which would otherwise redo the
    update and its BM25 rebuild for nothing."""
    put(w, "Notes/n.md", note())
    ingest(w, "Notes/n.md")
    put(w, "Notes/legacy.md", note(one="legacy " + ONE))
    ingest(w, "Notes/legacy.md", record=False)
    put(w, "Notes/n.md", note(two=TWO + " A tail edit."), age=50)
    vscan.scan(w.cfg)
    assert vscan.changes(w.cfg)["counts"] == {"modified": 1, "unknown": 1}
    _update(w, all_modified=True)
    vup.adopt(w.cfg, files=["Notes/legacy.md"], verify=True, client=w.client)

    got = vscan.changes(w.cfg)
    assert got["rows"] == [] and got["counts"] == {"unchanged": 2}
    assert vscan.status(w.cfg)["last_scan"]["counts"] == {"unchanged": 2}
    files, _recs = vscan.payload_view(w.cfg)
    assert {e["state"] for e in files.values()} == {"unchanged"}
    assert files[norm_key("Notes/n.md")]["indexed"]["basis"] == "recorded"
    with pytest.raises(VersioningError, match="no updatable modified"):
        _update(w, all_modified=True)


def test_adopt_verify_fetches_the_index_in_batches_and_never_for_pdfs(w, monkeypatch):
    """Adopt all unknown on a whole vault verifies thousands of documents: fetching every row at
    once is the kind of memory spike that gets a container's job OOM-killed. It fetches VERIFY_BATCH
    documents at a time, and never the PDF rows it does not verify."""
    for i in range(5):
        put(w, f"Notes/n{i}.md", note(one=f"n{i} " + ONE))
        ingest(w, f"Notes/n{i}.md", record=False)
    put(w, "Books/b.pdf", "%PDF-1.4 not parsed")
    ingest(w, "Books/b.pdf", record=False, rows=[{"doc_id": "p1", "text": "page one", "metadata": {
        "source_file": "Books/b.pdf", "file_type": "pdf"}}])
    vscan.scan(w.cfg)
    calls, real = [], vup.fetch_indexed
    monkeypatch.setattr(vup, "fetch_indexed", lambda col, sources: calls.append(list(sources)) or real(col, sources))
    monkeypatch.setattr(vup, "VERIFY_BATCH", 2)
    out = vup.adopt(w.cfg, all_unknown=True, verify=True, client=w.client)
    assert out["counts"]["verified"] == 5 and out["skipped"][0]["source_file"] == "Books/b.pdf"
    assert calls and max(len(c) for c in calls) <= 2 and not any(s.endswith(".pdf") for c in calls for s in c)


# ---- a kill at every step of an update ----


def _record_steps(w, out, monkeypatch):
    """Copy all stores just before each write of update(). A kill runs no finally block, so the states
    are copied, not reached by raising. Returns the list of (label, folder, collection rows)."""
    points = []

    def snap(label):
        folder = out / f"{len(points):03}"
        shutil.copytree(w.data, folder / "data")
        points.append((label, folder / "data", {n: copy.deepcopy(c.rows) for n, c in w.client.cols.items()}))

    def watch(mp, obj, name, label):
        real = getattr(obj, name)

        def call(*a, **k):
            snap(f"{label} {Path(a[-1]).name.split('.tmp')[0]}" if label in ("replace", "open", "unlink") else label)
            return real(*a, **k)
        mp.setattr(obj, name, call)

    with monkeypatch.context() as mp:
        watch(mp, os, "replace", "replace")
        watch(mp, Path, "unlink", "unlink")
        for n, c in w.client.cols.items():
            for op in ("upsert", "update", "delete"):
                watch(mp, c, op, f"{op} {n}")
        watch(mp, E, "build_sparse_union", "sparse")
        yield points
        snap("end")


@pytest.mark.parametrize("edited_since", [False, True])
def test_an_update_killed_at_any_step_is_finished_by_the_next_one(w, tmp_path, monkeypatch, edited_since):
    """Two documents in one batch. From each state a kill can leave, the next update must end with all
    stores equal and the text that was indexed before still readable as a kept version."""
    files, other = ["a.md", "b.md"], "obsidian_vault_eg2"
    bm25 = w.data / "bm25.json"

    def sparse(*a, **k):
        rows = [r for f in index_ops.chunk_jsonls(w.cfg) for r in E.iter_jsonl_records(f)]
        bm25.write_text(json.dumps(sorted([r["doc_id"], r["text"]] for r in rows)), encoding="utf-8")
        return len(rows)

    def text(rel, last):
        return f"# {rel}\n\n{ONE}\n\n## Two\n\n{f'The {last} closing part of {rel}. ' * 9}\n"

    def stores():
        return {"dense": sorted([i, r[0]] for i, r in _col(w).rows.items()),
                "files": sorted([r["doc_id"], r["text"]] for rel in files for r in jsonl_rows(w, rel)),
                "sparse": json.loads(bm25.read_text(encoding="utf-8"))}

    def kept(rel):
        return [sorted([c["id"], c["text"]] for c in vup.history_version(w.cfg, rel, v["n"])["chunks"])
                for v in vup.history(w.cfg, rel)["versions"]]

    monkeypatch.setattr(E, "build_sparse_union", sparse)
    monkeypatch.setattr("src.versioning.state.LOCK_TRIES", 1)
    monkeypatch.setattr("src.versioning.state.LOCK_WAIT_S", 0)
    w.client.cols[other] = FakeCollection(other)
    before = {}
    for rel in files:
        put(w, rel, text(rel, "first"))
        before[rel] = sorted([r["doc_id"], r["text"]] for r in ingest(w, rel))
    w.client.cols[other].rows = copy.deepcopy(_col(w).rows)
    for rel in files:
        put(w, rel, text(rel, "second"), age=50)
    vscan.scan(w.cfg)

    steps = _record_steps(w, tmp_path / "steps", monkeypatch)
    points = next(steps)
    vup.update(w.cfg, files=files, client=w.client, embedder=w.emb)
    assert next(steps, None) is None
    want = stores()
    assert want["dense"] == want["files"] == want["sparse"] and len(points) > 20
    recorded = max(i for i, (label, *_) in enumerate(points) if label == "replace state.json")

    bad = []
    for k, (label, data, rows) in enumerate(points):
        shutil.rmtree(w.data)
        shutil.copytree(data, w.data)
        for n, c in w.client.cols.items():
            c.rows = copy.deepcopy(rows[n])
        (w.data / "versions" / "state.json.lock").unlink(missing_ok=True)     # its message says to delete it
        for rel in files:
            put(w, rel, text(rel, "third" if edited_since else "second"), age=20 if edited_since else 50)
        vscan.scan(w.cfg, label=f"step-{k}")          # two scans in one second need two names
        monkeypatch.setattr(os, "getpid", lambda k=k: 900000 + k)             # the next update is another process
        try:
            vup.update(w.cfg, files=files, client=w.client, embedder=w.emb)
        except VersioningError as e:
            if edited_since or stores() != want:
                bad.append((k, label, f"refused: {e}"))
                continue
        now = stores()
        if not now["dense"] == now["files"] == now["sparse"] or not edited_since and now != want:
            bad.append((k, label, "the stores differ"))
        if not (edited_since and k > recorded):       # the killed update was complete: its own text is kept now
            bad += [(k, label, f"{rel}: the earlier text is lost") for rel in files if before[rel] not in kept(rel)]
    assert not bad, bad[:3]
