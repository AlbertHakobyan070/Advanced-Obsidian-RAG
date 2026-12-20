"""An inbox PDF whose exact path is already indexed cannot be ingested again, force or not.

THE BUG THIS PINS (slice B review DR-3). `force: true` is the inbox's "ingest anyway" for a
file that merely looks indexed (same stem, elsewhere in the corpus). But a PDF at the SAME
path as indexed rows is a re-ingest of that source: an edited file mints new doc_ids, and
`index --append` now refuses to keep the old rows beside them. By then the ingest job has
already archived the PDFs to Inbox/_ingested/ (it does that inside the job), so one
re-ingested file stranded every other file in the batch: archived, never indexed, and gone
from the inbox. The console now refuses up front, before anything is queued or moved.

Run:  python -m pytest tests/test_inbox_same_path.py -q
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.utils.config_loader import Config


@pytest.fixture
def inbox(management_module, monkeypatch, tmp_path):
    m = management_module
    vault = tmp_path / "vault"
    folder = vault / "Inbox"
    folder.mkdir(parents=True)
    for name in ("A.pdf", "B.pdf"):
        (folder / name).write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(m, "CFG", Config({"pdf": {"vault_path": str(vault)},
                                          "webui": {"inbox_dir": "Inbox"}}, tmp_path))
    queued = []
    monkeypatch.setattr(m, "enqueue", lambda kind, prm, after="": queued.append((kind, prm))
                        or SimpleNamespace(id=kind, public=lambda: {"kind": kind}))
    indexed = {}
    monkeypatch.setattr(m, "build_manifest", lambda force=False: indexed)
    return SimpleNamespace(m=m, folder=folder, queued=queued, indexed=indexed)


def _index(w, source):
    w.indexed[source] = {"filename": Path(source).stem, "jsonls": ["inbox_old_chunks.jsonl"]}


def test_force_cannot_re_ingest_a_file_whose_path_is_indexed(inbox):
    _index(inbox, str(Path("Inbox") / "A.pdf"))             # A was ingested from here before

    r = inbox.m.ingest_inbox(inbox.m.InboxIngestIn(force=True))

    body = json.loads(r.body)
    assert r.status_code == 409 and body["ok"] is False
    assert body["already_indexed"] == ["A.pdf"]
    assert "documents/delete" in body["error"] and "REPLACE" in body["error"]
    # review SB2-C4: a DIFFERENT document that only shares the name must be renamed, not
    # have the indexed one deleted (its original sits in _ingested/, which no lane rediscovers)
    assert "DIFFERENT document" in body["error"] and "rename" in body["error"]
    assert inbox.queued == []                                # no job, so no PDF is archived
    assert sorted(p.name for p in inbox.folder.iterdir()) == ["A.pdf", "B.pdf"]


def test_force_still_ingests_a_file_whose_stem_is_indexed_elsewhere(inbox):
    _index(inbox, str(Path("Tech Books") / "A.pdf"))        # same stem, another path: a duplicate, not a REPLACE

    r = inbox.m.ingest_inbox(inbox.m.InboxIngestIn(force=True))

    assert r["ok"] is True and [k for k, _ in inbox.queued] == ["ingest_pdfs", "index_append"]


def test_the_custom_designer_refuses_the_same_path_for_a_pdf_group(inbox):
    _index(inbox, str(Path("Inbox") / "A.pdf"))
    groups = [inbox.m.CustomGroupIn(kind="pdf", files=["A.pdf"]),
              inbox.m.CustomGroupIn(kind="pdf", files=["B.pdf"])]

    r = inbox.m.ingest_custom(inbox.m.CustomIngestIn(groups=groups, force=True))

    assert r.status_code == 409 and json.loads(r.body)["already_indexed"] == ["A.pdf"]
    assert inbox.queued == []
    assert sorted(p.name for p in inbox.folder.iterdir()) == ["A.pdf", "B.pdf"]


def test_a_page_range_top_up_of_an_indexed_inbox_pdf_is_queued(inbox):
    """REGRESSION (review B2-2): the documented top-up (a wider --pages range only ADDS
    pages) went through the Custom job's Pages field until the same-path refusal blocked
    it, and the refusal's advice (delete, then repeat) would have dropped the indexed
    pages. A group with `pages` is left to the append's page-by-page check."""
    _index(inbox, str(Path("Inbox") / "A.pdf"))             # pages 1-50 went in earlier
    groups = [inbox.m.CustomGroupIn(kind="pdf", files=["A.pdf"], pages="51-100")]

    r = inbox.m.ingest_custom(inbox.m.CustomIngestIn(groups=groups, force=True))

    assert r["ok"] is True and [k for k, _ in inbox.queued] == ["ingest_pdfs", "index_append"]
    assert inbox.queued[0][1]["pages"] == "51-100"


# ---- a group's output, checked before anything moves (review 0.36, item 7a) ----

@pytest.mark.parametrize("output", ["src/x.py", "data/notes.txt", "../escape_chunks.jsonl",
                                    "C:/elsewhere_chunks.jsonl", "data/sub/deeper_chunks.jsonl",
                                    "data/pdf_chunks.jsonl", "data/chunks.jsonl"])
def test_a_bad_group_output_is_refused_before_any_file_moves(inbox, monkeypatch, tmp_path, output):
    """groups[].output was checked only inside the enqueue loop, so a bad one in group 1 raised
    AFTER group 0 was queued and its files moved. It must be a *_chunks.jsonl directly in the
    active vault's data folder (the sparse rebuild's union), and no lane's canonical file."""
    m = inbox.m
    monkeypatch.setattr(m, "DATA_DIR", tmp_path / "data")
    groups = [m.CustomGroupIn(kind="pdf", files=["A.pdf"], dest_dir="Moved"),
              m.CustomGroupIn(kind="code", files=["B.pdf"], output=output)]

    r = m.ingest_custom(m.CustomIngestIn(groups=groups, force=True))

    assert getattr(r, "status_code", 200) == 400, "a bad output got past the plan check"
    assert any("group 1" in p for p in json.loads(r.body)["problems"])
    assert inbox.queued == []
    assert sorted(p.name for p in inbox.folder.iterdir()) == ["A.pdf", "B.pdf"]


def test_a_good_group_output_is_still_queued(inbox, monkeypatch, tmp_path):
    m = inbox.m
    monkeypatch.setattr(m, "DATA_DIR", tmp_path / "data")
    groups = [m.CustomGroupIn(kind="code", files=["B.pdf"], output="data/mine_chunks.jsonl")]

    r = m.ingest_custom(m.CustomIngestIn(groups=groups, force=True))

    assert r["ok"] is True and inbox.queued[0][1]["output"] == "data/mine_chunks.jsonl"


# ---- the inbox upload (review 0.36, item 7b) ----

def _upload(m, monkeypatch, *files):
    from fastapi.testclient import TestClient
    monkeypatch.setitem(m.app.state._state, "guard_settings", None)
    return TestClient(m.app, base_url="http://127.0.0.1").post(
        "/api/upload", files=[("files", (name, data)) for name, data in files])


def test_an_upload_over_the_cap_is_a_413_and_leaves_no_partial_file(inbox, monkeypatch, tmp_path):
    """There was no cap: an upload of any size streamed into the vault. webui.upload_max_mb holds
    while each file is copied; the file over it is deleted, the ones before it stay, named."""
    m = inbox.m
    monkeypatch.setattr(m, "CFG", Config({"pdf": {"vault_path": str(tmp_path / "vault")},
                                          "webui": {"inbox_dir": "Inbox", "upload_max_mb": 0.001}}, tmp_path))
    r = _upload(m, monkeypatch, ("small.md", b"x" * 100), ("big.pdf", b"y" * 5000))
    assert r.status_code == 413, "the upload was not capped"
    assert "webui.upload_max_mb" in r.json()["error"] and r.json()["saved"] == ["small.md"]
    assert sorted(p.name for p in inbox.folder.iterdir()) == ["A.pdf", "B.pdf", "small.md"]


def _cap(m, monkeypatch, tmp_path, cap):
    monkeypatch.setattr(m, "CFG", Config({"pdf": {"vault_path": str(tmp_path / "vault")},
                                          "webui": {"inbox_dir": "Inbox", "upload_max_mb": cap}}, tmp_path))


def test_a_null_upload_cap_means_no_cap(inbox, monkeypatch, tmp_path):
    """webui.upload_max_mb: null made every upload a 500 (float(None)). Null is "off", as elsewhere
    in config.yaml: no cap (review 0.36.x, item 5)."""
    _cap(inbox.m, monkeypatch, tmp_path, None)
    r = _upload(inbox.m, monkeypatch, ("big.pdf", b"y" * 5000))
    assert r.status_code == 200 and r.json()["saved"] == ["big.pdf"]


@pytest.mark.parametrize("cap", ["500MB", "500", True, 0, -1])
def test_a_bad_upload_cap_is_an_error_naming_the_key(inbox, monkeypatch, tmp_path, cap):
    """A cap that is not a number (true reads as 1 MB in float()) or not above 0 is the config's
    fault: a 500 naming the key, before any file is written."""
    _cap(inbox.m, monkeypatch, tmp_path, cap)
    r = _upload(inbox.m, monkeypatch, ("small.md", b"x" * 100))
    assert r.status_code == 500, f"upload_max_mb: {cap!r} answered {r.status_code}"
    assert "webui.upload_max_mb" in r.json()["error"] and r.json()["ok"] is False
    assert sorted(p.name for p in inbox.folder.iterdir()) == ["A.pdf", "B.pdf"]


def test_an_upload_never_overwrites_and_runs_off_the_event_loop(inbox, monkeypatch):
    """The name is claimed with "xb", which fails when it exists, so two uploads of one name each
    get their own file instead of racing an exists() check; and a plain def runs in the
    threadpool, so a large copy no longer blocks every other request of the console."""
    import inspect
    m = inbox.m
    (inbox.folder / "x.md").write_bytes(b"original")
    r = _upload(m, monkeypatch, ("x.md", b"new"), ("x.md", b"newer"))
    assert r.status_code == 200 and r.json()["saved"] == ["x (2).md", "x (3).md"]
    assert (inbox.folder / "x.md").read_bytes() == b"original"
    assert (inbox.folder / "x (3).md").read_bytes() == b"newer"
    assert not inspect.iscoroutinefunction(m.upload)


def _built(w, monkeypatch):
    """Queue for real as far as the command: a bad parameter raises here, as it does in the console."""
    queue = w.m.enqueue
    monkeypatch.setattr(w.m, "enqueue", lambda kind, prm, after="": w.m._build_argv(kind, prm)
                        and queue(kind, prm, after))


@pytest.mark.parametrize("pages", ["10-", "0", "9-3", "x"])
def test_a_bad_page_range_is_refused_before_any_file_moves(inbox, monkeypatch, pages):
    """`pages` was read only as its own job was queued: group 0 was already queued, and the bad
    group's file had left the inbox for a folder where nothing indexed it."""
    m = inbox.m
    _built(inbox, monkeypatch)
    groups = [m.CustomGroupIn(kind="pdf", files=["A.pdf"], dest_dir="Moved"),
              m.CustomGroupIn(kind="pdf", files=["B.pdf"], dest_dir="Moved", pages=pages)]

    r = m.ingest_custom(m.CustomIngestIn(groups=groups, force=True))

    assert getattr(r, "status_code", 200) == 400
    left = sorted(p.name for p in inbox.folder.iterdir())
    assert (left, inbox.queued) == (["A.pdf", "B.pdf"], []), "refused, after files moved and jobs were queued"
    assert any("group 1" in p and "page" in p for p in json.loads(r.body)["problems"])


@pytest.mark.parametrize("kind, name", [("pdf", "Ng, notes.pdf"), ("code", "a,b.sql"), ("nb", "a,b.ipynb")])
def test_a_comma_in_a_group_files_name_is_refused_before_any_file_moves(inbox, monkeypatch, kind, name):
    m = inbox.m
    _built(inbox, monkeypatch)
    (inbox.folder / name).write_bytes(b"x")
    groups = [m.CustomGroupIn(kind="pdf", files=["A.pdf"], dest_dir="Moved"),
              m.CustomGroupIn(kind=kind, files=[name], dest_dir="Moved")]

    r = m.ingest_custom(m.CustomIngestIn(groups=groups, force=True))

    assert getattr(r, "status_code", 200) == 400
    assert (inbox.folder / "A.pdf").exists() and (inbox.folder / name).exists() and inbox.queued == []
    assert any("group 1" in p and name in p for p in json.loads(r.body)["problems"])


def test_a_note_with_a_comma_in_its_name_is_still_queued(inbox, monkeypatch):
    """A note is scoped by its path, not by a comma-separated list of names."""
    m = inbox.m
    _built(inbox, monkeypatch)
    (inbox.folder / "Ng, notes.md").write_text("x", encoding="utf-8")

    r = m.ingest_custom(m.CustomIngestIn(groups=[m.CustomGroupIn(kind="md", files=["Ng, notes.md"])]))

    assert r["ok"] is True and [k for k, _ in inbox.queued] == ["ingest_md", "index_append"]


def test_the_inbox_lane_refuses_a_comma_in_a_name_before_the_file_moves(inbox, monkeypatch):
    """An upload loses its commas; a PDF copied into the inbox folder by hand keeps them."""
    m = inbox.m
    _built(inbox, monkeypatch)
    (inbox.folder / "Ng, notes.pdf").write_bytes(b"%PDF-1.4")

    r = m.ingest_inbox(m.InboxIngestIn(dest_dir="Moved"))

    assert r.status_code == 400 and "Ng, notes.pdf" in json.loads(r.body)["error"]
    assert inbox.queued == []
    assert sorted(p.name for p in inbox.folder.iterdir()) == ["A.pdf", "B.pdf", "Ng, notes.pdf"]


def test_an_empty_destination_archives_like_none_and_a_missing_file_is_named(inbox):
    """dest_dir "" moved nothing and archived nothing, so the next inbox ingest stopped on the
    same files; a requested name that is not in the inbox was dropped without a word."""
    r = inbox.m.ingest_inbox(inbox.m.InboxIngestIn(dest_dir="", files=["A.pdf", "gone.pdf"]))

    assert r["ok"] is True and r["moved_to"] is None and r["files"] == ["A.pdf"]
    assert inbox.queued[0][1]["archive_processed"] is True
    assert r["missing"] == ["gone.pdf"]
