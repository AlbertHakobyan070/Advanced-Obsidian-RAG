"""Two guards against silent data loss / misleading job chains.

1. `main.py index` without --append rebuilds both indexes from chunks.jsonl ALONE,
   so every appended lane (data/*_chunks.jsonl: PDFs, notebooks, code, canvases,
   inbox, OCR Studio) drops out. It now refuses while such a file holds rows,
   unless --drop-appended-lanes says the loss is intended.
2. A console job queued `after` another (an ingest's index_append) is skipped,
   not run, when its predecessor did not finish `done`.
"""
import json

import pytest

from src.embeddings.embedder import Embedder


class _FakeEmb:
    def __init__(self):
        self.built = False

    def build_indexes(self):
        self.built = True
        return {"chunks": 1}


def _setup(tmp_path, monkeypatch, lane_rows: int | None):
    (tmp_path / "config.yaml").write_text(
        "paths:\n  chunks_file: data/chunks.jsonl\n  chroma_dir: data/chroma\n"
        "  bm25_index: data/bm25.pkl\n", encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir()
    (data / "chunks.jsonl").write_text(json.dumps({"id": "a", "text": "x"}) + "\n",
                                       encoding="utf-8")
    if lane_rows is not None:
        (data / "pdf_chunks.jsonl").write_text(
            "".join(json.dumps({"id": f"p{i}", "text": "y"}) + "\n" for i in range(lane_rows)),
            encoding="utf-8")
    emb = _FakeEmb()
    monkeypatch.setattr(Embedder, "from_config", classmethod(lambda cls, c, **kw: emb))
    return emb


def _run(tmp_path, *extra):
    import main
    args = main.build_parser().parse_args(
        ["--config", str(tmp_path / "config.yaml"), "index", *extra])
    return args.func(args)


def test_full_rebuild_refuses_while_an_appended_lane_has_rows(tmp_path, monkeypatch, capsys):
    emb = _setup(tmp_path, monkeypatch, lane_rows=2)
    with pytest.raises(SystemExit) as exc:
        _run(tmp_path)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "pdf_chunks.jsonl" in err and "--drop-appended-lanes" in err
    assert emb.built is False


def test_full_rebuild_runs_when_the_drop_is_explicit(tmp_path, monkeypatch):
    emb = _setup(tmp_path, monkeypatch, lane_rows=2)
    _run(tmp_path, "--drop-appended-lanes")
    assert emb.built is True


def test_full_rebuild_runs_when_no_lane_has_rows(tmp_path, monkeypatch):
    emb = _setup(tmp_path, monkeypatch, lane_rows=0)     # an empty lane file loses nothing
    _run(tmp_path)
    assert emb.built is True


def test_console_rebuild_job_passes_the_drop_only_when_asked(management_module):
    argv = management_module._build_argv("index_rebuild", {})
    assert "--drop-appended-lanes" not in argv
    argv = management_module._build_argv("index_rebuild", {"drop_appended_lanes": True})
    assert argv[-1] == "--drop-appended-lanes"


# ------------------------------------------------------------- job chains

@pytest.fixture
def jobs(tmp_path, monkeypatch, management_module):
    d = tmp_path / "jobs"
    d.mkdir()
    monkeypatch.setattr(management_module, "JOBS_DIR", d)
    return management_module


def _job(m, jid, status, after=""):
    job = m.Job(id=jid, kind="index_append", argv=["py", "main.py"], params={}, after=after)
    job.status = status
    job.log_file = str(m.JOBS_DIR / f"{jid}.log")
    m._JOBS[jid] = job
    return job


@pytest.mark.parametrize("pred_status", ["failed", "cancelled", "skipped", "interrupted"])
def test_a_chained_job_is_skipped_when_its_predecessor_did_not_finish_done(jobs, pred_status):
    m = jobs
    _job(m, "pred1", pred_status)
    job = _job(m, "next1", "queued", after="pred1")
    assert m._skip_if_blocked(job) is True
    assert job.status == "skipped" and job.returncode is None
    assert "pred1" in (m.JOBS_DIR / "next1.log").read_text(encoding="utf-8")
    assert json.loads((m.JOBS_DIR / "next1.json").read_text(encoding="utf-8"))["status"] == "skipped"


def test_a_chained_job_runs_when_its_predecessor_is_done(jobs):
    m = jobs
    _job(m, "pred2", "done")
    job = _job(m, "next2", "queued", after="pred2")
    assert m._skip_if_blocked(job) is False and job.status == "queued"


def test_a_sigkilled_job_says_why_its_log_stops(management_module):
    """rc -9 leaves no traceback (job 3813842a12 on the Mac just stopped at
    'Tokenizing'): the log gets a line naming the out-of-memory killer."""
    note = management_module._killed_note(-9)
    assert "SIGKILL" in note and "out-of-memory" in note and "Retry" in note
    for rc in (0, 1, 3, -15):
        assert management_module._killed_note(rc) is None


def test_an_unchained_job_is_never_blocked(jobs):
    job = _job(jobs, "solo", "queued")
    assert jobs._skip_if_blocked(job) is False


def test_enqueue_records_the_predecessor(jobs, monkeypatch):
    m = jobs
    monkeypatch.setattr(m, "_QUEUE", type("Q", (), {"put": lambda self, x: None})())
    first = m.enqueue("rebuild_bm25", {})
    second = m.enqueue("rebuild_bm25", {}, after=first.id)
    assert second.after == first.id and first.after == ""
