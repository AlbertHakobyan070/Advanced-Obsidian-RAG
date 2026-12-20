"""Job records: the durable half of the job system.

WHAT THIS PROTECTS. `_JOBS` is in-memory and dies with the process, so before
records existed a finished job left only its .log — enough to see WHAT
happened, not HOW. A 2026-09-20 audit found ~97% of this corpus had no recorded
ingest command anywhere, which is what makes those chunk files primary data
rather than regenerable artefacts.

The contracts worth pinning:

  1. A record exists from the moment a job is QUEUED, not when it finishes —
     otherwise a crash mid-run leaves nothing, which is exactly the case the
     feature is for.
  2. It carries enough to replay: argv, cwd, the active vault, and the config
     state, because identical argv under a different config produces different
     chunks and therefore different doc_ids.
  3. Restored jobs come back as history, never as work. A job left `running` by
     a killed process must not look runnable.
  4. A chunk file can be traced back to the command that wrote it. That lookup
     is the whole point.
"""
import json
import queue
import threading
import time

import pytest
import yaml


@pytest.fixture
def jobs_dir(tmp_path, monkeypatch, management_module):
    """Point the module's JOBS_DIR at a scratch directory.

    Set explicitly rather than relying on the chdir in `management_module`:
    manage_api resolves JOBS_DIR at import, and the module is cached across the
    whole session, so whichever test imported it first would otherwise own the
    directory for all the others.
    """
    d = tmp_path / "jobs"
    d.mkdir()
    monkeypatch.setattr(management_module, "JOBS_DIR", d)
    return d


def _job(management_module, **kw):
    defaults = dict(id="abc123", kind="ingest_md",
                    argv=["py", "main.py", "ingest-md",
                          "--output", "data/probe_chunks.jsonl"],
                    params={"chunking": "document"})
    defaults.update(kw)
    job = management_module.Job(**defaults)
    job.log_file = str(management_module.JOBS_DIR / f"{job.id}.log")
    return job


# ------------------------------------------------------------- what it holds

def test_a_record_carries_what_a_replay_needs(management_module, jobs_dir):
    m = management_module
    job = _job(m)
    job.status, job.returncode = "done", 0
    m._write_job_record(job)

    rec = json.loads((jobs_dir / "abc123.json").read_text(encoding="utf-8"))

    assert rec["argv"] == job.argv
    assert rec["cwd"], "argv is relative to a working directory; record it"
    assert rec["params"] == {"chunking": "document"}
    # The vault switcher moves DATA_DIR. Replaying against the wrong vault
    # writes one corpus into another, silently.
    assert "vault_path" in rec and "data_dir" in rec
    # Identical argv under a different config yields different doc_ids. The digest
    # is of the console's own config.yaml, which a fresh clone lacks (see conftest).
    if (m.ROOT / "config.yaml").exists():
        assert rec["ingestion"]["config_sha256_16"]
    assert rec["ingestion"]["values"], "the chunk-shaping settings are the point"


def test_the_output_file_is_extracted_so_a_chunk_file_can_be_traced_back(
        management_module):
    out_of = management_module._output_of
    assert out_of(["py", "main.py", "ingest-md", "--output",
                   "data/x_chunks.jsonl"]) == "x_chunks.jsonl"
    assert out_of(["py", "main.py", "index", "--append",
                   "data/y_chunks.jsonl"]) == "y_chunks.jsonl"
    assert out_of(["py", "rebuild_bm25.py"]) is None
    # A flag with no value must not crash the record write.
    assert out_of(["py", "main.py", "ingest-md", "--output"]) is None


def test_bookkeeping_never_takes_a_job_down(management_module, jobs_dir,
                                            monkeypatch):
    """A record that cannot be written is a warning, not a failed ingest."""
    m = management_module
    monkeypatch.setattr(m, "JOBS_DIR", jobs_dir / "does" / "not" / "exist")
    m._write_job_record(_job(m))          # must not raise


# --------------------------------------------------------- when it is written

def test_the_record_exists_before_the_job_runs(management_module, jobs_dir,
                                               monkeypatch):
    """Written at QUEUE time: a process that dies mid-run must still leave
    behind what it was about to do."""
    m = management_module
    queued = []
    monkeypatch.setattr(m._QUEUE, "put", lambda jid: queued.append(jid))

    job = m.enqueue("recalibrate", {"dry_run": True})

    assert queued == [job.id], "the job should have been queued"
    rec = json.loads((jobs_dir / f"{job.id}.json").read_text(encoding="utf-8"))
    assert rec["status"] == "queued"
    assert rec["argv"] == job.argv
    assert "--dry-run" in rec["argv"]


# ------------------------------------------------------------- restoring them

def _write(jobs_dir, jid, status, created, **extra):
    rec = {"record_version": 1, "id": jid, "kind": "ingest_md",
           "status": status, "argv": ["py", "main.py", "ingest-md"],
           "params": {"a": 1}, "cwd": ".", "output": None,
           "log_file": f"{jid}.log", "returncode": 0, "created": created,
           "started": None, "ended": None, "created_iso": "x",
           "vault_path": "", "data_dir": "",
           "ingestion": {"config_sha256_16": "d", "values": {}}}
    rec.update(extra)
    (jobs_dir / f"{jid}.json").write_text(json.dumps(rec), encoding="utf-8")


def test_history_survives_a_restart(management_module, jobs_dir, monkeypatch):
    m = management_module
    monkeypatch.setattr(m, "_JOBS", {})
    monkeypatch.setattr(m, "_ORDER", [])
    _write(jobs_dir, "old00", "done", time.time() - 100)
    _write(jobs_dir, "new00", "failed", time.time())

    assert m._load_job_records() == 2
    assert set(m._JOBS) == {"old00", "new00"}
    # _ORDER is oldest-first; the console reverses it to show newest first.
    assert m._ORDER == ["old00", "new00"]
    assert m._JOBS["old00"].restored is True
    assert m._JOBS["old00"].params == {"a": 1}, "retry rebuilds argv from params"


def test_a_job_killed_mid_run_comes_back_interrupted_not_runnable(
        management_module, jobs_dir, monkeypatch):
    """`running` on disk means the console died, not that the job is alive.
    Leaving that status would make the UI wait forever for output that is never
    coming, and would let it be read as a failure the job never had."""
    m = management_module
    monkeypatch.setattr(m, "_JOBS", {})
    monkeypatch.setattr(m, "_ORDER", [])
    _write(jobs_dir, "mid00", "running", time.time())
    _write(jobs_dir, "que00", "queued", time.time())

    m._load_job_records()

    assert m._JOBS["mid00"].status == "interrupted"
    assert m._JOBS["que00"].status == "interrupted"


def test_an_unreadable_record_is_skipped_not_fatal(management_module, jobs_dir,
                                                   monkeypatch):
    m = management_module
    monkeypatch.setattr(m, "_JOBS", {})
    monkeypatch.setattr(m, "_ORDER", [])
    _write(jobs_dir, "good0", "done", time.time())
    (jobs_dir / "broken.json").write_text("{not json", encoding="utf-8")

    assert m._load_job_records() == 1
    assert set(m._JOBS) == {"good0"}


def test_restoring_twice_does_not_duplicate_history(management_module,
                                                    jobs_dir, monkeypatch):
    m = management_module
    monkeypatch.setattr(m, "_JOBS", {})
    monkeypatch.setattr(m, "_ORDER", [])
    _write(jobs_dir, "once0", "done", time.time())

    m._load_job_records()
    m._load_job_records()

    assert m._ORDER == ["once0"]


# ---------------------------------------------------------------- provenance

def test_provenance_links_a_chunk_file_to_the_command_that_wrote_it(
        management_module, jobs_dir, tmp_path, monkeypatch):
    m = management_module
    chunks = tmp_path / "known_chunks.jsonl"
    chunks.write_text('{"doc_id":"a"}\n{"doc_id":"b"}\n', encoding="utf-8")
    orphan = tmp_path / "orphan_chunks.jsonl"
    orphan.write_text('{"doc_id":"c"}\n', encoding="utf-8")
    monkeypatch.setattr(m, "chunk_files", lambda: [chunks, orphan])

    _write(jobs_dir, "made0", "done", time.time(),
           output="known_chunks.jsonl",
           argv=["py", "main.py", "ingest-md", "--output",
                 "data/known_chunks.jsonl"])

    out = m.jobs_provenance()

    assert out["summary"]["with_a_recorded_command"] == 1
    assert out["summary"]["rows_recorded"] == 2
    assert out["summary"]["rows_unrecorded"] == 1
    assert [e["file"] for e in out["unrecorded"]] == ["orphan_chunks.jsonl"]

    rec = out["recorded"][0]
    assert rec["job_id"] == "made0"
    assert rec["replay"].endswith("--output data/known_chunks.jsonl")


def test_provenance_names_the_ingest_not_the_append_after_it(
        management_module, jobs_dir, tmp_path, monkeypatch):
    """Every console ingest queues an append of the same file. The append is newer, and it cannot
    make the file again; a file known only from an append has no command on record."""
    m = management_module
    files = [tmp_path / "made_chunks.jsonl", tmp_path / "appended_chunks.jsonl"]
    for f in files:
        f.write_text('{"doc_id":"a"}\n', encoding="utf-8")
    monkeypatch.setattr(m, "chunk_files", lambda: files)
    _write(jobs_dir, "made1", "done", 1.0, output="made_chunks.jsonl")
    _write(jobs_dir, "app1", "done", 2.0, kind="index_append", output="made_chunks.jsonl")
    _write(jobs_dir, "app2", "done", 3.0, kind="index_append", output="appended_chunks.jsonl")

    out = m.jobs_provenance()

    assert [(e["job_id"], e["kind"], e["runs"]) for e in out["recorded"]] == [("made1", "ingest_md", 1)]
    assert [e["file"] for e in out["unrecorded"]] == ["appended_chunks.jsonl"]


def test_provenance_flags_a_config_that_has_changed_since_the_ingest(
        management_module, jobs_dir, tmp_path, monkeypatch):
    """The command alone is not sufficient to reproduce a chunk file, so an
    entry that implied it was would be worse than no entry."""
    m = management_module
    chunks = tmp_path / "a_chunks.jsonl"
    chunks.write_text('{"doc_id":"a"}\n', encoding="utf-8")
    monkeypatch.setattr(m, "chunk_files", lambda: [chunks])
    monkeypatch.setattr(m, "_ingestion_fingerprint",
                        lambda: {"config_sha256_16": "CURRENT", "values": {}})

    _write(jobs_dir, "stale", "done", time.time(), output="a_chunks.jsonl",
           ingestion={"config_sha256_16": "OLDDIGEST", "values": {}})

    assert m.jobs_provenance()["recorded"][0]["config_changed_since"] is True

    _write(jobs_dir, "stale", "done", time.time(), output="a_chunks.jsonl",
           ingestion={"config_sha256_16": "CURRENT", "values": {}})

    assert m.jobs_provenance()["recorded"][0]["config_changed_since"] is False


def test_provenance_route_is_not_swallowed_by_the_job_id_route(
        management_module):
    """`/api/jobs/provenance` must be declared before `/api/jobs/{jid}`, or
    FastAPI matches it as a job whose id is the literal string 'provenance'."""
    paths = [r.path for r in management_module.app.routes
             if getattr(r, "path", "").startswith("/api/jobs")]
    assert paths.index("/api/jobs/provenance") < paths.index("/api/jobs/{jid}")


# ------------------------------------------------------ a job and its vault

@pytest.fixture
def two_vaults(management_module, jobs_dir, monkeypatch, tmp_path):
    """The console started on the example config's vault, with a second one to switch to. Yields
    (module, switch, run): `run` hands a queued job to the real worker, whose child is a stand-in
    that records the vault config.yaml names as it starts, which is what main.py would load."""
    m = management_module
    cfg = tmp_path / "config.yaml"

    def on_disk():
        return yaml.safe_load(cfg.read_text(encoding="utf-8"))["parser"]["vault_path"]

    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(m, "_VAULT_REGISTRY", tmp_path / "data" / ".vault_registry.json")
    monkeypatch.setitem(m.CFG._data, "parser", {**m.CFG._data["parser"], "vault_path": on_disk()})
    monkeypatch.setattr(m, "_JOBS", {})
    monkeypatch.setattr(m, "_ORDER", [])
    started = []

    class Child:                                     # exits 1: a success would look for :8051 to restart
        def __init__(self, argv, **kw):
            self.pid = 424242
            started.append(on_disk())

        def poll(self):
            return 1

        def wait(self):
            return 1

    monkeypatch.setattr(m.subprocess, "Popen", Child)
    worker_queue = m._QUEUE                          # the live worker waits on this one
    monkeypatch.setattr(m, "_QUEUE", queue.Queue())  # held: a job queued now waits behind another

    recorded, write_record = threading.Event(), m._write_job_record

    def record(job):
        write_record(job)
        if job.ended is not None:
            recorded.set()

    monkeypatch.setattr(m, "_write_job_record", record)

    def switch():
        (tmp_path / "Vault B").mkdir()
        assert m.vaults_switch(m.VaultSwitchIn(path=str(tmp_path / "Vault B")))["ok"] is True

    def run(job):
        if m._QUEUE is not worker_queue:             # let go: the worker looks _QUEUE up for each job
            monkeypatch.setattr(m, "_QUEUE", worker_queue)
            worker_queue.put(job.id)
        assert recorded.wait(20), "the worker never finished the job"
        recorded.clear()
        return json.loads((jobs_dir / f"{job.id}.json").read_text(encoding="utf-8")), started

    return m, switch, run


@pytest.mark.parametrize("queued", ["before the switch", "after it, with no restart"])
def test_a_job_never_runs_against_another_vaults_config(two_vaults, jobs_dir, queued):
    """The command names one vault's files and the child reads config.yaml, which names the other's:
    its rows went into the wrong index, or the wrong notes into its chunk file, in silence. The job
    ends as skipped, and its log names both vaults."""
    m, switch, run = two_vaults
    if queued == "before the switch":
        job = m.enqueue("index_append", {"file": "data/a_chunks.jsonl"})
        switch()
    else:
        switch()
        job = m.enqueue("index_append", {"file": "data/a_chunks.jsonl"})
    rec, started = run(job)
    assert started == [], f"a job queued for {job.vault!r} ran with another vault's config: {started}"
    assert job.status == rec["status"] == "skipped"
    said = (jobs_dir / f"{job.id}.log").read_text(encoding="utf-8")
    assert job.vault in said and "Vault B" in said


def test_a_job_whose_vault_is_still_the_configured_one_runs(two_vaults):
    m, _, run = two_vaults
    rec, started = run(m.enqueue("index_append", {"file": "data/a_chunks.jsonl"}))
    assert rec["status"] == "failed" and len(started) == 1      # it ran, and the stand-in exits 1


def test_a_vault_path_written_as_a_variable_is_no_other_vault(two_vaults, monkeypatch, tmp_path):
    """The container's config spells the vault ${RAG_HOST_HOME}: a job carries the expanded path, so
    comparing it with the text of the file would skip every job there."""
    m, _, run = two_vaults
    cfg = tmp_path / "config.yaml"
    vault = m.CFG.get("parser.vault_path")
    monkeypatch.setenv("NOETRIX_TEST_VAULT", vault)
    cfg.write_text(cfg.read_text(encoding="utf-8").replace(
        f'vault_path: "{vault}"', 'vault_path: "${NOETRIX_TEST_VAULT}"', 1), encoding="utf-8")
    assert "${NOETRIX_TEST_VAULT}" in cfg.read_text(encoding="utf-8")
    rec, started = run(m.enqueue("index_append", {"file": "data/a_chunks.jsonl"}))
    assert rec["status"] == "failed" and len(started) == 1


def test_a_config_that_cannot_be_read_fails_the_job_not_the_worker(two_vaults, jobs_dir, tmp_path):
    """The worker is one thread for the life of the console: an error that left it would stop every
    later job without a word."""
    m, _, run = two_vaults
    cfg = tmp_path / "config.yaml"
    good = cfg.read_bytes()
    broken = m.enqueue("index_append", {"file": "data/a_chunks.jsonl"})
    cfg.write_text("parser: [", encoding="utf-8")
    rec, started = run(broken)
    assert rec["status"] == "failed" and started == []
    assert "launch failed" in (jobs_dir / f"{broken.id}.log").read_text(encoding="utf-8")
    cfg.write_bytes(good)
    _, started = run(m.enqueue("index_append", {"file": "data/a_chunks.jsonl"}))
    assert len(started) == 1


def test_a_retry_after_a_vault_switch_and_a_restart_is_refused(two_vaults, monkeypatch, tmp_path):
    """The parameters are relative to the vault the job was queued for. A restarted console runs on
    the new one, so the retry would carry the new vault's name and the worker would let it run."""
    m, switch, _ = two_vaults
    old = m.CFG.get("parser.vault_path")
    job = m.enqueue("index_append", {"file": "data/a_chunks.jsonl"})
    job.status = "failed"
    switch()
    monkeypatch.setitem(m.CFG._data, "parser", {**m.CFG._data["parser"],    # the restart
                                                "vault_path": str(tmp_path / "Vault B")})
    r = m.jobs_retry(job.id)

    assert getattr(r, "status_code", 200) == 409, "another vault's job was queued on this one"
    said = json.loads(r.body)["error"]
    assert old in said and "Vault B" in said and "switch back" in said
    assert list(m._JOBS) == [job.id]

    job.vault = ""                                   # no vault on record: nothing to compare
    assert m.jobs_retry(job.id)["ok"] is True


def test_a_retry_on_the_same_vault_spelled_differently_is_queued(two_vaults):
    m, _, _ = two_vaults
    job = m.enqueue("index_append", {"file": "data/a_chunks.jsonl"})
    job.status, job.vault = "failed", job.vault.replace("/", "\\").upper() + "\\"
    assert m.jobs_retry(job.id)["ok"] is True
