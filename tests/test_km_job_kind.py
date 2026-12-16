"""The `map` console job kind: argv, refusals (400), and the mutating tier (also over MCP)."""
import json
import os
import sys
from types import SimpleNamespace

import pytest

from src.mcp_bridge.catalog import console_tiers


def test_build_argv_map(management_module):
    m = management_module
    assert m._build_argv("map", {"pdf": "b.pdf", "chapter": "Storage"}) == \
        [sys.executable, "main.py", "map", "b.pdf", "--chapter", "Storage"]
    assert m._build_argv("map", {"pdf": "b.pdf", "pages": "140-240", "template": "concept", "dry_run": True}) == \
        [sys.executable, "main.py", "map", "b.pdf", "--pages", "140-240", "--template", "concept", "--dry-run"]


def test_build_argv_map_title(management_module):
    """M3: a queued job can name its book (otherwise PDF metadata names the folder and canvas)."""
    assert management_module._build_argv("map", {"pdf": "Books/b.pdf", "pages": "1-2", "title": "DDIA"}) ==         [sys.executable, "main.py", "map", "Books/b.pdf", "--pages", "1-2", "--title", "DDIA"]


def test_map_params_refused(management_module):
    m = management_module
    for prm in ({}, {"pdf": ""}, {"pdf": 3, "chapter": "x"}):
        with pytest.raises(ValueError, match="pdf is required"):
            m._build_argv("map", prm)
    for prm in ({"pdf": "b.pdf"}, {"pdf": "b.pdf", "chapter": "x", "pages": "1-2"}):
        with pytest.raises(ValueError, match="exactly one of chapter or pages"):
            m._build_argv("map", prm)


def test_a_pdf_that_reads_as_an_option_is_refused(management_module):
    """main.py declares map's pdf with nargs="?", so a pdf value of --estimate=C:/Users became that
    option and the job walked any folder (review 0.36, item 5): refused before argv is built."""
    for pdf in ("--estimate=C:/Users", "--export-prompts=C:/x", "-h"):
        with pytest.raises(ValueError, match="option"):
            management_module._build_argv("map", {"pdf": pdf, "chapter": "x"})


@pytest.mark.parametrize("pdf", [r"\\evilhost\share\a.pdf", "//evilhost/share/a.pdf",
                                 r"\\?\UNC\evilhost\share\a.pdf", r"\\.\evilhost\a.pdf"])
def test_a_unc_pdf_is_refused_before_any_filesystem_call(management_module, monkeypatch, pdf):
    r"""An absolute pdf such as \\host\share\a.pdf went into the job as given, and the run's scout.py
    asked is_file() of it: Windows then connects to host and offers this account's NTLM hash. Refused
    at queue time by its text (400): nothing is queued, and a spy on os.stat / os.lstat (what
    is_file, exists and is_dir ask) sees no call naming the host (review 0.36.x, item 3)."""
    m = management_module
    touched = []

    def spy(real):
        def call(p, *a, **k):
            try:
                named = "evilhost" in os.fsdecode(p)
            except TypeError:                            # a file descriptor
                named = False
            if named:
                touched.append(p)
                raise AssertionError(f"a filesystem call reached {p!r}")
            return real(p, *a, **k)
        return call
    monkeypatch.setattr(os, "stat", spy(os.stat))
    monkeypatch.setattr(os, "lstat", spy(os.lstat))
    queued = []
    monkeypatch.setattr(m, "_JOBS", {})
    monkeypatch.setattr(m, "_ORDER", [])
    monkeypatch.setattr(m, "_QUEUE", SimpleNamespace(put=queued.append))   # never the real worker
    monkeypatch.setattr(m, "_write_job_record", lambda job: None)

    r = m.jobs_create(m.JobIn(kind="map", params={"pdf": pdf, "pages": "1-2"}))

    assert getattr(r, "status_code", 200) == 400, f"the UNC pdf was queued: {r}"
    assert "UNC" in json.loads(r.body)["error"]
    assert queued == [] and m._JOBS == {} and touched == []


def test_bad_map_params_are_a_400(management_module, monkeypatch):
    m = management_module
    monkeypatch.setattr(m, "_JOBS", {})
    monkeypatch.setattr(m, "_ORDER", [])
    r = m.jobs_create(m.JobIn(kind="map", params={"pdf": "b.pdf"}))
    assert r.status_code == 400 and "exactly one of chapter or pages" in json.loads(r.body)["error"]


def test_map_kind_has_mutating_tier(management_module):
    schema = management_module.api_schema()
    entry = schema["job_kinds"]["map"]
    assert entry["permission"] == "mutating"
    assert "staging" in entry["note"] and "never writes the vault" in entry["note"]
    assert "relative to parser.vault_path" in entry["params"]["pdf"] and "title" in entry["params"]
    _, _, kinds = console_tiers(schema)           # what the MCP catalog reads
    assert kinds["map"] == "mutating"
