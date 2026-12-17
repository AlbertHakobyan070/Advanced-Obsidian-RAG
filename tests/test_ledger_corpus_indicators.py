"""The Ledger's Domains card fills the space under its bars with two indicators:

  1. Content mix: /api/overview reports chunks and documents per source file type
     (`by_file_type`), counted in the same manifest pass as `by_domain`.
  2. Metadata gaps: /api/overview counts documents with no domain, no course and no
     tags (`gaps`), and /api/documents takes `missing=domain|course|tags` so each
     counter can open the Documents tab on exactly those documents.
"""
import re
from pathlib import Path

import pytest
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")


def _doc(sf, chunks, ft, domain="ml", course="DS 201", tags=("svm",)):
    return {"source_file": sf, "filename": Path(sf).stem, "chunks": chunks, "course": course,
            "domain": domain, "file_types": [ft] if ft else [], "tags": list(tags),
            "jsonls": ["a_chunks.jsonl"]}


MANIFEST = {d["source_file"]: d for d in [
    _doc("Books/islr.pdf", 120, "pdf"),
    _doc("Books/esl.pdf", 80, "pdf", tags=()),
    _doc("Notes/svm.md", 6, "note", course=""),
    _doc("Daily/2026-12-01.md", 2, "daily_note", domain="", course="", tags=()),
    _doc("Maps/ml.canvas", 9, "canvas", domain="unknown"),
    _doc("odd.bin", 1, None),
]}


@pytest.fixture
def m(monkeypatch, management_module):
    monkeypatch.setattr(management_module, "build_manifest", lambda: MANIFEST)
    monkeypatch.setattr(management_module, "chunk_files", lambda: [])
    monkeypatch.setattr(management_module, "_versions_view", lambda: None)

    def no_store():
        raise RuntimeError("no Chroma in this test")
    monkeypatch.setattr(management_module, "_collection", no_store)

    def no_rag(*a, **kw):
        raise ConnectionError(":8051 is not part of this test")
    monkeypatch.setattr("requests.get", no_rag)
    return management_module


# 1 · content mix

def test_overview_counts_chunks_and_documents_per_file_type_biggest_first(m):
    mix = m.overview()["by_file_type"]
    assert mix == {"pdf": {"chunks": 200, "docs": 2}, "canvas": {"chunks": 9, "docs": 1},
                   "note": {"chunks": 6, "docs": 1}, "daily_note": {"chunks": 2, "docs": 1},
                   "unknown": {"chunks": 1, "docs": 1}}
    assert list(mix) == ["pdf", "canvas", "note", "daily_note", "unknown"]
    # every chunk is counted once
    assert sum(v["chunks"] for v in mix.values()) == m.overview()["chunks"]


# 2 · metadata gaps

def test_overview_counts_documents_missing_each_kind_of_metadata(m):
    # no domain: "" and the literal "unknown" (by_domain files both under "unknown")
    assert m.overview()["gaps"] == {"no_domain": 2, "no_course": 2, "no_tags": 2}


@pytest.mark.parametrize("missing,expected", [
    ("domain", {"Daily/2026-12-01.md", "Maps/ml.canvas"}),
    ("course", {"Notes/svm.md", "Daily/2026-12-01.md"}),
    ("tags", {"Books/esl.pdf", "Daily/2026-12-01.md"}),
])
def test_documents_can_list_only_the_documents_missing_a_field(m, missing, expected):
    r = m.documents(missing=missing)
    assert {d["source_file"] for d in r["rows"]} == expected
    assert r["total"] == len(expected)
    # and the gap counter agrees with the list it opens
    assert m.overview()["gaps"]["no_" + missing] == r["total"]


def test_an_unknown_missing_field_is_refused_not_ignored(m):
    r = m.documents(missing="colour")
    assert isinstance(r, JSONResponse) and r.status_code == 400
    assert b"colour" in r.body


# the console side

def test_the_domains_card_renders_the_mix_and_the_gaps():
    ledger = HTML[HTML.index('<section id="tab-ledger"'):HTML.index('<section id="tab-ingest"')]
    assert 'id="led-mix"' in ledger and 'id="led-gaps"' in ledger
    start = HTML.index("function renderCorpusIndicators(")
    fn = HTML[start:HTML.index("\n}\n", start)]
    assert "o.by_file_type" in fn and "o.gaps" in fn
    # each gap row opens the Documents tab filtered to it
    assert "data-missing" in fn


def test_the_documents_tab_filters_by_missing_metadata():
    sel = re.search(r'<select id="d-missing"[^>]*>(.*?)</select>', HTML, re.S)
    assert sel, "no #d-missing select"
    assert {v for v in re.findall(r'value="(\w*)"', sel.group(1))} == {"", "domain", "course", "tags"}
    start = HTML.index("async function loadDocs(")
    assert 'missing:$("#d-missing").value' in HTML[start:HTML.index("\n}\n", start)]
    # a gap link sets the filter, shows the tab and reloads the list
    start = HTML.index('const g=e.target.closest("[data-missing]")')
    link = HTML[start:HTML.index("\n});", start)]
    assert '$("#d-missing").value=g.dataset.missing' in link
    assert 'navTo("docs")' in link and "loadDocs(true)" in link
