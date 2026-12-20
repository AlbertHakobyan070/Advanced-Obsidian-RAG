"""Scanned pages that OCR cannot read today: the calls that fail, and the rows earlier runs read.

Run:  python -m pytest tests/test_unread_scan_pages.py -q

Real PDFs built with pymupdf under tmp_path (a scan is a page that is one image), a fake OCR
endpoint behind requests.post, no model and no server.
"""
import io
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pymupdf
import pytest
import requests
from PIL import Image

from src.ingestion.ocr_paddle import PaddleOCRClient
from src.ingestion.ocr_vlm import VLMOCR
from src.ingestion.pdf_loader import PDFLoader

_NOISE = io.BytesIO()
Image.effect_noise((120, 160), 60).save(_NOISE, "PNG")


def scan(page):
    page.insert_image(page.rect, stream=_NOISE.getvalue())


def text(words):
    def draw(page):
        page.insert_textbox(page.rect + (40, 40, -40, -40), f"{words} and what follows from it. " * 12)
    return draw


def blank(page):
    pass


def make_pdf(path: Path, *pages) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for draw in pages:
        draw(doc.new_page())
    doc.save(path)
    doc.close()
    return path


class Reply:
    status_code = 200

    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


# ---- the endpoint ---------------------------------------------------------------------------

def _endpoint(monkeypatch, answers):
    """requests.post answering from `answers`: a text, or an exception to raise. Returns the URLs asked."""
    asked, answers = [], iter(answers)

    def post(url, **kw):
        asked.append(url)
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return Reply({"text": a, "choices": [{"finish_reason": "stop", "message": {"content": a}}]})

    monkeypatch.setattr("requests.post", post)
    return asked


@pytest.mark.parametrize("client, path", [(VLMOCR, "/chat/completions"), (PaddleOCRClient, "/ocr")])
def test_an_ocr_server_that_never_answers_is_given_up_after_three_pages(tmp_path, monkeypatch, client, path):
    """Each page costs the full timeout (minutes): a 400-page scan waited hours on a stuck server."""
    ocr = client()
    late = requests.exceptions.ReadTimeout("read timed out")
    asked = _endpoint(monkeypatch, [late] * 10)
    one, many = make_pdf(tmp_path / "one.pdf", scan), make_pdf(tmp_path / "many.pdf", *[scan] * 6)
    assert ocr.ocr_pages(one, [0]) == {} and len(asked) == 1       # the count runs on across books
    assert ocr.ocr_pages(many, list(range(6))) == {} and len(asked) == 3
    assert ocr.ocr_pages(many, list(range(6))) == {} and len(asked) == 3
    assert all(url.endswith(path) for url in asked)


@pytest.mark.parametrize("client", [VLMOCR, PaddleOCRClient])
@pytest.mark.parametrize("answer", ["page text", requests.exceptions.HTTPError("500")])
def test_a_slow_page_now_and_then_does_not_stop_the_run(tmp_path, monkeypatch, client, answer):
    late = requests.exceptions.ReadTimeout("read timed out")
    asked = _endpoint(monkeypatch, [late, late, answer, late, late, "the last page"])
    assert client().ocr_pages(make_pdf(tmp_path / "b.pdf", *[scan] * 6), list(range(6)))[5] == "the last page"
    assert len(asked) == 6


def test_a_page_cut_off_by_the_token_limit_is_kept_with_a_warning_in_a_book_ingest(tmp_path, monkeypatch, caplog):
    """Half a page is better than none in a whole book, but somebody has to be told which page it is."""
    finish = iter(["stop", "length", "stop"])
    monkeypatch.setattr("requests.post", lambda *a, **k: Reply(
        {"choices": [{"finish_reason": next(finish), "message": {"content": "| Table 4 | first half of the"}}]}))
    with caplog.at_level(logging.WARNING):
        got = VLMOCR(max_tokens=77).ocr_pages(make_pdf(tmp_path / "dense.pdf", *[scan] * 3), [0, 1, 2])
    assert set(got) == {0, 1, 2}
    (said,) = [r.getMessage() for r in caplog.records if "cut off" in r.getMessage()]
    assert "dense.pdf p.2" in said and "max_tokens=77" in said


# ---- the rows of the pages it did not read ------------------------------------------------------

class FakeOCR:
    """ocr_pages of either client: `texts` by 1-based page, the rest missing (failed or empty)."""

    def __init__(self, texts):
        self.texts = texts

    def ocr_pages(self, filepath, pages):
        return {p: self.texts[p + 1] for p in pages if p + 1 in self.texts}


def said_by_ocr(page, version=""):
    return f"What the scan of page {page} says{version}, " + f"in words only page {page} has. " * 12


def ingest(tmp_path, ocr=None, **settings):
    """One whole-lane run over tmp_path/vault. Returns the loader; `ocr` None = no OCR at all."""
    loader = PDFLoader(vault_path=tmp_path / "vault", output_file=tmp_path / "data" / "pdf_chunks.jsonl",
                       scratch_dir=tmp_path, ocr_engine_pref="none" if ocr is None else "vlm",
                       vlm_ocr=None if ocr is None else FakeOCR(ocr))
    for k, v in settings.items():
        setattr(loader, k, v)
    loader.ingest_vault(verbose=False)
    return loader


def rows(tmp_path):
    """{page: [(text, kept)]} of the chunk file."""
    out = {}
    for line in (tmp_path / "data" / "pdf_chunks.jsonl").read_text(encoding="utf-8").split("\n"):
        if line:
            r = json.loads(line)
            out.setdefault(r["metadata"]["page_start"], []).append((r["text"].split("\n", 1)[-1], bool(r.get("kept"))))
    return out


def pages_kept(tmp_path):
    return {p: kept for p, ((_text, kept),) in sorted(rows(tmp_path).items())}      # one row per page, too


def book(tmp_path, *pages, name="scan.pdf"):
    return make_pdf(tmp_path / "vault" / "Books" / name, *pages)


@pytest.mark.parametrize("how", ["endpoint down", "no engine", "no ocr", "down half way"])
def test_pages_ocr_cannot_read_today_keep_what_an_earlier_run_read(tmp_path, caplog, how):
    """The PDF is not a failed file, its text pages read fine: the scanned ones left the chunk file."""
    book(tmp_path, text("Opening"), scan, scan, blank)
    book(tmp_path, text("Another"), name="plain.pdf")
    ingest(tmp_path, {2: said_by_ocr(2), 3: said_by_ocr(3)})
    before = rows(tmp_path)
    if how == "down half way":
        ingest(tmp_path, {2: said_by_ocr(2, " now")})
        kept = {3}
    else:
        ingest(tmp_path, {} if how == "endpoint down" else None, **({"ocr_enabled": False} if how == "no ocr" else {}))
        kept = {2, 3}
    after = rows(tmp_path)
    assert after.keys() == {1, 2, 3}
    for p in (2, 3):
        ((was, _),), ((is_now, marked),) = before[p], after[p]
        assert marked is (p in kept) and (is_now == was) is (p in kept)
    said = [r.getMessage() for r in caplog.records if "could NOT read" in r.getMessage()]
    assert len(said) == 1 and "scan.pdf" in said[0] and "plain.pdf" not in said[0]
    assert f"({len(kept)} row(s), page(s) {', '.join(map(str, sorted(kept)))})" in said[0]


def test_kept_pages_outlive_several_runs_and_leave_once_they_are_read_again(tmp_path):
    book(tmp_path, text("Opening"), scan, scan)
    ingest(tmp_path, {2: said_by_ocr(2), 3: said_by_ocr(3)})
    ingest(tmp_path)
    ingest(tmp_path)
    assert pages_kept(tmp_path) == {1: False, 2: True, 3: True}
    ingest(tmp_path, {2: said_by_ocr(2, " now"), 3: said_by_ocr(3)})        # page 3 comes out the same: same id
    assert pages_kept(tmp_path) == {1: False, 2: False, 3: False}


def test_a_scan_nothing_could_be_read_from_keeps_every_row(tmp_path):
    book(tmp_path, scan, scan)
    ingest(tmp_path, {1: said_by_ocr(1), 2: said_by_ocr(2)})
    ingest(tmp_path, {})
    assert pages_kept(tmp_path) == {1: True, 2: True}


def test_a_page_with_nothing_on_it_any_more_leaves(tmp_path):
    """Emptied on purpose, or down to a line of text: it was read, so its old text is not kept."""
    book(tmp_path, text("Opening"), text("Second"), scan, scan)
    ingest(tmp_path, {3: said_by_ocr(3), 4: said_by_ocr(4)})
    book(tmp_path, text("Opening"), lambda p: p.insert_text((50, 50), "Moved."), blank, scan)
    ingest(tmp_path)
    assert pages_kept(tmp_path) == {1: False, 4: True}


def test_a_scan_under_a_library_stamp_counts_as_unread(tmp_path):
    """Its text layer is over skip_scanned_threshold, and still says nothing of the page."""
    def stamped(page):
        scan(page)
        page.insert_text((40, 40), "Downloaded from the library by a reader on 12 March, for private study only.")

    book(tmp_path, text("Opening"), stamped)
    out = tmp_path / "data" / "pdf_chunks.jsonl"
    ingest(tmp_path)
    with open(out, "a", encoding="utf-8") as f:             # Tesseract, inside pymupdf4llm, reads such pages
        f.write(json.dumps({"doc_id": "t2", "text": said_by_ocr(2), "metadata": {
            "source_file": "Books/scan.pdf", "page_start": 2, "page_end": 2}}) + "\n")
    ingest(tmp_path)
    assert pages_kept(tmp_path) == {1: False, 2: True}


@pytest.mark.parametrize("edit, pages, moved", [
    ("first page removed", [1, 2, 3, 4], {3: 4, 4: 5}),
    ("page put in front", ["new", 0, 1, 2, 3, 4], {5: 4, 6: 5}),
    ("last page removed", [0, 1, 2, 3], {4: 4})])
def test_an_edited_pdf_keeps_each_unread_page_under_its_new_number(tmp_path, edit, pages, moved):
    """By number alone, the removed page's neighbour lost its text, and a page could end up with two."""
    old = [text("One"), text("Two"), text("Three"), scan, scan]
    book(tmp_path, *old)
    ingest(tmp_path, {4: said_by_ocr(4), 5: said_by_ocr(5)})
    book(tmp_path, *[text("New") if i == "new" else old[i] for i in pages])
    for _ in range(2):                                      # and again, from a file that holds kept rows
        ingest(tmp_path)
        got = rows(tmp_path)
        assert {p: said_by_ocr(was).strip() for p, was in moved.items()} == {
            p: t for p, ((t, kept),) in got.items() if kept}
        assert got.keys() == set(range(1, len(pages) + 1))


def test_a_row_that_spans_a_page_read_now_is_not_kept(tmp_path):
    """Keeping it would leave two versions of that page; one whose pages are all unread or empty stays."""
    book(tmp_path, text("Opening"), scan, scan)
    ingest(tmp_path, {2: said_by_ocr(2)})
    with open(tmp_path / "data" / "pdf_chunks.jsonl", "a", encoding="utf-8") as f:
        for i, a, b in (("w1", 1, 2), ("w2", 2, 3), ("w3", None, None)):
            f.write(json.dumps({"doc_id": i, "text": i, "metadata": {
                "source_file": "Books\\scan.pdf", "page_start": a, "page_end": b}}) + "\n")
    ingest(tmp_path)
    ids = {json.loads(x)["doc_id"] for x in (tmp_path / "data" / "pdf_chunks.jsonl").read_text(
        encoding="utf-8").splitlines()}
    assert "w2" in ids and not {"w1", "w3"} & ids


def test_pages_left_out_by_a_page_filter_are_not_kept(tmp_path):
    """--pages drops front matter and index on purpose; only what it asked for can be unread."""
    book(tmp_path, text("Opening"), scan, scan, scan)
    ingest(tmp_path, {p: said_by_ocr(p) for p in (2, 3, 4)})
    ingest(tmp_path, {}, page_spec="1-2,4")
    assert pages_kept(tmp_path) == {1: False, 2: True, 4: True}


def test_a_cut_off_pdf_that_mupdf_repairs_keeps_the_pages_it_lost(tmp_path):
    """A download or a sync that stopped half way: it opens, and its lost pages read as empty."""
    pdf = book(tmp_path, text("Opening"), scan, scan, text("Closing"))
    ingest(tmp_path, {2: said_by_ocr(2), 3: said_by_ocr(3)})
    assert rows(tmp_path).keys() == {1, 2, 3, 4}
    whole = pdf.read_bytes()
    pdf.write_bytes(whole[:len(whole) // 2])
    with pymupdf.open(pdf) as doc:
        assert doc.is_repaired and len(doc[0].get_text()) > 200
    ingest(tmp_path, {})
    assert pages_kept(tmp_path) == {1: False, 2: True, 3: True, 4: True}
    ingest(tmp_path, {}, page_spec="1-3")
    assert pages_kept(tmp_path) == {1: False, 2: True, 3: True}


def test_a_damaged_old_line_stops_a_run_that_must_keep_pages(tmp_path):
    book(tmp_path, text("Opening"), scan)
    ingest(tmp_path, {2: said_by_ocr(2)})
    out = tmp_path / "data" / "pdf_chunks.jsonl"
    with open(out, "ab") as f:
        f.write(b'{"doc_id": "b2", "te')
    raw = out.read_bytes()
    with pytest.raises(ValueError, match="line 3 is damaged"):
        ingest(tmp_path)
    assert out.read_bytes() == raw


def test_a_run_that_can_read_every_page_changes_nothing_else(tmp_path, caplog):
    """No mark, no warning, and a document that is gone still leaves."""
    book(tmp_path, text("Opening"), scan)
    gone = book(tmp_path, text("Gone"), name="gone.pdf")
    ingest(tmp_path, {2: said_by_ocr(2)})
    gone.unlink()
    loader = ingest(tmp_path, {2: said_by_ocr(2)})
    assert pages_kept(tmp_path) == {1: False, 2: False} and loader.unread == {}
    assert "could NOT read" not in caplog.text
