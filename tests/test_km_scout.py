import dataclasses
from pathlib import Path

import fitz
import pytest

from src.knowledge_map.config import KMConfig
from src.knowledge_map.scout import Heading, alias_articles, article_count, unit_for, ScoutError, inventory, scout

BODY = "Body text of the page. " * 5   # > scanned_threshold chars


def kcfg(vault: Path, **over) -> KMConfig:
    base = KMConfig(
        staging_dir=vault.parent / "staging", vault_root=vault, min_grounded_ratio=0.9,
        max_span_pages=2, node_cap=40, fanout_max=8, quote_words=(6, 12),
        max_wall_minutes=10, max_llm_calls=50, retries=1, verify_batch=5,
        max_unit_chars=10_000, window_pages=3, max_scanned_ratio=0.3, scanned_threshold=50,
        heading_min_ratio=1.15, min_section_chars=400, chars_per_node=2000,
        rate_limit_sleep_s=0.0, request_timeout_s=60.0, generated_markers=("(generated)",), roles={})
    return dataclasses.replace(base, **over)


def make_pdf(path: Path, pages: list[str], toc=None, title=None, images: dict[int, int] | None = None) -> Path:
    doc = fitz.open()
    for i, text in enumerate(pages, start=1):
        page = doc.new_page()
        if text:
            y = 72
            for line in text.split("\n"):
                page.insert_text((72, y), line)
                y += 14
        for n in range((images or {}).get(i, 0)):
            pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 8 + n, 8))   # distinct sizes -> distinct images
            pix.clear_with(200)
            page.insert_image(fitz.Rect(100, 400 + 60 * n, 150, 450 + 60 * n), pixmap=pix)
    if toc:
        doc.set_toc(toc)
    if title:
        doc.set_metadata({"title": title})
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def vault(tmp_path):
    v = tmp_path / "vault"
    v.mkdir()
    return v


def book(vault):
    toc = [[1, "1. Intro", 1], [2, "Why", 1], [1, "3. Data Models", 3], [2, "Relational", 3], [2, "Graph", 5],
           [1, "4. Storage", 7]]
    return make_pdf(vault / "ddia.pdf", [f"page {i} {BODY}" for i in range(1, 9)], toc=toc)


def test_chapter_range_from_toc(vault):
    s = scout(book(vault), kcfg(vault), chapter="3. Data Models")
    assert (s.page_start, s.page_end) == (3, 6)
    assert sorted(s.pages) == [3, 4, 5, 6]
    assert s.chapter_title == "3. Data Models"
    assert s.toc_used and s.vault_rel == "ddia.pdf" and len(s.sha256) == 64
    assert "page 3" in s.pages[3]


def test_last_chapter_runs_to_last_page(vault):
    assert scout(book(vault), kcfg(vault), chapter="Storage").page_end == 8


def test_chapter_prefix_ignored(vault):
    assert scout(book(vault), kcfg(vault), chapter="Data Models").page_start == 3
    assert scout(book(vault), kcfg(vault), chapter="  chapter 3.  DATA   models ").page_start == 3


def test_chapter_not_found(vault):
    with pytest.raises(ScoutError, match="Nope"):
        scout(book(vault), kcfg(vault), chapter="Nope")


def test_sections_one_level_below(vault):
    s = scout(book(vault), kcfg(vault), chapter="Data Models")
    assert [(x.id, x.title, x.page_start, x.page_end) for x in s.sections] == [
        ("sec-1", "Relational", 3, 4), ("sec-2", "Graph", 5, 6)]


def test_no_toc_windows(vault):
    pdf = make_pdf(vault / "plain.pdf", [f"p{i} {BODY}" for i in range(1, 8)])
    s = scout(pdf, kcfg(vault), pages=(2, 7))
    assert not s.toc_used
    assert [(x.title, x.page_start, x.page_end) for x in s.sections] == [
        ("Pages 2-4", 2, 4), ("Pages 5-7", 5, 7)]
    assert s.chapter_title == "Pages 2-7" and (s.page_start, s.page_end) == (2, 7)
    assert s.book_title == "plain"


def test_no_toc_chapter_errors(vault):
    pdf = make_pdf(vault / "plain.pdf", [BODY] * 3)
    with pytest.raises(ScoutError, match="--pages"):
        scout(pdf, kcfg(vault), chapter="Anything")


def test_unit_split_under_cap(vault):
    pdf = make_pdf(vault / "u.pdf", [f"p{i} {BODY}" for i in range(1, 5)])
    one = len(scout(pdf, kcfg(vault), pages=(1, 1)).pages[1])
    s = scout(pdf, kcfg(vault, window_pages=4, max_unit_chars=2 * one + 5), pages=(1, 4))
    assert [(u.id, u.section_id, u.page_start, u.page_end) for u in s.units] == [
        ("sec-1-u1", "sec-1", 1, 2), ("sec-1-u2", "sec-1", 3, 4)]
    assert all(u.chars == len(u.text) <= 2 * one + 5 for u in s.units)
    # a single page over the cap is its own unit
    s = scout(pdf, kcfg(vault, window_pages=4, max_unit_chars=10), pages=(1, 4))
    assert [(u.page_start, u.page_end) for u in s.units] == [(1, 1), (2, 2), (3, 3), (4, 4)]


def test_captions_and_images(vault):
    pdf = make_pdf(vault / "c.pdf", [f"Figure 2-1. A thing\n{BODY}\nTable 3: Rows\nFig. 4 small\nnot a Figure 9 caption", BODY],
                   images={1: 2})
    s = scout(pdf, kcfg(vault), pages=(1, 2))
    assert s.captions[1] == ["Figure 2-1. A thing", "Table 3: Rows", "Fig. 4 small"]
    assert 2 not in s.captions
    assert s.image_counts == {1: 2, 2: 0}


def test_headings_from_font_size(vault):
    """No outline needed: large lines are headings, a wrapped one is joined, a large line on
    three pages is a running header, and a glyph-only line is not a heading."""
    doc = fitz.open()
    for i, head in enumerate([["Data Models and", "Query Languages"], ["Graph Models"], []], start=1):
        page = doc.new_page()
        page.insert_text((72, 40), "Running Head", fontsize=16)
        y = 80
        for line in head:
            page.insert_text((72, y), line, fontsize=20)
            y += 24
        if i == 2:
            page.insert_text((72, y), "**", fontsize=20)
            y += 24
        for _ in range(6):
            page.insert_text((72, y), BODY[:80])
            y += 14
    doc.save(vault / "h.pdf")
    doc.close()
    s = scout(vault / "h.pdf", kcfg(vault), pages=(1, 3))
    assert [(h.title, h.page) for h in s.headings] == [("Data Models and Query Languages", 1), ("Graph Models", 2)]


def test_scanned_ratio_errors(vault):
    pdf = make_pdf(vault / "s.pdf", [BODY, "", "", BODY])
    assert scout(pdf, kcfg(vault, max_scanned_ratio=0.5), pages=(1, 4)).scanned_pages == [2, 3]
    with pytest.raises(ScoutError, match="OCR"):
        scout(pdf, kcfg(vault, max_scanned_ratio=0.3), pages=(1, 4))


def test_pdf_outside_vault(vault, tmp_path):
    pdf = make_pdf(tmp_path / "elsewhere.pdf", [BODY])
    with pytest.raises(ScoutError, match="parser.vault_path"):
        scout(pdf, kcfg(vault), pages=(1, 1))


def test_relative_pdf_resolves_against_the_vault(vault):
    """I3: a non-absolute path is vault-relative (what the documents API hands an agent)."""
    (vault / "Books").mkdir()
    make_pdf(vault / "Books" / "b.pdf", [BODY])
    s = scout(Path("Books/b.pdf"), kcfg(vault), pages=(1, 1))
    assert s.vault_rel == "Books/b.pdf" and s.pdf_path == vault / "Books" / "b.pdf"


def test_missing_or_non_pdf_file(vault):
    """M2: a ScoutError (CLI: ERROR, exit 2), not a fitz traceback or a map that routes nothing."""
    with pytest.raises(ScoutError, match="PDF not found"):
        scout(vault / "nope.pdf", kcfg(vault), pages=(1, 1))
    with pytest.raises(ScoutError, match="PDF not found"):
        scout(Path("nope.pdf"), kcfg(vault), pages=(1, 1))
    (vault / "notes.txt").write_text(BODY, encoding="utf-8")
    with pytest.raises(ScoutError, match="not a .pdf file"):
        scout(vault / "notes.txt", kcfg(vault), pages=(1, 1))
    upper = make_pdf(vault / "UP.PDF", [BODY])            # the suffix check is case-folded
    assert scout(upper, kcfg(vault), pages=(1, 1)).page_end == 1


def test_pages_and_chapter_exclusive(vault):
    pdf = book(vault)
    with pytest.raises(ScoutError, match="exactly one"):
        scout(pdf, kcfg(vault))
    with pytest.raises(ScoutError, match="exactly one"):
        scout(pdf, kcfg(vault), chapter="Storage", pages=(1, 2))


def test_pages_out_of_range(vault):
    with pytest.raises(ScoutError, match="pages"):
        scout(book(vault), kcfg(vault), pages=(5, 99))


def test_book_title_from_metadata(vault):
    pdf = make_pdf(vault / "m.pdf", [BODY], title="  A   Very\nLong " + "x" * 80)
    t = scout(pdf, kcfg(vault), pages=(1, 1)).book_title
    assert t.startswith("A Very Long x") and len(t) <= 60


def test_inventory_counts(vault):
    book(vault)
    sub = vault / "sub"
    sub.mkdir()
    make_pdf(sub / "scan.pdf", [BODY, "", f"Figure 1. x\n{BODY}"], images={2: 1})
    (vault / "notes.txt").write_text("ignored")
    inv = inventory(vault, kcfg(vault))
    assert [r["file"] for r in inv] == ["ddia.pdf", "sub/scan.pdf"]
    assert inv[0] == {"file": "ddia.pdf", "pages": 8, "text_pages": 8, "scanned_pages": 0,
                      "toc_chapters": 3, "captions": 0, "images": 0}
    assert inv[1] == {"file": "sub/scan.pdf", "pages": 3, "text_pages": 2, "scanned_pages": 1,
                      "toc_chapters": 0, "captions": 1, "images": 1}


# --- page-range mode: sections follow the document's own chapter headings ------------------

def law(vault):
    """A statute-like PDF with no outline: CHAPTER lines at body size, titles in capitals, and a
    chapter that starts mid-page."""
    pages = [
        f"REPUBLIC OF ARMENIA\nLAW\nON BANKS\n{BODY}",
        f"CHAPTER  I.\nGENERAL PROVISIONS\nArticle 1. Subject\n{BODY}",
        f"Article 2. Scope\n{BODY}\nCHAPTER 2\nORGANIZATIONAL-LEGAL TYPES OF BANKS,\nSTRUCTURE AND MANAGEMENT\n"
        f"Article 12. Types\n{BODY}",
        f"Article 13. Participants\n{BODY}",
        f"In Chapter 2 of this Law the participants are defined at length and in detail. {BODY}\n"
        f"CHAPTER 3\nLICENSING\nArticle 23. Custom License\n{BODY}",
    ]
    return make_pdf(vault / "law.pdf", pages)


def test_pages_mode_cuts_sections_at_chapter_headings(vault):
    s = scout(law(vault), kcfg(vault), pages=(1, 5))
    assert [(x.title, x.page_start, x.page_end) for x in s.sections] == [
        ("Chapter I. General provisions", 1, 3),
        ("Chapter 2. Organizational-legal types of banks, structure and management", 3, 5),
        ("Chapter 3. Licensing", 5, 5)]
    by_sec = {}
    for u in s.units:
        by_sec.setdefault(u.section_id, "")
        by_sec[u.section_id] += u.text
    # a mid-page chapter start splits the page: each section's units hold only its own text
    assert "Article 2. Scope" in by_sec["sec-1"] and "Article 12" not in by_sec["sec-1"]
    assert "Article 12. Types" in by_sec["sec-2"] and "Article 2. Scope" not in by_sec["sec-2"]
    assert "Article 23" in by_sec["sec-3"] and "Article 23" not in by_sec["sec-2"]
    assert "REPUBLIC OF ARMENIA" in by_sec["sec-1"]          # lead-in pages join the first chapter
    # the chapter headings are coverage headings too (their descriptive part)
    titles = [h.title for h in s.headings]
    assert "GENERAL PROVISIONS" in titles and "LICENSING" in titles
    assert {h.title for h in s.headings if h.hub} >= {"GENERAL PROVISIONS", "LICENSING"}   # each is its group's own idea


def test_pages_mode_keeps_page_windows_without_two_chapter_headings(vault):
    pdf = make_pdf(vault / "plain.pdf", [f"page {i} {BODY}" for i in range(1, 7)] + [f"CHAPTER 9\n{BODY}"])
    s = scout(pdf, kcfg(vault), pages=(1, 7))
    assert [x.title for x in s.sections] == ["Pages 1-3", "Pages 4-6", "Pages 7-7"]


def test_section_patterns_come_from_config(vault):
    s = scout(law(vault), kcfg(vault, section_patterns=()), pages=(1, 5))
    assert s.sections[0].title == "Pages 1-3"


def test_flattened_superscript_article_numbers_become_aliases(vault):
    """A text layer that drops superscripts prints Article 18¹ as "Article 181"; the order of the
    article headings tells such numbers from real ones."""
    pdf = make_pdf(vault / "sup.pdf", [
        f"Article 18. Limits\n{BODY}\nArticle 181. Consent\n{BODY}",
        f"Article 19. Next\n{BODY}\nArticle 21. Bodies\n{BODY}\nArticle 211. Meeting\n{BODY}",
        f"Article 2110. Director\n{BODY}\nArticle 9. of this Law is cited here\n{BODY}\nArticle 22. Managers\n{BODY}"])
    s = scout(pdf, kcfg(vault), pages=(1, 3))
    assert s.article_aliases == {"181": "18.1", "211": "21.1", "2110": "21.10"}
    assert alias_articles("Art. 181. Consent; see Article 2110 and Article 18", s.article_aliases) == \
        "Art. 18.1. Consent; see Article 21.10 and Article 18"


def test_a_heading_on_a_shared_page_belongs_to_the_unit_that_holds_it(vault):
    s = scout(law(vault), kcfg(vault), pages=(1, 5))
    h = next(h for h in s.headings if h.title.startswith("ORGANIZATIONAL"))
    assert h.page == 3 and unit_for(s.units, h).section_id == "sec-2"      # page 3 is shared with sec-1
    assert unit_for(s.units, Heading("Nowhere to be found", 4)).section_id == "sec-2"   # no text match: by page


def test_a_cross_reference_is_never_an_alias(vault):
    """"Article 21." opening a line right after Article 2 is a reference to a real Article 21."""
    pdf = make_pdf(vault / "xref.pdf", [
        f"Article 2. Scope\n{BODY}\nArticle 21. of this Law applies\n{BODY}",
        f"Article 3. Terms\n{BODY}\nArticle 21. Bodies\n{BODY}\nArticle 22. Managers\n{BODY}"])
    assert scout(pdf, kcfg(vault), pages=(1, 2)).article_aliases == {}


def test_article_count_counts_line_start_article_headings():
    text = "Article 44. List\ntext Article 45 in a sentence\nArticle 45. Capital\n  Article 451. Note\n"
    assert article_count(text) == 3
    assert article_count("no articles here") == 0


def test_a_bookmark_without_a_page_does_not_cut_the_chapter_short(vault):
    toc = [[1, "Part I", 1], [2, "1 Intro", 1], [2, "2 Data", 3], [1, "Part II", -1], [2, "3 Storage", 6],
           [3, "Rows", -1], [3, "Pages", 7], [1, "Back cover", -1]]
    pdf = make_pdf(vault / "parts.pdf", [f"page {i} {BODY}" for i in range(1, 9)], toc=toc)
    s = scout(pdf, kcfg(vault), chapter="2 Data")
    assert (s.page_start, s.page_end) == (3, 5)
    s = scout(pdf, kcfg(vault), chapter="3 Storage")            # nothing with a page follows: to the last page
    assert (s.page_start, s.page_end) == (6, 8)
    assert [(x.title, x.page_start, x.page_end) for x in s.sections] == [("Rows", 6, 6), ("Pages", 7, 8)]
    with pytest.raises(ScoutError, match="--pages"):
        scout(pdf, kcfg(vault), chapter="Part II")              # the chosen entry itself has no page
