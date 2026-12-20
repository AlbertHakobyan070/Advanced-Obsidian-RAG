"""0.38 source fixes: web-import block pages, empty course property, built-in
heading names only under the built-in taxonomy."""
import sys
import types
from types import SimpleNamespace

import pytest

from src.ingestion import web_import
from src.ingestion import obsidian_parser as P

BODY = "A sentence about the subject that is long enough to be kept by the minimum size. " * 5


@pytest.fixture
def maps():
    saved = (dict(P.FOLDER_COURSE_MAP), dict(P.DOMAIN_MAP), dict(P.COURSE_MAP),
             list(P.COURSE_KEYWORDS), P._DETECT_FROM_PATH, P._BUILTIN_HEADINGS)
    yield P
    P.FOLDER_COURSE_MAP.clear(); P.FOLDER_COURSE_MAP.update(saved[0])
    P.DOMAIN_MAP.clear(); P.DOMAIN_MAP.update(saved[1])
    P.COURSE_MAP.clear(); P.COURSE_MAP.update(saved[2])
    del P.COURSE_KEYWORDS[:]; P.COURSE_KEYWORDS.extend(saved[3])
    P._DETECT_FROM_PATH, P._BUILTIN_HEADINGS = saved[4], saved[5]


@pytest.mark.parametrize("backend", ["crawl4ai", "scrapling"])
def test_blocked_or_error_page_is_not_returned_as_the_page(monkeypatch, backend):
    class Crawler:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def arun(self, url):
            return SimpleNamespace(success=False, error_message="Blocked by anti-bot protection", status_code=403,
                                   markdown="Checking your browser", html="<p>x</p>", redirected_url=url)

    crawl4ai, scrapling, fetchers = (types.ModuleType(n) for n in ("crawl4ai", "scrapling", "scrapling.fetchers"))
    crawl4ai.AsyncWebCrawler = Crawler
    fetchers.Fetcher = SimpleNamespace(get=lambda url: SimpleNamespace(
        status=404, html_content="<h1>Not Found</h1>", url=url))
    for name, mod in (("crawl4ai", crawl4ai), ("scrapling", scrapling), ("scrapling.fetchers", fetchers)):
        monkeypatch.setitem(sys.modules, name, mod)
    with pytest.raises(ValueError) as e:                  # not RuntimeError: auto reads that as "not installed"
        web_import.fetch_one("https://site.example/page", backend)
    assert not isinstance(e.value, RuntimeError)


def test_status_less_stand_in_still_passes(monkeypatch):
    fetchers = types.ModuleType("scrapling.fetchers")
    fetchers.Fetcher = SimpleNamespace(get=lambda url: SimpleNamespace(html_content="<p>ok</p>", url=url))
    monkeypatch.setitem(sys.modules, "scrapling", types.ModuleType("scrapling"))
    monkeypatch.setitem(sys.modules, "scrapling.fetchers", fetchers)
    assert web_import.fetch_one("https://site.example/p", "scrapling")[0] == b"<p>ok</p>"


def test_empty_course_property_is_no_course(tmp_path):
    (tmp_path / "n.md").write_text("---\ncourse:\n---\n# Topic\n" + BODY, encoding="utf-8")
    (doc,) = P.ObsidianParser(str(tmp_path)).parse_all(verbose=False)
    assert doc.metadata.get("course_name", "unknown") == "unknown"
    assert "Course: None" not in doc.text
    assert "frontmatter_course" not in doc.metadata


def test_empty_property_falls_back_to_the_folder(tmp_path):
    (tmp_path / "Trust").mkdir()
    (tmp_path / "Trust" / "n.md").write_text("---\ncourse:\n---\n# Topic\n" + BODY, encoding="utf-8")
    (doc,) = P.ObsidianParser(str(tmp_path)).parse_all(verbose=False)
    assert doc.metadata["course_name"] == "Trust"          # what the folder alone gives


def test_filled_property_unchanged(tmp_path):
    (tmp_path / "n.md").write_text("---\ncourse: Machine Learning\n---\n# Topic\n" + BODY, encoding="utf-8")
    (doc,) = P.ObsidianParser(str(tmp_path)).parse_all(verbose=False)
    assert doc.metadata["frontmatter_course"] == "Machine Learning"
    assert "Machine Learning" in doc.text.split("\n")[0] + doc.metadata.get("course_name", "")


def _vault(root):
    (root / "Trust").mkdir()
    (root / "Trust" / "deed.md").write_text("# Deed\n" + BODY, encoding="utf-8")
    (root / "Journal").mkdir()
    (root / "Journal" / "2024-01-05.md").write_text(
        "# Day\n## Plan for the merger\n" + BODY + "\n## Notes\n" + BODY, encoding="utf-8")
    return root


def _dump(root):
    docs = P.ObsidianParser(str(root)).parse_all(verbose=False)
    return sorted((d.doc_id, d.text, d.metadata.get("course_name")) for d in docs)


def test_detection_off_labels_nothing_and_skips_nothing(tmp_path, maps):
    root = _vault(tmp_path)
    P.configure_taxonomy(SimpleNamespace(get=lambda k, d=None: False if k == "taxonomy.detect_from_path" else None))
    dump = _dump(root)
    assert {c for _, _, c in dump} <= {"unknown", None}
    assert any("merger" in t for _, t, _ in dump)           # the section is not dropped


def test_own_taxonomy_drops_builtin_heading_names(maps):
    P.configure_taxonomy(SimpleNamespace(get=lambda k, d=None: {"taxonomy.folder_map": {"x": "X"}}.get(k, d)))
    assert P.detect_course_from_heading("Plan for the merger") is None
    assert P.detect_course_from_heading("Machine Learning") is None


def test_own_taxonomy_still_reads_its_course_codes(tmp_path, maps):
    P.configure_taxonomy(SimpleNamespace(
        get=lambda k, d=None: {"taxonomy.code_map": {"CS 101": "Foundations"}}.get(k, d)))
    (tmp_path / "CS 101").mkdir()
    (tmp_path / "CS 101" / "n.md").write_text("# Topic\n" + BODY, encoding="utf-8")
    (doc,) = P.ObsidianParser(str(tmp_path)).parse_all(verbose=False)
    assert doc.metadata["course_name"] == "Foundations"


def test_default_install_is_unchanged(tmp_path, maps):
    """Built-in names on, no own taxonomy: headers (so ids) are what 0.37 produced.
    Checked once against a 0.37 checkout: the full (doc_id, text, course metadata) dump was byte-identical."""
    (tmp_path / "Natural Language Processing").mkdir()
    (tmp_path / "Natural Language Processing" / "a.md").write_text(
        "---\ncourse: Machine Learning\n---\n# T\n" + BODY, encoding="utf-8")
    (tmp_path / "Natural Language Processing" / "b.md").write_text("# T\n" + BODY, encoding="utf-8")
    P.configure_taxonomy(SimpleNamespace(get=lambda k, d=None: d))
    assert P.detect_course_from_heading("Plan for the merger") == "__SKIP__"
    assert P.detect_course_from_heading("CS 251 notes") == "CS 251"
    docs = {d.metadata["source_file"].replace("\\", "/").split("/")[-1]: d
            for d in P.ObsidianParser(str(tmp_path)).parse_all(verbose=False)}
    assert docs["a.md"].metadata["course_name"] == "Machine Learning"       # filled property wins
    assert docs["b.md"].metadata["course_name"] == "Natural Language Processing"
    assert docs["a.md"].text.startswith("[Course: Machine Learning |")
