"""PDF scout: resolve a chapter / page range, cut it into sections and size-capped units.

No LLM, no network. Every failure raises ScoutError with the fix in the message.
Page numbers are 1-based PDF pages everywhere (`doc[i]` is page `i + 1`).
"""
import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import fitz

from .config import KMConfig

CAPTION_RE = re.compile(r"^(Figure|Fig\.|Table)\s*\d+[-.:]?\d*")
_PREFIX_RE = re.compile(r"^(chapter\s+\d+|\d+)[.:)]?\s+")
_LETTERS_RE = re.compile(r"[^\W\d_]{2}")
_HEADING_MAX = 100     # longer lines are prose, not headings


class ScoutError(ValueError):
    pass


@dataclass
class Section:
    id: str
    title: str
    page_start: int
    page_end: int


@dataclass
class Heading:
    title: str
    page: int
    hub: bool = False      # a chapter heading the scout made a section of: its group is its own idea


@dataclass
class Unit:
    id: str
    section_id: str
    page_start: int
    page_end: int
    text: str
    chars: int


@dataclass
class Scout:
    pdf_path: Path
    vault_rel: str
    sha256: str
    book_title: str
    chapter_title: str
    page_start: int
    page_end: int
    pages: dict[int, str]
    sections: list[Section]
    units: list[Unit]
    captions: dict[int, list[str]]
    image_counts: dict[int, int]
    scanned_pages: list[int]
    toc_used: bool
    headings: list[Heading] = field(default_factory=list)
    article_aliases: dict[str, str] = field(default_factory=dict)   # "181" -> "18.1" (see _article_aliases)


def _collapse(s: str) -> str:
    return " ".join(s.split())


def _norm(title: str) -> str:
    """Lowercase, collapse whitespace, drop a leading 'Chapter N.' / 'N ' prefix."""
    return _PREFIX_RE.sub("", _collapse(title).lower())


def _read(doc, nums, kcfg: KMConfig):
    pages, captions, image_counts, scanned = {}, {}, {}, []
    for n in nums:
        page = doc[n - 1]
        text = page.get_text("text")
        pages[n] = text
        if len(text.strip()) < kcfg.scanned_threshold:
            scanned.append(n)
        caps = [ln.strip() for ln in text.splitlines() if CAPTION_RE.match(ln.strip())]
        if caps:
            captions[n] = caps
        image_counts[n] = len(page.get_images())   # embedded image references on the page
    return pages, captions, image_counts, scanned


def _headings(doc, nums, ratio: float) -> list[Heading]:
    """Lines set at least `ratio` times the body font size, which needs no outline. A line's size
    is its smallest span (a drop cap does not make a sentence a heading); consecutive heading lines
    of one size on one page are one wrapped heading; a line on 3+ pages is a running header."""
    lines, sizes = [], Counter()
    for n in nums:
        for block in doc[n - 1].get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if spans:
                    for s in spans:
                        sizes[round(s["size"], 1)] += len(s["text"])
                    lines.append((n, round(min(s["size"] for s in spans), 1),
                                  " ".join(s["text"].strip() for s in spans)))
    if not sizes:
        return []
    floor = sizes.most_common(1)[0][0] * ratio             # the body size: most characters are set in it
    pages_of = defaultdict(set)
    for n, _, t in lines:
        pages_of[t].add(n)
    out, prev = [], None
    for n, size, t in lines:
        hit = size >= floor and len(t) <= _HEADING_MAX and _LETTERS_RE.search(t) and len(pages_of[t]) < 3
        if hit and prev == (n, size):
            out[-1].title += " " + t
        elif hit:
            out.append(Heading(t, n))
        prev = (n, size) if hit else None
    return out


def _chapter_range(toc, chapter: str, n_pages: int):
    want = _norm(chapter)
    for i, (level, title, page) in enumerate(toc):
        if _norm(title) == want:
            end = n_pages
            for lvl2, _, p2 in toc[i + 1:]:
                if lvl2 <= level:
                    end = p2 - 1
                    break
            return i, level, _collapse(title), page, max(page, end)
    raise ScoutError(f"chapter {chapter!r} not found in the PDF outline; check the title or pass --pages A-B")


def _sections(toc, ch_i, ch_level, start, end, window_pages) -> list[Section]:
    subs = []
    for lvl, title, page in toc[ch_i + 1:]:
        if lvl <= ch_level or page > end:
            break
        if lvl == ch_level + 1:
            subs.append((_collapse(title), page))
    if subs:
        # first section absorbs any lead-in pages so the sections cover the whole range
        subs[0] = (subs[0][0], start)
        return [Section(f"sec-{i}", t, p, max(p, (subs[i][1] - 1) if i < len(subs) else end))
                for i, (t, p) in enumerate(subs, start=1)]
    wins = [(a, min(a + window_pages - 1, end)) for a in range(start, end + 1, window_pages)]
    return [Section(f"sec-{i}", f"Pages {a}-{b}", a, b) for i, (a, b) in enumerate(wins, start=1)]


def _units(sec: Section, pages: dict[int, str], cap: int, cut: tuple[int, int | None] = (0, None)) -> list[Unit]:
    """`cut` = (offset where the section starts on its first page, offset where it ends on its
    last page or None): a chapter that starts mid-page gets only its own part of that page."""
    out, cur = [], []

    def body(p: int) -> str:
        t = pages[p]
        a = cut[0] if p == sec.page_start else 0
        b = cut[1] if p == sec.page_end and cut[1] is not None else len(t)
        return t[a:b]

    def flush():
        if cur:
            text = "\n".join(body(p) for p in cur)
            out.append(Unit(f"{sec.id}-u{len(out) + 1}", sec.id, cur[0], cur[-1], text, len(text)))
            cur.clear()

    for p in range(sec.page_start, sec.page_end + 1):
        if cur and len("\n".join(body(q) for q in cur + [p])) > cap:
            flush()
        cur.append(p)
    flush()
    return out


def _structural(texts: dict[int, str], patterns) -> list[tuple[int, int, str, str]]:
    """Chapter-like headings in reading order: (page, offset of the heading line in that page's
    text, the heading line, its title). A heading is a whole line one of `patterns` matches
    ("CHAPTER 2"); its title is the capitalised lines right after it ("GENERAL PROVISIONS")."""
    rx = [re.compile(p) for p in patterns]
    out = []
    for n in sorted(texts):
        lines, off = texts[n].split("\n"), 0
        offs = []
        for ln in lines:
            offs.append(off)
            off += len(ln) + 1
        i = 0
        while i < len(lines):
            head = _collapse(lines[i])
            if not head or not any(r.fullmatch(head) for r in rx):
                i += 1
                continue
            rest, j = [], i + 1
            while j < len(lines) and len(rest) < 3:
                t = _collapse(lines[j])
                if t and not (t.isupper() and _LETTERS_RE.search(t) and len(t) <= _HEADING_MAX):
                    break
                if t:
                    rest.append(t)
                j += 1
            out.append((n, offs[i], head, " ".join(rest)))
            i = j
    return out


def _label(head: str, title: str) -> str:
    """'CHAPTER 2' + 'ORGANIZATIONAL-LEGAL TYPES OF BANKS,' -> 'Chapter 2. Organizational-legal types of banks'."""
    kw, _, num = head.partition(" ")
    out = f"{kw.capitalize()} {num.strip().rstrip('.:։')}"
    title = title.strip().rstrip(",;:")
    if title:
        if title.isupper():
            title = title.lower()
            title = title[0].upper() + title[1:]
        out += f". {title}"
    return out


def _chapter_sections(found, start: int, end: int) -> tuple[list[Section], dict[str, tuple[int, int | None]]]:
    """Sections from structural headings (the first absorbs any lead-in pages), with the page cuts."""
    secs, cuts = [], {}
    for i, (n, off, head, title) in enumerate(found, start=1):
        s_page, s_off = (start, 0) if i == 1 else (n, off)
        if i < len(found):
            e_page, e_off = found[i][0], found[i][1]
            if e_off == 0:                      # the next chapter opens its page: this one ends a page earlier
                e_page, e_off = e_page - 1, None
        else:
            e_page, e_off = end, None
        sid = f"sec-{i}"
        secs.append(Section(sid, _label(head, title), s_page, max(s_page, e_page)))
        cuts[sid] = (s_off, e_off)
    return secs, cuts


def scout(pdf: Path, kcfg: KMConfig, *, chapter: str | None = None,
          pages: tuple[int, int] | None = None) -> Scout:
    if (chapter is None) == (pages is None):
        raise ScoutError("pass exactly one of --chapter or --pages")
    pdf = Path(pdf)
    if not pdf.is_absolute():       # the contract (CLI and job kind): absolute, or relative to parser.vault_path
        pdf = kcfg.vault_root / pdf
    if not pdf.is_file():
        raise ScoutError(f"PDF not found: {pdf}")
    if pdf.suffix.casefold() != ".pdf":
        raise ScoutError(f"{pdf} is not a .pdf file; the map harness reads PDFs only")
    try:
        vault_rel = pdf.resolve().relative_to(kcfg.vault_root.resolve()).as_posix()
    except ValueError:
        raise ScoutError(f"{pdf} is outside the vault; set parser.vault_path in config.yaml to a folder that contains it")
    with fitz.open(pdf) as doc:
        n_pages = len(doc)
        raw = doc.get_toc()
        # An entry without a page (-1, often a part title) starts where the next one with a page does.
        toc, after = [], n_pages + 1
        for level, t, p in reversed(raw):
            after = p if p > 0 else after
            toc.insert(0, [level, t, after])
        if chapter is not None:
            if not toc:
                raise ScoutError("this PDF has no outline (table of contents); pass --pages A-B instead of --chapter")
            ch_i, ch_level, chapter_title, start, end = _chapter_range(toc, chapter, n_pages)
            if raw[ch_i][2] < 1:
                raise ScoutError(f"{chapter_title!r} has no page in the PDF outline; pass --pages A-B instead")
            sections = _sections(toc, ch_i, ch_level, start, end, kcfg.window_pages)
        else:
            start, end = pages
            if not 1 <= start <= end <= n_pages:
                raise ScoutError(f"--pages {start}-{end} is outside the PDF (1-{n_pages})")
            chapter_title = f"Pages {start}-{end}"
            sections = _sections([], 0, 0, start, end, kcfg.window_pages)
        texts, captions, image_counts, scanned = _read(doc, range(start, end + 1), kcfg)
        headings = _headings(doc, range(start, end + 1), kcfg.heading_min_ratio)
        cuts: dict[str, tuple[int, int | None]] = {}
        if chapter is None and kcfg.section_patterns:
            found = _structural(texts, kcfg.section_patterns)
            if len(found) >= 2:            # the document's own chapters, not page windows
                sections, cuts = _chapter_sections(found, start, end)
                chapters = {_norm(t or h) for _, _, h, t in found}
                seen = {_norm(h.title) for h in headings}
                headings = [Heading(h.title, h.page, _norm(h.title) in chapters) for h in headings]
                extra = [Heading(t or h, n, True) for n, _, h, t in found if _norm(t or h) not in seen]
                headings = sorted(headings + extra, key=lambda h: h.page)
        book_title = _collapse(doc.metadata.get("title") or "")[:60].strip() or pdf.stem
    if len(scanned) / len(texts) > kcfg.max_scanned_ratio:
        raise ScoutError(f"{len(scanned)} of {len(texts)} pages in {start}-{end} have no text layer; "
                         "OCR is needed first (scanned pages exceed knowledge_map.scout.max_scanned_ratio)")
    return Scout(
        pdf_path=pdf, vault_rel=vault_rel, sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        book_title=book_title, chapter_title=chapter_title, page_start=start, page_end=end,
        pages=texts, sections=sections,
        units=[u for s in sections for u in _units(s, texts, kcfg.max_unit_chars, cuts.get(s.id, (0, None)))],
        captions=captions, image_counts=image_counts, scanned_pages=scanned,
        toc_used=chapter is not None, headings=headings, article_aliases=_article_aliases(texts),
    )


_ARTICLE_HEAD_RE = re.compile(r"^\s*(?:Article|Հոդված)\s+(\d+)\s*\.", re.M)
_ARTICLE_REF_RE = re.compile(r"\b(Art(?:icle|\.)\s*)(\d+)\b")
_ARTICLE_GAP = 5       # a later article heading at most this far on is a real one (void articles leave gaps)


def _article_aliases(texts: dict[int, str]) -> dict[str, str]:
    """Article numbers whose superscript the text layer dropped: after "Article 18." a heading
    "Article 181." that is not the next article is 18¹, written "18.1". Read from the order of the
    line-start article headings, so a cross-reference ("Article 9." after Article 21) is ignored.
    An alias must also exceed every other article number in the text: a line-start "Article 21."
    after Article 2 is a reference to the real Article 21, and a missed alias is the safe mistake."""
    aliases, last, seen = {}, None, []
    for n in sorted(texts):
        for s in _ARTICLE_HEAD_RE.findall(texts[n]):
            seen.append(s)
            v = int(s)
            if last is None or last < v <= last + _ARTICLE_GAP:
                last = v
            elif s.startswith(str(last)) and len(s) > len(str(last)) and s[len(str(last))] != "0":
                aliases[s] = f"{last}.{s[len(str(last)):]}"
    top = max((int(s) for s in seen if s not in aliases), default=0)
    return {s: a for s, a in aliases.items() if int(s) > top}


def article_count(text: str) -> int:
    """Line-start article headings (\"Article 45.\") in `text`: a statute's own count of rules."""
    return len(_ARTICLE_HEAD_RE.findall(text))


def alias_articles(text: str, aliases: dict[str, str]) -> str:
    """`text` with every "Art. 181" / "Article 181" written as its alias ("Art. 18.1")."""
    if not aliases:
        return text
    return _ARTICLE_REF_RE.sub(lambda m: m.group(1) + aliases.get(m.group(2), m.group(2)), text)


def unit_for(units: list[Unit], heading: Heading) -> Unit:
    """The unit a heading's text sits in: of the units covering its page, the one whose text holds
    the heading (two chapters can share a page), else the first by page."""
    on_page = [u for u in units if u.page_start <= heading.page <= u.page_end]
    want = _collapse(heading.title).casefold()
    return next((u for u in on_page if want in _collapse(u.text).casefold()), on_page[0])


def inventory(folder: Path, kcfg: KMConfig) -> list[dict]:
    """Per-PDF counts for choosing what to map. Counts only; no LLM."""
    folder = Path(folder)
    rows = []
    for pdf in sorted(folder.rglob("*.pdf")):
        with fitz.open(pdf) as doc:
            texts, captions, image_counts, scanned = _read(doc, range(1, len(doc) + 1), kcfg)
            rows.append({
                "file": pdf.relative_to(folder).as_posix(),
                "pages": len(doc),
                "text_pages": len(texts) - len(scanned),
                "scanned_pages": len(scanned),
                "toc_chapters": sum(1 for e in doc.get_toc() if e[0] == 1),
                "captions": sum(len(c) for c in captions.values()),
                "images": sum(image_counts.values()),
            })
    return rows
