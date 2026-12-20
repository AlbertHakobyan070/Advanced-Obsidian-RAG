"""
web_import.py — Online-source fetcher + any-file→markdown converter.

Two lanes, both writing .md files into the inbox's `_converted/` staging
subfolder (they do NOT index anything — promote the outputs to the inbox and
run the normal ingest lane):

  fetch_urls()     pull web pages (requests | crawl4ai | scrapling | crawlee
                   backends, "auto" = best installed of crawl4ai > scrapling >
                   requests; crawlee is opt-in by name) and convert the HTML
                   to markdown via markitdown.
  convert_files()  convert already-uploaded inbox files (pdf/docx/pptx/xlsx/
                   html/…) to markdown via markitdown; optional Tesseract OCR
                   for selected PDF pages when the text layer is missing.

Design rules honored:
  * Optional backends fail READABLE: naming a backend that isn't installed
    raises with the pip command to fix it; "auto" quietly falls back down the
    chain and plain requests is always available.
  * Nothing here touches the indexes — output is staged .md only.
"""
from __future__ import annotations

import ipaddress
import re
import socket
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from src.utils.logger import get_logger

log = get_logger(__name__)

FETCH_BACKENDS = ("auto", "requests", "crawl4ai", "scrapling", "crawlee")

_SAFE_NAME = re.compile(r"[^\w.\- ()\[\]]")

# staged web pages and converted files are sources, not the author's notes: the answer contract cites them as source (design 1.1 step 5)
_SOURCE_FRONTMATTER = "---\nprovenance: source\n---\n"


def _slug_for(url: str) -> str:
    tail = re.sub(r"[?#].*$", "", url).rstrip("/").rsplit("/", 1)[-1] or "page"
    host = re.sub(r"^https?://(www\.)?", "", url).split("/", 1)[0]
    name = f"{host}__{tail}"[:120]
    return _SAFE_NAME.sub("_", name)


def _unique(dest_dir: Path, stem: str, suffix: str) -> Path:
    p = dest_dir / f"{stem}{suffix}"
    i = 1
    while p.exists():
        p = dest_dir / f"{stem} ({i}){suffix}"
        i += 1
    return p


def _markitdown():
    try:
        from markitdown import MarkItDown
    except ImportError as e:
        raise RuntimeError(
            "markitdown is not installed in this venv — "
            "pip install \"markitdown[pdf,docx,pptx,xlsx]\"") from e
    return MarkItDown(enable_plugins=False)


# ---------------------------------------------------------------- fetching

def _non_public(addr: str) -> str | None:
    """The kind of non-public address `addr` is, or None for a public one. An IPv4-mapped IPv6
    address (::ffff:127.0.0.1) is judged as the IPv4 address it carries. The kinds go in the order
    an error names them (169.254.169.254 is private as well as link-local; link-local says more);
    non-global is what the others miss: 100.64.0.0/10, the shared space of carrier-grade NAT and
    of Tailscale (the PC<->Mac tailnet), is neither private nor global to ipaddress."""
    ip = ipaddress.ip_address(addr)
    ip = getattr(ip, "ipv4_mapped", None) or ip
    for kind, hit in (("loopback", ip.is_loopback), ("unspecified", ip.is_unspecified),
                      ("link-local", ip.is_link_local), ("multicast", ip.is_multicast),
                      ("reserved", ip.is_reserved), ("private", ip.is_private),
                      ("non-global", not ip.is_global)):
        if hit:
            return kind
    return None


def _resolved(host: str | None, seen: dict[str, list[str]]) -> list[str]:
    """Every address getaddrinfo gives `host`, IPv4 and IPv6 (requests may connect to any of
    them). Resolved once per fetch, so the host a hop's check judged public is the same host when
    it is the next hop's origin. Raises OSError when there is no address to judge."""
    if host not in seen:
        if not host:
            raise OSError("the URL names no host")
        seen[host] = sorted({info[4][0] for info in socket.getaddrinfo(host, None)})
    if not seen[host]:
        raise OSError("getaddrinfo gave no address")
    return seen[host]


def _refuse_crossing(refused: str, origin: str | None, host: str | None,
                     seen: dict[str, list[str]]) -> None:
    """Raise ValueError, led by `refused` (which names the hop), when a page on a public host
    redirects to a host with any non-public address. A page whose host has no public address is
    on the user's own network: its redirects are theirs to follow, as the first URL may point at
    their own machine on purpose. Once a hop reaches a public host, though, that host writes the
    next Location, so a local start does not let it lead back inside. A host that does not
    resolve is refused, never waved through: requests resolves it again when it connects."""
    try:
        if all(_non_public(a) for a in _resolved(origin, seen)):
            return
    except (OSError, UnicodeError) as e:
        raise ValueError(f"{refused}: {origin} does not resolve ({e}), so the hop cannot "
                         f"be checked") from e
    try:
        addrs = _resolved(host, seen)
    except (OSError, UnicodeError) as e:
        raise ValueError(f"{refused}: {host} does not resolve ({e}), so it cannot be checked "
                         f"for a non-public address") from e
    for a in addrs:
        kind = _non_public(a)
        if kind:
            where = host if a == host else f"{host} ({a})"
            raise ValueError(f"{refused}: {where} is a {kind} address, and a public page may not "
                             f"redirect a fetch into a non-public one (only the URL you give may "
                             f"be local)")


class _RedirectRefused(ValueError):
    """A fetch ended on a non-public host after starting on a public one. Its own type so the
    "auto" chain re-raises it instead of trying the next backend."""


def _refuse_final_url(requested: str, final: str | None, backend: str) -> None:
    """The browser/crawler backends follow redirects themselves, where _fetch_requests walks
    them hop by hop, so they are judged on the URL they report having ended at: a public page
    that 302s to http://127.0.0.1:8052/... or 169.254.169.254 must not be staged. The rule is
    _refuse_crossing's (a public start, a non-public end; an unresolvable end is refused; the
    user's own local URL may stay local). Only the final URL is visible here, not each hop, so
    this catches where the page ended up, which is what gets imported."""
    if not final:
        return
    origin, host = urlsplit(requested).hostname, urlsplit(final).hostname
    if host is not None and host == origin:
        return
    try:
        _refuse_crossing(f"refused the {backend} fetch of {requested}, which ended at {final}",
                         origin, host, {})
    except ValueError as e:
        raise _RedirectRefused(str(e)) from e


def _fetch_requests(url: str) -> tuple[bytes, str]:
    import requests
    # Redirects are followed here, one hop at a time, never by requests itself: requests followed
    # a public page's 302 to http://127.0.0.1:8051/history, or to the cloud metadata address
    # 169.254.169.254 in the Docker/k8s deploys, and the answer was staged in _converted like any
    # page. Each hop is checked before it is requested (its scheme, then where its host
    # resolves) and refused as a ValueError that names it; fetch_urls reports that as the URL's
    # error line. One Session for the whole chain, so a cookie set on a 302 still rides along to
    # the next hop as before, and requests' own bound (Session.max_redirects, 30) stays the
    # bound, with the TooManyRedirects it raised.
    headers = {"User-Agent": "Mozilla/5.0 (personal-rag importer)"}
    seen: dict[str, list[str]] = {}
    with requests.Session() as s:
        r = s.get(url, timeout=45, headers=headers, allow_redirects=False)
        hop = 0
        while location := s.get_redirect_target(r):     # requests' own Location decoding
            hop += 1
            nxt = urljoin(r.url, location)               # a relative Location joins the current URL
            refused = f"refused redirect hop {hop} from {r.url} to {nxt}"
            if hop > s.max_redirects:
                raise requests.TooManyRedirects(
                    f"Exceeded {s.max_redirects} redirects: {refused}", response=r)
            if urlsplit(nxt).scheme not in ("http", "https"):
                raise ValueError(f"{refused}: only http(s) URLs are fetched")
            # The host as requests will resolve it: requests IDNA-encodes a non-ASCII host by
            # IDNA 2008, getaddrinfo by IDNA 2003, and those differ (faß.example is
            # xn--fa-hia.example to one and fass.example to the other).
            prepared = requests.PreparedRequest()
            prepared.prepare_url(nxt, None)
            nxt = prepared.url
            _refuse_crossing(refused, urlsplit(r.url).hostname, urlsplit(nxt).hostname, seen)
            r.close()
            r = s.get(nxt, timeout=45, headers=headers, allow_redirects=False)
        r.raise_for_status()
        ctype = (r.headers.get("content-type") or "").lower()
        return r.content, ctype


def _fetch_crawl4ai(url: str) -> tuple[bytes, str]:
    try:
        import asyncio
        from crawl4ai import AsyncWebCrawler
    except ImportError as e:
        raise RuntimeError(
            "crawl4ai backend requested but not installed — "
            "pip install crawl4ai (heavy: pulls playwright)") from e

    async def _run():
        async with AsyncWebCrawler() as crawler:
            res = await crawler.arun(url=url)
            return res
    res = asyncio.run(_run())
    _refuse_final_url(url, getattr(res, "redirected_url", None), "crawl4ai")
    status = getattr(res, "status_code", None)
    if getattr(res, "success", True) is False or (isinstance(status, int) and status >= 400):
        # ValueError, not RuntimeError: the auto chain reads RuntimeError as "not installed"
        raise ValueError(f"crawl4ai could not fetch {url}: "
                         f"{getattr(res, 'error_message', None) or 'HTTP ' + str(status)}")
    md = getattr(res, "markdown", None)
    if md:                                    # crawl4ai already made markdown
        return str(md).encode("utf-8"), "text/markdown"
    return (res.html or "").encode("utf-8"), "text/html"


def _fetch_scrapling(url: str) -> tuple[bytes, str]:
    try:
        from scrapling.fetchers import Fetcher
    except ImportError as e:
        raise RuntimeError(
            "scrapling backend requested but not installed — "
            "pip install scrapling") from e
    page = Fetcher.get(url)
    _refuse_final_url(url, page.url, "scrapling")     # Response.url: the URL after redirects
    status = getattr(page, "status", None)
    if isinstance(status, int) and status >= 400:
        raise ValueError(f"scrapling could not fetch {url}: HTTP {status}")
    return page.html_content.encode("utf-8"), "text/html"


def _fetch_crawlee(url: str) -> tuple[bytes, str]:
    try:
        import asyncio
        from crawlee import Request
        from crawlee.crawlers import PlaywrightCrawler
        from crawlee.storage_clients import MemoryStorageClient
    except ImportError as e:
        raise RuntimeError(
            "crawlee backend requested but not installed — "
            "pip install \"crawlee[playwright,beautifulsoup]\" "
            "(it drives Chromium: python -m playwright install chromium)") from e

    async def _run():
        got: dict = {}
        # Memory storage: crawlee's default is a ./storage folder in the working
        # directory, which for a CLI run is the repo root.
        crawler = PlaywrightCrawler(max_requests_per_crawl=1,
                                    storage_client=MemoryStorageClient())

        @crawler.router.default_handler
        async def _page(context):
            got["html"] = await context.page.content()
            got["final"] = context.page.url

        @crawler.failed_request_handler
        async def _failed(context, error):    # retries spent; crawlee only logs it
            got["error"] = error

        # always_enqueue: crawlee caches its storages process-wide, so a URL an
        # earlier fetch in this run already handled would be skipped silently.
        await crawler.run([Request.from_url(url, always_enqueue=True)])
        return got
    got = asyncio.run(_run())
    if "html" not in got:
        err = got.get("error")
        raise RuntimeError(
            f"crawlee could not fetch {url}: "
            f"{err if err is not None else 'no page was returned'}") from err
    _refuse_final_url(url, got.get("final"), "crawlee")
    return got["html"].encode("utf-8"), "text/html"


def fetch_one(url: str, backend: str = "auto") -> tuple[bytes, str]:
    """Return (payload_bytes, content_type). Explicit missing backend raises
    readable; 'auto' tries crawl4ai -> scrapling -> requests, using whatever
    exists (requests is a hard dependency of the project). crawlee is never in
    that chain: it runs only when asked for by name."""
    if backend not in FETCH_BACKENDS:
        raise ValueError(f"backend must be one of {FETCH_BACKENDS}")
    if backend == "requests":
        return _fetch_requests(url)
    if backend == "crawl4ai":
        return _fetch_crawl4ai(url)
    if backend == "scrapling":
        return _fetch_scrapling(url)
    if backend == "crawlee":
        return _fetch_crawlee(url)
    for fn in (_fetch_crawl4ai, _fetch_scrapling):
        try:
            return fn(url)
        except _RedirectRefused:              # a refusal, not a failure: no other backend
            raise
        except RuntimeError:                  # backend not installed
            continue
        except Exception as e:                # backend installed but failed
            log.warning("auto backend %s failed on %s: %s",
                        fn.__name__, url, e)
            continue
    return _fetch_requests(url)


def _print_pdf(url: str, dest: Path) -> None:
    """Render the live page in headless Chromium and print it to PDF.
    Keeps the site's own rendering — LaTeX (KaTeX/MathJax), tables, syntax-
    highlighted code — which markdown conversion necessarily flattens."""
    try:
        from playwright.sync_api import Error as PWError, sync_playwright
        from playwright.sync_api import TimeoutError as PWTimeout
    except ImportError as e:
        raise RuntimeError(
            "PDF fetch needs playwright — pip install playwright && "
            "python -m playwright install chromium") from e
    try:
        with sync_playwright() as pw:
            try:
                browser = pw.chromium.launch()
            except PWError as e:
                # The single most common failure in a fresh env: the browser
                # binary was never downloaded, or it lives at a path the
                # process can't see (PLAYWRIGHT_BROWSERS_PATH). Say exactly that
                # instead of surfacing a raw "chromium error".
                raise RuntimeError(
                    "headless Chromium is not available — run "
                    "`python -m playwright install chromium`. If it is already "
                    "installed elsewhere, point PLAYWRIGHT_BROWSERS_PATH at that "
                    f"cache before launching. (playwright said: {e})") from e
            try:
                page = browser.new_page(viewport={"width": 1280, "height": 1024})
                page.goto(url, wait_until="load", timeout=90_000)
                _refuse_final_url(url, page.url, "PDF print")
                # Then let late requests settle, but only for so long: a page with
                # constant background traffic (ads, analytics, polling) never goes
                # network-idle, and waiting for it failed every such page after
                # 90 s although it had long since rendered.
                try:
                    page.wait_for_load_state("networkidle", timeout=15_000)
                except PWTimeout:
                    pass
                page.wait_for_timeout(1500)   # late math/highlight rendering
                page.pdf(path=str(dest), format="A4", print_background=True,
                         margin={"top": "14mm", "bottom": "14mm",
                                 "left": "12mm", "right": "12mm"})
                # Judged again on where the page is once printed. The check above runs right after
                # the load event, but the page runs on through both waits, and a
                # <meta http-equiv="refresh" content="1;url=http://169.254.169.254/..."> or a
                # delayed JS redirect takes it inside there: that page is what was printed. A
                # refusal raises into the except below, which deletes the PDF.
                _refuse_final_url(url, page.url, "PDF print")
            finally:
                browser.close()
    except Exception:
        dest.unlink(missing_ok=True)          # never leave a partial PDF staged
        raise


def fetch_urls(urls: list[str], dest_dir: Path, backend: str = "auto",
               fmt: str = "md") -> list[dict]:
    """Fetch every URL and write one .md (or printed .pdf) per page into
    dest_dir. Returns per-URL result dicts; a failed URL reports its error and
    the run continues (partial success is the useful behavior for link
    batches). fmt="pdf" prints the rendered page via headless Chromium —
    URLs that ARE a PDF are saved as-is either way in that mode."""
    if fmt not in ("md", "pdf"):
        raise ValueError("fmt must be md|pdf")
    dest_dir.mkdir(parents=True, exist_ok=True)
    md = _markitdown() if fmt == "md" else None
    out: list[dict] = []
    for url in urls:
        url = url.strip()
        if not url:
            continue
        if not re.match(r"^https?://", url):
            out.append({"url": url, "ok": False,
                        "error": "only http(s) URLs are fetched"})
            continue
        try:
            if fmt == "pdf":
                stem = _slug_for(url)
                dest = _unique(dest_dir, stem, ".pdf")
                if url.lower().split("?")[0].endswith(".pdf"):
                    payload, _ = _fetch_requests(url)   # already a PDF
                    dest.write_bytes(payload)
                else:
                    _print_pdf(url, dest)
                out.append({"url": url, "ok": True, "file": dest.name,
                            "bytes": dest.stat().st_size})
                log.info("printed %s -> %s (%d bytes)", url, dest.name,
                         dest.stat().st_size)
                continue
            payload, ctype = fetch_one(url, backend)
            stem = _slug_for(url)
            if "markdown" in ctype:
                text = payload.decode("utf-8", errors="replace")
            else:
                # hand markitdown the raw payload with a type-appropriate
                # temp suffix (html pages, PDFs linked directly, docx, …)
                suffix = ".html"
                if "pdf" in ctype or url.lower().endswith(".pdf"):
                    suffix = ".pdf"
                tmp = _unique(dest_dir, f"_fetch_{stem}", suffix)
                tmp.write_bytes(payload)
                try:
                    text = md.convert(str(tmp)).text_content
                finally:
                    tmp.unlink(missing_ok=True)
            header = f"# {stem}\n\n> Source: {url}\n> Fetched: " \
                     f"{time.strftime('%Y-%m-%d %H:%M')}\n\n"
            dest = _unique(dest_dir, stem, ".md")
            dest.write_text(_SOURCE_FRONTMATTER + header + text, encoding="utf-8")
            out.append({"url": url, "ok": True, "file": dest.name,
                        "chars": len(text)})
            log.info("fetched %s -> %s (%d chars)", url, dest.name, len(text))
        except Exception as e:
            out.append({"url": url, "ok": False,
                        "error": f"{type(e).__name__}: {e}"})
            log.warning("fetch failed for %s: %s", url, e)
    return out


# ---------------------------------------------------------------- converting

def _ocr_pdf_pages(pdf_path: Path, pages_spec: str, lang: str = "eng") -> str:
    """OCR the selected 1-based pages of a PDF with Tesseract (the same engine
    the ingest lane uses) and return them as markdown-ish text. `lang` is the
    Tesseract language code; the caller reads it from pdf.ocr_language, so this
    helper never re-loads config.yaml.

    Runs through PyMuPDF's built-in Tesseract hook, not pytesseract: that
    package is in neither requirements.txt nor the runtime venv, so the old
    implementation raised on every call. PyMuPDF is already a hard dependency."""
    import fitz                                # pymupdf
    from src.ingestion.pdf_loader import parse_page_spec
    doc = fitz.open(pdf_path)
    try:
        idxs = parse_page_spec(pages_spec, page_count=doc.page_count)
        parts = []
        for i in idxs:
            page = doc[i]
            try:
                # full=True OCRs the whole page image, as the old pixmap ->
                # Tesseract path did; the default only fills in image areas and
                # keeps the page's own text layer, which is what the caller is
                # bypassing. 200 dpi because PyMuPDF's default of 72 is
                # unreadable to Tesseract.
                tp = page.get_textpage_ocr(language=lang, dpi=200, full=True)
            except (RuntimeError, fitz.mupdf.FzErrorLibrary) as e:
                # Both are what PyMuPDF raises when Tesseract or its tessdata is
                # unusable: RuntimeError when none can be found, FzErrorLibrary
                # (not a RuntimeError) when the folder lacks the language. Neither
                # message names the env var or the language, so say both here.
                raise RuntimeError(
                    f"Tesseract OCR failed on page {i + 1}: it needs tessdata for "
                    f"language {lang!r} - set TESSDATA_PREFIX to the tessdata "
                    f"folder that holds it. PyMuPDF said: {e}") from e
            # textpage= is load-bearing: without it get_text() quietly returns
            # the page's own text layer, which for a scan is empty.
            txt = page.get_text("text", textpage=tp)
            parts.append(f"## Page {i + 1}\n\n{txt.strip()}")
        return "\n\n".join(parts)
    finally:
        doc.close()


def convert_files(files: list[str], inbox: Path, dest_dir: Path,
                  ocr_pages: str = "", ocr_language: str = "eng") -> list[dict]:
    """Convert named inbox files to markdown into dest_dir via markitdown.
    `ocr_pages` (e.g. \"1-4,9\") additionally OCRs those pages of each PDF and
    appends the OCR text — for scanned pages markitdown's text layer misses —
    in `ocr_language` (a Tesseract code; the CLI passes pdf.ocr_language).
    Names must be plain filenames living in the inbox (no path parts)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    md = _markitdown()
    out: list[dict] = []
    for name in files:
        name = (name or "").strip()
        if not name or Path(name).name != name:
            out.append({"file": name, "ok": False,
                        "error": "plain inbox filenames only"})
            continue
        src = inbox / name
        if not src.is_file():
            out.append({"file": name, "ok": False, "error": "not in inbox"})
            continue
        try:
            text = md.convert(str(src)).text_content or ""
            if ocr_pages and src.suffix.lower() == ".pdf":
                ocr_txt = _ocr_pdf_pages(src, ocr_pages, ocr_language)
                text += f"\n\n---\n\n# OCR (pages {ocr_pages})\n\n{ocr_txt}"
            dest = _unique(dest_dir, src.stem, ".md")
            header = f"# {src.stem}\n\n> Converted from: {name}\n\n"
            dest.write_text(_SOURCE_FRONTMATTER + header + text, encoding="utf-8")
            out.append({"file": name, "ok": True, "output": dest.name,
                        "chars": len(text)})
            log.info("converted %s -> %s (%d chars)", name, dest.name, len(text))
        except Exception as e:
            out.append({"file": name, "ok": False,
                        "error": f"{type(e).__name__}: {e}"})
            log.warning("convert failed for %s: %s", name, e)
    return out
