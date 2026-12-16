"""Review fixes (0.36): figure paths are judged by text first, a null timeout means the
client's own limit, a failed HyPE lane is not a lane that ran, and the non-requests fetch
backends refuse a public -> private redirect."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.ocr_studio import pages


# ---- 1. figure_inside never lets a client path reach the filesystem when it is remote
@pytest.mark.parametrize("fig", [r"\\host\share\a.png", "//host/share/a.png", r"\\?\UNC\host\s\a.png",
                                 r"\\.\pipe\x", r"\??\C:\x.png", r"/??/C:/x.png"])
def test_a_network_or_device_figure_never_reaches_the_filesystem(monkeypatch, tmp_path, fig):
    def boom(*a, **k):
        raise AssertionError("the filesystem was touched")
    monkeypatch.setattr(Path, "resolve", boom)
    monkeypatch.setattr(os.path, "realpath", boom)
    assert pages.figure_inside(fig, tmp_path) is False


def test_a_local_figure_under_the_root_still_passes(tmp_path):
    f = tmp_path / "crop.png"
    f.write_bytes(b"x")
    assert pages.figure_inside(str(f), tmp_path) is True
    assert pages.figure_inside(str(tmp_path.parent / "other.png"), tmp_path) is False


# ---- 2. null timeouts
from src.retrieval.decompose import Decomposer
from src.retrieval.hyde import HyDE


class _Cfg:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)

    def path(self, key, default=None):
        return Path(default or key)


def test_a_null_hyde_timeout_means_the_clients_own_limit():
    g = HyDE.from_config(_Cfg({"retrieval.hyde_timeout_s": None}), llm=object())
    assert g.timeout_s is None


@pytest.mark.parametrize("bad", ["soon", 0, -3, True])
def test_a_bad_hyde_timeout_is_a_readable_error(bad):
    with pytest.raises(ValueError, match="retrieval.hyde_timeout_s"):
        HyDE.from_config(_Cfg({"retrieval.hyde_timeout_s": bad}), llm=object())


def test_a_null_decompose_timeout_means_the_clients_own_limit():
    d = Decomposer.from_config(_Cfg({"retrieval.decompose": {"enabled": True, "timeout_s": None}}), object())
    assert d.timeout_s is None


@pytest.mark.parametrize("bad", ["soon", 0, -3, True])
def test_a_bad_decompose_timeout_is_a_readable_error(bad):
    with pytest.raises(ValueError, match="retrieval.decompose.timeout_s"):
        Decomposer.from_config(_Cfg({"retrieval.decompose": {"timeout_s": bad}}), object())


# ---- 3. a failed HyPE lane is in lanes_failed and not among the lanes that ran:
# see test_lane_selection.py::test_a_transient_chroma_error_fails_the_hype_lane_for_that_call_only


# ---- 4. the non-requests fetch backends judge the FINAL url they report
import sys
import types

from src.ingestion import web_import

PUB, INSIDE = "https://public.example/a", "http://127.0.0.1:8052/api/x"
META = "http://169.254.169.254/latest/meta-data/"


@pytest.fixture
def dns(monkeypatch):
    table = {"public.example": ["93.184.216.34"], "other.example": ["8.8.8.8"],
             "inside.example": ["10.0.0.5"]}

    def getaddrinfo(host, port, *a, **k):
        try:
            import ipaddress
            ipaddress.ip_address(host)
            return [(0, 0, 0, "", (host, 0))]
        except ValueError:
            pass
        if host not in table:
            raise socket_gaierror(host)
        return [(0, 0, 0, "", (ip, 0)) for ip in table[host]]
    import socket
    socket_gaierror = socket.gaierror
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


def _fake_crawl4ai(monkeypatch, final):
    class Crawler:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def arun(self, url):
            return types.SimpleNamespace(markdown="# page", html="<p>x</p>", redirected_url=final)
    mod = types.ModuleType("crawl4ai")
    mod.AsyncWebCrawler = Crawler
    monkeypatch.setitem(sys.modules, "crawl4ai", mod)


def _fake_scrapling(monkeypatch, final):
    class Fetcher:
        @staticmethod
        def get(url):
            return types.SimpleNamespace(html_content="<p>x</p>", url=final)
    pkg, sub = types.ModuleType("scrapling"), types.ModuleType("scrapling.fetchers")
    sub.Fetcher = Fetcher
    monkeypatch.setitem(sys.modules, "scrapling", pkg)
    monkeypatch.setitem(sys.modules, "scrapling.fetchers", sub)


@pytest.mark.parametrize("final", [INSIDE, META, "http://inside.example/x"])
@pytest.mark.parametrize("backend, fake", [("crawl4ai", _fake_crawl4ai), ("scrapling", _fake_scrapling)])
def test_a_backend_that_ended_inside_is_refused_naming_both_urls(monkeypatch, dns, backend, fake, final):
    fake(monkeypatch, final)
    with pytest.raises(ValueError) as e:
        web_import.fetch_one(PUB, backend)
    assert PUB in str(e.value) and final in str(e.value)


@pytest.mark.parametrize("backend, fake", [("crawl4ai", _fake_crawl4ai), ("scrapling", _fake_scrapling)])
def test_a_backend_that_ended_on_a_public_page_is_imported(monkeypatch, dns, backend, fake):
    fake(monkeypatch, "https://other.example/b")
    assert web_import.fetch_one(PUB, backend)[0]


def test_auto_does_not_fall_through_to_the_next_backend_after_a_refusal(monkeypatch, dns):
    _fake_crawl4ai(monkeypatch, INSIDE)
    _fake_scrapling(monkeypatch, "https://other.example/b")      # would happily succeed
    monkeypatch.setattr(web_import, "_fetch_requests", lambda u: pytest.fail("fell back"))
    with pytest.raises(ValueError, match="127.0.0.1"):
        web_import.fetch_one(PUB, "auto")


def test_the_users_own_local_url_may_stay_local(monkeypatch, dns):
    _fake_scrapling(monkeypatch, "http://127.0.0.1:8052/b")
    assert web_import.fetch_one("http://127.0.0.1:8052/a", "scrapling")[0]


def _fake_crawlee(monkeypatch, final):
    class Request:
        @classmethod
        def from_url(cls, url, always_enqueue=False):
            r = cls()
            r.url = url
            return r

    class Crawler:
        def __init__(self, **k):
            self.router = types.SimpleNamespace(default_handler=lambda fn: setattr(self, "h", fn) or fn)

        def failed_request_handler(self, fn):
            return fn

        async def run(self, reqs):
            async def content():
                return "<p>x</p>"
            await self.h(types.SimpleNamespace(page=types.SimpleNamespace(content=content, url=final)))
    mods = {"crawlee": types.ModuleType("crawlee"), "crawlee.crawlers": types.ModuleType("crawlee.crawlers"),
            "crawlee.storage_clients": types.ModuleType("crawlee.storage_clients")}
    mods["crawlee"].Request = Request
    mods["crawlee.crawlers"].PlaywrightCrawler = Crawler
    mods["crawlee.storage_clients"].MemoryStorageClient = object
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)


def test_crawlee_that_ended_inside_is_refused(monkeypatch, dns):
    _fake_crawlee(monkeypatch, INSIDE)
    with pytest.raises(ValueError, match="127.0.0.1"):
        web_import.fetch_one(PUB, "crawlee")


def test_a_printed_page_that_ended_inside_is_refused_and_leaves_no_pdf(monkeypatch, dns, tmp_path):
    class Page:
        url = PUB

        def goto(self, url, **k):
            self.url = INSIDE

        def wait_for_load_state(self, *a, **k):
            pass

        def wait_for_timeout(self, ms):
            pass

        def pdf(self, path, **k):
            Path(path).write_bytes(b"%PDF")
    browser = types.SimpleNamespace(new_page=lambda **k: Page(), close=lambda: None)

    class PW:
        chromium = types.SimpleNamespace(launch=lambda: browser)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    pkg, sync = types.ModuleType("playwright"), types.ModuleType("playwright.sync_api")
    sync.Error = sync.TimeoutError = type("E", (Exception,), {})
    sync.sync_playwright = PW
    monkeypatch.setitem(sys.modules, "playwright", pkg)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sync)
    out = web_import.fetch_urls([PUB], tmp_path, fmt="pdf")
    assert out[0]["ok"] is False and "127.0.0.1" in out[0]["error"] and PUB in out[0]["error"]
    assert list(tmp_path.iterdir()) == []


def test_a_printed_page_that_moves_inside_while_it_settles_is_refused_and_leaves_no_pdf(
        monkeypatch, dns, tmp_path):
    """The final URL was judged right after goto's load event, but the page runs on through the
    networkidle and 1.5 s waits before it is printed: a <meta http-equiv="refresh"
    content="1;url=http://169.254.169.254/..."> or a delayed JS redirect fires there, and the
    metadata page was printed and staged. Judged again once printed (review 0.36.x)."""
    class Page:
        url = "about:blank"

        def goto(self, url, **k):
            self.url = url                       # the load event: still the public page

        def wait_for_load_state(self, *a, **k):
            pass

        def wait_for_timeout(self, ms):
            self.url = META                      # the refresh fires during the settle wait

        def pdf(self, path, **k):
            Path(path).write_bytes(b"%PDF")
    browser = types.SimpleNamespace(new_page=lambda **k: Page(), close=lambda: None)

    class PW:
        chromium = types.SimpleNamespace(launch=lambda: browser)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    pkg, sync = types.ModuleType("playwright"), types.ModuleType("playwright.sync_api")
    sync.Error = sync.TimeoutError = type("E", (Exception,), {})
    sync.sync_playwright = PW
    monkeypatch.setitem(sys.modules, "playwright", pkg)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sync)
    out = web_import.fetch_urls([PUB], tmp_path, fmt="pdf")
    assert out[0]["ok"] is False, f"the page it moved to was printed and staged: {out[0]}"
    assert out[0]["error"].startswith("_RedirectRefused") and "link-local" in out[0]["error"]
    assert META in out[0]["error"] and PUB in out[0]["error"]
    assert list(tmp_path.iterdir()) == []
