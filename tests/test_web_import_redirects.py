"""fetch-web through the requests backend: redirects are followed hop by hop, and a public page can
never redirect a fetch into a non-public address.

requests used to follow every redirect itself, so a public URL that answered 302 with
http://127.0.0.1:8051/history, or with the cloud metadata address 169.254.169.254 in the Docker and
k8s deploys, had that answer staged in _converted like any page. Every test fakes the transport
(requests.adapters.HTTPAdapter.send: the Session, its headers and requests' own redirect code stay
the real ones) and the resolver (socket.getaddrinfo, with the other name lookups switched off), so
nothing here opens a socket or asks DNS.

Run:  python -m pytest tests/test_web_import_redirects.py -q
"""
import ipaddress
import re
import socket
import sys
import types
from pathlib import Path
from urllib.parse import urljoin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import requests
from requests.structures import CaseInsensitiveDict

from src.ingestion import web_import

# Global addresses: RFC 5737's documentation ranges (203.0.113.0/24, ...) are is_private, so a fake
# "public" host on one of them would be refused like an inside one.
PUBLIC, OTHER = "93.184.216.34", "8.8.8.8"
START = "https://public.example/a"
UA = "Mozilla/5.0 (personal-rag importer)"


@pytest.fixture
def net(monkeypatch):
    """A fake web and a fake DNS.
    net.pages      {url: (status, headers, body)}; a request for any other URL fails the test
    net.dns        {host: [addresses]}; an IP literal resolves to itself, as getaddrinfo does
    net.sent       (url, User-Agent, timeout) of every request that reached the transport
    net.looked_up  every host getaddrinfo was asked for
    """
    net = types.SimpleNamespace(pages={}, dns={}, sent=[], looked_up=[])

    def send(adapter, request, **kwargs):
        net.sent.append((request.url, request.headers.get("User-Agent"), kwargs.get("timeout")))
        assert request.url in net.pages, f"unexpected request to {request.url}"
        status, headers, body = net.pages[request.url]
        r = requests.models.Response()
        r.status_code, r.headers, r._content = status, CaseInsensitiveDict(headers), body
        r._content_consumed, r.url, r.request, r.reason = True, request.url, request, "fake"
        return r

    def getaddrinfo(host, port, *args, **kwargs):
        net.looked_up.append(host)
        try:
            ipaddress.ip_address(host)
            addrs = [host]
        except ValueError:
            if host not in net.dns:
                raise socket.gaierror(f"the fake DNS has no {host!r}") from None
            addrs = net.dns[host]
        return [(socket.AF_INET6 if ":" in a else socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "",
                 (a, 0, 0, 0) if ":" in a else (a, 0)) for a in addrs]

    def no_lookup(*args, **kwargs):
        # requests' proxy-bypass check calls these on a machine with a Windows proxy configured
        raise socket.gaierror("names resolve through the fake getaddrinfo only")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    for name in ("gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
        monkeypatch.setattr(socket, name, no_lookup)
    return net


def _hop(net, url, location, status=302):
    net.pages[url] = (status, {"Location": location}, b"")


def _page(net, url, body=b"<p>page</p>", ctype="text/html"):
    net.pages[url] = (200, {"Content-Type": ctype}, body)


def _sent(net):
    return [url for url, _ua, _timeout in net.sent]


@pytest.mark.parametrize("location, dns, kind", [
    ("http://127.0.0.1:8051/history", {}, "loopback"),
    ("http://169.254.169.254/latest/meta-data/", {}, "link-local"),
    ("http://[::1]:8051/history", {}, "loopback"),
    ("http://[::ffff:127.0.0.1]:8051/history", {}, "loopback"),                       # IPv4-mapped IPv6
    ("//127.0.0.1:8051/history", {}, "loopback"),                                     # scheme-relative
    ("http://intranet.example/admin", {"intranet.example": ["10.1.2.3"]}, "private"),  # a NAME inside
    ("http://split.example/x", {"split.example": [OTHER, "fd00::5"]}, "private"),      # one inside is enough
    ("http://tailnet.example/x", {"tailnet.example": ["100.100.100.100"]}, "non-global"),  # 100.64/10
])
def test_a_public_page_may_not_redirect_into_a_non_public_address(net, location, dns, kind):
    net.dns.update({"public.example": [PUBLIC], **dns})
    _hop(net, START, location)
    target = urljoin(START, location)
    _page(net, target, b"what only the inside sees")       # what requests used to fetch and stage
    with pytest.raises(ValueError, match=re.escape(f"refused redirect hop 1 from {START} to {target}: ")) as e:
        web_import._fetch_requests(START)
    assert f"is a {kind} address" in str(e.value)
    assert _sent(net) == [START]                            # the inside address was never asked


def test_a_hop_whose_host_does_not_resolve_is_refused_not_followed(net):
    """Fail closed: a name the check cannot resolve might be one requests resolves inside."""
    net.dns["public.example"] = [PUBLIC]
    _hop(net, START, "http://nowhere.example/x")
    _page(net, "http://nowhere.example/x")
    with pytest.raises(ValueError, match=re.escape(
            f"refused redirect hop 1 from {START} to http://nowhere.example/x: nowhere.example does not resolve")):
        web_import._fetch_requests(START)
    assert _sent(net) == [START]


def test_a_public_page_may_redirect_to_public_ones(net):
    """Relative Locations join the current URL; every hop keeps the importer's User-Agent and timeout."""
    net.dns.update({"public.example": [PUBLIC], "cdn.example": [OTHER, "2606:4700::1111"]})
    _hop(net, START, "/b?x=1", status=301)
    _hop(net, "https://public.example/b?x=1", "https://cdn.example/c/d")
    _hop(net, "https://cdn.example/c/d", "../e", status=307)
    _page(net, "https://cdn.example/e", ctype="Text/HTML; charset=UTF-8")
    assert web_import._fetch_requests(START) == (b"<p>page</p>", "text/html; charset=utf-8")
    assert net.sent == [(url, UA, 45) for url in (START, "https://public.example/b?x=1",
                                                  "https://cdn.example/c/d", "https://cdn.example/e")]


def test_the_users_own_first_url_may_be_local(net):
    """The URL the user gives is theirs to point anywhere, their own machine included, and so are
    its redirects inside their network. Without a redirect nothing is resolved at all: the fetch is
    the one it always was."""
    _page(net, "http://127.0.0.1:8000/page", b"mine")
    assert web_import._fetch_requests("http://127.0.0.1:8000/page") == (b"mine", "text/html")
    assert net.looked_up == []
    net.dns.update({"localhost": ["::1", "127.0.0.1"], "nas.lan": ["192.168.1.20"]})
    _hop(net, "http://localhost:8000/", "http://nas.lan/notes")
    _page(net, "http://nas.lan/notes", b"from the nas")
    assert web_import._fetch_requests("http://localhost:8000/")[0] == b"from the nas"


def test_a_local_start_does_not_let_a_public_hop_lead_back_inside(net):
    """Once a hop reaches a public host, that host writes the next Location: the crossing back
    inside is refused there, as it is in a fetch that started public."""
    net.dns.update({"localhost": ["127.0.0.1"], "public.example": [PUBLIC]})
    _hop(net, "http://localhost:8000/go", START)
    _hop(net, START, "http://127.0.0.1:8051/history")
    _page(net, "http://127.0.0.1:8051/history", b"what only the inside sees")
    with pytest.raises(ValueError, match=re.escape(
            f"refused redirect hop 2 from {START} to http://127.0.0.1:8051/history: ")):
        web_import._fetch_requests("http://localhost:8000/go")
    assert _sent(net) == ["http://localhost:8000/go", START]


def test_more_redirects_than_requests_allows_are_refused(net):
    net.dns["public.example"] = [PUBLIC]
    for i in range(40):
        _hop(net, f"https://public.example/{i}", f"/{i + 1}")
    with pytest.raises(requests.TooManyRedirects, match=re.escape(
            "Exceeded 30 redirects: refused redirect hop 31 from https://public.example/30 "
            "to https://public.example/31")):
        web_import._fetch_requests("https://public.example/0")
    assert len(net.sent) == 31          # requests' own bound, as before: 30 redirects followed


@pytest.mark.parametrize("start", [START, "http://127.0.0.1:8000/x"])
@pytest.mark.parametrize("location", ["file:///C:/Windows/win.ini", "FILE:///etc/passwd",
                                      "ftp://public.example/pub/x"])
def test_a_hop_that_leaves_http_is_refused(net, start, location):
    net.dns["public.example"] = [PUBLIC]
    _hop(net, start, location)
    with pytest.raises(ValueError, match=re.escape(
            f"refused redirect hop 1 from {start} to {location}: only http(s) URLs are fetched")):
        web_import._fetch_requests(start)
    assert _sent(net) == [start]


def test_fetch_urls_stages_nothing_and_names_the_refused_hop(net, tmp_path, monkeypatch):
    """What the fetch_web job shows: the URL's error line names the hop, and _converted stays empty."""
    class _MarkItDown:
        def convert(self, path):
            return types.SimpleNamespace(text_content=Path(path).read_text(encoding="utf-8"))
    monkeypatch.setattr(web_import, "_markitdown", lambda: _MarkItDown())
    net.dns["public.example"] = [PUBLIC]
    meta = "http://169.254.169.254/latest/meta-data/iam/security-credentials/"
    _hop(net, START, meta)
    _page(net, meta, b"role-with-keys", ctype="text/plain")
    out = tmp_path / "_converted"
    (res,) = web_import.fetch_urls([START], out, backend="requests")
    assert res["ok"] is False
    assert res["error"].startswith(f"ValueError: refused redirect hop 1 from {START} to {meta}: "
                                   f"169.254.169.254 is a link-local address")
    assert list(out.iterdir()) == []
