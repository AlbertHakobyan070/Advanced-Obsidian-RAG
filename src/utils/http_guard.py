"""
http_guard.py — the request guard in front of Noetrix's HTTP services.

Installed on serve_api (:8051), manage_api (:8052) and the MCP server's HTTP mode.
CORS stops a foreign web page READING a response; it does not stop the page SENDING
one, and DNS rebinding gets past it entirely. One pure-ASGI middleware runs four
checks, in this order:

  1. Host, every request: a loopback name or one listed in security.allowed_hosts,
     else 400. A rebound request is given away only by its Host header.
  2. Origin, on POST/PUT/PATCH/DELETE that carry one: the console's own origin, the
     service's own, or one listed in security.allowed_origins, else 403. No Origin
     (curl, agents, server-to-server) passes.
  3. Token, only when RAG_API_TOKEN is set: `Authorization: Bearer <token>`, else
     401. Exempt: GET /health (probes), any OPTIONS (a preflight cannot carry it),
     and whatever the service adds (the console adds its page shell, GET /). With no
     token set, security.serve_only answers callers on this machine alone, else 403;
     GET /health answers everyone.
  4. Route, only on a service that asks for it (:8051) and only under
     security.serve_only: a read, and one security.serve_only_routes lists if it lists
     any, else 403.

Every refusal is JSON naming the setting to change. install_cors puts CORS in front of the
guard for exactly the origins check 2 trusts.
"""
from __future__ import annotations

import hmac
import ipaddress
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from urllib.parse import urlsplit

from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Match

from src.mcp_bridge.catalog import READ_POSTS, norm_key
from src.utils.config_loader import serve_only

LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
TOKEN_ENV = "RAG_API_TOKEN"
_STATE_CHANGING = frozenset({"POST", "PUT", "PATCH", "DELETE"})
# What the MCP server builds its tool list from: security.serve_only_routes never closes them.
SERVE_ONLY_ALWAYS: frozenset[str] = frozenset({"GET /health", "GET /schema", "GET /openapi.json"})


@dataclass(frozen=True)
class GuardSettings:
    allowed_hosts: frozenset[str]    # LOOPBACK_HOSTS | lower-cased security.allowed_hosts
    allowed_origins: frozenset[str]  # pinned local origins | security.allowed_origins
    token: str | None                # None when RAG_API_TOKEN is unset or blank
    serve_only: bool = False         # security.serve_only
    serve_only_routes: frozenset[str] = frozenset()   # security.serve_only_routes, as norm_key writes them


def read_token() -> str | None:
    """RAG_API_TOKEN from the environment, stripped. Unset or blank means no token."""
    return os.environ.get(TOKEN_ENV, "").strip() or None


def auth_headers() -> dict[str, str]:
    """The header a client of either service sends: empty when no token is set."""
    token = read_token()
    return {"Authorization": f"Bearer {token}"} if token else {}


def _names(cfg, key: str, *, strict: bool = False) -> list[str]:
    value = cfg.get(key, [])
    if not value and not strict:         # no names there: no extras
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        # raw_get: the guard answers with this before it asks for a token, and a ${VAR} may be a secret.
        raise ValueError(f"{key} in config.yaml must be a list of strings, got {cfg.raw_get(key)!r}")
    return value


def serve_only_routes(cfg) -> frozenset[str]:
    """security.serve_only_routes, as norm_key writes them. An empty list opens every read route, so
    here, unlike for the host and origin lists, a blank, false, 0 or '' does not pass for one."""
    return frozenset(map(norm_key, _names(cfg, "security.serve_only_routes", strict=True)))


def check_serve_only_routes(cfg, permissions: dict[str, str]) -> None:
    """An error for every entry of security.serve_only_routes that is no read route in `permissions`,
    the query API's tiers. A typo would otherwise close a route nobody meant to close."""
    reads = [key for key, tier in permissions.items() if tier == "read"]
    known = SERVE_ONLY_ALWAYS.union(map(norm_key, reads))
    key = "security.serve_only_routes"          # checked as expanded, named as the file has them
    unknown = [raw for route, raw in zip(cfg.get(key, []), cfg.raw_get(key, []), strict=True)
               if norm_key(route) not in known]
    if unknown:
        raise ValueError(f"{key} in config.yaml lists {', '.join(map(repr, unknown))}, which is not a read "
                         f"route of the query API. Its read routes: {', '.join(reads)}")


def guard_settings(cfg, *, own_port: int) -> GuardSettings:
    """The guard's settings from a loaded config. The pinned origins are the console's
    (webui.port) and this service's own (own_port), each as localhost and 127.0.0.1."""
    ports = {int(own_port), int(cfg.get("webui.port", 8052))}
    pinned = {f"http://{host}:{port}" for host in ("localhost", "127.0.0.1") for port in ports}
    extra_origins = {o.rstrip("/").lower() for o in _names(cfg, "security.allowed_origins")}
    extra_hosts = {h.lower() for h in _names(cfg, "security.allowed_hosts")}
    return GuardSettings(allowed_hosts=LOOPBACK_HOSTS | extra_hosts,
                         allowed_origins=frozenset(pinned | extra_origins),
                         token=read_token(), serve_only=serve_only(cfg),
                         serve_only_routes=serve_only_routes(cfg))


def _hostname(raw: str) -> str:
    """'127.0.0.1:8051' -> '127.0.0.1', '[::1]:8051' -> '::1', lower-cased; '' if unparsable."""
    try:
        return urlsplit("//" + raw).hostname or ""
    except ValueError:                   # e.g. an unclosed '[::1'
        return ""


def _on_this_machine(client) -> bool:
    """Whether a connection's (host, port) is this machine's own. One that has no address is not."""
    try:
        return ipaddress.ip_address(client[0]).is_loopback
    except (TypeError, ValueError):
        return False


def _route_refusal(scope, s: GuardSettings, routes) -> tuple[int, str, str] | None:
    """Check 4. The router runs only after the guard, so this finds the route the way it will."""
    method, asked = scope["method"], f"{scope['method']} {scope['path']}"
    key = next((norm_key(f"{method} {r.path}") for r in routes if r.matches(scope)[0] is Match.FULL), None)
    if method not in ("GET", "HEAD") and key not in READ_POSTS:
        return (403, "serve_only", f"{asked} is refused: security.serve_only is true in config.yaml, "
                                   "so this service answers reads only")
    if s.serve_only_routes and key not in s.serve_only_routes | SERVE_ONLY_ALWAYS:
        return (403, "serve_only", f"{asked} is refused: security.serve_only_routes in config.yaml "
                                   "does not list it")
    return None


def _refusal(scope, s: GuardSettings, open_routes: frozenset, routes=None) -> tuple[int, str, str] | None:
    headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
    raw_host = headers.get("host", "")
    host = _hostname(raw_host)
    if host not in s.allowed_hosts:
        return (400, "host", f"Host {host or raw_host!r} is not allowed; add it to "
                             "security.allowed_hosts in config.yaml")

    method = scope["method"]
    origin = headers.get("origin")
    if method in _STATE_CHANGING and origin is not None:
        own = f"{scope['scheme']}://{raw_host}".lower()   # a page this server served itself
        if origin.rstrip("/").lower() not in s.allowed_origins and origin.lower() != own:
            return (403, "origin", f"Origin {origin!r} may not send {method} requests here; "
                                   "add it to security.allowed_origins in config.yaml")

    if (method, scope["path"]) in open_routes:
        return None
    if s.serve_only and s.token is None and not _on_this_machine(scope.get("client")):
        who = scope["client"][0] if scope.get("client") else "a caller with no address"
        return (403, "token", f"{who} is not on this machine: under security.serve_only, set {TOKEN_ENV} in "
                              "the server's .env to answer other machines (to a container, its own host is one)")
    if method == "OPTIONS":
        return None
    if s.token is not None:
        scheme, _, given = headers.get("authorization", "").partition(" ")
        # latin-1 restores the header's raw bytes, so a non-ASCII value compares instead of raising.
        if scheme.lower() != "bearer" or not hmac.compare_digest(
                given.strip().encode("latin-1"), s.token.encode("utf-8")):
            return (401, "token", f"missing or wrong bearer token: send 'Authorization: Bearer "
                                  f"<token>' with the value of {TOKEN_ENV} from the server's .env")
    # No token to check and a good one both come here: neither may skip check 4.
    return _route_refusal(scope, s, routes) if s.serve_only and routes is not None else None


class _Guard:
    def __init__(self, app, *, owner, settings: Callable[[], GuardSettings], open_routes: frozenset,
                 guard_routes: bool):
        self.app, self.owner, self.settings, self.open_routes = app, owner, settings, open_routes
        self.guard_routes = guard_routes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":      # lifespan; neither service has websocket routes
            await self.app(scope, receive, send)
            return
        state = self.owner.state
        if state.guard_settings is None:
            try:
                state.guard_settings = self.settings()
            except ValueError as e:      # a malformed security.* value: name it, not a bare 500
                await JSONResponse({"error": f"{type(e).__name__}: {e}", "guard": "config"},
                                   500)(scope, receive, send)
                return
        refusal = _refusal(scope, state.guard_settings, self.open_routes,
                           self.owner.routes if self.guard_routes else None)
        if refusal is None:
            await self.app(scope, receive, send)
            return
        status, guard, error = refusal
        headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
        await JSONResponse({"error": error, "guard": guard}, status, headers)(scope, receive, send)


def install_guard(app, settings: Callable[[], GuardSettings], *,
                  exempt: Iterable[tuple[str, str]] = (), guard_routes: bool = False) -> None:
    """Put the guard in front of `app`'s routes.

    Call it BEFORE install_cors. Starlette runs the middleware added last
    outermost, so CORS then wraps the guard and decorates its refusals:
    the console page reads :8051's 401 across ports, and without CORS headers the
    browser would hide it.

    `settings` is called on the first request, not here (serve_api loads its config
    only in its lifespan). The result stays in app.state.guard_settings; setting that
    back to None makes the next request read the settings again.
    `exempt` adds (METHOD, path) pairs that need no token, beside GET /health.
    `guard_routes` puts `app`'s routes under check 4 (:8051; the MCP server's one endpoint
    is a POST that check would refuse).
    """
    open_routes = frozenset({("GET", "/health"), *((m.upper(), p) for m, p in exempt)})
    app.state.guard_settings = None
    app.add_middleware(_Guard, owner=app, settings=settings, open_routes=open_routes,
                       guard_routes=guard_routes)


class _GuardCORS(CORSMiddleware):
    """CORS for exactly the origins the guard trusts with a write (GuardSettings.allowed_origins).

    It was every localhost port (allow_origin_regex), while the guard pins writes and never
    checks Origin on a read: with no token set, the default, a page on any other local port
    (Jupyter, Streamlit, a dev server) could READ history, settings, chunks and job logs. The
    settings are the guard's own: read on first use and kept in the same app.state slot."""

    def __init__(self, app, *, owner, settings: Callable[[], GuardSettings]):
        super().__init__(app, allow_methods=["*"], allow_headers=["*"])
        self.owner, self.settings = owner, settings

    def is_allowed_origin(self, origin: str) -> bool:
        state = self.owner.state
        if state.guard_settings is None:
            try:
                state.guard_settings = self.settings()
            except ValueError:           # a malformed security.* value: the guard answers the
                return False             # request itself with a JSON 500 naming it; trust no one
        return origin.rstrip("/").lower() in state.guard_settings.allowed_origins


def install_cors(app, settings: Callable[[], GuardSettings]) -> None:
    """CORS from the guard's settings. Call it AFTER install_guard (see there for why)."""
    app.add_middleware(_GuardCORS, owner=app, settings=settings)
