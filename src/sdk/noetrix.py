"""Noetrix client SDK: typed calls to the agent API (:8051) and the console (:8052).

Standard library only, so the file also loads by path under `python -I -S`.

Read tier only: there is no method for a mutating or destructive route. `call` sends
whatever op it is given and does not police it: the SDK is a convenience, not a guard.

Every call goes through `transport(op, params) -> (status, body)`. The default one
speaks HTTP over urllib, imported only when it runs; an injected one (tests, the
codemode child) gets the same error mapping, which lives in `Noetrix.call`. The token
is passed in, never read from the environment.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

_SLOT = re.compile(r"\{([^}:]*)[^}]*\}")       # a path parameter; group 1 is its bare name: {source:path}


class NoetrixError(Exception):
    """A failed call. `status` is the HTTP status (None when no answer came back),
    `detail` the response body (or why there was none), `op` the "METHOD /path" sent."""

    def __init__(self, status: int | None, detail: Any, op: str):
        reason = detail
        if isinstance(detail, dict):    # an `error`, FastAPI's `detail`, or /query's ERROR answer
            reason = next((detail[k] for k in ("error", "detail", "answer") if detail.get(k)), detail)
        super().__init__(f"{op}: {'no answer' if status is None else f'HTTP {status}'}: {reason}")
        self.status, self.detail, self.op = status, detail, op


def _body(resp) -> Any:
    """A response's JSON, or its text when it is not JSON (a plain 500, a proxy's page)."""
    raw = resp.read()
    return json.loads(raw) if "json" in (resp.headers.get("Content-Type") or "") else raw.decode("utf-8", "replace")


def _slot_keys(op: str, params: dict) -> list[str]:
    """The bare names of op's path placeholders, in order ({source:path} -> source): each is
    filled by the param of that name and by no other. A placeholder whose param is missing,
    or None, is a ValueError naming the op, the placeholder and the params given."""
    names = _SLOT.findall(op.partition(" ")[2].split("?", 1)[0])
    for name in names:
        if params.get(name) is None:
            raise ValueError(f"{op}: the path placeholder {{{name}}} has no value "
                             f"({'passed as None' if name in params else 'missing'}); pass {name}=... "
                             f"(given: {', '.join(params) or 'nothing'})")
    return names


class Noetrix:
    """One client for both services: an op whose path starts with /api/ goes to
    console_url, every other op to base_url."""

    def __init__(self, base_url: str = "http://127.0.0.1:8051", console_url: str = "http://127.0.0.1:8052",
                 token: str | None = None, timeout: float = 180.0,
                 transport: Callable[[str, dict], Any] | None = None):
        self.base_url, self.console_url = base_url.rstrip("/"), console_url.rstrip("/")
        self.token, self.timeout = token, timeout
        self.transport = transport or self._http

    def call(self, op: str, **params) -> Any:
        """Send `op` ("METHOD /path" as GET /schema writes it) with `params`, None values
        dropped. Each {placeholder} in the path takes the param of its bare name ({source:path}
        takes `source`), and no other param ever moves into the path; a placeholder without its
        param, or with None, raises ValueError before anything is sent. Raises NoetrixError on a
        non-2xx status, and on a 2xx whose body reports a failure the way the MCP bridge reads
        one (confidence "ERROR", or a non-empty `error` string), so no failure reads as "no
        results"."""
        _slot_keys(op, params)                          # before the transport, injected or not
        status, body = self.transport(op, {k: v for k, v in params.items() if v is not None})
        if not 200 <= status < 300 or (isinstance(body, dict) and (
                body.get("confidence") == "ERROR" or (isinstance(body.get("error"), str) and body["error"]))):
            raise NoetrixError(status, body, op)
        return body

    # ---- the agent API

    def health(self) -> dict:
        """GET /health. A pipeline that failed to build raises: its body carries `error`."""
        return self.call("GET /health")

    def schema(self) -> dict:
        """GET /schema: the knobs, the live presets and every route's tier."""
        return self.call("GET /schema")

    def stats(self) -> dict:
        """GET /stats: the corpus breakdown and recent per-endpoint latency."""
        return self.call("GET /stats")

    def search(self, q: str, *, profile=None, preset=None, top_k=None, include_text=None,
               max_sources=None, **knobs) -> dict:
        """POST /search: retrieval only, no LLM. `knobs` are any other request fields."""
        return self.call("POST /search", q=q, profile=profile, preset=preset, top_k=top_k,
                         include_text=include_text, max_sources=max_sources, **knobs)

    def query(self, q: str, *, profile=None, audit_mode=None, max_tokens=None, **knobs) -> dict:
        """POST /query: a grounded, cited answer. A failed generation raises; the body,
        sources included, is the error's `detail`."""
        return self.call("POST /query", q=q, profile=profile, audit_mode=audit_mode,
                         max_tokens=max_tokens, **knobs)

    def evidence_pack(self, q: str, sub_questions: list[str] | None = None, **knobs) -> dict:
        """POST /evidence_pack: a search per sub-question, merged, with coverage and gaps."""
        return self.call("POST /evidence_pack", q=q, sub_questions=sub_questions, **knobs)

    def graph_expand(self, *, q=None, seeds=None, **knobs) -> dict:
        """POST /graph/expand: walk the canvas graph from a query or from chunk ids."""
        return self.call("POST /graph/expand", q=q, seeds=seeds, **knobs)

    def get_chunk(self, chunk_id: str, include_text: int | None = None) -> dict:
        """GET /chunks/{chunk_id}: one evidence id from an earlier result."""
        return self.call("GET /chunks/{chunk_id}", chunk_id=chunk_id, include_text=include_text)

    def outline(self, **filters) -> dict:
        """GET /outline: what the vault holds, paged (limit, offset, domain, course)."""
        return self.call("GET /outline", **filters)

    def outline_source(self, source: str) -> dict:
        """GET /outline/{source}: one file's chapters, or a map's concepts."""
        return self.call("GET /outline/{source:path}", source=source)

    # ---- the console

    def documents(self, **filters) -> dict:
        """GET /api/documents: per-file index rows (q, domain, course, jsonl, tag, limit, offset)."""
        return self.call("GET /api/documents", **filters)

    def vault_search(self, q: str, limit: int | None = None) -> dict:
        """GET /api/vault/search: whole-vault filename search with each file's index status."""
        return self.call("GET /api/vault/search", q=q, limit=limit)

    # ---- the default transport

    def _http(self, op: str, params: dict) -> tuple[int, Any]:
        """One HTTP request over urllib. Each {placeholder} takes the param of its bare name,
        URL-quoted (a "?hint" pasted from GET /schema is dropped); a GET sends the rest as the
        query string, any other method as a JSON body. The bearer token follows HTTP redirects
        (urllib keeps the Authorization header), so point base_url and console_url only at a
        Noetrix service you trust."""
        import urllib.error
        import urllib.parse
        import urllib.request

        method, _, path = op.partition(" ")
        path = path.split("?", 1)[0]
        if not path.startswith("/"):
            raise ValueError(f"op {op!r} must read 'METHOD /path', as GET /schema writes it")
        keys = _slot_keys(op, params)
        values = iter([urllib.parse.quote(str(params[k]), safe="") for k in keys])
        # ponytail: the /api/ prefix picks the service, so a route that breaks that convention goes
        # to the wrong port; upgrade: look the op up in GET /schema's permissions and the console's
        # GET /api/schema endpoints. FastAPI's own routes (/openapi.json, /docs, /redoc) exist on
        # both apps and always go to base_url: use Noetrix(base_url=<console url>) for the console's.
        base = self.console_url if path.startswith("/api/") else self.base_url
        url, data = base + _SLOT.sub(lambda m: next(values), path), None
        rest = {k: v for k, v in params.items() if k not in keys}
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        if method != "GET":
            data, headers["Content-Type"] = json.dumps(rest).encode("utf-8"), "application/json"
        elif rest:
            url += "?" + urllib.parse.urlencode(rest, doseq=True)
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                return resp.status, _body(resp)
        except urllib.error.HTTPError as e:          # an answer with a 4xx/5xx status
            with e:
                return e.code, _body(e)
        except OSError as e:                         # refused, unreachable, timed out: no answer
            raise NoetrixError(None, f"{base} did not answer ({type(e).__name__}: {e}); is it running?",
                               op) from e
