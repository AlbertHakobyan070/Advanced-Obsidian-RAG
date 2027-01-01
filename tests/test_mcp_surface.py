"""What a read-only MCP client relies on, pinned in tests/mcp_surface.json.

The surface: the three tools such a client calls (noetrix_search, noetrix_get_chunk,
noetrix_health) as the bridge builds them from :8051's own OpenAPI document, the field
names they answer with, mcp.search_defaults and the `retrieval` block of
config.example.yaml, and requirements.txt. Descriptions are left out, so rewording a
docstring never trips it.

This test does not forbid change; it makes every change to that surface deliberate.
When it fails on purpose: run it once with NOETRIX_UPDATE_MCP_SURFACE=1 to rewrite the
snapshot (that run fails too; tests/ratchet.py says why), and in the same commit add a
line under "Changes for MCP clients" in CHANGELOG.md, whose introduction says where.
"""
import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import requests
import yaml
from fastapi.testclient import TestClient

import ratchet
from src.mcp_bridge import catalog as C
from src.mcp_bridge import client as K
from src.mcp_bridge import tools as T

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = Path(__file__).with_name("mcp_surface.json")
TOOLS = ("noetrix_search", "noetrix_get_chunk", "noetrix_health")
QUERY_URL = "http://127.0.0.1:8051"          # the guard admits loopback hosts only
CONSOLE_URL = "http://127.0.0.1:8052"


def _example() -> dict:
    """config.example.yaml as shipped. Plain YAML on purpose: load_config would also
    load a developer's .env into the process."""
    return yaml.safe_load((ROOT / "config.example.yaml").read_text(encoding="utf-8"))


def _shape(schema):
    """A JSON Schema without its prose: names, types, limits, defaults and enums stay.
    The names under `properties` are arguments, kept even when one is called title."""
    if isinstance(schema, dict):
        return {k: ({name: _shape(s) for name, s in v.items()} if k == "properties" and isinstance(v, dict)
                    else _shape(v))
                for k, v in schema.items() if k not in ("description", "title")}
    if isinstance(schema, list):
        return [_shape(v) for v in schema]
    return schema


def _tools() -> dict:
    import serve_api
    doc = serve_api.schema()
    tiers, purposes = C.query_tiers(doc)
    catalog = K.Catalog(routes=C.build_routes(serve_api.app.openapi(), tiers, purposes, "query"))
    by_name = {t.name: t for t in T.build_tool_list(catalog)}
    routes = {t.name: t.route_key for t in T.NAMED}
    out = {}
    for name in TOOLS:
        tool = by_name[name]
        ann = tool.annotations
        out[name] = {
            "route": routes[name],
            "tier": catalog.routes[routes[name]].tier if routes[name] else "read",
            "read_only": ann.read_only_hint,
            "destructive": bool(ann.destructive_hint),
            "open_world": ann.open_world_hint,
            "asks_the_user": tool.meta is not None,
            "input_schema": _shape(tool.input_schema),
        }
    return out


def _outputs(monkeypatch) -> dict:
    """The field names the two routes and noetrix_health answer with, from real calls
    into the app against a stand-in pipeline (no index, no model)."""
    import serve_api
    doc = SimpleNamespace(id="c1", text="evidence", metadata={}, debug={}, rerank_score=1.0, score=0.0,
                          source_label="")
    rows = {"ids": ["c1"], "documents": ["evidence"], "metadatas": [{}]}
    failing = {"on": False}

    def search(q, **kw):
        if failing["on"]:
            raise ValueError("bad option")
        return [doc], {}
    rag = SimpleNamespace(
        presets={}, search=search,
        retriever=SimpleNamespace(_get_collection=lambda: SimpleNamespace(get=lambda **kw: rows)),
        parent_ctx=SimpleNamespace(_load=lambda: {"p1": {"text": "section", "parent_id": "p1"}}))
    monkeypatch.setitem(serve_api._STATE, "rag", rag)
    monkeypatch.setattr(serve_api.app.state, "guard_settings", None)   # read again, from this test's environment
    client = TestClient(serve_api.app, base_url=QUERY_URL)
    defaults = _example()["mcp"]["search_defaults"]

    def post(body):
        r = client.post("/search", json=body)
        assert r.status_code == 200, r.text
        return r.json()
    found = post({"q": "x", **defaults})
    failing["on"] = True
    refused = post({"q": "x", **defaults})

    def get(cid):
        r = client.get(f"/chunks/{cid}")
        assert r.status_code == 200, r.text
        return r.json()
    return {
        "POST /search": {"answer": sorted(found), "result": sorted(found["results"][0]),
                         "error_answer": sorted(refused)},
        "GET /chunks/{chunk_id}": {"chunk": sorted(get("c1")), "parent_section": sorted(get("parent:p1"))},
        "noetrix_health": _health(monkeypatch, client),
    }


def _health(monkeypatch, client) -> dict:
    """The field names noetrix_health answers with, and those of :8051's own GET /health inside it, while :8051
    is ready, failed to build and is not running. The console is a stand-in, answering (the tool keeps two fields of
    its map) and refusing the call, as either service does without its token."""
    import serve_api
    console_map = SimpleNamespace(status_code=200, json=lambda: {"service": "", "version": "", "endpoints": {}})
    refusal = SimpleNamespace(status_code=401, json=lambda: {"detail": ""})

    def report(ready=False, boot_error=None, running=True, console=console_map) -> dict:
        def request(method, url, **kw):
            if url.startswith(CONSOLE_URL):
                return console
            if not running:
                raise requests.ConnectionError("refused")
            return client.request(method, url, headers=kw["headers"])
        monkeypatch.setattr(K.requests, "request", request)
        monkeypatch.setitem(serve_api._STATE, "ready", ready)
        monkeypatch.setitem(serve_api._STATE, "boot_error", boot_error)
        services = K.Services(QUERY_URL, CONSOLE_URL, {"default": 1})
        return json.loads(T.health(K.Catalog(), services, list(TOOLS)).text)
    ready = report(ready=True)
    return {
        "answer": sorted(ready), "tools": sorted(ready["tools"]),
        "console": {"answering": sorted(ready["console"]), "refusing": sorted(report(console=refusal)["console"])},
        "query_api": {"ready": sorted(ready["query_api"]),
                      "failed": sorted(report(boot_error="ValueError: bad config")["query_api"]),
                      "not_running": sorted(report(running=False)["query_api"])},
    }


def surface(monkeypatch, tmp_path) -> dict:
    # Anything that looks for config.yaml in the working folder finds the shipped example,
    # never a machine config. RAG_API_TOKEN stays as conftest set it: "", no token.
    shutil.copyfile(ROOT / "config.example.yaml", tmp_path / "config.yaml")
    monkeypatch.chdir(tmp_path)
    cfg = _example()
    requirements = (ROOT / "requirements.txt").read_bytes().replace(b"\r\n", b"\n")   # git may check it out as CRLF
    outputs = _outputs(monkeypatch)       # first: it installs the stand-in pipeline GET /schema reads presets from
    return {
        "tools": _tools(),
        "outputs": outputs,
        "config": {"mcp.search_defaults": cfg["mcp"]["search_defaults"], "retrieval": cfg["retrieval"]},
        "requirements_sha256": hashlib.sha256(requirements).hexdigest(),
    }


def _differences(old, new, path="") -> list[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for k in sorted(set(old) | set(new), key=str):
            where = f"{path}.{k}" if path else str(k)
            if k not in new:
                out.append(f"{where}: removed")
            elif k not in old:
                out.append(f"{where}: added")
            else:
                out += _differences(old[k], new[k], where)
        return out
    return [] if old == new else [f"{path}: {json.dumps(old)} -> {json.dumps(new)}"]


def test_the_mcp_surface_matches_its_snapshot(monkeypatch, tmp_path):
    now = json.loads(json.dumps(surface(monkeypatch, tmp_path)))       # tuples and the like as JSON sees them
    ratchet.rewrite_if_asked(SNAPSHOT, json.dumps(now, indent=2, sort_keys=True) + "\n", "NOETRIX_UPDATE_MCP_SURFACE")
    assert SNAPSHOT.is_file(), f"{SNAPSHOT.name} is missing: run with NOETRIX_UPDATE_MCP_SURFACE=1 to write it"
    old = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    changed = _differences(old, now)
    assert not changed, (
        "what an MCP client relies on changed:\n  " + "\n  ".join(changed[:40])
        + "\nIf this is intended, rerun with NOETRIX_UPDATE_MCP_SURFACE=1 and add a line under "
          "'Changes for MCP clients' in CHANGELOG.md in the same commit.")


def test_the_snapshot_test_catches_a_renamed_argument(monkeypatch, tmp_path):
    """The check above is only worth having if it fails: rename one search argument
    and one answer field in a copy of the surface and both must be reported."""
    now = json.loads(json.dumps(surface(monkeypatch, tmp_path)))
    renamed = json.loads(json.dumps(now))
    props = renamed["tools"]["noetrix_search"]["input_schema"]["properties"]
    props["query"] = props.pop("q")
    renamed["outputs"]["POST /search"]["result"] = ["identifier" if f == "id" else f
                                                    for f in renamed["outputs"]["POST /search"]["result"]]
    changed = _differences(now, renamed)
    assert any(c.startswith("tools.noetrix_search.input_schema.properties.q: removed") for c in changed)
    assert any(c.startswith("tools.noetrix_search.input_schema.properties.query: added") for c in changed)
    assert any(c.startswith("outputs.POST /search.result:") for c in changed)


def test_an_argument_named_like_an_annotation_stays_in_the_snapshot():
    """Only a schema's own prose is dropped: an argument called `title` or
    `description` is part of the surface like any other."""
    schema = {"type": "object", "title": "SearchIn", "description": "prose",
              "properties": {"title": {"type": "string", "title": "Title"},
                             "description": {"type": "string", "description": "prose"}}}
    assert _shape(schema) == {"type": "object",
                              "properties": {"title": {"type": "string"}, "description": {"type": "string"}}}


def test_the_check_keeps_the_empty_token_sentinel(monkeypatch, tmp_path):
    """conftest sets RAG_API_TOKEN to "" because load_dotenv never overrides a variable
    that exists: deleting it would let a developer's .env fill it, and the guard would
    answer every call here with a 401."""
    surface(monkeypatch, tmp_path)
    assert os.environ.get("RAG_API_TOKEN") == ""
