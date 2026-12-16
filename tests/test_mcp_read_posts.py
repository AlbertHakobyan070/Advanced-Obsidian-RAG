"""The MCP bridge does not take a service's word that a POST is a read.

A read tool runs without asking the user, so a POST mislabelled "read" (as
POST /api/providers/models was: it sends a stored key over the network) would be an
op a prompt injection can fire unprompted. src/mcp_bridge/catalog.py serves every
non-GET route outside READ_POSTS as mutating, whatever its service declares.
"""
from src.mcp_bridge.catalog import READ_POSTS, build_routes, norm_key, vetted_tier


def test_a_post_outside_the_list_is_never_read():
    assert vetted_tier("POST /api/providers/models", "read") == "mutating"
    assert vetted_tier("POST /api/fetch-engines/{name}/check", "read") == "mutating"
    assert vetted_tier("DELETE /anything", "read") == "mutating"
    assert vetted_tier("POST /search", "read") == "read"
    assert vetted_tier("GET /api/jobs/{jid}", "read") == "read"
    assert vetted_tier("POST /api/documents/delete", "destructive") == "destructive"


def test_build_routes_serves_the_vetted_tier():
    body = {"requestBody": {"content": {"application/json": {"schema": {
        "type": "object", "properties": {"id": {"type": "string"}}}}}}}
    openapi = {"paths": {"/api/new/thing": {"post": body}, "/search": {"post": body}}}
    tiers = {"POST /api/new/thing": "read", "POST /search": "read"}
    routes = build_routes(openapi, tiers, {}, "console")
    assert routes["POST /api/new/thing"].tier == "mutating"
    assert routes["POST /search"].tier == "read"


def test_every_read_post_the_services_declare_today_is_on_the_list(management_module):
    """So the list elevates only what is added later, not what is reviewed today."""
    import importlib
    console = management_module.api_schema()["endpoints"]
    declared = {norm_key(k) for k, e in console.items()
                if e.get("permission") == "read" and not k.startswith("GET ")}
    try:
        serve = importlib.import_module("serve_api").ROUTE_PERMISSIONS
        declared |= {norm_key(k) for k, t in serve.items() if t == "read" and not k.startswith("GET ")}
    except ImportError:                      # serve_api's dependencies absent: the console half still runs
        pass
    assert declared <= {norm_key(k) for k in READ_POSTS}, declared - {norm_key(k) for k in READ_POSTS}
    # and the two routes this release moved off read stay off it
    assert "POST /api/providers/models" not in READ_POSTS
    assert norm_key("POST /api/fetch-engines/{name}/check") not in {norm_key(k) for k in READ_POSTS}
