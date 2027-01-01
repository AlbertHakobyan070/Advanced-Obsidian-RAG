"""The request guard (src/utils/http_guard.py), against a tiny app of its own.

The checks run Host -> Origin -> token -> serve-only, and every refusal is JSON naming
the setting that would let the request through.
"""
from dataclasses import replace

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.mcp_bridge.catalog import norm_key
from src.utils.config_loader import Config, expand_env
from src.utils.http_guard import (LOOPBACK_HOSTS, TOKEN_ENV, GuardSettings, auth_headers,
                                  guard_settings, install_guard, read_token)

CONSOLE = "http://127.0.0.1:8052"


def _settings(token=None, hosts=(), origins=()):
    return GuardSettings(allowed_hosts=LOOPBACK_HOSTS | set(hosts),
                         allowed_origins=frozenset({CONSOLE, *origins}), token=token)


def _client(settings, exempt=(), base_url="http://127.0.0.1:8051"):
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.get("/")
    def page():
        return {"page": True}

    @app.get("/data")
    def read():
        return {"data": 1}

    @app.post("/data")
    def write():
        return {"written": True}

    install_guard(app, lambda: settings, exempt=exempt)
    return TestClient(app, base_url=base_url)


# ---- the token and the settings ----

@pytest.mark.parametrize("raw, token", [(None, None), ("", None), ("   ", None), (" s3cret ", "s3cret")])
def test_an_empty_token_is_no_token(monkeypatch, raw, token):
    if raw is None:
        monkeypatch.delenv(TOKEN_ENV, raising=False)
    else:
        monkeypatch.setenv(TOKEN_ENV, raw)
    assert read_token() == token
    assert auth_headers() == ({"Authorization": f"Bearer {token}"} if token else {})


def test_settings_pin_the_console_and_the_service_and_add_the_listed_names(monkeypatch, tmp_path):
    monkeypatch.setenv(TOKEN_ENV, "s3cret")
    cfg = Config({"webui": {"port": 8052},
                  "security": {"allowed_hosts": ["NAS.lan"], "allowed_origins": ["http://nas.lan:8052/"]}},
                 tmp_path)
    s = guard_settings(cfg, own_port=8051)
    assert s.allowed_hosts == LOOPBACK_HOSTS | {"nas.lan"}
    assert s.allowed_origins == {"http://localhost:8051", "http://127.0.0.1:8051",
                                 "http://localhost:8052", "http://127.0.0.1:8052", "http://nas.lan:8052"}
    assert s.token == "s3cret"


def test_a_config_without_the_security_block_allows_loopback_only(monkeypatch, tmp_path):
    monkeypatch.setenv(TOKEN_ENV, "")
    s = guard_settings(Config({}, tmp_path), own_port=8051)
    assert s.allowed_hosts == LOOPBACK_HOSTS and s.token is None
    assert "http://127.0.0.1:8052" in s.allowed_origins       # webui.port's default


def test_a_security_value_that_is_not_a_list_is_an_error(tmp_path):
    cfg = Config({"security": {"allowed_hosts": "nas.lan"}}, tmp_path)
    with pytest.raises(ValueError, match="security.allowed_hosts.*list of strings"):
        guard_settings(cfg, own_port=8051)


def test_a_malformed_security_value_is_a_json_500_naming_the_setting(tmp_path):
    cfg = Config({"security": {"allowed_origins": "http://nas.lan"}}, tmp_path)
    app = FastAPI()
    install_guard(app, lambda: guard_settings(cfg, own_port=8051))
    r = TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False).get("/data")
    assert r.status_code == 500 and r.json()["guard"] == "config"
    assert "ValueError" in r.json()["error"] and "security.allowed_origins" in r.json()["error"]
    assert app.state.guard_settings is None             # read again once the config is fixed


def test_settings_are_read_on_the_first_request_and_kept_until_reset():
    calls = []
    app = FastAPI()

    @app.get("/data")
    def read():
        return {"data": 1}

    install_guard(app, lambda: calls.append(1) or _settings())
    assert calls == [] and app.state.guard_settings is None    # nothing read at install
    client = TestClient(app, base_url="http://127.0.0.1")
    client.get("/data")
    client.get("/data")
    assert calls == [1]
    app.state.guard_settings = None
    client.get("/data")
    assert calls == [1, 1]


def test_the_lifespan_passes_through():
    started = []
    app = FastAPI(on_startup=[lambda: started.append(True)])
    install_guard(app, _settings)
    with TestClient(app, base_url="http://127.0.0.1"):
        pass
    assert started == [True]


# ---- 1. Host ----

@pytest.mark.parametrize("host", ["127.0.0.1:8051", "localhost:8051", "LocalHost", "[::1]:8051"])
def test_loopback_hosts_are_allowed(host):
    assert _client(_settings()).get("/data", headers={"Host": host}).status_code == 200


def test_another_host_is_refused_naming_the_setting_unless_listed():
    r = _client(_settings(), base_url="http://evil.example:8051").get("/health")
    assert r.status_code == 400
    assert r.json() == {"guard": "host", "error": "Host 'evil.example' is not allowed; add it to "
                                                  "security.allowed_hosts in config.yaml"}
    assert _client(_settings(hosts={"nas.lan"}), base_url="http://nas.lan:8051").get("/data").status_code == 200


def test_a_missing_or_malformed_host_is_refused():
    client = _client(_settings())
    assert client.get("/data", headers={"Host": ""}).status_code == 400
    assert client.get("/data", headers={"Host": "[::1"}).status_code == 400


# ---- 2. Origin ----

def test_a_post_from_the_console_origin_or_with_no_origin_passes():
    client = _client(_settings())
    assert client.post("/data", headers={"Origin": CONSOLE}).status_code == 200
    assert client.post("/data").status_code == 200


@pytest.mark.parametrize("origin", ["http://127.0.0.1:8888", "http://localhost:8888", "https://evil.example",
                                    "null"])
def test_a_post_from_another_origin_is_refused_naming_the_setting(origin):
    r = _client(_settings()).post("/data", headers={"Origin": origin})
    assert r.status_code == 403
    assert r.json() == {"guard": "origin", "error": f"Origin {origin!r} may not send POST requests here; "
                                                    "add it to security.allowed_origins in config.yaml"}


def test_a_listed_origin_and_the_request_s_own_origin_pass():
    assert _client(_settings(origins={"http://nas.lan:8052"})).post(
        "/data", headers={"Origin": "http://nas.lan:8052"}).status_code == 200
    # A page this server served itself, whatever port it is published on (a remapped container).
    assert _client(_settings(), base_url="http://127.0.0.1:9052").post(
        "/data", headers={"Origin": "http://127.0.0.1:9052"}).status_code == 200


def test_a_read_is_not_origin_checked():
    assert _client(_settings()).get("/data", headers={"Origin": "https://evil.example"}).status_code == 200


# ---- 3. Token ----

def test_no_token_set_means_no_token_check():
    assert _client(_settings(token=None)).get("/data").status_code == 200


def test_a_set_token_is_required_and_compared():
    client = _client(_settings(token="s3cret"))
    missing = client.get("/data")
    assert missing.status_code == 401 and missing.headers["www-authenticate"] == "Bearer"
    assert missing.json() == {"guard": "token", "error": "missing or wrong bearer token: send "
                              "'Authorization: Bearer <token>' with the value of RAG_API_TOKEN "
                              "from the server's .env"}
    assert client.get("/data", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/data", headers={"Authorization": "Basic s3cret"}).status_code == 401
    assert client.get("/data", headers={"Authorization": "Bearer s3crét".encode()}).status_code == 401
    assert client.get("/data", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert client.get("/data", headers={"Authorization": "bearer s3cret"}).status_code == 200


def test_health_preflights_and_the_listed_routes_need_no_token():
    client = _client(_settings(token="s3cret"), exempt={("get", "/")})
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    assert client.options("/data").status_code != 401
    # an exemption is per method, not per path
    assert client.post("/health").status_code == 401


def test_the_checks_run_host_then_origin_then_token():
    s = _settings(token="s3cret")
    assert _client(s, base_url="http://evil.example").post(
        "/data", headers={"Origin": "https://evil.example"}).json()["guard"] == "host"
    assert _client(s).post("/data", headers={"Origin": "https://evil.example"}).json()["guard"] == "origin"


# ---- 4. security.serve_only ----

LOCAL = ("127.0.0.1", 50000)


def _serving(client=LOCAL, token=None, routes=(), guard_routes=True):
    """A service with security.serve_only on, called from `client`. POST /search is a read the
    bridge has reviewed (READ_POSTS); no write to /config is."""
    app = FastAPI()
    for method, path in (("GET", "/health"), ("GET", "/schema"), ("GET", "/stats"), ("GET", "/chunks/{chunk_id}"),
                         ("POST", "/search"), ("POST", "/config"), ("PUT", "/config"), ("DELETE", "/config")):
        app.add_api_route(path, lambda: {"ran": True}, methods=[method])
    settings = replace(_settings(token=token), serve_only=True,
                       serve_only_routes=frozenset(norm_key(r) for r in routes))
    install_guard(app, lambda: settings, guard_routes=guard_routes)
    return TestClient(app, base_url="http://127.0.0.1:8051", client=client)


def _refused(response) -> tuple[int, str]:
    return response.status_code, response.json()["guard"]


@pytest.mark.parametrize("token", [None, "s3cret"])
def test_serve_only_answers_reads_and_refuses_everything_else(token):
    """With no token set (the default) as well as after a good one: the token check used to
    be the last, and both ways out of it must still reach this one."""
    client = _serving(token=token)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    for method, path in (("GET", "/stats"), ("GET", "/chunks/c1"), ("POST", "/search"), ("GET", "/openapi.json"),
                         ("HEAD", "/openapi.json"), ("GET", "/health")):
        assert client.request(method, path, headers=headers).status_code == 200, (method, path)
    # a write, a write by another method, a POST no route takes, and a method nobody reviewed
    for method, path in (("POST", "/config"), ("PUT", "/config"), ("DELETE", "/config"), ("POST", "/stats"),
                         ("POST", "/config/"), ("POST", "/nowhere"), ("PROPFIND", "/stats")):
        r = client.request(method, path, headers=headers)
        assert _refused(r) == (403, "serve_only"), (method, path)
        assert "security.serve_only" in r.json()["error"] and f"{method} {path}" in r.json()["error"]


def test_serve_only_routes_narrows_the_reads_but_not_what_the_bridge_starts_from():
    client = _serving(routes=["POST /search", "GET /chunks/{id}"])       # the parameter's name does not matter
    for method, path in (("POST", "/search"), ("GET", "/chunks/c1"), ("GET", "/health"), ("GET", "/schema"),
                         ("GET", "/openapi.json")):
        assert client.request(method, path).status_code == 200, (method, path)
    for path in ("/stats", "/docs", "/nowhere"):
        r = client.get(path)
        assert _refused(r) == (403, "serve_only"), path
        assert "security.serve_only_routes" in r.json()["error"]


def test_listing_a_write_does_not_open_it():
    assert _refused(_serving(routes=["POST /config"]).post("/config")) == (403, "serve_only")


def test_the_route_rule_applies_only_where_a_service_asks_for_it():
    """The MCP server's HTTP mode has one endpoint, POST /mcp: it takes the address rule below,
    not this one."""
    assert _serving(guard_routes=False).post("/config").status_code == 200


@pytest.mark.parametrize("guard_routes", [True, False])
@pytest.mark.parametrize("host, here", [
    ("127.0.0.1", True), ("127.0.0.53", True), ("::1", True),
    ("192.168.1.20", False), ("172.18.0.1", False), ("::ffff:192.168.1.20", False), ("not-an-address", False)])
def test_with_no_token_serve_only_answers_this_machine_alone(host, here, guard_routes):
    client = _serving(client=(host, 50000), guard_routes=guard_routes)
    r = client.get("/stats")
    if here:
        assert r.status_code == 200
    else:
        assert _refused(r) == (403, "token")
        assert TOKEN_ENV in r.json()["error"] and host in r.json()["error"]
    assert client.options("/stats").status_code == (405 if here else 403)       # no way in for a stranger either
    assert client.get("/health").status_code == 200                      # probes, from anywhere, as before


def test_a_caller_the_server_cannot_place_counts_as_remote():
    assert _refused(_serving(client=None).get("/stats")) == (403, "token")


def test_a_token_opens_serve_only_to_other_machines():
    client = _serving(client=("192.168.1.20", 50000), token="s3cret")
    assert client.get("/stats", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert client.get("/stats").status_code == 401
    assert _refused(client.post("/config", headers={"Authorization": "Bearer s3cret"})) == (403, "serve_only")


def test_without_serve_only_neither_rule_applies():
    app = FastAPI()
    app.add_api_route("/config", lambda: {"ran": True}, methods=["POST"])
    install_guard(app, _settings, guard_routes=True)
    remote = TestClient(app, base_url="http://127.0.0.1:8051", client=("192.168.1.20", 50000))
    assert remote.post("/config").status_code == 200


def test_the_serve_only_settings_are_read_from_the_config(tmp_path):
    for tree in ({}, {"security": None}, {"security": {}}):       # no block, or nothing in it
        off = guard_settings(Config(tree, tmp_path), own_port=8051)
        assert (off.serve_only, off.serve_only_routes) == (False, frozenset())
    on = guard_settings(Config({"security": {"serve_only": True, "serve_only_routes": [
        "POST /search", "GET /outline/{source}"]}}, tmp_path), own_port=8051)
    assert (on.serve_only, on.serve_only_routes) == (True, {"POST /search", "GET /outline/{}"})


@pytest.mark.parametrize("value", ["true", "yes", "", None, 1])
def test_a_serve_only_value_that_is_not_true_or_false_is_an_error(tmp_path, value):
    """Never read as off: whoever wrote it meant to lock the install down."""
    with pytest.raises(ValueError, match="security.serve_only in config.yaml must be true or false"):
        guard_settings(Config({"security": {"serve_only": value}}, tmp_path), own_port=8051)


@pytest.mark.parametrize("text", ["security:\n  - serve_only: true", "security:\n  serve_only true",
                                  "security: false", "security: 0", "security: []", "security: ''"])
def test_a_security_block_that_yaml_reads_as_something_else_is_an_error(tmp_path, text):
    """A stray dash or a missing colon: every setting in the block would count as unset."""
    with pytest.raises(ValueError, match="security in config.yaml must hold"):
        guard_settings(Config(yaml.safe_load(text), tmp_path), own_port=8051)


@pytest.mark.parametrize("value", [None, False, 0, "", {}, "POST /search"])       # None: nothing after the name
def test_a_route_list_that_is_no_list_is_an_error_and_never_opens_every_route(tmp_path, value):
    with pytest.raises(ValueError, match="security.serve_only_routes in config.yaml must be a list of strings"):
        guard_settings(Config({"security": {"serve_only": True, "serve_only_routes": value}}, tmp_path), own_port=8051)


@pytest.mark.parametrize("block", [{"allowed_hosts": "${OOPS}"}, {"serve_only": "${OOPS}"},
                                   {"serve_only": True, "serve_only_routes": "${OOPS}"}])
def test_a_wrong_value_is_quoted_as_the_file_has_it(monkeypatch, tmp_path, block):
    """The guard answers with this error before it asks for a token, and a ${VAR} may stand for a secret."""
    monkeypatch.setenv("OOPS", "s3cret")
    with pytest.raises(ValueError) as e:
        guard_settings(Config(expand_env({"security": block}), tmp_path, raw={"security": block}), own_port=8051)
    assert "'${OOPS}'" in str(e.value) and "s3cret" not in str(e.value)


def test_an_empty_value_for_the_host_and_origin_lists_still_adds_no_names(tmp_path):
    """Empty is their closed side, so an install that has one there keeps working."""
    empty = Config({"security": {"allowed_hosts": False, "allowed_origins": ""}}, tmp_path)
    assert guard_settings(empty, own_port=8051) == guard_settings(Config({}, tmp_path), own_port=8051)


# ---- installed on the two services ----

@pytest.fixture
def console(management_module, monkeypatch, tmp_path):
    """manage_api with the two blind-POST targets stubbed, so a guard that let one
    through would hit a recorder instead of restarting a real :8051 or writing a real
    inbox. The guard's cached settings are reset to read this test's environment."""
    m = management_module
    reached = []
    monkeypatch.setattr(m, "_restart_rag_api", lambda: reached.append("restart") or {"port": 8051})
    monkeypatch.setattr(m, "_inbox", lambda: reached.append("upload") or tmp_path)
    monkeypatch.setitem(m.app.state._state, "guard_settings", None)
    return TestClient(m.app, base_url="http://127.0.0.1:8052"), reached


@pytest.mark.parametrize("origin", ["https://evil.example", "http://localhost:8888"])
def test_a_foreign_page_can_neither_restart_the_query_api_nor_upload(console, origin):
    client, reached = console
    restart = client.post("/api/service/restart", headers={"Origin": origin})
    upload = client.post("/api/upload", headers={"Origin": origin}, files={"files": ("x.md", b"x")})
    assert (restart.status_code, upload.status_code) == (403, 403)
    assert restart.json()["guard"] == upload.json()["guard"] == "origin"
    assert reached == []
    # the console's own page still can
    assert client.post("/api/service/restart", headers={"Origin": CONSOLE}).status_code == 200
    assert reached == ["restart"]


def test_both_services_refuse_a_host_that_is_not_loopback(console, monkeypatch):
    import serve_api
    monkeypatch.setitem(serve_api.app.state._state, "guard_settings", None)
    query = TestClient(serve_api.app, base_url="http://rebound.example:8051")
    assert query.get("/health").status_code == 400
    assert TestClient(serve_api.app, base_url="http://127.0.0.1:8051").get("/health").status_code == 200
    client, _ = console
    assert TestClient(client.app, base_url="http://rebound.example:8052").get("/api/schema").status_code == 400


def test_with_a_token_set_the_query_api_401_still_carries_cors_headers(monkeypatch):
    """The console reads :8051 from another port, so a refusal without CORS headers
    would reach its page as an opaque network error instead of a 401 to act on."""
    from types import SimpleNamespace
    import serve_api
    monkeypatch.setenv(TOKEN_ENV, "s3cret")
    monkeypatch.setitem(serve_api.app.state._state, "guard_settings", None)
    monkeypatch.setitem(serve_api._STATE, "rag", SimpleNamespace(presets={}))
    client = TestClient(serve_api.app, base_url="http://127.0.0.1:8051")
    refused = client.get("/schema", headers={"Origin": CONSOLE})
    assert refused.status_code == 401 and refused.json()["guard"] == "token"
    assert refused.headers["access-control-allow-origin"] == CONSOLE
    assert client.get("/health").status_code == 200                       # probes need no token
    assert client.get("/schema", headers={"Origin": CONSOLE, "Authorization": "Bearer s3cret"}).status_code == 200


def test_with_a_token_set_the_console_page_loads_but_its_api_needs_the_token(console, monkeypatch):
    client, _ = console
    monkeypatch.setenv(TOKEN_ENV, "s3cret")          # before the first request: settings are read then
    assert client.get("/").status_code == 200
    assert client.get("/api/schema").status_code == 401
    assert client.get("/api/schema", headers={"Authorization": "Bearer s3cret"}).status_code == 200


# ---- CORS answers only the origins the guard trusts (review 0.36, item 3) ----

def test_cors_reads_are_open_only_to_the_origins_the_guard_pins(console, monkeypatch):
    """CORS trusted every localhost port, while the guard pins write origins and never checks
    Origin on a read: with no token set (the default) a page on any other local port (Jupyter's
    :8888, a dev server) could READ /history, /api/settings, job logs. Both services now give
    the CORS header to the guard's origins only, and the console page still reads :8051."""
    import serve_api
    monkeypatch.setitem(serve_api.app.state._state, "guard_settings", None)
    query = TestClient(serve_api.app, base_url="http://127.0.0.1:8051")
    client, _ = console
    for c, path in ((query, "/health"), (client, "/api/schema")):
        assert c.get(path, headers={"Origin": CONSOLE}).headers.get("access-control-allow-origin") == CONSOLE
        foreign = c.get(path, headers={"Origin": "http://localhost:8888"})
        assert "access-control-allow-origin" not in foreign.headers, path
        pre = c.options(path, headers={"Origin": "http://localhost:8888", "Access-Control-Request-Method": "GET"})
        assert pre.status_code == 400 and "access-control-allow-origin" not in pre.headers
    # the console page's JSON POST to :8051 is preflighted, and passes
    pre = query.options("/query", headers={"Origin": CONSOLE, "Access-Control-Request-Method": "POST",
                                           "Access-Control-Request-Headers": "content-type"})
    assert pre.status_code == 200 and pre.headers["access-control-allow-origin"] == CONSOLE


def test_cors_answers_an_origin_listed_in_security_allowed_origins(console, monkeypatch):
    client, _ = console
    monkeypatch.setitem(client.app.state._state, "guard_settings", _settings(origins={"http://nas.lan:8052"}))
    r = client.get("/api/schema", headers={"Origin": "http://nas.lan:8052/"})
    assert r.headers.get("access-control-allow-origin") == "http://nas.lan:8052/"
