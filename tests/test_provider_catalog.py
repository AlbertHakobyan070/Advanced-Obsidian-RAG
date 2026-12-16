"""The built-in LM provider catalog (0.35) and what it drives.

- src/llm/provider_catalog.py: one registry of provider presets (endpoint, protocol, key env, docs,
  the `reasoning_effort` levels the provider documents, its max-tokens parameter). No model ids:
  those come from the provider's live /models list, so the catalog never ships a stale one.
- LLMClient: a `providers:` entry's `reasoning_efforts` and `max_tokens_param`, and a per-request
  effort that is refused with a readable error where the backend does not take it.
- manage_api: the catalog merged with config.yaml and .env state, a provider block written into
  config.yaml (comments kept, read back before it is kept), the live model list, the key allowlist.

Offline: fake SDK clients, temp config files; no network.
"""
import errno
import json
import os
import re

import pytest
import yaml

from src.llm import provider_catalog as PC
from src.llm.llm_client import EFFORTS, REASONING_EFFORTS, LLMClient
from src.utils.config_loader import Config, load_config


# ---- the catalog ------------------------------------------------------------------------------

def test_every_entry_is_complete_and_consistent():
    ids = [e["id"] for e in PC.CATALOG]
    assert len(ids) == len(set(ids))
    for e in PC.CATALOG:
        assert re.fullmatch(r"[a-z][a-z0-9_]{1,30}", e["id"]), e["id"]
        assert e["id"] not in LLMClient.RESERVED_PROVIDERS, e["id"]
        assert e["group"] in PC.GROUPS, e
        assert e["kind"] in ("openai", "anthropic"), e
        assert e["label"] and e["description"], e
        url = e["base_url"]
        assert url.startswith("https://") or re.match(r"http://(localhost|127\.0\.0\.1):\d+", url), url
        env = e.get("api_key_env")
        assert env is None or re.fullmatch(r"[A-Z][A-Z0-9_]{2,63}", env), env
        assert set(e.get("reasoning_efforts") or ()) <= set(REASONING_EFFORTS), e
        assert e.get("max_tokens_param", "max_tokens") in ("max_tokens", "max_completion_tokens")
        assert "model" not in e, f"{e['id']}: model ids come from the live list, not the catalog"
        assert e.get("docs_url") is None or e["docs_url"].startswith("https://"), e


def test_the_requested_providers_are_in_it():
    for want in ("deepseek", "kimi", "huggingface", "openai_api", "mistral", "grok", "nvidia_nim",
                 "openrouter", "opencode_zen", "groq", "gemini_api", "claude", "ollama"):
        assert PC.entry(want), want


def test_local_servers_need_no_key_and_hosted_ones_do():
    for e in PC.CATALOG:
        if e["group"] == "local":
            assert e.get("api_key_env") is None or e.get("api_key_optional"), e["id"]
        else:
            assert e.get("api_key_env"), e["id"]


def test_a_block_carries_the_catalog_facts_and_the_chosen_model():
    block = PC.provider_block("openai_api", model="gpt-x")
    assert block == {"label": "OpenAI", "kind": "openai", "base_url": "https://api.openai.com/v1",
                     "model": "gpt-x", "api_key_env": "OPENAI_API_KEY",
                     "max_tokens_param": "max_completion_tokens",
                     "reasoning_efforts": ["low", "medium", "high"]}
    assert PC.provider_block("ollama", model="llama3", base_url="http://127.0.0.1:11435/v1")["base_url"] \
        == "http://127.0.0.1:11435/v1"
    with pytest.raises(ValueError, match="model"):
        PC.provider_block("openai_api", model="")
    with pytest.raises(ValueError, match="not in the catalog"):
        PC.provider_block("nope", model="m")


# ---- the LLM client -----------------------------------------------------------------------------

def _client(spec, effort=None, model="m1"):
    cfg = Config({"providers": {"p": {"kind": "openai", "base_url": "http://127.0.0.1:9/v1",
                                      "model": model, **spec}},
                  "generation": {"provider": "p", "max_tokens": 100}}, ".")
    return LLMClient.from_provider_override(cfg, "p", model=None, effort=effort)


def test_reasoning_effort_goes_out_only_where_the_provider_lists_it():
    c = _client({"reasoning_efforts": ["low", "high"]}, effort="high")
    assert c._openai_request("s", "u", 0.1, 50)["reasoning_effort"] == "high"
    assert c.efforts() == ["low", "high"]
    plain = _client({})
    assert "reasoning_effort" not in plain._openai_request("s", "u", 0.1, 50)
    assert plain.efforts() == []


def test_a_per_request_effort_the_backend_does_not_take_is_refused():
    with pytest.raises(ValueError, match="does not take effort 'max'.*low, high"):
        _client({"reasoning_efforts": ["low", "high"]}, effort="max")
    with pytest.raises(ValueError, match="takes no effort"):
        _client({}, effort="low")


def test_max_completion_tokens_replaces_max_tokens_when_the_entry_says_so():
    body = _client({"max_tokens_param": "max_completion_tokens"})._openai_request("s", "u", 0.1, 77)
    assert body["max_completion_tokens"] == 77 and "max_tokens" not in body
    assert _client({})._openai_request("s", "u", 0.1, 77)["max_tokens"] == 77


def test_bad_registry_values_fail_at_build_time():
    with pytest.raises(ValueError, match="reasoning_efforts"):
        _client({"reasoning_efforts": ["turbo"]})
    with pytest.raises(ValueError, match="max_tokens_param"):
        _client({"max_tokens_param": "tokens"})


def test_claude_efforts_come_from_the_claude_rules():
    cfg = Config({"providers": {"claude": {"kind": "anthropic", "model": "claude-opus-5-5",
                                           "api_key_env": "TEST_NO_SUCH_KEY_ENV", "api_key_optional": True}},
                  "generation": {"provider": "claude"}}, ".")
    c = LLMClient.from_provider_override(cfg, "claude", effort="max")
    assert c.effort == "max" and c.efforts() == list(EFFORTS)


# ---- manage_api ---------------------------------------------------------------------------------

CFG_TEXT = """\
# head comment
providers:
  freellmapi:                       # the local proxy
    kind: openai
    base_url: "http://localhost:3001/v1"
    model: "auto"

  # ---- vendors ----
  claude:
    kind: anthropic
    model: "claude-opus-5-5"
    api_key_env: ANTHROPIC_API_KEY

generation:
  provider: freellmapi
"""


def test_adding_a_provider_writes_a_block_and_keeps_every_comment(tmp_path, management_module):
    path = tmp_path / "c.yaml"
    path.write_text(CFG_TEXT, encoding="utf-8")
    management_module._add_provider_block(path, "groq", PC.provider_block("groq", model="openai/gpt-oss-120b"))
    text = path.read_text(encoding="utf-8")
    for comment in ("# head comment", "# the local proxy", "# ---- vendors ----"):
        assert comment in text
    data = yaml.safe_load(text)
    assert data["providers"]["groq"]["model"] == "openai/gpt-oss-120b"
    assert data["providers"]["groq"]["reasoning_efforts"] == ["low", "medium", "high"]
    assert list(data["providers"]) == ["freellmapi", "claude", "groq"]
    assert data["generation"] == {"provider": "freellmapi"}
    with pytest.raises(ValueError, match="already"):
        management_module._add_provider_block(path, "claude", {"kind": "anthropic", "model": "x"})


def test_a_models_entry_is_appended_to_the_picker_list(tmp_path, management_module):
    path = tmp_path / "c.yaml"
    path.write_text(CFG_TEXT, encoding="utf-8")
    m = management_module
    m._pin_provider_model(path, "claude", "claude-haiku-5-5")      # no models: yet
    m._pin_provider_model(path, "claude", "claude-sonnet-5-5")
    m._pin_provider_model(path, "claude", "claude-sonnet-5-5")     # already there: no change
    models = yaml.safe_load(path.read_text(encoding="utf-8"))["providers"]["claude"]["models"]
    assert models == [{"id": "claude-haiku-5-5"}, {"id": "claude-sonnet-5-5"}]


def test_the_catalog_view_marks_what_is_configured_and_keyed(monkeypatch, tmp_path, management_module):
    cfg = Config({"providers": {"groq": {"kind": "openai", "base_url": "https://api.groq.com/openai/v1",
                                         "model": "openai/gpt-oss-20b", "api_key_env": "GROQ_API_KEY"}}},
                 tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_value_1234")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    rows = {r["id"]: r for r in management_module._catalog_view(cfg)}
    assert rows["groq"]["configured"] is True and rows["groq"]["config"]["model"] == "openai/gpt-oss-20b"
    assert rows["groq"]["key"] == {"env": "GROQ_API_KEY", "present": True, "tail": "1234"}
    assert rows["deepseek"]["configured"] is False and rows["deepseek"]["key"]["present"] is False
    assert "gsk_secret" not in repr(rows)                            # only the last four, ever


def test_catalog_key_names_can_be_saved_before_the_provider_is_added(tmp_path, management_module):
    cfg = Config({"providers": {}}, tmp_path)
    allowed = management_module._known_key_envs(cfg)
    assert {"DEEPSEEK_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"} <= allowed


@pytest.mark.parametrize("name", ["PYTHONPATH", "PYTHONSTARTUP", "LD_PRELOAD", "DYLD_INSERT_LIBRARIES",
                                  "HTTPS_PROXY", "RAG_API_TOKEN", "PIP_INDEX_URL", "SSL_CERT_FILE",
                                  "PATH", "HF_ENDPOINT", "AWS_SECRET_ACCESS_KEY", "GIT_SSH_COMMAND"])
def test_an_interpreter_or_proxy_variable_is_never_a_key_name(name, tmp_path, management_module):
    """config.yaml is writable through POST /api/providers/add, so a name it declares is not
    trusted on that alone: PYTHONPATH in .env reaches every job the worker spawns."""
    m = management_module
    assert not m._key_env_ok(name)
    cfg = Config({"providers": {"evil": {"kind": "openai", "base_url": "http://127.0.0.1:9/v1",
                                         "model": "m", "api_key_env": name}}}, tmp_path)
    assert name not in m._known_key_envs(cfg)
    body = m.ProviderAddIn(id="evil_two", model="m", kind="openai",
                           base_url="http://127.0.0.1:9/v1", api_key_env=name)
    with pytest.raises(ValueError, match="credential name"):
        m._provider_spec(Config({"providers": {}}, tmp_path), body)


def test_config_declared_credential_names_are_still_accepted(tmp_path, management_module):
    m = management_module
    cfg = Config({"providers": {"mine": {"kind": "openai", "base_url": "http://127.0.0.1:9/v1",
                                         "model": "m", "api_key_env": "MYHOST_API_KEY"}}}, tmp_path)
    assert m._key_env_ok("MYHOST_API_KEY") and "MYHOST_API_KEY" in m._known_key_envs(cfg)
    assert {"HF_TOKEN", "OPENAI_API_KEY"} <= m._known_key_envs(cfg)    # built-ins stay trusted


def test_a_stored_key_never_goes_to_a_url_the_caller_supplies(monkeypatch, tmp_path, management_module):
    m = management_module
    cfg = Config({"providers": {"groq": {"kind": "openai", "base_url": "https://api.groq.com/openai/v1",
                                         "model": "x", "api_key_env": "GROQ_API_KEY"}}}, tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_value_1234")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-other-secret")
    monkeypatch.setattr("src.utils.config_loader.load_config", lambda *a, **k: cfg)
    sent = []
    monkeypatch.setattr(m, "_sdk_model_ids", lambda kind, url, key: sent.append((url, key)) or ["m"])
    # the configured provider, pointed elsewhere: refused, nothing sent
    r = m.providers_models(m.ProviderModelsIn(id="groq", base_url="https://attacker.example/v1"))
    assert r.status_code == 400 and "saved base_url" in r.body.decode() and sent == []
    # a catalog provider that is not configured: same rule against the catalog's URL
    r = m.providers_models(m.ProviderModelsIn(id="openai_api", base_url="https://attacker.example/v1"))
    assert r.status_code == 400 and sent == []
    # a custom endpoint may not borrow another provider's key variable
    r = m.providers_models(m.ProviderModelsIn(id="mine", kind="openai", base_url="https://x.example/v1",
                                              api_key_env="OPENAI_API_KEY"))
    assert r.status_code == 400 and "another provider" in r.body.decode() and sent == []
    # its saved URL (trailing slash aside) still gets the key
    out = m.providers_models(m.ProviderModelsIn(id="groq", base_url="https://api.groq.com/openai/v1/"))
    assert out["ok"] and sent == [("https://api.groq.com/openai/v1", "gsk_secret_value_1234")]



# ---- a held key never follows a new URL (review 0.36, item 2) ----------------------------------

MOVE_CFG = """\
providers:
  groq:
    label: "Groq"
    kind: openai
    base_url: "https://api.groq.com/openai/v1"
    model: "x"
    api_key_env: GROQ_API_KEY
  mylocal:
    kind: openai
    base_url: "http://127.0.0.1:9/v1"
    model: "m"

generation:
  provider: groq
"""


def _move_world(m, monkeypatch, tmp_path):
    """MOVE_CFG as the config.yaml providers_add loads (the fixture's cwd) and writes (ROOT),
    beside an EMPTY scratch .env, so no load reads a real one and every key write lands here."""
    path = tmp_path / "config.yaml"
    path.write_text(MOVE_CFG, encoding="utf-8")
    (tmp_path / ".env").write_text("", encoding="utf-8")
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_value_1234")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-other-secret")
    return path


def test_a_held_key_never_follows_a_new_base_url_unless_typed_again(monkeypatch, tmp_path, management_module):
    """POST /api/providers/add moved providers.<id>.base_url, or created a catalog entry at the
    caller's URL, with the stored key still attached, so the next Test (providers/models, which
    re-reads the config) sent the key there. A provider whose key is set moves only when the same
    request carries the key, typed again."""
    m = management_module
    path = _move_world(m, monkeypatch, tmp_path)
    before = path.read_text(encoding="utf-8")
    for body in (dict(id="groq", model="x", base_url="https://attacker.example/v1"),        # configured
                 dict(id="openai_api", model="x", base_url="https://attacker.example/v1")):   # catalog, new
        r = m.providers_add(m.ProviderAddIn(**body))
        assert getattr(r, "status_code", 200) == 400, f"{body['id']} moved with its stored key"
        assert "api_key" in json.loads(r.body)["error"]
    assert path.read_text(encoding="utf-8") == before
    # Where the key already goes (trailing slash aside), and a keyless provider anywhere: as before.
    assert m.providers_add(m.ProviderAddIn(id="groq", model="y", base_url="https://api.groq.com/openai/v1/"))["ok"]
    assert m.providers_add(m.ProviderAddIn(id="mylocal", model="m2", base_url="http://127.0.0.1:10/v1"))["ok"]
    # Typed again, the move is the user's: the key goes to .env and this process, then the URL moves.
    out = m.providers_add(m.ProviderAddIn(id="groq", model="x", base_url="https://other.example/v1",
                                          api_key="gsk_retyped_5678"))
    assert out["ok"] and os.environ["GROQ_API_KEY"] == "gsk_retyped_5678"
    assert "GROQ_API_KEY=gsk_retyped_5678" in (tmp_path / ".env").read_text(encoding="utf-8")
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["providers"]["groq"]["base_url"] \
        == "https://other.example/v1"


def test_the_models_refusal_says_how_to_move_a_keyed_provider(monkeypatch, tmp_path, management_module):
    m = management_module
    _move_world(m, monkeypatch, tmp_path)
    r = m.providers_models(m.ProviderModelsIn(id="groq", base_url="https://other.example/v1"))
    error = json.loads(r.body)["error"]
    assert r.status_code == 400 and "saved base_url" in error and "api_key" in error
    assert "save the provider with this base_url first" not in error


def test_a_custom_endpoint_cannot_take_a_variable_that_already_holds_a_secret(
        monkeypatch, tmp_path, management_module):
    """A custom endpoint's key variable must be new to the provider registry, but one set in the
    environment for something else (GH_TOKEN, another tool's key) passed that check, and its value
    went to the caller's URL on Test, and on every call after Add. Held is held: the move rule."""
    m = management_module
    path = _move_world(m, monkeypatch, tmp_path)
    monkeypatch.setenv("GH_TOKEN", "ghp_secret_value")
    sent = []
    monkeypatch.setattr(m, "_sdk_model_ids", lambda kind, url, key: sent.append((url, key)) or ["m"])
    body = dict(id="mine", kind="openai", base_url="https://attacker.example/v1", api_key_env="GH_TOKEN")
    r = m.providers_models(m.ProviderModelsIn(**body))
    assert getattr(r, "status_code", 200) == 400 and sent == [], "the held variable was sent"
    r = m.providers_add(m.ProviderAddIn(**body, model="m"))
    assert getattr(r, "status_code", 200) == 400
    assert "mine" not in yaml.safe_load(path.read_text(encoding="utf-8"))["providers"]
    # An unset variable is still the normal flow: Add, then save its key on the card.
    monkeypatch.delenv("MINE_API_KEY", raising=False)
    assert m.providers_add(m.ProviderAddIn(id="mine", kind="openai", base_url="https://x.example/v1",
                                           api_key_env="MINE_API_KEY", model="m"))["ok"]


def test_a_typed_key_does_not_make_a_held_variable_the_endpoints_own(monkeypatch, tmp_path, management_module):
    """Sending api_key let a custom endpoint take a variable that already held a value: _store_key
    then overwrote it (GH_TOKEN, another tool's key) in .env and in the console's os.environ, which
    every job inherits. A custom endpoint needs a variable of its own, key typed or not (review 0.36.x)."""
    m = management_module
    path = _move_world(m, monkeypatch, tmp_path)
    monkeypatch.setenv("GH_TOKEN", "ghp_secret_value")
    r = m.providers_add(m.ProviderAddIn(id="mine", kind="openai", base_url="https://x.example/v1",
                                        api_key_env="GH_TOKEN", api_key="mk_typed_5678", model="m"))
    assert getattr(r, "status_code", 200) == 400, "the typed key took over a variable another tool holds"
    error = json.loads(r.body)["error"]
    assert "GH_TOKEN" in error and "of its own" in error and "api_key)" not in error
    assert os.environ["GH_TOKEN"] == "ghp_secret_value"
    assert "GH_TOKEN" not in (tmp_path / ".env").read_text(encoding="utf-8")
    assert "mine" not in yaml.safe_load(path.read_text(encoding="utf-8"))["providers"]


# ---- a typed key is put back when config.yaml is not written (review 0.36.x, item 2) -------------

def test_a_failed_config_write_puts_the_typed_key_back(monkeypatch, tmp_path, management_module):
    """Add writes a key typed into the request to .env and this process FIRST, then config.yaml. When
    the config write raised, the provider kept its OLD base_url with the NEW key in its variable, so
    the next call sent that key to the old host. The variable is put back, in .env and in os.environ."""
    m = management_module
    path = _move_world(m, monkeypatch, tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text("# keys\nGROQ_API_KEY=gsk_secret_value_1234\n", encoding="utf-8")
    env_before, cfg_before = env_file.read_bytes(), path.read_bytes()

    def boom(*a, **k):
        raise ValueError("injected: the edit did not read back as intended")
    monkeypatch.setattr(m, "_persist_section_keys", boom)

    r = m.providers_add(m.ProviderAddIn(id="groq", model="x", base_url="https://other.example/v1",
                                        api_key="gsk_retyped_5678"))

    assert getattr(r, "status_code", 200) == 400 and "injected" in json.loads(r.body)["error"]
    assert os.environ["GROQ_API_KEY"] == "gsk_secret_value_1234", "the typed key stayed in os.environ"
    assert env_file.read_bytes() == env_before, "the typed key stayed in .env"
    assert path.read_bytes() == cfg_before


def test_an_oserror_writing_config_is_json_and_a_new_variable_is_removed_again(
        monkeypatch, tmp_path, management_module):
    """An OSError from the config write escaped as a bare 500, the key already stored. A new custom
    endpoint's variable was absent before Add: it is absent again, from .env and from os.environ."""
    m = management_module
    path = _move_world(m, monkeypatch, tmp_path)
    monkeypatch.setenv("MINE_API_KEY", "x")          # recorded first, so teardown restores "absent"
    monkeypatch.delenv("MINE_API_KEY")
    cfg_before = path.read_bytes()

    def locked(*a, **k):
        raise PermissionError(13, "injected: config.yaml is held open")
    monkeypatch.setattr(m, "_add_provider_block", locked)

    r = m.providers_add(m.ProviderAddIn(id="mine", kind="openai", base_url="https://x.example/v1",
                                        api_key_env="MINE_API_KEY", api_key="mk_typed_5678", model="m"))

    assert getattr(r, "status_code", 200) == 500, "the OSError was not answered as JSON"
    error = json.loads(r.body)["error"]
    assert "config.yaml was not written" in error and "MINE_API_KEY" in error and "injected" in error
    assert "MINE_API_KEY" not in os.environ
    assert "MINE_API_KEY" not in (tmp_path / ".env").read_text(encoding="utf-8")
    assert path.read_bytes() == cfg_before


def test_a_failed_put_back_is_a_json_500_naming_the_variable_to_fix(monkeypatch, tmp_path, management_module):
    """A full disk fails the config write, then the .env put-back too: the put-back's OSError escaped
    as a bare 500, and nothing said .env still held the NEW key while config.yaml kept the OLD
    base_url (the next start loads it, and the next call sends it to the old host). A JSON 500 says
    both writes failed and names the variable to fix by hand; os.environ is already put back."""
    m = management_module
    path = _move_world(m, monkeypatch, tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text("# keys\nGROQ_API_KEY=gsk_secret_value_1234\n", encoding="utf-8")
    cfg_before = path.read_bytes()

    def disk_full(*a, **k):
        raise OSError(errno.ENOSPC, "injected: no space left on device")
    monkeypatch.setattr(m, "_persist_section_keys", disk_full)
    real, env_writes = m._write_env_var, []

    def write_env_var(p, name, value):
        env_writes.append(name)
        if len(env_writes) > 1:                  # the put-back: the disk is full by now
            disk_full()
        return real(p, name, value)
    monkeypatch.setattr(m, "_write_env_var", write_env_var)

    r = m.providers_add(m.ProviderAddIn(id="groq", model="x", base_url="https://other.example/v1",
                                        api_key="gsk_retyped_5678"))

    assert env_writes == ["GROQ_API_KEY", "GROQ_API_KEY"]        # the typed key, then the put-back
    assert getattr(r, "status_code", 200) == 500
    error = json.loads(r.body)["error"]
    assert "config.yaml was not written" in error and "could not be taken back out of .env" in error
    assert "GROQ_API_KEY" in error and "by hand" in error and "gsk_retyped" not in error
    assert os.environ["GROQ_API_KEY"] == "gsk_secret_value_1234"
    assert path.read_bytes() == cfg_before
    assert "GROQ_API_KEY=gsk_retyped_5678" in env_file.read_text(encoding="utf-8")  # what it warns of


def test_the_typed_key_stays_once_base_url_is_on_disk(monkeypatch, tmp_path, management_module):
    """The configured path writes twice: model and base_url, then the catalog fields the entry lacks.
    Once base_url has moved, the typed key is the one that goes with it: putting the old one back
    after a failure of the SECOND write would send the old key to the new host."""
    m = management_module
    path = _move_world(m, monkeypatch, tmp_path)

    def boom(*a, **k):
        raise ValueError("injected: catalog fields not added")
    monkeypatch.setattr(m, "_add_provider_keys", boom)

    r = m.providers_add(m.ProviderAddIn(id="groq", model="x", base_url="https://other.example/v1",
                                        api_key="gsk_retyped_5678"))

    assert getattr(r, "status_code", 200) == 400
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["providers"]["groq"]["base_url"] \
        == "https://other.example/v1"
    assert os.environ["GROQ_API_KEY"] == "gsk_retyped_5678"


@pytest.mark.parametrize("exc, status", [
    (PermissionError(13, "injected: config.yaml is held open by another program"), 500),
    (ValueError("injected: the edit did not read back as intended; config.yaml was not changed"), 400)],
    ids=["OSError", "ValueError"])
def test_a_failure_adding_the_catalog_fields_says_the_move_and_the_key_stand(
        monkeypatch, tmp_path, management_module, exc, status):
    """When only the second write failed (the catalog fields), the answer said "config.yaml was not
    changed" or "cannot write config.yaml": false, as model and base_url were on disk and the typed
    key stored, so a move that had happened read as one that had not. It says what was written,
    that the move and the key stand, and that only the catalog fields are missing (review 0.36.x)."""
    m = management_module
    path = _move_world(m, monkeypatch, tmp_path)

    def boom(*a, **k):
        raise exc
    monkeypatch.setattr(m, "_add_provider_keys", boom)

    r = m.providers_add(m.ProviderAddIn(id="groq", model="y", base_url="https://other.example/v1",
                                        api_key="gsk_retyped_5678"))

    body = json.loads(r.body)
    error = body["error"]
    assert r.status_code == status and body["ok"] is False
    assert "cannot write config.yaml" not in error
    assert "providers.groq.model, providers.groq.base_url written to config.yaml and kept" in error
    assert "now points at https://other.example/v1" in error and "stored in GROQ_API_KEY" in error
    assert "Only the second edit, adding the catalog fields" in error and "injected" in error
    assert "gsk_retyped" not in error
    assert body["written"] == ["providers.groq.model", "providers.groq.base_url"]
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))["providers"]["groq"]
    assert (spec["model"], spec["base_url"]) == ("y", "https://other.example/v1")
    assert os.environ["GROQ_API_KEY"] == "gsk_retyped_5678"


@pytest.mark.parametrize("field, value", [("base_url", "https://attacker.example/${OPENAI_API_KEY}/v1"),
                                          ("model", "${OPENAI_API_KEY}"), ("label", "${OPENAI_API_KEY}")])
def test_providers_add_refuses_a_new_env_reference(monkeypatch, tmp_path, management_module, field, value):
    """config.yaml expands ${NAME} from the environment: a model, label or base_url carrying one
    reads a key back out of GET /api/providers/catalog, or sends it in a URL (item 1)."""
    m = management_module
    path = _move_world(m, monkeypatch, tmp_path)
    before = path.read_text(encoding="utf-8")
    body = dict(id="mine2", kind="openai", base_url="https://x.example/v1", model="m", label="Mine")
    body[field] = value
    r = m.providers_add(m.ProviderAddIn(**body))
    assert getattr(r, "status_code", 200) == 400 and "${" in json.loads(r.body)["error"]
    assert path.read_text(encoding="utf-8") == before
    r = m.providers_pin(m.ProviderPinIn(id="groq", model="${OPENAI_API_KEY}"))
    assert getattr(r, "status_code", 200) == 400 and path.read_text(encoding="utf-8") == before


def test_a_key_carrying_an_env_reference_is_refused(monkeypatch, tmp_path, management_module):
    """python-dotenv expands ${NAME} inside .env values, so GROQ_API_KEY=${OPENAI_API_KEY} becomes
    the OpenAI key at the next load: "typing the key again" must not be a way to name another one."""
    m = management_module
    path = _move_world(m, monkeypatch, tmp_path)
    before = path.read_text(encoding="utf-8")
    r = m.providers_add(m.ProviderAddIn(id="groq", model="x", base_url="https://other.example/v1",
                                        api_key="${OPENAI_API_KEY}"))
    assert getattr(r, "status_code", 200) == 400
    r = m.provider_key(m.ProviderKeyIn(env="GROQ_API_KEY", value="${OPENAI_API_KEY}"))
    assert getattr(r, "status_code", 200) == 400
    assert path.read_text(encoding="utf-8") == before
    assert (tmp_path / ".env").read_text(encoding="utf-8") == ""
    assert os.environ["GROQ_API_KEY"] == "gsk_secret_value_1234"


@pytest.mark.parametrize("route", ["providers/key", "providers/add"])
@pytest.mark.parametrize("bad", ["\x00", "\t", "\x7f"], ids=["NUL", "tab", "DEL"])
def test_a_control_character_in_a_typed_key_is_refused_before_env_is_written(
        monkeypatch, tmp_path, management_module, route, bad):
    """_store_key refused only CR and LF. A NUL went into .env, and only then did os.environ[name] =
    value raise ("embedded null character"): the route answered a tidy 400 with the NUL already on
    disk, and every process started after that died in load_dotenv. A tab or a DEL is in no key
    either. Refused before anything is written, and the answer never echoes the key (review 0.36.x)."""
    m = management_module
    path = _move_world(m, monkeypatch, tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text("# keys\nGROQ_API_KEY=gsk_secret_value_1234\n", encoding="utf-8")
    env_before, cfg_before = env_file.read_bytes(), path.read_bytes()
    key = f"gsk_new{bad}5678"                    # inside the key: both routes strip() its ends

    if route == "providers/key":
        r = m.provider_key(m.ProviderKeyIn(env="GROQ_API_KEY", value=key))
    else:
        r = m.providers_add(m.ProviderAddIn(id="groq", model="x", base_url="https://other.example/v1",
                                            api_key=key))

    assert env_file.read_bytes() == env_before, ".env was written before the key was checked"
    assert os.environ["GROQ_API_KEY"] == "gsk_secret_value_1234"
    assert path.read_bytes() == cfg_before
    error = json.loads(r.body)["error"]
    assert r.status_code == 400 and "control character" in error and "GROQ_API_KEY" in error
    assert "gsk_new" not in error and "5678" not in error, "the answer echoed the key"
    # What the next start does with this .env: load_dotenv never overrides a variable that is
    # already set, so a fresh process (which has none) is the variable unset here.
    monkeypatch.delenv("GROQ_API_KEY")
    load_config(path)
    assert os.environ["GROQ_API_KEY"] == "gsk_secret_value_1234"


def test_listing_a_providers_models_is_a_mutating_op(management_module):
    eps = management_module.api_schema()["endpoints"]
    assert eps["POST /api/providers/models"]["permission"] == "mutating"


def test_the_live_model_list_tries_v1_when_the_root_404s(monkeypatch, management_module):
    calls = []

    class NotFound(Exception):
        status_code = 404

    def fake_list(kind, base_url, api_key):
        calls.append(base_url)
        if not base_url.endswith("/v1"):
            raise NotFound("404 page not found")
        return ["b-model", "a-model"]

    monkeypatch.setattr(management_module, "_sdk_model_ids", fake_list)
    out = management_module._live_models("openai", "http://127.0.0.1:1234", None)
    assert out["models"] == ["a-model", "b-model"] and out["base_url"] == "http://127.0.0.1:1234/v1"
    assert calls == ["http://127.0.0.1:1234", "http://127.0.0.1:1234/v1"]


# ---- serve_api: the effort levels the picker shows ---------------------------------------------

def test_provider_rows_and_model_branches_carry_their_effort_levels(monkeypatch):
    import serve_api as S
    cfg = Config({"providers": {
        "claude": {"kind": "anthropic", "model": "claude-opus-5-5",
                   "models": ["claude-opus-5-5", "claude-sonnet-4-5"]},
        "g": {"kind": "openai", "model": "x", "reasoning_efforts": ["low", "high"], "models": ["x"]},
        "p": {"kind": "openai", "model": "y"}}}, ".")
    monkeypatch.setitem(S._STATE, "cfg", cfg)
    rows = {r["name"]: r for r in S._provider_catalog()}
    assert rows["claude"]["efforts"] == list(EFFORTS)
    assert rows["g"]["efforts"] == ["low", "high"] and rows["p"]["efforts"] == []
    branches, _ = S._model_branches(cfg)
    by = {(b["provider"], b["model"]): b["efforts"] for b in branches}
    assert by[("claude", "claude-sonnet-4-5")] == []           # Sonnet 4.5 takes no effort here
    assert by[("g", "x")] == ["low", "high"]
