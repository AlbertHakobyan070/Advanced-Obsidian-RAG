"""Settings saves that keep config.yaml readable and keys at home, /stats after a live change, lexical reranking beyond Latin."""
from types import SimpleNamespace

import pytest
import yaml

from src.retrieval.reranker import Reranker
from src.retrieval.retriever import RetrievedDoc
from test_mcp_bridge import _fake_rag, apps  # noqa: F401 - fixtures


def _setup(m, monkeypatch, tmp_path):
    monkeypatch.setattr(m, "ROOT", tmp_path)
    registry = tmp_path / "data" / ".vault_registry.json"
    monkeypatch.setattr(m, "_VAULT_REGISTRY", registry)
    registry.parent.mkdir(exist_ok=True)
    return registry


def _disk(tmp_path, dotted):
    node = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    for part in dotted.split("."):
        node = node[part]
    return node


def _status(reply):
    return getattr(reply, "status_code", 200)


def _ocr(tmp_path, changes, presets):
    """Write the OCR part of config.yaml by hand, as its owner would."""
    cfg = tmp_path / "config.yaml"
    data = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    data["pdf"]["vlm_ocr"] |= changes
    data["pdf"]["vlm_ocr_presets"] = presets
    cfg.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _save(m, changes):
    return m.settings_update(m.SettingsIn(changes=changes))


@pytest.mark.parametrize("before, changes", [
    pytest.param({"webui.vault_tree_root": "C# course"},
                 {"webui.vault_tree_root": "Courses"}, id="hash-in-a-quoted-value"),
    pytest.param("block-list", {"versioning.scopes": ["Courses"]}, id="block-list"),
])
def test_settings_save_keeps_config_yaml_readable(management_module, monkeypatch, tmp_path, before, changes):
    """A save that answers ok holds what was saved; _persist_section_keys: "a line YAML cannot read
    is never written"."""
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    monkeypatch.setattr(m, "_torch_devices", lambda: ({}, ["auto", "cpu"]))
    cfg = tmp_path / "config.yaml"
    if before == "block-list":                      # the same setting, written by hand the other YAML way
        lines = cfg.read_text(encoding="utf-8").split("\n")
        i = next(n for n, ln in enumerate(lines) if ln.startswith("  scopes:"))
        lines[i:i + 1] = ["  scopes:", "    - Books"]
        cfg.write_text("\n".join(lines), encoding="utf-8")
        assert _disk(tmp_path, "versioning.scopes") == ["Books"]
    else:
        assert _status(_save(m, before)) == 200
    text = cfg.read_text(encoding="utf-8")
    reply = _save(m, changes)
    if _status(reply) == 400:
        assert cfg.read_text(encoding="utf-8") == text
        return
    key, want = next(iter(changes.items()))
    try:
        got = _disk(tmp_path, key)
    except yaml.YAMLError as e:
        got = f"config.yaml no longer parses: {getattr(e, 'problem', e)}"
    assert got == want, f"the save answered ok, but {key}: {got}"


def test_settings_does_not_send_the_openai_key_to_a_new_ocr_address(management_module, monkeypatch, tmp_path):
    """_provider_spec: "A key is only ever sent to the base_url it is stored for"."""
    from src.ingestion.ocr_vlm import VLMOCR
    from src.utils.config_loader import load_config
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    monkeypatch.setattr(m, "_torch_devices", lambda: ({}, ["auto", "cpu"]))
    (tmp_path / ".env").write_text("", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "test-value-not-a-key")
    _ocr(tmp_path, {"api_key_env": "OPENAI_API_KEY"}, {})      # the shipped "" sends no key to anyone
    new = "https://ocr.example/v1"
    _save(m, {"pdf.vlm_ocr.base_url": new})
    ocr = VLMOCR.from_config(load_config(tmp_path / "config.yaml"))
    assert not (ocr.base_url == new and "Authorization" in ocr._headers()), (
        f"the next OCR job sends OPENAI_API_KEY to {ocr.base_url}")


def test_stats_follows_a_live_config_change(apps, monkeypatch):  # noqa: F811
    """docs/api.md: POST /config changes the warm defaults "with no restart"; /stats's `config` block
    is the same _current_config() that GET /config answers with."""
    S = apps.query
    rag = SimpleNamespace(
        rerank_top_k=5, presets={}, hyde=SimpleNamespace(enabled=False),
        retriever=SimpleNamespace(dense_top_k=20, sparse_top_k=20, omnisearch=None,
                                  _get_bm25=lambda: {"metadatas": []}))
    monkeypatch.setitem(S._STATE, "rag", rag)
    monkeypatch.setitem(S._STATE, "stats", None)
    S._STATE.pop("stats")
    monkeypatch.setattr(S, "_current_config", lambda: {"rerank_top_k": rag.rerank_top_k})
    try:
        assert S.stats()["config"]["rerank_top_k"] == 5
        S.set_config(S.ConfigIn(rerank_top_k=9))
        assert S.stats()["config"]["rerank_top_k"] == 9
    finally:
        S._STATE.pop("stats", None)


@pytest.mark.parametrize("question, match, other", [
    ("կապիտալի նորմատիվ", "Բանկի կապիտալի նորմատիվ սահմանվում է", "Այլ թեմա առանց կապի"),      # Armenian
    ("норматив капитала", "Норматив капитала банка", "Совсем другая тема"),                      # Cyrillic
])
def test_lexical_rerank_reads_non_latin_text(question, match, other):
    """_lexical_score's docstring: query-term coverage, so the passage holding every query word ranks first."""
    docs = [RetrievedDoc(id="other", text=other, metadata={}), RetrievedDoc(id="match", text=match, metadata={})]
    top = Reranker(model_name="x", mode="lexical").rerank(question, docs, top_k=1)
    assert [d.id for d in top] == ["match"]


def test_stored_ocr_address_can_be_posted_back_and_the_refusal_names_the_way_out(management_module, monkeypatch, tmp_path):
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    monkeypatch.setattr(m, "_torch_devices", lambda: ({}, ["auto", "cpu"]))
    monkeypatch.setenv("OPENAI_API_KEY", "test-value-not-a-key")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(cfg.read_text(encoding="utf-8").replace(
        'api_key_env: ""  ', 'api_key_env: "OPENAI_API_KEY"  ', 1), encoding="utf-8")   # an owner's older file
    stored = _disk(tmp_path, "pdf.vlm_ocr.base_url")
    assert _status(_save(m, {"pdf.vlm_ocr.base_url": stored})) == 200
    reply = _save(m, {"pdf.vlm_ocr.base_url": "https://ocr.example/v1"})
    assert _status(reply) == 400 and "api_key_env" in reply.body.decode()


def test_writer_keeps_comments_and_reads_every_value_back(management_module, tmp_path):
    p = tmp_path / "config.yaml"
    text = ("# top\na:\n  one: 'x # y'   # keep me\n  two: \"p \\\" # q\" # and me\n"
            "  three: C# course\n  four: null\n  lst:\n    - A\n")
    p.write_text(text, encoding="utf-8")
    management_module._persist_section_keys(p, {"a.one": "new", "a.two": "n2", "a.three": "t3"})
    assert p.read_text(encoding="utf-8") == text.replace("'x # y'", "new").replace(
        '"p \\" # q"', "n2").replace("C# course", "t3")
    before = p.read_text(encoding="utf-8")
    with pytest.raises(ValueError):                 # a block list cannot take a flow value
        management_module._persist_section_keys(p, {"a.lst": ["B"]})
    assert p.read_text(encoding="utf-8") == before


def test_no_order_of_saves_sends_a_key_to_a_new_ocr_address(management_module, monkeypatch, tmp_path):
    """The address first, under a preset that sends no key, then the preset that does: each save
    looked harmless. A preset named "0" got past too (YAML reads it back as no preset)."""
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    (tmp_path / ".env").write_text("", encoding="utf-8")        # else load_dotenv finds the checkout's
    monkeypatch.setattr(m, "_torch_devices", lambda: ({}, ["auto", "cpu"]))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("HOSTED_API_KEY", "test-value-not-a-key")
    presets = {"keyless": {"api_key_env": ""}, "hosted": {"api_key_env": "HOSTED_API_KEY"}}
    _ocr(tmp_path, {"api_key_env": None, "preset": "keyless"}, presets)
    new = {"pdf.vlm_ocr.base_url": "https://ocr.example/v1"}
    for changes in (new, {"pdf.vlm_ocr.preset": "hosted", **new}):
        reply = _save(m, changes)
        assert _status(reply) == 400 and "HOSTED_API_KEY" in reply.body.decode(), changes
    assert _status(_save(m, {"pdf.vlm_ocr.preset": "hosted"})) == 200      # the stored address is the owner's
    monkeypatch.setenv("OPENAI_API_KEY", "test-value-not-a-key")
    _ocr(tmp_path, {"api_key_env": None}, {"0": {"api_key_env": ""}})
    assert _status(_save(m, {"pdf.vlm_ocr.preset": "0", **new})) == 400
    _ocr(tmp_path, {"api_key_env": ""}, presets)                           # the way out the refusal names
    assert _status(_save(m, new)) == 200


def test_no_order_of_saves_sends_the_openai_key_to_a_new_generation_address(management_module, monkeypatch, tmp_path):
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    (tmp_path / ".env").write_text("", encoding="utf-8")        # else load_dotenv finds the checkout's
    monkeypatch.setattr(m, "_torch_devices", lambda: ({}, ["auto", "cpu"]))
    new = {"generation.base_url": "https://gen.example/v1"}
    assert _disk(tmp_path, "generation.provider") != "openai"
    monkeypatch.setenv("OPENAI_API_KEY", "test-value-not-a-key")
    for changes in (new, {"generation.provider": "openai", **new}):
        reply = _save(m, changes)
        assert _status(reply) == 400 and "OPENAI_API_KEY" in reply.body.decode(), changes
    assert _status(_save(m, {"generation.base_url": str(_disk(tmp_path, "generation.base_url") or "")})) == 200
    monkeypatch.delenv("OPENAI_API_KEY")
    assert _status(_save(m, new)) == 200                                   # no key, nothing to send
