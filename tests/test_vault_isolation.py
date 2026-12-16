"""The vault switcher keeps each vault's files and embedder its own.

Every switch rewrites tmp_path/config.yaml (the fixture's copy of the example
config); the registry is pinned under tmp_path, so nothing touches the live one.
"""
import json

import yaml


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


def test_a_fresh_vault_gets_its_own_files_and_no_vault_relative_folders(
        management_module, monkeypatch, tmp_path):
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    model = _disk(tmp_path, "embedding.local_model")
    new = tmp_path / "Vault B"
    new.mkdir()
    assert m.vaults_switch(m.VaultSwitchIn(path=str(new)))["scaffolded"] is True
    own = "data/vaults/vault_b"
    for key, base in [("pdf.output_file", "pdf_chunks.jsonl"),
                      ("notebooks.output_file", "ipynb_chunks.jsonl"),
                      ("code.output_file", "code_chunks.jsonl"),
                      ("canvas.output_file", "canvas_chunks.jsonl"),
                      ("pdf.figures_dir", "figures"),
                      ("notebooks.figures_dir", "notebook_figures"),
                      ("canvas.backup_dir", "canvas_backups"),
                      ("knowledge_map.staging_dir", "canvas_maps/staging")]:
        assert _disk(tmp_path, key) == f"{own}/{base}", key
    assert _disk(tmp_path, "webui.inbox_dir") == "Inbox"
    assert _disk(tmp_path, "ocr_studio.upload_dir") == "OCR Studio"
    assert _disk(tmp_path, "graph.embedding_provider") is None
    assert _disk(tmp_path, "embedding.local_model") == model     # inherited


def test_each_vault_keeps_the_embedder_it_was_given(management_module, monkeypatch, tmp_path):
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    vault_a = tmp_path / "Vault A"
    vault_b = tmp_path / "Vault B"
    vault_a.mkdir()
    vault_b.mkdir()
    m.vaults_switch(m.VaultSwitchIn(path=str(vault_a)))
    a_model = _disk(tmp_path, "embedding.local_model")
    m.vaults_switch(m.VaultSwitchIn(path=str(vault_b)))
    m._persist_section_keys(tmp_path / "config.yaml", {
        "embedding.local_model": "intfloat/multilingual-e5-base",
        "embedding.query_prefix": "query: ", "embedding.doc_prefix": "passage: "})

    m.vaults_switch(m.VaultSwitchIn(path=str(vault_a)))
    assert _disk(tmp_path, "embedding.local_model") == a_model
    assert _disk(tmp_path, "embedding.query_prefix") == ""
    assert _disk(tmp_path, "pdf.output_file") == "data/vaults/vault_a/pdf_chunks.jsonl"

    m.vaults_switch(m.VaultSwitchIn(path=str(vault_b)))
    assert _disk(tmp_path, "embedding.local_model") == "intfloat/multilingual-e5-base"
    assert _disk(tmp_path, "embedding.query_prefix") == "query: "
    assert _disk(tmp_path, "embedding.doc_prefix") == "passage: "
    assert _disk(tmp_path, "pdf.output_file") == "data/vaults/vault_b/pdf_chunks.jsonl"


def test_an_old_registry_entry_is_backfilled_from_its_own_dir_and_sidecar(
        management_module, monkeypatch, tmp_path):
    """Registered before these keys existed: lane files go beside ITS chunks, and
    the embedder is the one its collection's fingerprint names."""
    m = management_module
    registry = _setup(m, monkeypatch, tmp_path)
    old, chroma = tmp_path / "Old Vault", tmp_path / "old_chroma"
    old.mkdir()
    chroma.mkdir()
    (chroma / "notes.embedding.json").write_text(json.dumps({
        "sidecar_version": 1, "collection": "notes", "role": "chunks",
        "status": "complete", "provider": "local", "kind": "local",
        "model": "BAAI/bge-m3", "dimension": 1024, "normalize": True,
        "query_prefix": "", "doc_prefix": ""}), encoding="utf-8")
    registry.write_text(json.dumps({"vaults": [{"path": str(old), "label": "old", "settings": {
        "parser.vault_path": old.as_posix(),
        "paths.chunks_file": "data/vaults/old/chunks.jsonl",
        "paths.chroma_dir": chroma.as_posix(), "paths.collection_name": "notes"}}]}),
        encoding="utf-8")
    assert m.vaults_switch(m.VaultSwitchIn(path=str(old)))["scaffolded"] is False
    assert _disk(tmp_path, "embedding.local_model") == "BAAI/bge-m3"
    assert _disk(tmp_path, "pdf.output_file") == "data/vaults/old/pdf_chunks.jsonl"
    assert _disk(tmp_path, "canvas.output_file") == "data/vaults/old/canvas_chunks.jsonl"


def test_a_null_setting_survives_the_round_trip(management_module, monkeypatch, tmp_path):
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    assert _disk(tmp_path, "graph.embedding_provider") is None
    vault_a, vault_b = tmp_path / "A", tmp_path / "B"
    vault_a.mkdir()
    vault_b.mkdir()
    m.vaults_switch(m.VaultSwitchIn(path=str(vault_a)))
    m.vaults_switch(m.VaultSwitchIn(path=str(vault_b)))
    m.vaults_switch(m.VaultSwitchIn(path=str(vault_a)))
    assert _disk(tmp_path, "graph.embedding_provider") is None


def _register(registry, vault, inbox, tree=""):
    registry.write_text(json.dumps({"vaults": [{"path": str(vault), "label": vault.name, "settings": {
        "parser.vault_path": vault.as_posix(), "paths.chunks_file": f"data/vaults/{vault.name}/chunks.jsonl",
        "webui.inbox_dir": inbox, "webui.vault_tree_root": tree}}]}), encoding="utf-8")


def test_a_stray_inbox_chain_is_removed_and_one_inbox_is_made(management_module, monkeypatch, tmp_path):
    """A vault that inherited another vault's inbox path got that whole chain of
    folder names created in it. The switch removes the empty chain and gives
    the vault a plain Inbox; a stale tree root goes back to the vault root."""
    m = management_module
    registry = _setup(m, monkeypatch, tmp_path)
    blank = tmp_path / "blank"
    (blank / "00 – AUA_DS" / "Other" / "Inbox" / "_converted").mkdir(parents=True)
    _register(registry, blank, "00 – AUA_DS/Other/Inbox", tree="00 – AUA_DS/Other")
    m.vaults_switch(m.VaultSwitchIn(path=str(blank)))
    assert _disk(tmp_path, "webui.inbox_dir") == "Inbox"
    assert sorted(p.name for p in blank.iterdir()) == ["Inbox"]
    assert _disk(tmp_path, "webui.vault_tree_root") == ""


def test_a_real_nested_inbox_is_kept(management_module, monkeypatch, tmp_path):
    m = management_module
    registry = _setup(m, monkeypatch, tmp_path)
    vault = tmp_path / "real"
    (vault / "Notes" / "Inbox").mkdir(parents=True)
    (vault / "Notes" / "a.md").write_text("x", encoding="utf-8")
    _register(registry, vault, "Notes/Inbox", tree="Notes")
    m.vaults_switch(m.VaultSwitchIn(path=str(vault)))
    assert _disk(tmp_path, "webui.inbox_dir") == "Notes/Inbox"
    assert _disk(tmp_path, "webui.vault_tree_root") == "Notes"
    assert not (vault / "Inbox").exists()


def test_back_and_forth_switches_keep_a_single_inbox(management_module, monkeypatch, tmp_path):
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    a, b = tmp_path / "A", tmp_path / "B"
    a.mkdir()
    (b / "inbox").mkdir(parents=True)                     # its own, lower-case
    for target in (a, b, a, b, a):
        m.vaults_switch(m.VaultSwitchIn(path=str(target)))
    assert [p.name for p in a.iterdir()] == ["Inbox"]
    assert [p.name for p in b.iterdir()] == ["inbox"]
    m.vaults_switch(m.VaultSwitchIn(path=str(b)))
    assert _disk(tmp_path, "webui.inbox_dir") == "inbox"


def test_what_landed_in_a_stray_chain_moves_into_the_vaults_own_inbox(
        management_module, monkeypatch, tmp_path):
    """The live case: a fetch wrote into the stray chain before it was noticed.
    Its file moves into Inbox (subfolders kept) and the chain goes."""
    m = management_module
    registry = _setup(m, monkeypatch, tmp_path)
    vault = tmp_path / "example data"
    conv = vault / "00 – AUA_DS" / "Other" / "Inbox" / "_converted"
    conv.mkdir(parents=True)
    (conv / "page.md").write_text("fetched", encoding="utf-8")
    _register(registry, vault, "00 – AUA_DS/Other/Inbox")
    m.vaults_switch(m.VaultSwitchIn(path=str(vault)))
    assert _disk(tmp_path, "webui.inbox_dir") == "Inbox"
    assert sorted(p.name for p in vault.iterdir()) == ["Inbox"]
    assert (vault / "Inbox" / "_converted" / "page.md").read_text(encoding="utf-8") == "fetched"


def test_a_single_folder_inbox_of_the_users_choosing_is_kept(management_module, monkeypatch, tmp_path):
    m = management_module
    registry = _setup(m, monkeypatch, tmp_path)
    vault = tmp_path / "custom"
    (vault / "Drop").mkdir(parents=True)
    (vault / "Drop" / "a.pdf").write_bytes(b"%PDF")
    _register(registry, vault, "Drop")
    m.vaults_switch(m.VaultSwitchIn(path=str(vault)))
    assert _disk(tmp_path, "webui.inbox_dir") == "Drop"
    assert sorted(p.name for p in vault.iterdir()) == ["Drop"]


def test_versioning_scopes_travel_with_their_vault(management_module, monkeypatch, tmp_path):
    """versioning.scopes are folders of ONE vault: left global, every scheduled scan after a
    switch failed with "not a folder" (review 0.36, item 10). A new vault starts with none, and
    the list comes back a list (the snapshot kept every value as its str())."""
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    vault_a, vault_b = tmp_path / "Vault A", tmp_path / "Vault B"
    vault_a.mkdir()
    vault_b.mkdir()
    m.vaults_switch(m.VaultSwitchIn(path=str(vault_a)))
    m._persist_section_keys(tmp_path / "config.yaml", {"versioning.scopes": ["Courses", "Books"]})

    m.vaults_switch(m.VaultSwitchIn(path=str(vault_b)))
    assert _disk(tmp_path, "versioning.scopes") == []
    m.vaults_switch(m.VaultSwitchIn(path=str(vault_a)))
    assert _disk(tmp_path, "versioning.scopes") == ["Courses", "Books"]


def test_a_config_without_a_versioning_block_still_switches(management_module, monkeypatch, tmp_path):
    """A config.yaml from before 0.35.2 has no versioning: block, and the switch writes every
    VAULT_KEYS key: versioning.scopes failed every switch with "no such key". Absent means []
    (the whole vault), so it is skipped and the block is not created (review 0.36.x, item 4)."""
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    cfg = tmp_path / "config.yaml"
    text = cfg.read_text(encoding="utf-8")
    cfg.write_text(text[:text.index("\nversioning:")] + "\n", encoding="utf-8")
    vault_a, vault_b = tmp_path / "Vault A", tmp_path / "Vault B"
    vault_a.mkdir()
    vault_b.mkdir()
    for target in (vault_a, vault_b, vault_a):       # scaffold, scaffold, restore
        out = m.vaults_switch(m.VaultSwitchIn(path=str(target)))
        assert getattr(out, "status_code", 200) == 200, json.loads(out.body)["error"]
        assert "versioning.scopes" not in out["written"]
    assert "versioning" not in yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert _disk(tmp_path, "pdf.output_file") == "data/vaults/vault_a/pdf_chunks.jsonl"


def test_a_vault_snapshotted_without_the_block_comes_back_with_a_list(management_module, monkeypatch, tmp_path):
    """Absent means [] when a vault is snapshotted too: recorded as null, a vault that left while
    the block was missing came back as scopes: null once config.yaml had the block, which versioning
    refuses ("must be a list") on every scan and update."""
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    cfg = tmp_path / "config.yaml"
    text = cfg.read_text(encoding="utf-8")
    cut = text.index("\nversioning:")
    cfg.write_text(text[:cut] + "\n", encoding="utf-8")
    vault_a, vault_b = tmp_path / "Vault A", tmp_path / "Vault B"
    vault_a.mkdir()
    vault_b.mkdir()
    m.vaults_switch(m.VaultSwitchIn(path=str(vault_a)))
    m.vaults_switch(m.VaultSwitchIn(path=str(vault_b)))     # A snapshotted with no block
    cfg.write_text(cfg.read_text(encoding="utf-8") + text[cut + 1:], encoding="utf-8")   # the block is back
    m.vaults_switch(m.VaultSwitchIn(path=str(vault_a)))
    assert _disk(tmp_path, "versioning.scopes") == []


def test_any_other_missing_vault_key_still_fails_the_switch(management_module, monkeypatch, tmp_path):
    """Only versioning.scopes may be absent: any other VAULT_KEYS key missing from config.yaml is
    still a 400 naming it, never a switch that leaves the previous vault's value in place."""
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    cfg = tmp_path / "config.yaml"
    lines = cfg.read_text(encoding="utf-8").split("\n")
    cfg.write_text("\n".join(ln for ln in lines if not ln.lstrip().startswith("vault_tree_root:")),
                   encoding="utf-8")
    new = tmp_path / "Vault B"
    new.mkdir()
    r = m.vaults_switch(m.VaultSwitchIn(path=str(new)))
    assert getattr(r, "status_code", 200) == 400 and "webui.vault_tree_root" in json.loads(r.body)["error"]


def test_the_switch_refuses_a_vault_path_naming_an_env_variable(management_module, monkeypatch, tmp_path):
    """parser.vault_path is expanded at load like every string: a folder named ${...} (an inbox
    dest_dir can make one) would carry that variable, a key, into GET /api/vaults and /api/settings."""
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    named = tmp_path / "${OPENAI_API_KEY}"
    named.mkdir()
    before = (tmp_path / "config.yaml").read_text(encoding="utf-8")

    r = m.vaults_switch(m.VaultSwitchIn(path=str(named)))

    assert getattr(r, "status_code", 200) == 400 and "${" in json.loads(r.body)["error"]
    assert (tmp_path / "config.yaml").read_text(encoding="utf-8") == before
