"""The vault switcher keeps each vault's files and embedder its own.

Every switch rewrites tmp_path/config.yaml (the fixture's copy of the example
config); the registry is pinned under tmp_path, so nothing touches the live one.
"""
import json
import os

import pytest
import yaml
from fastapi.testclient import TestClient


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
    indexes = m._shared_chroma_root(_disk(tmp_path, "paths.chroma_dir")).as_posix()
    new = tmp_path / "Vault B"
    new.mkdir()
    assert m.vaults_switch(m.VaultSwitchIn(path=str(new)))["scaffolded"] is True
    own = "data/vaults/vault_b"
    for key, base in [("paths.chunks_file", "chunks.jsonl"),
                      ("retrieval.parents_file", "parents_md.jsonl"),
                      ("pdf.output_file", "pdf_chunks.jsonl"),
                      ("notebooks.output_file", "ipynb_chunks.jsonl"),
                      ("code.output_file", "code_chunks.jsonl"),
                      ("canvas.output_file", "canvas_chunks.jsonl"),
                      ("pdf.figures_dir", "figures"),
                      ("notebooks.figures_dir", "notebook_figures"),
                      ("canvas.backup_dir", "canvas_backups"),
                      ("knowledge_map.staging_dir", "canvas_maps/staging")]:
        assert _disk(tmp_path, key) == f"{own}/{base}", key
    assert _disk(tmp_path, "paths.chroma_dir") == f"{indexes}/vault_vault_b/chroma_db"
    assert _disk(tmp_path, "paths.bm25_index") == f"{indexes}/vault_vault_b/bm25_index.pkl"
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


def test_the_switch_refuses_a_folder_that_is_not_there(management_module, monkeypatch, tmp_path):
    m = management_module
    registry = _setup(m, monkeypatch, tmp_path)
    before = (tmp_path / "config.yaml").read_bytes()
    r = m.vaults_switch(m.VaultSwitchIn(path=str(tmp_path / "gone")))
    assert getattr(r, "status_code", 200) == 400 and "does not exist" in json.loads(r.body)["error"]
    assert (tmp_path / "config.yaml").read_bytes() == before and not registry.exists()


# ------------------------------------------------ two vaults, one folder name

OWN_PATHS = ("paths.chunks_file", "pdf.output_file", "paths.chroma_dir", "paths.bm25_index")


def _open(m, tmp_path, vault):
    vault.mkdir(parents=True, exist_ok=True)
    r = m.vaults_switch(m.VaultSwitchIn(path=str(vault)))
    assert getattr(r, "status_code", 200) == 200, json.loads(r.body)["error"]
    return r, {k: _disk(tmp_path, k) for k in OWN_PATHS}


@pytest.mark.parametrize("second", ["Notes", "notes!"])
def test_two_vaults_with_one_folder_name_get_their_own_files(management_module, monkeypatch, tmp_path, second):
    """The data folder was named after the vault's folder alone, so Work/Notes and Home/Notes read and
    wrote one set of chunk files and one index. Each keeps its own, also on the way back."""
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    work, home = tmp_path / "Work" / "Notes", tmp_path / "Home" / second
    _, first = _open(m, tmp_path, work)
    _, other = _open(m, tmp_path, home)
    assert first["paths.chunks_file"] == "data/vaults/notes/chunks.jsonl"      # the plain name, while it is free
    shared = {k: v for k, v in first.items() if other[k] == v}
    assert not shared, f"two different vaults were given the same files: {shared}"
    assert _open(m, tmp_path, work)[1] == first
    assert _open(m, tmp_path, home)[1] == other


def test_a_forgotten_vault_finds_its_own_files_again(management_module, monkeypatch, tmp_path):
    """Forget keeps the files, and only the predictable name leads back to them. The answer says so,
    because the registry no longer knows whose files they are."""
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    work, home = tmp_path / "Work" / "Notes", tmp_path / "Home" / "Notes"
    paths = {}
    for vault in (work, home):
        out, paths[vault] = _open(m, tmp_path, vault)
        assert "already" not in out["note"]
        (tmp_path / paths[vault]["paths.chunks_file"]).write_text("{}\n", encoding="utf-8")
    _open(m, tmp_path, tmp_path / "Elsewhere")
    for vault in (work, home):
        assert m.vaults_forget(m.VaultForgetIn(path=str(vault)))["ok"] is True
    for vault in (home, work):                       # the one with the longer name first: "notes" is free now
        out, again = _open(m, tmp_path, vault)
        assert again == paths[vault]
        assert "already" in out["note"] and "data/vaults/notes" in out["note"], out["note"]


# ------------------------------------------------ a lane with a vault path of its own

def test_a_lanes_own_vault_path_follows_the_switch(management_module, monkeypatch, tmp_path):
    """pdf.vault_path (and the notebooks, code and canvas one) wins over parser.vault_path, and the
    console's tree and inbox read pdf.vault_path first: left alone by a switch, the old vault's PDFs
    were written into the new vault's chunk file."""
    from src.ingestion.pdf_loader import PDFLoader
    from src.utils.config_loader import load_config
    m = management_module
    registry = _setup(m, monkeypatch, tmp_path)
    monkeypatch.setattr("src.ingestion.pdf_loader.route_caches_to_disk", lambda p: None)
    old, new = tmp_path / "Vault A", tmp_path / "Vault B"
    old.mkdir()
    new.mkdir()
    cfg = tmp_path / "config.yaml"
    cfg.write_text(cfg.read_text(encoding="utf-8").replace(
        "\npdf:\n", f'\npdf:\n  vault_path: "{old.as_posix()}"\n', 1), encoding="utf-8")
    assert _disk(tmp_path, "pdf.vault_path") == old.as_posix()

    out = m.vaults_switch(m.VaultSwitchIn(path=str(new)))

    assert PDFLoader.from_config(load_config(cfg)).vault_path == new
    assert _disk(tmp_path, "pdf.output_file") == "data/vaults/vault_b/pdf_chunks.jsonl"
    # Someone may have pointed the lane elsewhere on purpose: the answer says what was replaced.
    assert "pdf.vault_path" in out["written"] and old.as_posix() in out["note"]
    on_disk = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert not any("vault_path" in on_disk[lane] for lane in ("notebooks", "code", "canvas"))   # never added
    # Not a per-vault setting: kept in the registry, it would fail every switch once the line is gone.
    assert all("pdf.vault_path" not in v["settings"]
               for v in json.loads(registry.read_text(encoding="utf-8"))["vaults"])


# ------------------------------------------------ the inbox move

def _stray(tmp_path):
    """A vault whose stored inbox is a stray chain holding a file of its own and one that clashes."""
    vault = tmp_path / "Vault B"
    stray = vault / "Drop" / "In"
    (stray / "a").mkdir(parents=True)
    (stray / "a" / "first.md").write_text("only here", encoding="utf-8")
    (stray / "page.md").write_text("new", encoding="utf-8")
    return vault, stray


def test_a_name_clash_in_the_inbox_refuses_the_switch_and_moves_nothing(management_module, monkeypatch, tmp_path):
    """It was a bare 500, after part of the inbox had moved; the file's name was only in the log."""
    m = management_module
    registry = _setup(m, monkeypatch, tmp_path)
    vault, stray = _stray(tmp_path)
    (vault / "Inbox" / "b").mkdir(parents=True)
    (vault / "Inbox" / "b" / "deep.md").write_text("old", encoding="utf-8")
    (stray / "b").mkdir()
    (stray / "b" / "deep.md").write_text("new", encoding="utf-8")
    _register(registry, vault, "Drop/In")
    files = {p: p.read_text(encoding="utf-8") for p in vault.rglob("*.md")}
    before = (tmp_path / "config.yaml").read_bytes(), registry.read_bytes()
    web = TestClient(m.app, base_url="http://127.0.0.1", raise_server_exceptions=False)

    r = web.post("/api/vaults/switch", json={"path": str(vault)})

    assert r.status_code == 400 and "deep.md" in r.json()["error"], r.text
    assert {p: p.read_text(encoding="utf-8") for p in vault.rglob("*.md")} == files
    assert ((tmp_path / "config.yaml").read_bytes(), registry.read_bytes()) == before


def test_a_refused_switch_leaves_the_stray_inbox_where_it_is(management_module, monkeypatch, tmp_path):
    """The other 400, a key config.yaml lacks, also came after the files had moved."""
    m = management_module
    registry = _setup(m, monkeypatch, tmp_path)
    vault, stray = _stray(tmp_path)
    _register(registry, vault, "Drop/In")
    cfg = tmp_path / "config.yaml"
    cfg.write_text("\n".join(ln for ln in cfg.read_text(encoding="utf-8").split("\n")
                             if not ln.lstrip().startswith("vault_tree_root:")), encoding="utf-8")
    r = m.vaults_switch(m.VaultSwitchIn(path=str(vault)))
    assert getattr(r, "status_code", 200) == 400
    assert (stray / "a" / "first.md").is_file() and not (vault / "Inbox").exists()


@pytest.mark.parametrize("stored", ["../drop", "../gone"])
def test_an_inbox_outside_the_vault_is_kept(management_module, monkeypatch, tmp_path, stored):
    """An inbox beside the vault is the owner's choice. Taken for a stray chain, its files moved into
    the vault and every empty folder of the vault's PARENT was removed."""
    m = management_module
    registry = _setup(m, monkeypatch, tmp_path)
    home = tmp_path / "home"
    vault = home / "Course"                          # no file in it yet: nothing else marks the parent as in use
    for d in (vault, home / "drop", home / "Archive" / "2024"):
        d.mkdir(parents=True)
    (home / "drop" / "a.pdf").write_bytes(b"%PDF")
    if stored == "../gone":
        (home / "drop" / "a.pdf").unlink()
    before = sorted(home.rglob("*"))
    _register(registry, vault, stored)
    out = m.vaults_switch(m.VaultSwitchIn(path=str(vault)))
    assert out["ok"] is True and _disk(tmp_path, "webui.inbox_dir") == stored
    assert set(before) <= set(home.rglob("*"))


@pytest.mark.parametrize("inbox", [
    "./Drop", pytest.param("an absolute path", marks=pytest.mark.skipif(
        os.name != "nt", reason="a leading / is stripped, and refused by Settings"))])
def test_an_inbox_however_it_is_spelled_is_no_stray_chain(management_module, monkeypatch, tmp_path, inbox):
    """Settings accepts an absolute path and "./Drop". The first folder of either, joined to the vault,
    is the vault itself: the files moved out of the inbox, and the vault's empty folders went."""
    m = management_module
    registry = _setup(m, monkeypatch, tmp_path)
    vault = tmp_path / "Course"
    drop = vault / "Drop" if inbox == "./Drop" else tmp_path / "Drop"
    for d in (vault / "Lectures" / "W1", drop):
        d.mkdir(parents=True)
    (drop / "a.pdf").write_bytes(b"%PDF")
    stored = inbox if inbox == "./Drop" else drop.as_posix()
    _register(registry, vault, stored)
    assert m.vaults_switch(m.VaultSwitchIn(path=str(vault)))["ok"] is True
    assert (drop / "a.pdf").is_file() and (vault / "Lectures" / "W1").is_dir()
    assert (vault / _disk(tmp_path, "webui.inbox_dir")).resolve() == (vault / stored).resolve()


@pytest.mark.parametrize("stored", [None, "Inbox", "Drop/In"])
def test_a_file_where_the_inbox_goes_refuses_the_switch(management_module, monkeypatch, tmp_path, stored):
    """The switch was saved, and then making the inbox folder failed: a bare 500."""
    m = management_module
    registry = _setup(m, monkeypatch, tmp_path)
    vault, stray = _stray(tmp_path)
    (vault / "Inbox").write_text("a file", encoding="utf-8")
    if stored:
        _register(registry, vault, stored)
    before = (tmp_path / "config.yaml").read_bytes(), registry.exists() and registry.read_bytes()
    r = m.vaults_switch(m.VaultSwitchIn(path=str(vault)))
    assert getattr(r, "status_code", 200) == 400 and "Inbox" in json.loads(r.body)["error"]
    assert ((tmp_path / "config.yaml").read_bytes(), registry.exists() and registry.read_bytes()) == before
    assert (stray / "page.md").is_file()


def test_a_registry_that_cannot_be_saved_strands_no_inbox_file(management_module, monkeypatch, tmp_path):
    """config.yaml names the new inbox by then, so a retry sees no stray chain: a file still in it
    would never be moved and never be mentioned."""
    m = management_module
    registry = _setup(m, monkeypatch, tmp_path)
    vault, stray = _stray(tmp_path)
    _register(registry, vault, "Drop/In")

    def held(vaults):
        raise PermissionError(13, "another program holds it open")

    monkeypatch.setattr(m, "_save_vaults", held)
    with pytest.raises(PermissionError):
        m.vaults_switch(m.VaultSwitchIn(path=str(vault)))
    assert _disk(tmp_path, "webui.inbox_dir") == "Inbox"
    assert (vault / "Inbox" / "page.md").is_file() and not stray.exists()


def test_a_switch_whose_inbox_move_fails_says_what_is_left(management_module, monkeypatch, tmp_path):
    """The move comes after config.yaml is saved, so a file another program holds open cannot undo the
    switch: the answer says it happened, and where the files still are."""
    m = management_module
    registry = _setup(m, monkeypatch, tmp_path)
    vault, stray = _stray(tmp_path)
    _register(registry, vault, "Drop/In")

    def held(src, dst):
        raise PermissionError(13, "another program holds it open", src)

    monkeypatch.setattr(m.shutil, "move", held)
    out = m.vaults_switch(m.VaultSwitchIn(path=str(vault)))
    assert out["ok"] is True and "Drop/In" in out["note"] and "holds it open" in out["note"]
    assert _disk(tmp_path, "webui.inbox_dir") == "Inbox" and (stray / "page.md").is_file()
    saved = {v["label"]: v["settings"]["webui.inbox_dir"]
             for v in json.loads(registry.read_text(encoding="utf-8"))["vaults"] if v["label"] == vault.name}
    assert saved == {vault.name: "Inbox"}


# ------------------------------------------------ another vault through Settings

LANE_FILES = ("pdf.output_file", "notebooks.output_file", "code.output_file", "canvas.output_file")


@pytest.fixture
def settings(management_module, monkeypatch, tmp_path):
    """(save, lanes): POST /api/settings against the scratch config, and the lane files it names."""
    m = management_module
    _setup(m, monkeypatch, tmp_path)
    monkeypatch.setattr(m, "_torch_devices", lambda: ({}, ["auto", "cpu"]))
    (tmp_path / "Vault B").mkdir()

    def save(changes):
        r = m.settings_update(m.SettingsIn(changes=changes))
        return (r.status_code, json.loads(r.body)) if hasattr(r, "status_code") else (200, r)

    return save, lambda: {k: _disk(tmp_path, k) for k in LANE_FILES}


def test_another_vault_set_up_in_settings_gets_its_own_lane_files(settings, tmp_path):
    """Settings > Paths told people to change the vault root, Chroma folder, BM25 file and chunks file
    for another vault. The lane files, which that page cannot edit, stayed the first vault's, and an
    ingest of the second one replaced them."""
    save, lanes = settings
    first, own = lanes(), (tmp_path / "data_b").as_posix()
    code, out = save({"parser.vault_path": (tmp_path / "Vault B").as_posix(),
                      "paths.chroma_dir": f"{own}/chroma_db", "paths.bm25_index": f"{own}/bm25_index.pkl",
                      "paths.chunks_file": f"{own}/chunks.jsonl"})
    assert code == 200, out
    assert lanes() == {k: f"{own}/{v.rsplit('/', 1)[-1]}" for k, v in first.items()}
    assert _disk(tmp_path, "eval.sets_dir") == f"{own}/eval_sets"
    assert set(LANE_FILES) <= set(out["written"]) and "pdf.output_file" in out["note"]
    assert "WARNING" not in out["note"]


def test_a_save_that_leaves_the_index_shared_says_so(settings, tmp_path):
    save, _ = settings
    code, out = save({"parser.vault_path": (tmp_path / "Vault B").as_posix(),
                      "paths.chunks_file": "data_b/chunks.jsonl", "paths.bm25_index": "data_b/bm25_index.pkl"})
    assert code == 200 and "WARNING: paths.chroma_dir" in out["note"], out["note"]


def test_another_vault_set_up_in_settings_takes_a_lanes_own_path_along(settings, tmp_path):
    """The lane writes the new vault's file from here on, so it must not go on reading the old vault."""
    save, _ = settings
    cfg = tmp_path / "config.yaml"
    cfg.write_text(cfg.read_text(encoding="utf-8").replace(
        "\npdf:\n", '\npdf:\n  vault_path: "D:/Vault A"\n', 1), encoding="utf-8")
    new = (tmp_path / "Vault B").as_posix()
    assert save({"parser.vault_path": new})[0] == 200
    assert _disk(tmp_path, "pdf.vault_path") == "D:/Vault A"                 # a moved folder: not touched
    assert save({"parser.vault_path": tmp_path.as_posix()})[0] == 200
    code, out = save({"parser.vault_path": new, "paths.chunks_file": "data_b/chunks.jsonl"})
    assert code == 200 and _disk(tmp_path, "pdf.vault_path") == new
    assert "pdf.vault_path" in out["written"] and "D:/Vault A" in out["note"]


def test_a_second_vault_cannot_take_a_registered_vaults_data_folder(
        settings, management_module, monkeypatch, tmp_path):
    """Not only the active vault's: with B open, files beside A's chunks file would be A's."""
    save, lanes = settings
    m = management_module
    _open(m, tmp_path, tmp_path / "Vault A")
    a = lanes()
    _open(m, tmp_path, tmp_path / "Vault B")
    b = lanes()
    (tmp_path / "Vault C").mkdir()
    code, out = save({"parser.vault_path": (tmp_path / "Vault C").as_posix(),
                      "paths.chunks_file": "data/vaults/vault_a/c_chunks.jsonl"})
    assert code == 400 and "Vault A" in out["error"], out
    assert lanes() == b != a


def test_the_first_setup_may_keep_the_shipped_data_folder(settings, management_module, tmp_path):
    """The example config's vault is a placeholder: it has no folder and no files to protect, even
    once opening the Settings page has put it in the registry."""
    save, _ = settings
    management_module.vaults_list()
    code, out = save({"parser.vault_path": (tmp_path / "Vault B").as_posix(),
                      "paths.chunks_file": "data/b_chunks.jsonl"})
    assert code == 200, out


def test_a_second_vault_cannot_share_the_first_ones_data_folder(settings, tmp_path):
    """Beside the first vault's chunks file, the second one's lane files ARE the first one's."""
    save, _ = settings
    (tmp_path / _disk(tmp_path, "pdf.output_file")).write_text("{}\n", encoding="utf-8")
    before = (tmp_path / "config.yaml").read_bytes()
    beside = _disk(tmp_path, "paths.chunks_file").replace("chunks.jsonl", "b_chunks.jsonl")
    code, out = save({"parser.vault_path": (tmp_path / "Vault B").as_posix(), "paths.chunks_file": beside})
    assert code == 400 and "Vaults" in out["error"]
    assert (tmp_path / "config.yaml").read_bytes() == before


@pytest.mark.parametrize("also", ["nothing", "the same chunks file", "a new chunks file, same vault"])
def test_settings_that_open_no_other_vault_leave_the_lane_files_alone(settings, tmp_path, also):
    """A vault root changed alone is a vault folder that moved; a client may post every field back."""
    save, lanes = settings
    first, chunks = lanes(), _disk(tmp_path, "paths.chunks_file")
    changes = {"parser.vault_path": (tmp_path / "Vault B").as_posix()}
    if also == "the same chunks file":
        changes["paths.chunks_file"] = chunks
    elif also != "nothing":
        assert save(changes)[0] == 200
        changes["paths.chunks_file"] = "data_b/chunks.jsonl"
    code, out = save(changes)
    assert code == 200, out
    assert lanes() == first and sorted(out["written"]) == sorted(changes)
