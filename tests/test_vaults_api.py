"""GET /api/vaults and the registry file it reads and rewrites.

A fresh source clone has no data/ until something ingests, and the vault
registry lives at ROOT/data/.vault_registry.json. The first GET registers the
current vault, so it writes that file: with the folder missing, the console's
Settings > Vaults panel got a 500 on first run.

A registry that exists but cannot be read is a different case: reading it as
"no vaults yet" made that same GET save a registry holding only the current
vault, dropping every other vault and its saved settings.
"""
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


def test_get_vaults_succeeds_before_the_data_folder_exists(
        management_module, monkeypatch, tmp_path):
    # The real registry sits beside manage_api.py, in the checkout's own data/:
    # point it at a temp root that has no data/ folder.
    registry = tmp_path / "data" / ".vault_registry.json"
    monkeypatch.setattr(management_module, "_VAULT_REGISTRY", registry)
    assert not registry.parent.exists()

    client = TestClient(management_module.app, base_url="http://127.0.0.1")
    r = client.get("/api/vaults")

    assert r.status_code == 200, r.text
    # The shipped config names a vault, so this GET self-registered it. Without
    # the write, the test would pass without ever reaching the missing folder.
    assert registry.exists()


@pytest.mark.parametrize("raw", [
    # An in-place write cut short: the other vault's entry is half on disk.
    pytest.param(b'{\n  "vaults": [\n    {\n      "path": "D:/Notes/Other vault",'
                 b'\n      "lab', id="truncated-json"),
    # Valid JSON, but no "vaults" list to read.
    pytest.param(b'{"vault": [{"path": "D:/Notes/Other vault", "label": "Other vault"}]}',
                 id="no-vaults-key"),
])
def test_get_vaults_leaves_a_registry_it_cannot_read_untouched(
        management_module, monkeypatch, tmp_path, raw):
    registry = tmp_path / "data" / ".vault_registry.json"
    registry.parent.mkdir()
    registry.write_bytes(raw)
    monkeypatch.setattr(management_module, "_VAULT_REGISTRY", registry)

    client = TestClient(management_module.app, base_url="http://127.0.0.1",
                        raise_server_exceptions=False)
    r = client.get("/api/vaults")

    # The shipped config names a vault this file does not list: taking the read
    # error for "no vaults yet" self-registers that vault and saves over the file.
    assert registry.read_bytes() == raw
    assert r.status_code == 500


def test_a_save_that_dies_midway_leaves_the_previous_registry_whole(
        management_module, monkeypatch, tmp_path):
    registry = tmp_path / "data" / ".vault_registry.json"
    registry.parent.mkdir()
    before = b'{"vaults": [{"path": "D:/Notes/Other vault", "label": "Other vault"}]}'
    registry.write_bytes(before)
    monkeypatch.setattr(management_module, "_VAULT_REGISTRY", registry)

    def dies(fd):
        os.ftruncate(fd, 20)                                # half a file reaches the disk...
        raise OSError("power cut")                          # ...and then the process dies

    monkeypatch.setattr(os, "fsync", dies)
    with pytest.raises(OSError, match="power cut"):
        management_module._save_vaults([{"path": "D:/Notes/New vault", "label": "New vault"}])

    assert registry.read_bytes() == before                                  # the old file is whole
    assert [p.name for p in registry.parent.iterdir()] == [registry.name]   # and no temp is left


def test_the_registry_is_on_disk_before_it_replaces_the_old_one(management_module, monkeypatch, tmp_path):
    """A rename can reach the disk before the data it publishes: without an fsync first, a power cut
    just after a save left the registry zero-length (atomic_io and rewrite_jsonl say the same)."""
    registry = tmp_path / "data" / ".vault_registry.json"
    registry.parent.mkdir()
    registry.write_text('{"vaults": []}', encoding="utf-8")
    monkeypatch.setattr(management_module, "_VAULT_REGISTRY", registry)
    events, real_fsync, real_replace = [], os.fsync, os.replace

    def fsync(fd):
        events.append("fsync")
        real_fsync(fd)

    def replace(src, dst):
        if Path(dst) == registry:
            events.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    management_module._save_vaults([{"path": "D:/Notes/Other vault", "label": "Other vault"}])

    assert "Other vault" in registry.read_text(encoding="utf-8")
    assert events == ["fsync", "replace"]


def test_a_save_refused_by_a_lock_can_be_tried_again(management_module, monkeypatch, tmp_path):
    """The console lives for days and its threads are reused: a temp file kept after a refused swap
    (another program holding the registry open) would make every later save on that thread fail."""
    registry = tmp_path / "data" / ".vault_registry.json"
    registry.parent.mkdir()
    registry.write_text('{"vaults": []}', encoding="utf-8")
    monkeypatch.setattr(management_module, "_VAULT_REGISTRY", registry)
    entry = [{"path": "D:/Notes/Other vault", "label": "Other vault"}]

    def held(src, dst):
        raise PermissionError(13, "another program holds it open")

    with monkeypatch.context() as locked:
        locked.setattr(os, "replace", held)
        locked.setattr("src.utils.atomic_io._WAIT", 0)
        with pytest.raises(PermissionError, match="was not replaced"):
            management_module._save_vaults(entry)
        assert [p.name for p in registry.parent.iterdir()] == [registry.name]
        # Held itself (a scanner opens what was just written), the temp file cannot be deleted either.
        locked.setattr(Path, "unlink", lambda self, missing_ok=False: held(self, None))
        with pytest.raises(PermissionError, match="was not replaced"):
            management_module._save_vaults(entry)
    assert registry.read_text(encoding="utf-8") == '{"vaults": []}'

    management_module._save_vaults(entry)
    assert "Other vault" in registry.read_text(encoding="utf-8")


def _registered(m, client):
    return [Path(v["path"]).name for v in client.get("/api/vaults").json()["vaults"]]


def test_forgetting_a_vault_drops_its_entry_and_nothing_else(management_module, monkeypatch, tmp_path):
    m = management_module
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(m, "_VAULT_REGISTRY", tmp_path / "data" / ".vault_registry.json")
    client = TestClient(m.app, base_url="http://127.0.0.1")
    a, b = tmp_path / "Vault A", tmp_path / "Vault B"
    for v in (a, b):
        v.mkdir()
        assert client.post("/api/vaults/switch", json={"path": str(v)}).status_code == 200
    chunks = tmp_path / "data" / "vaults" / "vault_a" / "chunks.jsonl"
    chunks.write_text("{}\n", encoding="utf-8")
    before = _registered(m, client)
    config = (tmp_path / "config.yaml").read_bytes()

    r = client.post("/api/vaults/forget", json={"path": str(b)})        # the active one
    assert r.status_code == 400 and "active" in r.json()["error"]
    r = client.post("/api/vaults/forget", json={"path": str(tmp_path / "Never opened")})
    assert r.status_code == 404
    assert _registered(m, client) == before

    r = client.post("/api/vaults/forget", json={"path": str(a)})
    assert r.status_code == 200, r.text
    assert _registered(m, client) == [n for n in before if n != "Vault A"]
    assert chunks.is_file() and a.is_dir() and (tmp_path / "config.yaml").read_bytes() == config
