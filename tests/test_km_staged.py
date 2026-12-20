"""Staged knowledge maps: listing, guarded paths, removal, vault twins (src/knowledge_map/staged.py)."""
import json
from pathlib import Path

import pytest

from src.knowledge_map import staged


def _map(staging: Path, book="cba-law-on-custom", chap="pages-1-55", sha="ab" * 32, pages=(1, 55),
         started="20261209T051556123456Z") -> Path:
    d = staging / book / chap
    d.mkdir(parents=True)
    nodes = [{"id": "chapter", "kind": "hub"}, {"id": "sec-1", "kind": "hub"},
             {"id": "concept-a", "kind": "concept"}, {"id": "concept-b", "kind": "concept"}]
    edges = [{"id": "e1", "status": "inferred"}, {"id": "e2", "status": "structural"}]
    (d / "map.json").write_text(json.dumps({
        "source": {"file": "CBA Law On Custom.pdf", "sha256": sha, "pages": list(pages),
                   "title": "CBA Law On Custom"},
        "chapter": {"title": f"Pages {pages[0]}-{pages[1]}", "template": "outline"},
        "nodes": nodes, "edges": edges, "canvas": "x (generated).canvas"}), encoding="utf-8")
    (d / "x (generated).canvas").write_text(json.dumps({"nodes": [{"id": "chapter"}], "edges": []}),
                                           encoding="utf-8")
    (d / "run.json").write_text(json.dumps({"started_utc": started, "gate": {"ratio": 0.93}}),
                                encoding="utf-8")
    return d


def test_list_maps_summarises_each_map_newest_first(tmp_path):
    _map(tmp_path, chap="pages-1-8", pages=(1, 8), started="20261208T000000000000Z")
    _map(tmp_path)
    (tmp_path / "half" / "done").mkdir(parents=True)          # a failed run: no map.json
    maps = staged.list_maps(tmp_path)
    assert [m["path"] for m in maps] == ["cba-law-on-custom/pages-1-55", "cba-law-on-custom/pages-1-8"]
    m = maps[0]
    assert m["nodes"] == 2 and m["edges"] == 1                 # hubs and structural edges left out
    assert m["label"] == "CBA Law On Custom · Pages 1-55"
    assert m["pages"] == [1, 55] and m["gate_ratio"] == 0.93
    assert m["created"] == "2026-12-09T05:15:56Z"


def test_list_maps_of_a_missing_staging_dir_is_empty(tmp_path):
    assert staged.list_maps(tmp_path / "nope") == []


@pytest.mark.parametrize("bad", ["", "..", "../x", "a/../../x", "/etc", "C:/x", "a", "a/b/c"])
def test_map_dir_refuses_anything_but_a_map_folder(tmp_path, bad):
    _map(tmp_path)
    with pytest.raises(ValueError):
        staged.map_dir(tmp_path, bad)


def test_map_dir_refuses_a_folder_without_a_map(tmp_path):
    (tmp_path / "b" / "c").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        staged.map_dir(tmp_path, "b/c")


def test_read_canvas_and_remove(tmp_path):
    _map(tmp_path)
    data, summary = staged.read_canvas(tmp_path, "cba-law-on-custom/pages-1-55")
    assert data == {"nodes": [{"id": "chapter"}], "edges": []}
    assert summary["path"] == "cba-law-on-custom/pages-1-55"
    staged.remove_map(tmp_path, "cba-law-on-custom/pages-1-55")
    assert not (tmp_path / "cba-law-on-custom").exists()     # the emptied book folder goes too
    assert tmp_path.exists()


def test_remove_keeps_the_book_folder_while_other_maps_remain(tmp_path):
    _map(tmp_path)
    _map(tmp_path, chap="pages-1-8", pages=(1, 8))
    staged.remove_map(tmp_path, "cba-law-on-custom/pages-1-55")
    assert [m["path"] for m in staged.list_maps(tmp_path)] == ["cba-law-on-custom/pages-1-8"]


def test_remove_also_clears_a_failed_runs_checkpoints(tmp_path):
    d = tmp_path / "b" / "pages-1-2"
    (d / ".work" / "k").mkdir(parents=True)
    (d / "runs").mkdir()
    (d / "runs" / "t.json").write_text("{}")
    staged.remove_map(tmp_path, "b/pages-1-2")
    assert not (tmp_path / "b").exists()


def test_mapped_finds_maps_of_the_same_bytes(tmp_path):
    _map(tmp_path, sha="cd" * 32)
    _map(tmp_path, book="other", sha="ef" * 32)
    assert [m["path"] for m in staged.mapped(tmp_path, "cd" * 32)] == ["cba-law-on-custom/pages-1-55"]


def test_folder_for_matches_the_run(tmp_path):
    assert staged.folder_for("CBA Law On Custom", 1, 55) == "cba-law-on-custom/pages-1-55"


def test_find_twin_matches_bytes_not_names_and_skips_excluded_trees(tmp_path):
    vault = tmp_path / "vault"
    (vault / "Course").mkdir(parents=True)
    (vault / "Inbox" / "_converted").mkdir(parents=True)
    (vault / ".obsidian").mkdir()
    body = b"%PDF-1.4 the law" * 50
    fetched = vault / "Inbox" / "_converted" / "old.cba.am__custom.pdf"
    fetched.write_bytes(body)
    (vault / ".obsidian" / "copy.pdf").write_bytes(body)             # a skipped dir
    (vault / "Course" / "same size.pdf").write_bytes(b"x" * len(body))  # same size, other bytes
    twin = vault / "Course" / "CBA Law On Custom.pdf"
    twin.write_bytes(body)
    found = staged.find_twin(fetched, vault, skip_dirs={".obsidian"}, exclude=[vault / "Inbox"])
    assert found == twin
    # without the inbox excluded, the fetched copy must still never be its own twin
    assert staged.find_twin(fetched, vault, skip_dirs={".obsidian"}, exclude=[]) == twin
    twin.unlink()
    assert staged.find_twin(fetched, vault, skip_dirs={".obsidian"}, exclude=[vault / "Inbox"]) is None


def test_one_unreadable_map_does_not_hide_the_others(tmp_path):
    _map(tmp_path)
    for book, text in (("torn", '{"sou'), ("list", "[]")):
        (tmp_path / book / "pages-1-2").mkdir(parents=True)
        (tmp_path / book / "pages-1-2" / "map.json").write_text(text, encoding="utf-8")
    skipped = []
    assert [m["path"] for m in staged.list_maps(tmp_path, skipped)] == ["cba-law-on-custom/pages-1-55"]
    assert sorted(s["map"] for s in skipped) == ["list/pages-1-2", "torn/pages-1-2"]
    assert all(s["reason"] for s in skipped)
    with pytest.raises(ValueError):                            # the one map asked for still fails
        staged.read_canvas(tmp_path, "torn/pages-1-2")
