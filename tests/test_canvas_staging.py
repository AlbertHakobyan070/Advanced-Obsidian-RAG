"""Canvas staging (0.37.0): dropped canvases wait in <inbox>/_canvas/, which no canvas walk enters,
and are placed into the vault with one call that also queues their re-index."""
import errno
import io
import os
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.ingestion.canvas_loader import CanvasLoader, iter_canvas_files
from src.utils.config_loader import Config

CANVAS = (b'{"nodes":[{"id":"n1","type":"text","text":"A node with enough words to become one chunk '
          b'of text, well past the canvas lane minimum chunk size of fifty characters.",'
          b'"x":0,"y":0,"width":100,"height":60}],"edges":[]}')


@pytest.fixture
def st(management_module, monkeypatch, tmp_path):
    m = management_module
    vault = tmp_path / "vault"
    (vault / "Inbox").mkdir(parents=True)
    monkeypatch.setattr(m, "CFG", Config({"pdf": {"vault_path": str(vault)},
                                          "parser": {"vault_path": str(vault)},
                                          "webui": {"inbox_dir": "Inbox"}}, tmp_path))
    return SimpleNamespace(m=m, vault=vault, staging=vault / "Inbox" / "_canvas",
                           http=TestClient(m.app, base_url="http://127.0.0.1"))


def _up(st, *names, subdir="_canvas"):
    files = [("files", (n, io.BytesIO(CANVAS), "application/octet-stream")) for n in names]
    return st.http.post("/api/upload", files=files, data={"subdir": subdir})


def test_the_canvas_walk_never_enters_a_staging_folder(tmp_path):
    (tmp_path / "a.canvas").write_bytes(CANVAS)
    (tmp_path / "Inbox" / "_canvas").mkdir(parents=True)
    (tmp_path / "Inbox" / "_canvas" / "b.canvas").write_bytes(CANVAS)
    for skip in (None, {"custom"}):          # a configured skip list must not re-expose staging
        assert [p.name for p in iter_canvas_files(tmp_path, skip)] == ["a.canvas"]
        loader = CanvasLoader(tmp_path, tmp_path / "out.jsonl", skip_dirs=skip)
        assert [p.name for p in loader.discover_files()] == ["a.canvas"]


def test_canvas_upload_lands_in_staging_and_not_in_the_inbox_list(st):
    r = _up(st, "x.canvas")
    assert r.status_code == 200, r.text
    assert (st.staging / "x.canvas").is_file()
    assert "x.canvas" not in [f["name"] for f in st.http.get("/api/inbox").json()["files"]]
    staged = st.http.get("/api/canvas/staged").json()
    assert staged["ok"] and [f["name"] for f in staged["files"]] == ["x.canvas"]


def test_two_drops_of_one_name_both_survive(st):
    assert _up(st, "x.canvas").status_code == 200
    assert _up(st, "x.canvas").status_code == 200
    assert sorted(p.name for p in st.staging.iterdir()) == ["x (2).canvas", "x.canvas"]


def test_upper_case_extension_is_accepted_and_a_note_is_refused_first(st):
    assert _up(st, "MAP.CANVAS").status_code == 200
    r = _up(st, "ok.canvas", "notes.md")
    assert r.status_code == 400 and "notes.md" in r.json()["error"]
    assert not (st.staging / "ok.canvas").exists()     # refused before anything was written


def test_an_unknown_subdir_is_refused(st):
    r = _up(st, "x.canvas", subdir="../x")
    assert r.status_code == 400
    assert not (st.vault / "x").exists() and not (st.vault / "Inbox" / "x.canvas").exists()


def test_a_plain_upload_still_lands_in_the_inbox_root(st):
    r = st.http.post("/api/upload", files=[("files", ("a.pdf", io.BytesIO(b"%PDF-1.4"), "application/pdf"))])
    assert r.status_code == 200 and (st.vault / "Inbox" / "a.pdf").is_file()


# ---- Place & make walkable (POST /api/canvas/place) ------------------------------

@pytest.fixture
def pl(st, monkeypatch, tmp_path):
    m = st.m

    def cfg(mode="drop"):
        c = Config({"pdf": {"vault_path": str(st.vault)}, "parser": {"vault_path": str(st.vault)},
                    "webui": {"inbox_dir": "Inbox"}, "retrieval": {"generated_mode": mode}}, tmp_path)
        monkeypatch.setattr(m, "CFG", c)
        monkeypatch.setattr(m, "load_config", lambda *a, **k: c)
    cfg()
    queued, indexed = [], {}

    def enqueue(kind, prm, after=""):
        jid = f"{kind}#{len(queued)}"
        queued.append((kind, prm, after))
        return SimpleNamespace(id=jid, public=lambda: {"id": jid, "kind": kind})
    monkeypatch.setattr(m, "enqueue", enqueue)
    monkeypatch.setattr(m, "build_manifest", lambda force=False: indexed)
    km = tmp_path / "km"
    monkeypatch.setattr(m, "_km_staging", lambda: km)
    (st.vault / "Maps").mkdir()
    return SimpleNamespace(st=st, cfg=cfg, queued=queued, indexed=indexed, km=km,
                           place=lambda **b: st.http.post("/api/canvas/place", json=b))


def _map(pl, name="Book (generated).canvas"):
    d = pl.km / "book" / "pages-1-9"
    d.mkdir(parents=True)
    (d / "map.json").write_text(json.dumps({"canvas": name, "nodes": [], "edges": []}), encoding="utf-8")
    (d / name).write_bytes(CANVAS)
    return "book/pages-1-9", d / name


def test_place_moves_a_dropped_canvas_and_queues_ingest_then_append(pl):
    assert _up(pl.st, "x.canvas").status_code == 200
    r = pl.place(source="inbox", name="x.canvas", dest_dir="Maps")
    assert r.status_code == 200, r.text
    assert r.json()["placed"] == "Maps/x.canvas"
    assert (pl.st.vault / "Maps" / "x.canvas").is_file() and not (pl.st.staging / "x.canvas").exists()
    assert [k for k, _, _ in pl.queued] == ["ingest_canvas", "index_append"]
    assert pl.queued[1][2] == "ingest_canvas#0"            # the append waits for the ingest


def test_place_moves_a_canvas_across_drives(pl, monkeypatch):
    """An inbox or a folder that is a link to another drive: a rename cannot cross it."""
    assert _up(pl.st, "x.canvas").status_code == 200
    for name in ("replace", "rename"):
        def crossing(src, dst, *a, _real=getattr(os, name), **k):
            if os.fspath(src) == str(pl.st.staging / "x.canvas"):
                raise OSError(errno.EXDEV, "cannot move the file to a different disk drive")
            return _real(src, dst, *a, **k)
        monkeypatch.setattr(os, name, crossing)
    r = pl.place(source="inbox", name="x.canvas", dest_dir="Maps")
    assert r.status_code == 200, r.text
    assert (pl.st.vault / "Maps" / "x.canvas").read_bytes() == CANVAS
    assert not (pl.st.staging / "x.canvas").exists()


def test_place_copies_a_map_and_leaves_the_staged_map(pl):
    path, src = _map(pl)
    r = pl.place(source="map", map_path=path, dest_dir="Maps")
    assert r.status_code == 200, r.text
    assert (pl.st.vault / "Maps" / src.name).is_file() and src.is_file()


def test_place_never_overwrites(pl):
    (pl.st.vault / "Maps" / "x.canvas").write_bytes(b"mine")
    _up(pl.st, "x.canvas")
    r = pl.place(source="inbox", name="x.canvas", dest_dir="Maps")
    assert r.status_code == 409
    assert (pl.st.vault / "Maps" / "x.canvas").read_bytes() == b"mine"
    assert (pl.st.staging / "x.canvas").exists() and pl.queued == []


@pytest.mark.parametrize("dest", ["../x", "C:/elsewhere", "//server/share"])
def test_place_refuses_a_destination_outside_the_vault(pl, dest):
    _up(pl.st, "x.canvas")
    assert pl.place(source="inbox", name="x.canvas", dest_dir=dest).status_code == 400
    assert (pl.st.staging / "x.canvas").exists()


def test_place_refuses_a_missing_folder_or_a_file_and_creates_nothing(pl):
    _up(pl.st, "x.canvas")
    (pl.st.vault / "afile.md").write_text("x", encoding="utf-8")
    for dest in ("Nope/Deeper", "afile.md"):
        r = pl.place(source="inbox", name="x.canvas", dest_dir=dest)
        assert r.status_code == 404 and dest in r.json()["error"]
    assert not (pl.st.vault / "Nope").exists() and (pl.st.staging / "x.canvas").exists()


def test_place_refuses_a_staged_canvas_that_has_indexed_rows(pl):
    _up(pl.st, "x.canvas")
    pl.indexed["Inbox/_canvas/x.canvas"] = {"chunks": 1, "jsonls": ["canvas_chunks.jsonl"]}
    r = pl.place(source="inbox", name="x.canvas", dest_dir="Maps")
    assert r.status_code == 409 and "indexed" in r.json()["error"]


def test_place_refuses_a_name_that_is_not_a_plain_file_name(pl):
    assert pl.place(source="inbox", name="../secret.canvas", dest_dir="Maps").status_code == 400


def test_route_pointers_follow_a_generated_canvas_only_in_route_mode(pl):
    path, _ = _map(pl)
    pl.cfg("route")
    r = pl.place(source="map", map_path=path, dest_dir="Maps")
    assert r.status_code == 200, r.text
    assert [k for k, _, _ in pl.queued] == ["ingest_canvas", "index_append", "route_pointers"]
    pl.queued.clear()
    _up(pl.st, "plain.canvas")
    assert pl.place(source="inbox", name="plain.canvas", dest_dir="Maps").status_code == 200
    assert "route_pointers" not in [k for k, _, _ in pl.queued]


# ---- review fixes: every refusal Place can know about comes BEFORE the move --------------

def test_place_refuses_an_absolute_path_even_one_naming_a_vault_folder(pl):
    _up(pl.st, "x.canvas")
    r = pl.place(source="inbox", name="x.canvas", dest_dir="/Maps")
    assert r.status_code == 400 and "relative to the vault" in r.json()["error"]
    assert (pl.st.staging / "x.canvas").exists() and pl.queued == []


def test_place_checks_for_a_colliding_canvas_before_it_moves_anything(pl):
    (pl.st.vault / "Old Maps").mkdir()
    (pl.st.vault / "Old Maps" / "x.canvas").write_bytes(CANVAS)   # 'maps/x.canvas' is a substring of it
    _up(pl.st, "x.canvas")
    r = pl.place(source="inbox", name="x.canvas", dest_dir="Maps")
    assert r.status_code == 400 and "Old Maps/x.canvas" in r.json()["error"]
    assert (pl.st.staging / "x.canvas").exists() and not (pl.st.vault / "Maps" / "x.canvas").exists()
    assert pl.queued == []


def test_place_refuses_an_unreadable_canvas_before_it_moves(pl):
    pl.st.staging.mkdir(parents=True)
    (pl.st.staging / "bad.canvas").write_bytes(b"{not json")
    r = pl.place(source="inbox", name="bad.canvas", dest_dir="Maps")
    assert r.status_code == 400 and "nothing was moved" in r.json()["error"]
    assert (pl.st.staging / "bad.canvas").exists() and not (pl.st.vault / "Maps" / "bad.canvas").exists()


def test_place_refuses_a_folder_the_canvas_lane_never_reads(pl):
    (pl.st.vault / "Maps" / "_canvas").mkdir()
    _up(pl.st, "x.canvas")
    r = pl.place(source="inbox", name="x.canvas", dest_dir="Maps/_canvas")
    assert r.status_code == 400 and "never read" in r.json()["error"]
    assert (pl.st.staging / "x.canvas").exists() and pl.queued == []


# ---- fix-pass review: the check works in the canvas lane's own frame -------------------

def _cfg(pl, monkeypatch, tmp_path, vault, **extra):
    c = Config({"pdf": {"vault_path": str(vault)}, "parser": {"vault_path": str(vault)},
                "webui": {"inbox_dir": "Inbox"}, **extra}, tmp_path)
    monkeypatch.setattr(pl.st.m, "CFG", c)
    monkeypatch.setattr(pl.st.m, "load_config", lambda *a, **k: c)


def test_place_refuses_when_the_canvas_lane_reads_another_root(pl, monkeypatch, tmp_path):
    _up(pl.st, "x.canvas")
    _cfg(pl, monkeypatch, tmp_path, pl.st.vault, canvas={"vault_path": str(pl.st.vault / "Maps")})
    r = pl.place(source="inbox", name="x.canvas", dest_dir="Maps")
    assert r.status_code == 400 and "canvas lane reads" in r.json()["error"]
    assert (pl.st.staging / "x.canvas").exists() and pl.queued == []


def test_make_walkable_works_in_a_vault_reached_through_a_junction(pl, monkeypatch, tmp_path):
    real, link = tmp_path / "real", tmp_path / "jvault"
    (real / "Maps").mkdir(parents=True)
    (real / "Maps" / "x.canvas").write_bytes(CANVAS)
    try:
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(real), str(link))
        else:
            os.symlink(real, link, target_is_directory=True)
    except OSError as e:
        pytest.skip(f"cannot make a directory link here: {e}")
    _cfg(pl, monkeypatch, tmp_path, link)
    r = pl.st.http.post("/api/canvas/reindex", json={"path": "Maps/x.canvas"})
    assert r.status_code == 200, r.text
    assert [k for k, _, _ in pl.queued] == ["ingest_canvas", "index_append"]


def test_place_works_from_an_inbox_outside_the_vault(pl, monkeypatch, tmp_path):
    _cfg(pl, monkeypatch, tmp_path, pl.st.vault, webui={"inbox_dir": "../outbox"})
    assert _up(pl.st, "x.canvas").status_code == 200
    staged = tmp_path / "outbox" / "_canvas" / "x.canvas"
    assert staged.is_file()
    r = pl.place(source="inbox", name="x.canvas", dest_dir="Maps")
    assert r.status_code == 200, r.text
    assert (pl.st.vault / "Maps" / "x.canvas").is_file() and not staged.exists()


def test_a_canvas_of_the_wrong_shape_is_refused_readably_before_the_move(pl):
    pl.st.staging.mkdir(parents=True)
    (pl.st.staging / "odd.canvas").write_bytes(b'{"nodes": 5, "edges": []}')
    r = pl.place(source="inbox", name="odd.canvas", dest_dir="Maps")
    assert r.status_code == 400 and "nothing was moved" in r.json()["error"]
    assert (pl.st.staging / "odd.canvas").exists()


def test_place_strips_the_destination_before_judging_it(pl):
    _up(pl.st, "x.canvas")
    assert pl.place(source="inbox", name="x.canvas", dest_dir=" /Maps").status_code == 400
    assert (pl.st.staging / "x.canvas").exists()


def test_a_new_canvas_with_no_chunk_is_not_told_to_delete_old_chunks(pl):
    pl.st.staging.mkdir(parents=True)
    (pl.st.staging / "files.canvas").write_bytes(
        b'{"nodes":[{"id":"f","type":"file","file":"a.md","x":0,"y":0,"width":9,"height":9}],"edges":[]}')
    r = pl.place(source="inbox", name="files.canvas", dest_dir="Maps")
    assert r.status_code == 400 and "no text node" in r.json()["error"]
    assert "Documents tab" not in r.json()["error"]
