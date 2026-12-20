"""No run may silently empty or shrink a chunk file, or an index built from one.

Run:  python -m pytest tests/test_chunk_file_losses.py -q

The chunk JSONLs are primary data: most of the corpus has no recorded ingest command. Every
loader replaces its whole output file, so a run that finds nothing (an offline vault drive),
fails on one file, or is narrowed by config.yaml used to drop rows from it, without a backup
and mostly from a job that reported success. The sparse index is re-derived from those files,
so the same rows then left keyword search while the dense index kept them.

Real files and real Chroma stores under tmp_path, a fake embedding backend, no model.
"""
import contextlib
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import yaml

from src.embeddings.embedder import Embedder, build_sparse_union
from src.embeddings.registry import EmbeddingSpec
from src.utils.chroma_client import persistent_client
from src.utils.config_loader import Config

DIM = 16
BODY = "A sentence about the subject that is long enough to be kept by the minimum size. " * 5


class FakeBackend:
    dimension = DIM

    def embed(self, texts):
        raw = [np.frombuffer(hashlib.sha256(t.encode()).digest()[:DIM], dtype=np.uint8) - 127.5 for t in texts]
        return [(v / np.linalg.norm(v)).tolist() for v in raw]


def _cfg(tmp_path) -> Config:
    (tmp_path / "data").mkdir(exist_ok=True)
    return Config({"paths": {"chunks_file": "data/chunks.jsonl", "chroma_dir": "chroma_db",
                             "bm25_index": "index/bm25.pkl", "collection_name": "active"}}, tmp_path)


def _embedder(cfg) -> Embedder:
    return Embedder(backend=FakeBackend(), chunks_file=cfg.path("paths.chunks_file"),
                    chroma_dir=cfg.path("paths.chroma_dir"), bm25_index=cfg.path("paths.bm25_index"),
                    collection_name="active", batch_size=2, spec=EmbeddingSpec("local", "local", "fake/model"))


def _row(i, text, source="a.md", **meta):
    return {"doc_id": i, "text": text, "metadata": {"source_file": source, **meta}}


def _jsonl(path: Path, *rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _ids_in(path: Path) -> set[str]:
    return {json.loads(line)["doc_id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _dense_ids(cfg) -> set[str]:
    return set(persistent_client(cfg.path("paths.chroma_dir")).get_collection("active").get(include=[])["ids"])


def _sparse_ids(cfg) -> set[str]:
    with open(cfg.path("paths.bm25_index"), "rb") as f:
        return set(pickle.load(f)["ids"])


def _rebuild_bm25(cfg) -> int:
    return build_sparse_union(cfg.path("paths.chunks_file"), cfg.path("paths.bm25_index"))


def _run_lane(tmp_path, monkeypatch, command: str, sections: dict, *flags) -> int:
    """`python main.py --config <this> <command> <flags>` in process. Returns the exit code
    (1 for a refusal raised)."""
    import main
    from src.ingestion import pdf_loader
    monkeypatch.setattr(pdf_loader, "route_caches_to_disk", lambda p: None)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(sections), encoding="utf-8")
    args = main.build_parser().parse_args(["--config", str(path), command, *flags])
    try:
        args.func(args)
    except SystemExit as e:
        return int(e.code or 0)
    except ValueError:
        return 1
    return 0


# ---- a run that finds nothing ---------------------------------------------------------------

@pytest.mark.parametrize("command, section", [
    ("ingest-pdfs", "pdf"), ("ingest-notebooks", "notebooks"), ("ingest-code", "code"),
    ("ingest-canvas", "canvas")])
def test_a_run_that_finds_no_file_keeps_the_old_chunk_file(tmp_path, monkeypatch, command, section):
    """main.py says "NOTHING was ingested", and atomic_io calls the chunk JSONLs primary data; the old rows must stay."""
    old = _jsonl(tmp_path / "data" / "lane_chunks.jsonl", _row("p1", "page one", "Books/a.pdf"))
    _run_lane(tmp_path, monkeypatch, command, {
        "parser": {"vault_path": str(tmp_path / "unplugged_drive")},
        section: {"output_file": str(old), **({"ocr_enabled": False} if section == "pdf" else {})}})
    assert _ids_in(old) == {"p1"}


@pytest.mark.parametrize("command, section", [
    ("ingest-pdfs", "pdf"), ("ingest-notebooks", "notebooks"), ("ingest-code", "code"),
    ("ingest-canvas", "canvas")])
@pytest.mark.parametrize("old_rows", [True, False])
def test_a_run_that_finds_no_file_exits_3_and_says_why(tmp_path, monkeypatch, capsys, command, section, old_rows):
    """Exit 3 is what skips the queued index_append, with or without an old file to protect.
    ingest-notebooks used to print its success line and exit 0."""
    out = tmp_path / "data" / "lane_chunks.jsonl"
    if old_rows:
        _jsonl(out, _row("p1", "page one", "Books/a.pdf"))
    code = _run_lane(tmp_path, monkeypatch, command, {
        "parser": {"vault_path": str(tmp_path / "unplugged_drive")},
        section: {"output_file": str(out), **({"ocr_enabled": False} if section == "pdf" else {})}})
    said = capsys.readouterr().out
    assert code == 3 and "✅" not in said
    assert ("api/documents/delete" in said) is old_rows         # the way to drop a lane's last documents
    assert [p.name for p in out.parent.iterdir()] == [out.name]             # no temp file left


def test_a_markdown_export_of_nothing_keeps_the_old_chunk_file(tmp_path):
    """The whole-vault parse refuses a missing folder, but not an empty one (an unmounted volume)."""
    from src.ingestion.obsidian_parser import ObsidianParser
    from src.utils.lane_guard import EmptyOutput
    out = _jsonl(tmp_path / "chunks.jsonl", _row("m1", "a note"))
    (tmp_path / "vault").mkdir()
    parser = ObsidianParser(str(tmp_path / "vault"))
    with pytest.raises(EmptyOutput):
        parser.export_jsonl(parser.parse_all(verbose=False), str(out))
    assert _ids_in(out) == {"m1"}


@pytest.mark.parametrize("module, flags", [("obsidian_parser", ("{vault}", "-o", "{out}", "--parents-out", "")),
                                           ("code_loader", ("--output", "{out}")),
                                           ("ipynb_loader", ("--output", "{out}")), ("pdf_loader", ("--no-ocr",))])
def test_a_loader_run_by_itself_that_finds_nothing_exits_3_with_the_reason(tmp_path, monkeypatch, capsys, module, flags):
    """`python -m src.ingestion.<loader>` ended in a traceback where main.py prints the message."""
    import importlib
    from src.ingestion import pdf_loader
    from src.utils import config_loader
    monkeypatch.setattr(pdf_loader, "route_caches_to_disk", lambda p: None)
    vault, out = tmp_path / "vault", tmp_path / "data" / "pdf_chunks.jsonl"
    vault.mkdir()
    if module != "pdf_loader":                               # it has no --output: its own file it is
        out = out.with_name("x_chunks.jsonl")
    _jsonl(out, _row("p1", "indexed earlier"))
    cfg = Config({"parser": {"vault_path": str(vault)}}, tmp_path)
    monkeypatch.setattr(config_loader, "load_config", lambda *a: cfg)
    monkeypatch.setattr(sys, "argv", [module, *(f.format(vault=vault, out=out) for f in flags)])
    with pytest.raises(SystemExit) as exc:
        importlib.import_module(f"src.ingestion.{module}").main()
    assert exc.value.code == 3 and "produced no rows" in capsys.readouterr().err
    assert _ids_in(out) == {"p1"}


def test_an_old_file_without_rows_may_be_replaced_by_an_empty_one(tmp_path):
    """What a delete of the lane's last document leaves: nothing to protect, so nothing is refused."""
    from src.utils.lane_guard import refuse_empty_output
    (tmp_path / "blank_chunks.jsonl").write_bytes(b"\r\n\r\n")
    for name in ("blank_chunks.jsonl", "missing_chunks.jsonl"):
        refuse_empty_output(tmp_path / name, 0)


# ---- a folder that cannot be listed -----------------------------------------------------------

def _lane_with_a_locked_folder(tmp_path, monkeypatch, lane):
    """(run, out, ext): a lane over Course/good and Locked/Sub/bad, where Locked refuses a listing."""
    from src.ingestion.canvas_loader import CanvasLoader
    from src.ingestion.code_loader import CodeLoader
    from src.ingestion.ipynb_loader import NotebookLoader
    from src.ingestion.obsidian_parser import ObsidianParser
    from src.ingestion.pdf_loader import PDFLoader
    vault, out = tmp_path / "vault", tmp_path / "data" / "x_chunks.jsonl"
    ext = {"md": ".md", "notebooks": ".py", "code": ".js", "pdf": ".pdf", "canvas": ".canvas"}[lane]
    body = f"# Title\n\n{BODY}\n" if lane != "canvas" else json.dumps({"nodes": [
        {"id": "n1", "type": "text", "text": BODY, "x": 0, "y": 0, "width": 9, "height": 9}], "edges": []})
    for rel in ("Course/good", "Locked/Sub/bad"):
        (vault / rel).parent.mkdir(parents=True)
        (vault / (rel + ext)).write_text(body, encoding="utf-8")
    real = os.scandir

    def scandir(path="."):
        if Path(path).name == "Locked":
            raise PermissionError(13, "Access is denied", str(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    if lane == "md":
        def run():
            parser = ObsidianParser(str(vault))
            parser.export_jsonl(parser.parse_all(verbose=False), str(out))
        return run, out, ext
    if lane == "pdf":
        loader = PDFLoader(vault_path=vault, output_file=out, scratch_dir=tmp_path, ocr_enabled=False)
        monkeypatch.setattr(loader, "load_pdf", lambda p: loader._chunks_from_md(
            [{"text": BODY, "metadata": {"page_number": 1}}], str(p.relative_to(vault)), p, {}, {}))
    else:
        loader = {"code": CodeLoader, "notebooks": NotebookLoader, "canvas": CanvasLoader}[lane](
            vault_path=vault, output_file=out)
    return loader.ingest_vault, out, ext


LANES = ["md", "notebooks", "code", "pdf", "canvas"]


@pytest.mark.parametrize("lane", LANES)
def test_a_folder_that_cannot_be_listed_stops_the_run_that_would_drop_its_rows(tmp_path, monkeypatch, lane):
    """os.walk passes over such a folder without a word: its files read as deleted, and their rows left."""
    from src.utils.lane_guard import EmptyOutput
    run, out, ext = _lane_with_a_locked_folder(tmp_path, monkeypatch, lane)
    _jsonl(out, _row("g1", "good", f"Course/good{ext}"), _row("b1", "bad", f"locked\\Sub\\bad{ext}"))
    raw = out.read_bytes()
    with pytest.raises(EmptyOutput, match="cannot list .*Locked.*Access is denied"):
        run()
    assert out.read_bytes() == raw and [p.name for p in out.parent.iterdir()] == [out.name]


@pytest.mark.parametrize("lane", LANES)
def test_a_folder_that_never_gave_a_row_is_only_warned_about(tmp_path, monkeypatch, caplog, lane):
    """A vault at the root of a drive holds System Volume Information: its ingests work today."""
    run, out, ext = _lane_with_a_locked_folder(tmp_path, monkeypatch, lane)
    _jsonl(out, _row("g0", "good, as it was", f"Course/good{ext}"), _row("z1", "a name that starts alike", f"Locked up{ext}"))
    run()
    assert len(_ids_in(out)) == 1 and not {"g0", "z1"} & _ids_in(out)
    assert "cannot list" in caplog.text and "Locked" in caplog.text


@pytest.mark.parametrize("command, section, ext", [("ingest-code", "code", ".js"), ("ingest-md", "parser", ".md")])
def test_a_folder_that_cannot_be_listed_is_a_message_and_exit_3(tmp_path, monkeypatch, capsys, command, section, ext):
    _run, out, _ext = _lane_with_a_locked_folder(tmp_path, monkeypatch, {".js": "code", ".md": "md"}[ext])
    _jsonl(out, _row("b1", "bad", f"Locked/Sub/bad{ext}"))
    code = _run_lane(tmp_path, monkeypatch, command, {"parser": {"vault_path": str(tmp_path / "vault")}},
                     "--include-path", "o", "--output", str(out))
    said = capsys.readouterr()
    assert code == 3 and "cannot list" in said.out + said.err and _ids_in(out) == {"b1"}


@pytest.mark.skipif(sys.platform != "win32", reason="os.walk enters a junction, not a symlink")
def test_a_junction_whose_drive_is_gone_is_such_a_folder(tmp_path):
    import _winapi
    import shutil
    from src.ingestion.canvas_loader import iter_canvas_files
    from src.ingestion.code_loader import CodeLoader
    from src.utils.lane_guard import EmptyOutput
    vault, drive, out = tmp_path / "vault", tmp_path / "drive", tmp_path / "data" / "code_chunks.jsonl"
    for folder, name in ((vault, "a.js"), (drive, "b.js")):
        folder.mkdir()
        (folder / name).write_text(f"// {name}\n" + "const x = compute(1);\n" * 20, encoding="utf-8")
    _winapi.CreateJunction(str(drive), str(vault / "Linked"))
    CodeLoader(vault_path=vault, output_file=out).ingest_vault(verbose=False)
    before = _ids_in(out)
    assert len(before) == 2
    shutil.rmtree(drive)
    with pytest.raises(EmptyOutput, match="Linked"):
        CodeLoader(vault_path=vault, output_file=out).ingest_vault(verbose=False)
    assert _ids_in(out) == before
    assert list(iter_canvas_files(vault)) == []             # the console's listings go on without it


# ---- a run in which one file fails ----------------------------------------------------------

def test_a_failed_file_does_not_lose_its_rows_in_a_run_that_reports_success(tmp_path, monkeypatch):
    """src/utils/lane_guard.py names the harm: rows leave the chunk file "from a job that reported success"."""
    vault = tmp_path / "vault"
    vault.mkdir()
    cell = {"cell_type": "markdown", "metadata": {}, "source": BODY}
    (vault / "good.ipynb").write_text(json.dumps({"cells": [cell], "metadata": {}, "nbformat": 4,
                                                  "nbformat_minor": 5}), encoding="utf-8")
    (vault / "bad.ipynb").write_text('{"cells": [', encoding="utf-8")       # cut off mid-save
    out = _jsonl(tmp_path / "data" / "ipynb_chunks.jsonl", _row("b1", "bad's rows, indexed earlier", "bad.ipynb"))
    code = _run_lane(tmp_path, monkeypatch, "ingest-notebooks", {
        "parser": {"vault_path": str(vault)}, "notebooks": {"output_file": str(out)}})
    assert code == 0 and "b1" in _ids_in(out) and len(_ids_in(out)) == 2


def _lane_with_a_bad_file(tmp_path, monkeypatch, lane, bad_by):
    """(run, out, bad's stored source_file): a lane over Course/good and Course/bad, bad failing."""
    from src.ingestion.code_loader import CodeLoader
    from src.ingestion.ipynb_loader import NotebookLoader
    from src.ingestion.obsidian_parser import ObsidianParser
    from src.ingestion.pdf_loader import PDFLoader
    vault, out = tmp_path / "vault", tmp_path / "data" / "x_chunks.jsonl"
    (vault / "Course").mkdir(parents=True)
    ext = {"md": ".md", "notebooks": ".py", "code": ".js", "pdf": ".pdf"}[lane]
    for name in ("good", "bad"):
        (vault / "Course" / (name + ext)).write_text(f"# {name}\n\n{BODY}\n", encoding="utf-8")

    real = Path.read_text

    def locked(self, *a, **kw):
        if self.stem == "bad":
            raise PermissionError(13, "held open by another program")
        return real(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", locked)
    if lane == "md":
        def run():
            parser = ObsidianParser(str(vault))
            parser.export_jsonl(parser.parse_all(verbose=False), str(out))
    elif lane == "pdf":
        loader = PDFLoader(vault_path=vault, output_file=out, scratch_dir=tmp_path, ocr_enabled=False)
        real_load = loader.load_pdf

        def load(p):
            if p.stem == "good":
                return loader._chunks_from_md([{"text": BODY, "metadata": {"page_number": 1}}],
                                              str(p.relative_to(vault)), p, {}, {})
            if bad_by == "raise":
                raise MemoryError("a page too large")
            return real_load(p)                         # not a PDF at all: load_pdf logs it and returns []

        monkeypatch.setattr(loader, "load_pdf", load)
        run = loader.ingest_vault
    else:
        run = {"code": CodeLoader, "notebooks": NotebookLoader}[lane](vault_path=vault, output_file=out).ingest_vault
    return run, out, f"Course/bad{ext}"


@pytest.mark.parametrize("lane, bad_by", [("md", ""), ("notebooks", ""), ("code", ""), ("pdf", "open"), ("pdf", "raise")])
@pytest.mark.parametrize("sep", ["/", "\\"])
def test_every_lane_keeps_the_rows_of_a_file_that_failed(tmp_path, monkeypatch, caplog, capsys, lane, bad_by, sep):
    """The failed file's rows stay, whichever separator stored them (a PC-built file on a Mac); the
    good file's are replaced, a row of a file that is gone leaves, and the failure is named."""
    run, out, bad = _lane_with_a_bad_file(tmp_path, monkeypatch, lane, bad_by)
    ext = Path(bad).suffix
    _jsonl(out, _row("b1", "bad, part one \u2028 with a line separator", bad.replace("/", sep)),
           _row("g1", "good, as it was", bad.replace("bad", "good").replace("/", sep)),
           _row("b2", "bad, part two", bad.replace("/", sep)), _row("z1", "deleted long ago", f"Course/gone{ext}"))
    before = [json.loads(x) for x in out.read_text(encoding="utf-8").split("\n") if x]
    run()
    rows = {r["doc_id"]: r for r in (json.loads(x) for x in out.read_text(encoding="utf-8").split("\n") if x)}
    assert {"b1", "b2"} <= set(rows) and not {"g1", "z1"} & set(rows) and len(rows) >= 3
    for old in (before[0], before[2]):
        assert rows[old["doc_id"]] == {**old, "kept": True}                  # text and metadata untouched
    assert all("kept" not in r for i, r in rows.items() if i not in ("b1", "b2"))
    said = caplog.text + capsys.readouterr().err
    assert "FAILED, 2 row(s) of earlier runs kept" in said and "bad" in said.rsplit("kept for them", 1)[1]


def test_a_run_in_which_every_file_failed_is_not_refused_as_empty(tmp_path, monkeypatch):
    run, out, bad = _lane_with_a_bad_file(tmp_path, monkeypatch, "code", "")
    (tmp_path / "vault" / "Course" / "good.js").unlink()
    _jsonl(out, _row("b1", "bad", bad))
    run()
    assert _ids_in(out) == {"b1"}


def test_a_failed_note_keeps_the_parent_sections_its_rows_name(tmp_path, monkeypatch):
    """The sidecar is rewritten after the chunk file: kept rows whose sections left it lost their context."""
    from src.ingestion.obsidian_parser import ObsidianParser
    vault, out, side = tmp_path / "vault", tmp_path / "chunks.jsonl", tmp_path / "parents_md.jsonl"
    vault.mkdir()
    for name in ("good", "bad"):
        (vault / f"{name}.md").write_text(f"# {name}\n\n## One\n\n{BODY}\n\n## Two\n\n{BODY}{name}\n", encoding="utf-8")

    def run():
        parser = ObsidianParser(str(vault))
        parser.export_jsonl(parser.parse_all(verbose=False), str(out))
        parser.export_parents_jsonl(str(side))
        rows, parents = ([json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x] for p in (out, side))
        return {r["metadata"]["parent_id"] for r in rows if r["metadata"].get("parent_id")}, \
            [p["parent_id"] for p in parents]

    named, held = run()
    assert len(named) == 2 and sorted(named) == sorted(held)
    real = Path.read_text
    for failing in ({"bad"}, {"bad", "good"}):                      # and again, from a file holding kept rows
        def locked(self, *a, **kw):
            if self.stem in failing:
                raise PermissionError(13, "held open by another program")
            return real(self, *a, **kw)
        monkeypatch.setattr(Path, "read_text", locked)
        again, held = run()
        assert again == named and sorted(held) == sorted(named)


def test_a_failed_file_is_matched_in_the_letter_case_its_rows_were_stored_in(tmp_path, monkeypatch):
    run, out, _bad = _lane_with_a_bad_file(tmp_path, monkeypatch, "code", "")
    _jsonl(out, _row("b1", "bad", "COURSE/Bad.js"))          # the folder was re-cased since: one file on NTFS
    run()
    assert "b1" in _ids_in(out)


@pytest.mark.parametrize("line", [b'{"doc_id": "b2", "te', b"null\n", b'{"doc_id": "b2", "metadata": "x"}\n'])
def test_a_damaged_old_line_stops_a_run_that_must_keep_rows(tmp_path, monkeypatch, line):
    """A line that does not parse may be one of the failed file's rows, so it is not dropped in passing."""
    run, out, bad = _lane_with_a_bad_file(tmp_path, monkeypatch, "code", "")
    _jsonl(out, _row("b1", "bad", bad))
    with open(out, "ab") as f:
        f.write(line)
    raw = out.read_bytes()
    with pytest.raises(ValueError, match="line 2 is damaged"):
        run()
    assert out.read_bytes() == raw and [p.name for p in out.parent.iterdir()] == [out.name]


def test_a_kept_row_is_not_recorded_as_the_files_present_bytes(tmp_path):
    """index --append records each source's current bytes as indexed. A kept row's text is older:
    recorded, an edited file that could not be read would show as up to date for good."""
    from src.versioning.state import load_state, norm_key
    from src.versioning.update import record_append
    (tmp_path / "vault").mkdir()
    for name in ("good.py", "bad.py"):
        (tmp_path / "vault" / name).write_text("x = 1", encoding="utf-8")
    cfg = Config({"parser": {"vault_path": str(tmp_path / "vault")}, "versioning": {"enabled": True},
                  "paths": {"chunks_file": str(tmp_path / "data" / "chunks.jsonl")}}, tmp_path)
    jsonl = _jsonl(tmp_path / "data" / "ipynb_chunks.jsonl", _row("g1", "good", "good.py", file_type="py"),
                   {**_row("b1", "bad", "bad.py", file_type="py"), "kept": True})
    later = time.time() + 60
    os.utime(jsonl, (later, later))
    assert "recorded 1 of 1" in record_append(cfg, jsonl, time.time_ns() + 10 ** 11)
    assert set(load_state(cfg)["files"]) == {norm_key("good.py")}


def test_a_source_with_one_kept_row_is_not_recorded_as_indexed(tmp_path):
    """A PDF read in part has new rows and kept ones: its present bytes are not all in the index."""
    from src.versioning.state import load_state, norm_key
    from src.versioning.update import record_append
    (tmp_path / "vault").mkdir()
    for name in ("whole.pdf", "part.pdf"):
        (tmp_path / "vault" / name).write_bytes(b"%PDF-1.4")
    cfg = Config({"parser": {"vault_path": str(tmp_path / "vault")}, "versioning": {"enabled": True},
                  "paths": {"chunks_file": str(tmp_path / "data" / "chunks.jsonl")}}, tmp_path)
    jsonl = _jsonl(tmp_path / "data" / "pdf_chunks.jsonl", _row("w1", "page 1", "whole.pdf", file_type="pdf"),
                   _row("p1", "page 1", "part.pdf", file_type="pdf"),
                   {**_row("p2", "page 2, read last month", "part.pdf", file_type="pdf"), "kept": True},
                   _row("p3", "page 3", "part.pdf", file_type="pdf"))
    later = time.time() + 60
    os.utime(jsonl, (later, later))
    said = record_append(cfg, jsonl, time.time_ns() + 10 ** 11)
    assert "recorded 1 of 1" in said and "part.pdf" in said
    assert set(load_state(cfg)["files"]) == {norm_key("whole.pdf")}


# ---- a lane narrowed by config.yaml -----------------------------------------------------------

def test_a_lane_narrowed_in_the_config_does_not_shrink_the_whole_lanes_file(tmp_path, monkeypatch):
    """src/utils/lane_guard.py: no run writes "a lane's canonical file from a narrowed scope"."""
    vault = tmp_path / "vault"
    for folder in ("A", "B"):
        (vault / folder).mkdir(parents=True)
        (vault / folder / "q.sql").write_text(f"-- {folder}\n" + "SELECT a, b FROM some_table WHERE c = 1;\n" * 12,
                                              encoding="utf-8")
    out = tmp_path / "data" / "code_chunks.jsonl"
    cfg = {"parser": {"vault_path": str(vault)}, "code": {"output_file": str(out)}}
    assert _run_lane(tmp_path, monkeypatch, "ingest-code", cfg) == 0
    whole = _ids_in(out)
    cfg["code"]["include_path"] = "a/"
    assert _run_lane(tmp_path, monkeypatch, "ingest-code", cfg) == 2
    assert _ids_in(out) == whole


@pytest.mark.parametrize("lane, key, value", [
    ("pdf", "include_path", "Books"), ("pdf", "exclude_path", "Old"), ("pdf", "max_pages_per_pdf", 5),
    ("code", "include_path", "src"), ("code", "exclude_path", "gen"), ("canvas", "include_path", "maps")])
def test_every_config_filter_counts_as_a_scope_and_is_named(tmp_path, lane, key, value):
    from src.utils import lane_guard
    cfg = Config({lane: {key: value}}, tmp_path)
    default = lane_guard.LANE_CHUNK_FILES[lane][1]
    for out in (None, f"data/{default.upper()}"):
        with pytest.raises(ValueError, match=f"{lane}.{key}"):
            lane_guard.check_output(cfg, lane, out, scoped=False)
    lane_guard.check_output(cfg, lane, "data/scoped_chunks.jsonl", scoped=False)     # its own file is fine


@pytest.mark.parametrize("lane, section", [
    ("pdf", {"include_path": None, "max_pages_per_pdf": None, "only_book_folders": True, "skip_folders": ["x"]}),
    ("notebooks", {"include_path": "x"}),                   # a key NotebookLoader never reads narrows nothing
    ("code", {"include_path": ""}), ("canvas", {"skip_roots": ["x"]}), ("markdown", {})])
def test_settings_that_do_not_narrow_a_run_leave_the_canonical_file_writable(tmp_path, lane, section):
    from src.utils import lane_guard
    lane_guard.check_output(Config({lane: section}, tmp_path), lane, None, scoped=False)


# ---- a file name typed in another case ----------------------------------------------------------

def test_the_notebook_file_filter_ignores_letter_case(tmp_path, monkeypatch):
    """The pdf and code lanes take --include-files in any case; this one found nothing and said done."""
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "Lab.py").write_text("x = 1  # " + BODY, encoding="utf-8")
    out = tmp_path / "data" / "x_chunks.jsonl"
    code = _run_lane(tmp_path, monkeypatch, "ingest-notebooks", {"parser": {"vault_path": str(vault)}},
                     "--include-files", "lab.PY", "--output", str(out))
    assert code == 0
    assert len(_ids_in(out)) == 1


# ---- the indexes derived from the chunk files -------------------------------------------------

def test_an_appended_file_outside_the_union_is_not_lost_by_the_next_rebuild(tmp_path):
    """src/embeddings/embedder.py: "the dense and sparse indexes hold the SAME set of doc_ids"."""
    cfg = _cfg(tmp_path)
    emb = _embedder(cfg)
    emb.append_indexes(_jsonl(tmp_path / "data" / "chunks.jsonl", _row("d1", "alpha")))
    with contextlib.suppress(ValueError, RuntimeError):     # refusing the name is a fix too
        emb.append_indexes(_jsonl(tmp_path / "data" / "lecture.jsonl", _row("e1", "echo", "b.md")))
    _rebuild_bm25(cfg)                                      # what every console delete queues
    assert _sparse_ids(cfg) == _dense_ids(cfg)


def test_an_append_outside_the_union_is_refused_before_anything_is_embedded(tmp_path):
    cfg = _cfg(tmp_path)
    emb = _embedder(cfg)
    emb.backend.embed = None                                # calling it would raise TypeError
    for path in (tmp_path / "data" / "lecture.jsonl", tmp_path / "elsewhere" / "x_chunks.jsonl",
                 tmp_path / "data" / "sub" / "x_chunks.jsonl"):
        with pytest.raises(ValueError, match="chunks.jsonl and put it directly in"):
            emb.append_indexes(_jsonl(path, _row("e1", "echo")))
    assert not cfg.path("paths.chroma_dir").exists() and not cfg.path("paths.bm25_index").exists()


def test_index_append_outside_the_union_is_an_error_line_and_exit_2(tmp_path, monkeypatch, capsys):
    import main
    emb = _embedder(_cfg(tmp_path))
    (tmp_path / "config.yaml").write_text("paths:\n  chunks_file: data/chunks.jsonl\n", encoding="utf-8")
    monkeypatch.setattr(Embedder, "from_config", classmethod(lambda cls, c, **kw: emb))
    stray = _jsonl(tmp_path / "data" / "lecture.jsonl", _row("e1", "echo"))
    args = main.build_parser().parse_args(["--config", str(tmp_path / "config.yaml"), "index", "--append", str(stray)])
    with pytest.raises(SystemExit) as exc:
        args.func(args)
    assert exc.value.code == 2 and "ERROR: index --append refused" in capsys.readouterr().err


def test_an_append_through_a_linked_data_folder_is_taken(tmp_path):
    """The owner's data folder is a junction: config names the link, the console passes the path behind it."""
    real = tmp_path / "on_g"
    real.mkdir()
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(real), str(tmp_path / "data"))
    else:
        (tmp_path / "data").symlink_to(real, target_is_directory=True)
    cfg = _cfg(tmp_path)
    emb = _embedder(cfg)
    assert emb.append_indexes(_jsonl(real / "x_chunks.jsonl", _row("e1", "echo")))["appended"] == 1
    assert emb.append_indexes(_jsonl(tmp_path / "data" / "y_chunks.jsonl", _row("f1", "fox", "f.md")))["appended"] == 1
    _rebuild_bm25(cfg)
    assert _sparse_ids(cfg) == _dense_ids(cfg) == {"e1", "f1"}


def test_a_label_removed_by_a_re_ingest_leaves_the_dense_row_too(tmp_path):
    """Chroma merges metadata on upsert, so a removed tag or generated mark stayed in the dense
    index for good while keyword search dropped it."""
    cfg = _cfg(tmp_path)
    emb = _embedder(cfg)
    f = tmp_path / "data" / "canvas_chunks.jsonl"
    emb.append_indexes(_jsonl(f, _row("n1", "a node", "m.canvas", file_type="canvas", provenance="generated",
                                      tags=["exam"])))
    emb.append_indexes(_jsonl(f, _row("n1", "a node", "m.canvas", file_type="canvas")))
    col = persistent_client(cfg.path("paths.chroma_dir")).get_collection("active")
    assert col.get(include=["metadatas"])["metadatas"] == [{"source_file": "m.canvas", "file_type": "canvas"}]


def test_a_rebuild_over_emptied_files_still_empties_the_index(tmp_path):
    """Deleting the last document leaves an empty chunk file: its text must leave keyword search."""
    cfg = _cfg(tmp_path)
    chunks = _jsonl(cfg.path("paths.chunks_file"), _row("d1", "alpha"))
    _rebuild_bm25(cfg)
    chunks.write_text("", encoding="utf-8")
    assert _rebuild_bm25(cfg) == 0
    assert _sparse_ids(cfg) == set()


def test_a_rebuild_that_finds_no_chunk_file_keeps_the_old_index(tmp_path, monkeypatch):
    """rebuild_bm25.py said "nothing indexed" after it had already written an empty index."""
    import rebuild_bm25
    cfg = _cfg(tmp_path)
    _jsonl(cfg.path("paths.chunks_file"), _row("d1", "alpha"), _row("d2", "beta"))
    assert _rebuild_bm25(cfg) == 2
    cfg.path("paths.chunks_file").unlink()                  # the data drive or junction is gone
    monkeypatch.setattr(rebuild_bm25, "load_config", lambda _p=None: cfg)
    with pytest.raises(FileNotFoundError, match="left as it is"):
        rebuild_bm25.main()
    assert _sparse_ids(cfg) == {"d1", "d2"}
