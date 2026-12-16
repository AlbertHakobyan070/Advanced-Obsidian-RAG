"""The primary-data writers fail whole: a loader or a sparse build that dies midway leaves
the file it was replacing byte-identical.

Run:  python -m pytest tests/test_atomic_outputs.py -q

The chunk JSONLs are primary data (most of the corpus has no recorded ingest command and
cannot be re-ingested), yet every loader opened its output with "w" before reading its
first input: an exception, a Ctrl-C or a console cancel mid-run left only the chunks
written so far (reproduced with a malformed second canvas). The BM25 pickle was dumped in
place with its meta written after it, so a dump that died left a truncated pickle that the
index-health card, reading the old meta, still called in sync.
"""
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from src.embeddings import embedder
from src.embeddings.embedder import Chunk, Embedder, build_sparse_union
from src.ingestion.canvas_loader import CanvasLoader
from src.ingestion.code_loader import CodeLoader
from src.ingestion.ipynb_loader import NotebookLoader
from src.ingestion.obsidian_parser import ObsidianParser
from src.ingestion.pdf_loader import PDFLoader

OLD = b'{"doc_id": "SENTINEL", "text": "primary data", "metadata": {}}\r\n'
PROSE = ("Café notes — plain prose about gradient descent, repeated to clear "
         "every lane's minimum chunk size. ") * 4
COURSE = {"course_code": "unknown", "course_name": "unknown", "domain": "general"}
LANES = ["canvas", "ipynb", "code", "pdf"]


class Stop(BaseException):
    """A run cut short. A BaseException, as Ctrl-C is, so the PDF loader's per-file
    `except Exception` cannot swallow it."""


def _vault(tmp_path: Path, lane: str) -> Path:
    vault = tmp_path / "vault"
    vault.mkdir()
    for name in ("a", "b"):
        if lane == "canvas":
            (vault / f"{name}.canvas").write_text(json.dumps({"nodes": [
                {"id": "n", "type": "text", "text": PROSE, "x": 0, "y": 0, "width": 1, "height": 1}],
                "edges": []}), encoding="utf-8")
        elif lane == "ipynb":
            (vault / f"{name}.ipynb").write_text(json.dumps(
                {"cells": [{"cell_type": "markdown", "source": PROSE}]}), encoding="utf-8")
        elif lane == "code":
            (vault / f"{name}.js").write_text(f"// {PROSE}\nfunction f(a) {{\n  return a;\n}}\n" * 3,
                                              encoding="utf-8")
        else:                       # discovery never opens a PDF, and load_pdf is replaced below
            (vault / f"{name}.pdf").write_bytes(b"%PDF-1.4 stub")
    return vault


def _loader(lane: str, vault: Path, out: Path, tmp_path: Path):
    if lane == "canvas":
        return CanvasLoader(vault_path=vault, output_file=out, min_chunk=10)
    if lane == "ipynb":
        return NotebookLoader(vault_path=vault, output_file=out)
    if lane == "code":
        return CodeLoader(vault_path=vault, output_file=out)
    loader = PDFLoader(vault_path=vault, output_file=out, scratch_dir=tmp_path, ocr_enabled=False)
    # Real PDF chunks without a real PDF: the page text goes through the lane's own chunker.
    loader.load_pdf = lambda p: loader._chunks_from_md(
        [{"text": PROSE, "metadata": {"page_number": 1}}], str(p.relative_to(vault)), p, COURSE, {})
    return loader


def _stop_on_the_second_file(loader, lane: str, monkeypatch) -> list:
    """The second file raises Stop; returns the chunk lists the files before it produced."""
    name = "load_pdf" if lane == "pdf" else "load_file"
    real, produced = getattr(loader, name), []

    def per_file(path):
        if produced:
            raise Stop
        produced.append(real(path))
        return produced[-1]

    monkeypatch.setattr(loader, name, per_file)
    return produced


def _plain_open_bytes(path: Path, tmp_path: Path) -> bytes:
    """The same records written the way every writer did before: open(path, "w", encoding="utf-8")."""
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    reference = tmp_path / "reference.jsonl"
    with open(reference, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    assert records
    return reference.read_bytes()


def _temp_files(d: Path) -> list[str]:
    return sorted(p.name for p in d.iterdir() if p.name.endswith(".tmp"))


# ---- the loaders --------------------------------------------------------------------

@pytest.mark.parametrize("lane", LANES)
def test_a_loader_that_dies_midway_leaves_the_old_output_byte_identical(tmp_path, monkeypatch, lane):
    out = tmp_path / "out_chunks.jsonl"
    out.write_bytes(OLD)
    loader = _loader(lane, _vault(tmp_path, lane), out, tmp_path)
    produced = _stop_on_the_second_file(loader, lane, monkeypatch)
    with pytest.raises(Stop):
        loader.ingest_vault(verbose=False)
    assert produced and produced[0], "the first file wrote no chunk: the run never got midway"
    assert out.read_bytes() == OLD
    assert _temp_files(tmp_path) == []


def test_a_malformed_canvas_no_longer_destroys_the_previous_file(tmp_path):
    """The review's reproduction, unchanged: load_file raises on a canvas without nodes."""
    vault = _vault(tmp_path, "canvas")
    (vault / "b.canvas").write_text("{}", encoding="utf-8")
    out = tmp_path / "canvas_chunks.jsonl"
    out.write_bytes(OLD)
    with pytest.raises(ValueError, match="b.canvas"):
        CanvasLoader(vault_path=vault, output_file=out, min_chunk=10).ingest_vault(verbose=False)
    assert out.read_bytes() == OLD


@pytest.mark.parametrize("lane", LANES)
def test_a_finished_run_replaces_the_file_with_the_bytes_a_plain_open_wrote(tmp_path, lane):
    out = tmp_path / "out_chunks.jsonl"
    out.write_bytes(OLD)
    _loader(lane, _vault(tmp_path, lane), out, tmp_path).ingest_vault(verbose=False)
    assert b"SENTINEL" not in out.read_bytes()
    assert out.read_bytes() == _plain_open_bytes(out, tmp_path)   # utf-8, the platform's newline
    assert _temp_files(tmp_path) == []


def test_the_markdown_exports_die_whole_and_finish_with_plain_open_bytes(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "note.md").write_text("# Heading one\n\n" + PROSE + "\n\n## Heading two\n\n" + PROSE + "\n",
                                   encoding="utf-8")
    parser = ObsidianParser(str(vault))
    docs = parser.parse_all(verbose=False)
    assert docs and parser.parents
    out, parents = tmp_path / "chunks.jsonl", tmp_path / "parents_md.jsonl"
    out.write_bytes(OLD)
    parents.write_bytes(OLD)

    class Unwritable:                       # dies when serialised, after the real ones were written
        def to_dict(self):
            raise Stop

    with pytest.raises(Stop):
        parser.export_jsonl(docs + [Unwritable()], str(out))
    parser.parents["broken"] = {"not json": object()}           # last: the real sections go first
    with pytest.raises(TypeError):
        parser.export_parents_jsonl(str(parents))
    assert out.read_bytes() == OLD and parents.read_bytes() == OLD
    assert _temp_files(tmp_path) == []

    del parser.parents["broken"]
    parser.export_jsonl(docs, str(out))
    parser.export_parents_jsonl(str(parents))
    for path in (out, parents):
        assert path.read_bytes() == _plain_open_bytes(path, tmp_path)


def test_an_inbox_pdf_is_archived_only_after_its_chunks_are_committed(tmp_path, monkeypatch):
    """archive_processed moves each ingested PDF into _ingested/, which discovery never walks
    again. The chunks now sit in a temp file until the run ends, so a PDF moved mid-run by a
    run that then died would have lost its chunks for good: nothing moves until the output
    has replaced the old file."""
    vault = _vault(tmp_path, "pdf")
    out = tmp_path / "inbox_chunks.jsonl"
    dying = _loader("pdf", vault, out, tmp_path)
    dying.archive_processed = True
    _stop_on_the_second_file(dying, "pdf", monkeypatch)
    with pytest.raises(Stop):
        dying.ingest_vault(verbose=False)
    assert sorted(p.name for p in vault.iterdir()) == ["a.pdf", "b.pdf"]    # nothing moved
    assert not out.exists()

    clean = _loader("pdf", vault, out, tmp_path)
    clean.archive_processed = True
    lines_when_moved, real_archive = [], clean._archive_pdf

    def archive(pdf):
        lines_when_moved.append(len(out.read_text(encoding="utf-8").splitlines()))
        real_archive(pdf)

    monkeypatch.setattr(clean, "_archive_pdf", archive)
    clean.ingest_vault(verbose=False)
    total = len(out.read_text(encoding="utf-8").splitlines())
    assert total and lines_when_moved == [total, total]          # every chunk was in place first
    assert sorted(p.name for p in (vault / "_ingested").iterdir()) == ["a.pdf", "b.pdf"]


# ---- the BM25 pickle and its meta ---------------------------------------------------

def _chunks_jsonl(data: Path, n: int) -> Path:
    path = data / "chunks.jsonl"
    path.write_text("".join(json.dumps({"doc_id": f"d{i}", "text": f"gradient descent note {i}",
                                        "metadata": {"source_file": f"n{i}.md"}}) + "\n"
                            for i in range(n)), encoding="utf-8")
    return path


def _dies_midway(obj, f, *args, **kwargs):
    f.write(b"\x80\x04 the first bytes of a payload")
    raise MemoryError("killed mid-dump")


def test_a_sparse_union_dump_that_dies_leaves_the_old_pickle_and_meta(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    chunks = _chunks_jsonl(data, 3)
    pkl = tmp_path / "index" / "bm25_index.pkl"
    meta = Path(str(pkl) + ".meta.json")
    assert build_sparse_union(chunks, pkl) == 3
    old_pkl, old_meta = pkl.read_bytes(), meta.read_bytes()

    _chunks_jsonl(data, 5)
    monkeypatch.setattr(embedder.pickle, "dump", _dies_midway)
    with pytest.raises(MemoryError):
        build_sparse_union(chunks, pkl)
    assert pkl.read_bytes() == old_pkl and meta.read_bytes() == old_meta
    assert sorted(p.name for p in pkl.parent.iterdir()) == [pkl.name, meta.name]   # no temp left

    monkeypatch.undo()
    pickled_when_meta_written, real_meta = [], embedder.write_sparse_meta

    def write_meta(path, count):
        pickled_when_meta_written.append(len(pickle.loads(pkl.read_bytes())["ids"]))
        return real_meta(path, count)

    monkeypatch.setattr(embedder, "write_sparse_meta", write_meta)
    assert build_sparse_union(chunks, pkl) == 5
    assert pickled_when_meta_written == [5]                      # the meta follows the new pickle
    assert json.loads(meta.read_text(encoding="utf-8"))["count"] == 5


def test_a_full_rebuild_writes_the_pickle_whole_and_then_its_meta(tmp_path, monkeypatch):
    emb = Embedder.__new__(Embedder)
    emb.bm25_index, emb.sparse_backend = tmp_path / "bm25_index.pkl", "bm25s"
    meta = Path(str(emb.bm25_index) + ".meta.json")
    emb.bm25_index.write_bytes(b"old pickle")
    meta.write_text('{"count": 9, "built_at": "x"}', encoding="utf-8")
    chunks = [Chunk(id=f"d{i}", text=f"gradient descent note {i}", metadata={}) for i in range(4)]

    monkeypatch.setattr(embedder.pickle, "dump", _dies_midway)
    with pytest.raises(MemoryError):
        emb._build_sparse(chunks)
    assert emb.bm25_index.read_bytes() == b"old pickle"
    assert meta.read_text(encoding="utf-8") == '{"count": 9, "built_at": "x"}'
    assert _temp_files(tmp_path) == []

    monkeypatch.undo()
    emb._build_sparse(chunks)
    assert pickle.loads(emb.bm25_index.read_bytes())["ids"] == ["d0", "d1", "d2", "d3"]
    # build_indexes used to leave the last union build's count here, beside a new pickle
    assert json.loads(meta.read_text(encoding="utf-8"))["count"] == 4
