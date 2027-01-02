#!/usr/bin/env python3
"""
main.py — CLI entry point for Noetrix.

Build the corpus
    python -m src.ingestion.obsidian_parser <vault> -o data/chunks.jsonl
                                               # whole-vault markdown parse
    python main.py index                       # FULL rebuild from chunks.jsonl only
    python main.py index --append data/NAME_chunks.jsonl   # add one more chunk file
    python main.py stamp                       # verify, then record, which embedder built
                                               # the collection (:8051 refuses a mismatch)
    python main.py index --rebuild-into NAME [--embedding PROVIDER]
                                               # re-embed into a NEW collection, resumably;
                                               # the active one is never written
    python main.py graph-embed                 # rebuild <collection>__graph from scratch
    python main.py relocate --map rename_map.jsonl [--dry-run|--verify]
                                               # metadata-only move of indexed files
                                               # (servers down)
    python main.py stamp-provenance --dry-run|--yes
                                               # metadata-only provenance: generated stamp
                                               # by the rule (--yes: servers down)
    python main.py versions scan|adopt|plan|update|keep
                                               # document versioning (versioning.enabled)
    python main.py route-pointers [--out PATH] # route mode's pointer sidecar
                                               # (generated chunk -> cited pages)
    python main.py map PDF --chapter T|--pages A-B   # grounded knowledge map into the staging
                                               # folder; --estimate FOLDER inventories PDFs

Ingest lanes (each writes its own *_chunks.jsonl; then `index --append` it)
    ingest-pdfs | ingest-notebooks | ingest-code | ingest-canvas | ingest-md
    fetch-web | convert-files                  # stage web pages / office files
                                               # into <inbox>/_converted first

Ask and measure
    python main.py query "What is ARIMA?"      # one-shot question
    python main.py chat                        # interactive REPL
    python main.py bench run --configs ladder  # the v2 eval: labelled questions scored per
                                               # named pipeline configuration; also
                                               # bench validate | split | report | sample
    python main.py serve                       # launch the Streamlit app

`index` WITHOUT --append deletes the dense collection and rebuilds both
indexes from chunks.jsonl alone, so every appended lane (PDFs, notebooks,
code, canvases) drops out of both — see Embedder.build_indexes. The console
runs these same commands as subprocesses (manage_api._build_argv), including
that full rebuild as the `index_rebuild` job.
"""
from __future__ import annotations

import argparse
import inspect
import sys
import time
from pathlib import Path

_STARTED_NS = time.time_ns()       # versioning: a file last written after this gets no index-time record

# Make 'src' importable when run as `python main.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval.bench.cli import add_bench_parser
from src import index_ops
from src.generation.citation_audit import AUDIT_MODES
from src.profiles import fill
from src.utils import lane_guard
from src.utils.config_loader import load_config
from src.utils.console import force_utf8_console
from src.utils.logger import configure_logging, get_logger

# This import-time call configures logging with the DEFAULTS, which turns
# every _bootstrap_logging(cfg) below into a no-op: config.yaml's
# logging.level / logging.file are not applied. See src/utils/logger.py.
log = get_logger(__name__)


def _bootstrap_logging(cfg):
    configure_logging(
        level=cfg.get("logging.level", "INFO"),
        log_file=cfg.path("logging.file") if cfg.get("logging.file") else None,
        console=cfg.get("logging.console", True),
    )


def _cmd_rebuild_into(cfg, args):
    from src.embeddings.embedder import Embedder
    from src.embeddings.reembed import ReembedError, rebuild_into
    from src.embeddings.registry import resolve_embedding_spec
    from src.embeddings.sidecar import StampError

    try:
        spec = resolve_embedding_spec(cfg, args.embedding)
        emb = Embedder.from_config(cfg, spec=spec)
        print(f"Re-embedding {cfg.get('paths.collection_name')!r} into {args.rebuild_into!r} "
              f"with {spec.label()} (doc_prefix {spec.doc_prefix!r}, max_seq_length "
              f"{spec.max_seq_length})")
        sidecar = rebuild_into(cfg, args.rebuild_into, emb, limit=args.limit)
    except (ReembedError, StampError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)

    build = sidecar["build"]
    print(f"\n{'OK' if sidecar['status'] == 'complete' else 'PARTIAL'} {args.rebuild_into!r}: "
          f"{sidecar['count']} of {sidecar['expected']} chunks, {sidecar['dimension']}-d, "
          f"status {sidecar['status']} ({build['embedded']} embedded this run, "
          f"{build['chunks_per_s']} chunks/s; sample cosine {sidecar['verified']['min_cosine']:.5f})")
    if sidecar["status"] == "building":
        print("   --limit run: left 'building' on purpose, :8051 will refuse to serve it. "
              "Delete it when done.")
        return
    print("   HyPE: NOT re-embedded (deferred); keep retrieval.hype.enabled off if you activate it.")
    print(f"   Score it:  python main.py bench run --collection {args.rebuild_into} ...")
    print(f"   Activate:  paths.collection_name: {args.rebuild_into}  and  "
          f"embedding.provider: {sidecar['provider']}, then restart :8051")


def cmd_graph_embed(args):
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    from src.embeddings.embedder import Embedder
    from src.embeddings.graph_twin import build_twin, graph_collection_name, graph_spec
    from src.embeddings.reembed import ReembedError
    from src.embeddings.sidecar import StampError

    name = graph_collection_name(cfg)
    try:
        spec = graph_spec(cfg)
        if spec is None:
            raise ValueError("graph.embedding_provider is null: graph mode seeds from the main "
                             "collection with its own embedder, so there is no graph index to "
                             "build. Set it to an embedding.providers name first")
        if spec.api_key_env and not spec.api_key_optional:
            # Embedder.from_config reads this key with Config.require_secret, whose
            # plain RuntimeError is too broad to catch around the build (torch's
            # out-of-memory error is one too), so the key is asked for here, alone.
            try:
                cfg.require_secret(spec.api_key_env)
            except RuntimeError as e:
                raise ValueError(f"{spec.label()} needs its API key: {e}") from e
        emb = Embedder.from_config(cfg, spec=spec)
        print(f"Rebuilding {name!r} from scratch: the {cfg.get('graph.file_type', 'canvas')!r} "
              f"chunks of {cfg.get('paths.collection_name')!r}, embedded by {spec.label()} "
              f"(doc_prefix {spec.doc_prefix!r}, max_seq_length {spec.max_seq_length})")
        sidecar = build_twin(cfg, emb, limit=args.limit)
    except (ReembedError, StampError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)

    build = sidecar["build"]
    print(f"\n{'OK' if sidecar['status'] == 'complete' else 'PARTIAL'} {name!r}: "
          f"{sidecar['count']} of {sidecar['expected']} chunks, {sidecar['dimension']}-d, "
          f"status {sidecar['status']} ({build['embedded']} embedded, "
          f"{build['chunks_per_s']} chunks/s; sample cosine {sidecar['verified']['min_cosine']:.5f})")
    if sidecar["status"] == "building":
        print("   --limit run: left 'building' on purpose; graph-mode query seeding refuses it. "
              "Run graph-embed without --limit to replace it.")
        return
    print("   Restart :8051 so graph mode seeds from it.")


def cmd_index(args):
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    rebuild_only = {"--embedding": args.embedding, "--limit": args.limit}
    if args.rebuild_into and args.append:
        print("ERROR: --rebuild-into and --append cannot be combined", file=sys.stderr)
        sys.exit(2)
    if not args.rebuild_into and any(v is not None for v in rebuild_only.values()):
        print(f"ERROR: {' / '.join(rebuild_only)} only apply with --rebuild-into", file=sys.stderr)
        sys.exit(2)
    replace = {"replace": True} if getattr(args, "replace", False) else {}
    if replace and not args.append:
        print("ERROR: --replace only applies with --append", file=sys.stderr)
        sys.exit(2)
    if args.rebuild_into:
        return _cmd_rebuild_into(cfg, args)
    if not args.append and not args.drop_appended_lanes:
        base = cfg.path("paths.chunks_file")
        lanes = [p.name for p in index_ops.chunk_jsonls(cfg)
                 if p != base and p.stat().st_size > 0]
        if lanes:
            print(f"ERROR: a full rebuild indexes {base.name} alone, so these appended lanes "
                  f"would drop out of both indexes: {', '.join(lanes)}. Use `index --append "
                  f"<file>` or rebuild_bm25.py instead; pass --drop-appended-lanes only if "
                  f"losing them is intended", file=sys.stderr)
            sys.exit(2)
    from src.embeddings.embedder import Embedder, OutsideSparseUnion

    emb = Embedder.from_config(cfg)
    if getattr(args, "append", None):
        try:
            stats = emb.append_indexes(Path(args.append), **replace)
        except (index_ops.ReplaceRequired, index_ops.StoreBusy, OutsideSparseUnion) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            sys.exit(2)
        if stats["appended"] == 0:
            # An append that appends nothing is always an upstream mistake
            # (empty/misfiltered ingest). Fail loudly so job queues show it red.
            print(f"\n❌ {args.append} contains 0 chunks — nothing appended. "
                  f"The ingest that produced it found no documents; "
                  f"check its log/filters.")
            sys.exit(3)
        print(f"\n✅ Appended {stats['appended']} chunks to existing index.")
        from src.versioning.update import record_append
        recorded = record_append(cfg, Path(args.append), _STARTED_NS)     # None: versioning is off
        if recorded:
            print(recorded)
    else:
        stats = emb.build_indexes()
        print(f"\n✅ Indexed {stats['chunks']} chunks.")
        print(f"   Dense:  {cfg.path('paths.chroma_dir')}")
        print(f"   Sparse: {cfg.path('paths.bm25_index')}")


def _ingest_vault(loader) -> Path:
    """loader.ingest_vault(), with its refusal to empty a chunk file as exit 3, the code of every
    other ingest that finds nothing (an index_append chained after it is then skipped)."""
    try:
        return loader.ingest_vault()
    except lane_guard.EmptyOutput as e:
        print(f"\n❌ {e}")
        sys.exit(3)


def cmd_ingest_pdfs(args):
    try:
        from rapidocr_onnxruntime import RapidOCR
        if not hasattr(RapidOCR, 'text_detector'):
            @property
            def text_detector_patch(self):
                # Map what PyMuPDF looks for to what RapidOCR actually uses
                return getattr(self, 'text_detect', None)
            RapidOCR.text_detector = text_detector_patch
    except ImportError:
        pass
        
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    lane_guard.exit_if_refused(
        cfg, "pdf", args.output,
        scoped=any((args.include_path, args.exclude_path, getattr(args, "include_files", None),
                    args.only_books, args.skip_books, args.max_pages,
                    getattr(args, "pages", None))))
    from src.ingestion.pdf_loader import PDFLoader, load_skip_set

    loader = PDFLoader.from_config(cfg)
    if args.vault:
        loader.vault_path = Path(args.vault)
    if args.only_books:
        loader.only_book_folders = True
    if args.skip_books:
        loader.skip_books = True
    if args.include_path:
        loader.include_path = args.include_path.lower()
    if args.exclude_path:
        loader.exclude_path = args.exclude_path.lower()
    if getattr(args, "include_files", None):
        loader.include_files = {f.strip().lower()
                                for f in args.include_files.split(",") if f.strip()}
    if args.output:
        loader.output_file = Path(args.output)
    if args.max_pages:
        loader.max_pages_per_pdf = args.max_pages
    if getattr(args, "pages", None):
        from src.ingestion.pdf_loader import parse_page_spec
        try:
            parse_page_spec(args.pages)          # validate format up front
        except ValueError as e:
            print(f"ERROR: --pages: {e}")
            sys.exit(2)
        loader.page_spec = args.pages
    if args.ocr_engine:
        loader.set_ocr_engine(args.ocr_engine)
    if args.no_ocr:
        loader.ocr_enabled = False
        loader.ocr_engine = None
    if args.skip_list:
        loader.skip_set = load_skip_set(Path(args.skip_list))
    if args.no_images:
        loader.extract_images = False
    if args.archive_processed:
        loader.archive_processed = True
    if getattr(args, "chunking", None):
        loader.chunking = args.chunking
    if args.force_domain:
        loader.force_domain = args.force_domain.strip().lower()
    if args.force_tags:
        loader.force_tags = [t.strip().lstrip("#").lower()
                             for t in args.force_tags.split(",") if t.strip()]
    out = _ingest_vault(loader)
    s = loader.stats
    if s["pdfs_found"] == 0:
        # 3558 PDFs seen / 0 kept has silently produced "done" no-op job chains
        # before (only_books vs inbox). A zero-document ingest is never success.
        print("\n❌ No PDFs matched the discovery filters — NOTHING was ingested.")
        print("   See the 'Where they went' warning above for which filter bit.")
        sys.exit(3)
    if s["chunks_total"] == 0:
        print(f"\n❌ {s['pdfs_found']} PDF(s) matched but produced 0 chunks "
              f"({s['pdfs_failed']} failed) — nothing to index.")
        sys.exit(3)
    print(f"\n✅ PDF chunks written to {out}")
    print(f"   Now run: python main.py index --append {out}")


def cmd_ingest_notebooks(args):
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    lane_guard.exit_if_refused(
        cfg, "notebooks", args.output,
        scoped=any((args.include_path, args.include_files, args.exts)))
    from src.ingestion.ipynb_loader import NotebookLoader

    loader = NotebookLoader.from_config(cfg)
    if args.vault:
        loader.vault_path = Path(args.vault)
    if args.output:
        loader.output_file = Path(args.output)
    if args.no_outputs:
        loader.include_outputs = False
    if args.save_figures:
        loader.save_figures = True
    if args.exts:
        loader.exts = {e.strip().lower() for e in args.exts.split(",") if e.strip()}
    if getattr(args, "include_path", None):
        loader.include_path = args.include_path
    if getattr(args, "include_files", None):
        loader.include_files = {f.strip().lower() for f in args.include_files.split(",") if f.strip()}
    if getattr(args, "force_domain", None):
        loader.force_domain = args.force_domain.strip().lower()
    if getattr(args, "force_tags", None):
        loader.force_tags = [t.strip().lstrip("#").lower()
                             for t in args.force_tags.split(",") if t.strip()]
    out = _ingest_vault(loader)
    if loader.stats["chunks_total"] == 0:
        print(f"\n❌ {loader.stats['files_found']} notebook/script file(s) matched and produced 0 chunks "
              f"({loader.stats['files_failed']} failed) — nothing to index.")
        sys.exit(3)
    print(f"\n✅ Notebook/code chunks written to {out}")
    print(f"   Now run: python main.py index --append {out}")


def cmd_ingest_code(args):
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    lane_guard.exit_if_refused(
        cfg, "code", args.output,
        scoped=any((args.include_path, args.exclude_path, args.include_files, args.exts)))
    from src.ingestion.code_loader import CodeLoader

    loader = CodeLoader.from_config(cfg)
    if args.vault:
        loader.vault_path = Path(args.vault)
    if args.output:
        loader.output_file = Path(args.output)
    if args.include_path:
        loader.include_path = args.include_path.lower()
    if args.exclude_path:
        loader.exclude_path = args.exclude_path.lower()
    if getattr(args, "include_files", None):
        loader.include_files = {f.strip().lower()
                                for f in args.include_files.split(",") if f.strip()}
    if args.exts:
        loader.exts = {e.strip().lower() for e in args.exts.split(",") if e.strip()}
    if getattr(args, "force_domain", None):
        loader.force_domain = args.force_domain.strip().lower()
    if getattr(args, "force_tags", None):
        loader.force_tags = [t.strip().lstrip("#").lower()
                             for t in args.force_tags.split(",") if t.strip()]
    out = _ingest_vault(loader)
    if loader.stats["chunks_total"] == 0:
        print("\n❌ 0 code chunks produced — no matching files in scope "
              "(agent-project roots are skipped unless --include-path names them).")
        sys.exit(3)
    print(f"\n✅ Code chunks written to {out}")
    print(f"   Now run: python main.py index --append {out}")


def cmd_ingest_canvas(args):
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    lane_guard.exit_if_refused(cfg, "canvas", args.output, scoped=bool(args.include_path))
    from src.ingestion.canvas_loader import CanvasLoader

    loader = CanvasLoader.from_config(cfg)
    if args.vault:
        loader.vault_path = Path(args.vault)
    if args.output:
        loader.output_file = Path(args.output)
    if args.include_path:
        loader.include_path = args.include_path.lower()
    if getattr(args, "max_chunk_size", None):
        loader.max_chunk = int(args.max_chunk_size)
    if getattr(args, "chunking", None):
        loader.chunking = args.chunking
    if getattr(args, "context_depth", None) is not None:
        loader.context_depth = int(args.context_depth)
    if getattr(args, "force_domain", None):
        loader.force_domain = args.force_domain.strip().lower()
    if getattr(args, "force_tags", None):
        loader.force_tags = [t.strip().lstrip("#").lower()
                             for t in args.force_tags.split(",") if t.strip()]
    out = _ingest_vault(loader)
    if loader.stats["chunks_total"] == 0:
        print("\n❌ 0 canvas chunks produced — no matching files in scope.")
        sys.exit(3)
    print(f"\n✅ Canvas chunks written to {out}")
    print(f"   Now run: python main.py index --append {out}")


def cmd_ocr_studio_ingest(args):
    """OCR Studio pages of ONE document -> its own chunk file (never a lane's
    canonical one). The console queues `index --append` of it next."""
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    # Alias and cross-lane refusal only: the console pins the name to
    # ocrstudio_*_chunks.jsonl, and this lane has no canonical file to protect.
    lane_guard.exit_if_refused(cfg, "ocrstudio", args.output, scoped=False)
    from src.ocr_studio.ingest import build_chunks, write_chunks

    vault = Path(cfg.get("pdf.vault_path") or cfg.get("parser.vault_path"))
    chunks, info = build_chunks(cfg, vault, args.doc, args.pages)
    print(f"{args.doc}: {info['pages_selected']} of {info['pages_saved']} saved page(s) "
          f"selected ({args.pages}), {info['pages_with_text']} with text, "
          f"{info['chunks']} chunk(s)")
    if not chunks:
        print("\n❌ 0 chunks produced — mark pages done (or ingest --pages all) and "
              "make sure their regions hold text.")
        sys.exit(3)
    out = write_chunks(chunks, Path(args.output))
    print(f"\n✅ OCR Studio chunks written to {out}")


def cmd_ingest_md(args):
    """Scoped markdown parse (inbox md lane). Unlike the vault-wide parser
    run, this REQUIRES an include filter + its own output so the canonical
    chunks.jsonl can never be clobbered. E2 parent sidecars are skipped for
    scoped runs (parents_md.jsonl is a whole-vault artifact)."""
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    lane_guard.exit_if_refused(cfg, "markdown", args.output, scoped=True)   # --include-path is required
    from src.ingestion.obsidian_parser import ObsidianParser
    from src.utils.provenance import provenance_rule

    vault = args.vault or cfg.get("parser.vault_path") or cfg.get("pdf.vault_path")
    parser = ObsidianParser(vault, config={
        "chunking": args.chunking or cfg.get("parser.chunking", "heading"),
        "include_path": args.include_path,
        "skip_dirs": list(cfg.get("parser.skip_dirs") or []),
        "skip_roots": [],                      # include_path is the scope here
        "provenance_rule": provenance_rule(cfg),
    })
    docs = parser.parse_all()
    if not docs:
        print("\n❌ 0 markdown chunks produced — no matching .md files in scope.")
        sys.exit(3)
    fd = (args.force_domain or "").strip().lower() or None
    ft = [t.strip().lstrip("#").lower()
          for t in (args.force_tags or "").split(",") if t.strip()]
    if fd or ft:
        from src.ingestion.obsidian_parser import apply_forced_meta
        for d in docs:
            apply_forced_meta(d.metadata, fd, ft)
    with lane_guard.exit_if_empty():        # a vault folder it could not list
        parser.export_jsonl(docs, args.output)
    print(f"\n✅ {len(docs)} markdown chunks written to {args.output}")
    print(f"   Now run: python main.py index --append {args.output}")


def cmd_fetch_web(args):
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    from src.ingestion.web_import import fetch_urls

    urls = [u.strip() for u in args.urls.split(",") if u.strip()]
    out_dir = Path(args.out_dir) if args.out_dir else _inbox_dir(cfg) / "_converted"
    res = fetch_urls(urls, out_dir, backend=args.backend, fmt=args.format)
    ok = sum(1 for r in res if r["ok"])
    for r in res:
        print(("✅" if r["ok"] else "❌") + f" {r.get('url')}: "
              f"{r.get('file') or r.get('error')}")
    print(f"\n{ok}/{len(res)} page(s) fetched into {out_dir}")
    if ok < len(res):
        sys.exit(3)


def cmd_convert_files(args):
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    from src.ingestion.web_import import convert_files

    inbox = _inbox_dir(cfg)
    out_dir = Path(args.out_dir) if args.out_dir else inbox / "_converted"
    files = [f.strip() for f in args.files.split(",") if f.strip()]
    res = convert_files(files, inbox, out_dir, ocr_pages=args.ocr_pages or "",
                        ocr_language=cfg.get("pdf.ocr_language", "eng"))
    ok = sum(1 for r in res if r["ok"])
    for r in res:
        print(("✅" if r["ok"] else "❌") + f" {r.get('file')}: "
              f"{r.get('output') or r.get('error')}")
    print(f"\n{ok}/{len(res)} file(s) converted into {out_dir}")
    if ok < len(res):
        sys.exit(3)


def _inbox_dir(cfg) -> Path:
    vault = Path(cfg.get("pdf.vault_path") or cfg.get("parser.vault_path"))
    return vault / (cfg.get("webui.inbox_dir") or "Inbox")


def _print_no_answer(e: Exception) -> None:
    """The model replied, but not with an answer: say so, with the sources retrieved for it."""
    print("\n".join([f"ERROR: {type(e).__name__}: {e}", *getattr(e, "__notes__", [])]))


def _render_answer(answer) -> None:
    print("\n" + "=" * 70)
    print(answer.text)
    print("=" * 70)
    if getattr(answer, "stop_reason", None) == "max_tokens":
        print("⚠ This answer is cut off: it stopped at max_tokens.")
    print(f"Confidence: {answer.confidence}")
    if getattr(answer, "retrieval", None):
        r = answer.retrieval
        line = (f"Retrieval:  preset={r.get('preset') or 'default'}"
                f" · k={r.get('rerank_top_k')}"
                f" · hyde={'on' if r.get('hyde_used') else 'off'}"
                f" · candidates={r.get('candidates')}")
        if r.get("scope"):
            line += f" · scope={','.join(r['scope'])}"
        print(line)
    if answer.citations:
        print("\nSources:")
        for c in answer.citations:
            mark = ""
            if c.supported is True:
                mark = " ✓"
            elif c.supported is False:
                mark = f" ⚠ unsupported ({c.note})"
            print(f"  [{c.number}] {c.source_label}{mark}")
    if answer.audit:
        a = answer.audit
        print(f"\nAudit mode: {a['mode']}"
              + (f" · flagged: {', '.join(a['reasons'])}" if a["flagged"] else " · no flags"))
        for c in a["checks"]:
            if c["flag"]:
                print(f"  [{c['n']}] coverage {c['coverage']:.2f}")
        if a["dropped_markers"]:
            print(f"  dropped markers: {', '.join(f'[{n}]' for n in a['dropped_markers'])}")
        if a["escalated"]:          # overall is set only when the LLM pass ran
            print(f"  LLM audit: {a['overall']}" + (f" ({a['error']})" if a["error"] else ""))
    if answer.usage:
        print(f"\nTokens: {answer.usage}")


def cmd_query(args):
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    from src.llm.llm_client import EmptyReplyError, RefusalError
    from src.pipeline import RAGPipeline

    kw = {"preset": args.preset, "top_k": args.top_k, "max_tokens": args.max_tokens,
          "audit_mode": args.audit_mode}
    if args.profile is not None:
        # :8051's own check (QueryIn), so a bundle arrives here as it would there; imported
        # only with --profile. Before the build, so an unknown name loads no model.
        from serve_api import checked_profiles
        profiles = checked_profiles(cfg)
        if args.profile not in profiles:
            print(f"ERROR: Unknown profile {args.profile!r}. Available: {sorted(profiles)}")
            sys.exit(2)
        # A flag the user gave beats the profile, as a request field does on the API.
        kw.update(fill(profiles[args.profile], {k for k, v in kw.items() if v is not None},
                       set(inspect.signature(RAGPipeline.query).parameters)))
    rag = RAGPipeline.from_config(cfg)
    try:
        answer = rag.query(args.question, **kw)
    except KeyError as e:
        print(f"ERROR: {e.args[0]}")
        sys.exit(2)
    except (EmptyReplyError, RefusalError) as e:
        _print_no_answer(e)
        sys.exit(1)
    _render_answer(answer)


def cmd_chat(args):
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    from src.llm.llm_client import EmptyReplyError, RefusalError
    from src.pipeline import RAGPipeline

    rag = RAGPipeline.from_config(cfg)
    print("Noetrix — interactive mode. Type 'exit' or Ctrl-C to quit.\n")
    try:
        while True:
            q = input("❓ ").strip()
            if q.lower() in {"exit", "quit", ""}:
                break
            try:
                _render_answer(rag.query(q))
            except (EmptyReplyError, RefusalError) as e:      # this question's reply: the next may do better
                _print_no_answer(e)
            print()
    except (KeyboardInterrupt, EOFError):
        print("\nbye.")


def cmd_stamp(args):
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    from src.embeddings.embedder import Embedder
    from src.embeddings.sidecar import (
        EmbeddingMismatchError, StampError, read_sidecar, sidecar_label, sidecar_path,
        stamp_collection)

    emb = Embedder.from_config(cfg)
    try:
        sidecar, outcome = stamp_collection(cfg, emb, args.collection, force=args.force)
    except (StampError, EmbeddingMismatchError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)

    name, chroma_dir = sidecar["collection"], cfg.path("paths.chroma_dir")
    label = sidecar_label(sidecar)
    if outcome == "already":
        print(f"✅ {name!r} already has a matching fingerprint: {label}, "
              f"{sidecar['dimension']}-d. Nothing to do.")
    else:
        verified = sidecar["verified"]
        print(f"Verifying {name!r} ({sidecar['count']} chunks) against {label} ...")
        print(f"  {verified['sample']} sampled chunks re-embedded: min cosine "
              f"{verified['min_cosine']:.5f} (threshold {verified['threshold']})")
        print(f"✅ Stamped {name!r}: {label}, {sidecar['dimension']}-d, {sidecar['count']} chunks")
        print(f"   {sidecar_path(chroma_dir, name)}")
    # The HyPE twin is a collection of its own: say so when it exists unstamped.
    twin = sidecar.get("hype_collection")
    if sidecar["role"] == "chunks" and twin:
        from src.utils.chroma_client import persistent_client
        existing = {c.name for c in persistent_client(chroma_dir).list_collections()}
        if twin in existing and read_sidecar(chroma_dir, twin) is None:
            print(f"   HyPE collection {twin!r} is not stamped: "
                  f"`rag stamp --collection {twin}` verifies it too.")


def _print_relocate_plan(p):
    """The relocate dry-run: one block per row, the batch totals, and whether apply would run."""
    shown = set()
    for r in p["rows"]:
        files = ", ".join(f"{f}: {n}" for f, n in r["jsonl"].items()) or "none"
        print(f"[{r['n']}] {r['old_sf']}")
        print(f" -> {r['new_sf']}")
        print(f"    n_chunks {r['n_chunks']} | jsonl ids {r['ids']} ({files}) | "
              f"parents {r['parents']} | hype {r['hype']}")
        print("    " + " | ".join(f"{c} {n}" for c, n in r["cols"].items()))
        ocr = r["ocr_dir"].name if r["ocr_dir"] else "none"
        disk = (f"new {'present' if r['disk_new'] else 'MISSING'}, "
                f"old {'absent' if r['disk_old_gone'] else 'PRESENT'}")
        print(f"    ocr_studio: {ocr} | eval gold lines: {r['eval']} | disk: {disk}")
        for w in r["warnings"]:
            print(f"    warn: {w}")
            shown.add(w)
    for w in p["warnings"]:
        if w not in shown:
            print(f"warn: {w}")
    print("TOTAL  " + " · ".join(f"{k} {v}" for k, v in p["totals"].items()))
    if p["blockers"]:
        print("Apply would: REFUSE")
        for b in p["blockers"]:
            print(f"  - {b}")
    else:
        print("Apply would: PROCEED")


def cmd_relocate(args):
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    up = index_ops.answering_ports(cfg)
    if up:
        ports = ", ".join(":" + str(p) for p in up)
        print(f"ERROR: {ports} answers. Stop :8051, :8052 and Streamlit first "
              f"(a live reader blocks Chroma's writes)", file=sys.stderr)
        sys.exit(2)
    from src.utils.chroma_client import persistent_client

    client = persistent_client(cfg.path("paths.chroma_dir"))
    try:
        moves, quarantined = index_ops.load_map(args.map)
        if args.verify:
            failures = index_ops.verify(cfg, moves, quarantined, client)
            for line in failures:
                print(f"FAIL: {line}")
            if failures:
                sys.exit(1)
            print(f"PASS: {len(moves)} moved file(s) and {len(quarantined)} quarantine row(s) verified")
            return
        if args.dry_run:
            p = index_ops.plan(cfg, moves, quarantined, client)
            _print_relocate_plan(p)
            if p["blockers"]:
                sys.exit(1)
            return
        done = index_ops.apply(cfg, moves, quarantined, client)
    except index_ops.RelocateError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)

    print(f"Relocated {len(moves)} file(s): " + " · ".join(
        [f"jsonl {sum(done['jsonl'].values())}", f"parents {done['parents']}", f"hype {done['hype']}"]
        + [f"{c} {n}" for c, n in done["collections"].items()] + [f"ocr_studio {done['ocr_studio']}"]))
    print(f"NEXT: python rebuild_bm25.py (servers still down), then main.py relocate --map {args.map} "
          f"--verify. Relocated files: re-ingest only as REPLACE (contract 2.6).")


def cmd_stamp_provenance(args):
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    from src.utils.chroma_client import persistent_client
    from src.utils.provenance import provenance_rule

    rule = provenance_rule(cfg)
    chroma_dir = cfg.path("paths.chroma_dir")
    client = persistent_client(chroma_dir)
    try:
        index_ops.refuse_if_building(chroma_dir, client)
    except index_ops.StoreBusy as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
    if args.yes:
        up = index_ops.answering_ports(cfg)
        if up:
            ports = ", ".join(":" + str(p) for p in up)
            print(f"ERROR: {ports} answers. Stop :8051, :8052 and Streamlit first "
                  f"(a live reader blocks Chroma's writes)", file=sys.stderr)
            sys.exit(2)
    try:
        p = (index_ops.stamp_provenance if args.yes else index_ops.provenance_plan)(cfg, client, rule)
    except index_ops.ProvenanceStampError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
    for sf, n in sorted(p["files"].items()):
        print(f"{sf}: {n} row(s)")
    for name, n in sorted(p["unparseable"].items()):
        print(f"warn: {name}: {n} unparseable line(s); the stamp passes them through untouched "
              f"and cannot read their provenance")
    print("stamp  " + " · ".join([f"{f} {n}" for f, n in p["jsonl"].items()]
                                 + [f"{c} {n}" for c, n in p["chroma"].items()] or ["nothing"]))
    t = p["totals"]
    print(f"TOTAL  jsonl ids {t['jsonl_ids']} · bm25 {t['bm25']} · "
          + " · ".join(f"{c} {n}" for c, n in t["chroma"].items()))
    if not args.yes:
        print(f"Dry run: {len(p['ids'])} id(s) would be stamped provenance: generated. Nothing was written")
        return
    print(f"Stamped {len(p['ids'])} id(s) provenance: generated")
    print(f"NEXT: {sys.executable} rebuild_bm25.py, then restart :8051")


def cmd_check_stores(args):
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    from src.utils.chroma_client import persistent_client

    chroma_dir = cfg.path("paths.chroma_dir")
    if not (chroma_dir / "chroma.sqlite3").is_file():     # opening a store that is not there would create it
        print(f"ERROR: no vector store at {chroma_dir}", file=sys.stderr)
        sys.exit(2)
    name = cfg.get("paths.collection_name", "obsidian_vault")
    client = persistent_client(chroma_dir)
    if name not in {c.name for c in client.list_collections()}:
        print(f"ERROR: {chroma_dir} has no collection {name}", file=sys.stderr)
        sys.exit(2)
    d = index_ops.store_differences(cfg, client, name)
    print(f"chunk files {d['file_ids']} id(s), {name} {d['dense_ids']} id(s)")
    for key, what in (("file_only", f"only in the chunk files, not in {name}"),
                      ("dense_only", f"only in {name}, not in the chunk files")):
        for source, n in sorted(d[key].items()):
            print(f"{source or '(no source file)'}: {n} id(s) {what}")
    for file, n in sorted(d["unreadable"].items()):
        print(f"{file}: {n} line(s) that are no chunk record")
    if d["file_only"] or d["dense_only"] or d["unreadable"]:
        sys.exit(1)
    print("The stores hold the same chunks")


def cmd_versions(args):
    """Document versioning: scan | adopt | plan | update | keep. Prints a JSON line last."""
    import json

    from src.embeddings.sidecar import EmbeddingMismatchError
    from src.versioning import scan as vscan
    from src.versioning import update as vupdate
    from src.versioning.state import VersioningError

    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    files = [f.strip() for f in (getattr(args, "files", None) or "").split(",") if f.strip()]
    try:
        if args.action == "scan":
            name, snap = vscan.scan(cfg, args.scope, args.indexed_only, args.label)
            print(f"{name}: " + (" · ".join(f"{n} {s}" for s, n in sorted(snap["counts"].items()))
                                 or "no file in scope"))
            out = {"scan": name, "counts": snap["counts"], "maps_outdated": len(snap["maps_outdated"])}
        elif args.action == "adopt":
            out = vupdate.adopt(cfg, files=files, all_unknown=args.all_unknown, verify=args.verify)
        elif args.action == "plan":
            out = vupdate.plan(cfg, files=files, all_modified=args.all_modified, allow_unknown=args.allow_unknown)
        elif args.action == "update":
            out = vupdate.update(cfg, files=files, all_modified=args.all_modified, allow_unknown=args.allow_unknown,
                                 confirm_embeds=args.confirm_embeds)
            for note in out["notes"]:
                print(f"note: {note}")
        else:
            out = vupdate.set_keep(cfg, files, None if args.keep == "default" else int(args.keep))
    except (VersioningError, index_ops.StoreBusy, EmbeddingMismatchError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
    print(json.dumps(out, ensure_ascii=False))


def _keep_arg(s: str) -> str:
    if s != "default" and not s.isdigit():
        raise argparse.ArgumentTypeError(f"{s!r} is not a whole number >= 0 or default")
    return s


def cmd_route_pointers(args):
    from collections import Counter

    from src.retrieval.route import build_pointers, write_pointers
    from src.utils.provenance import provenance_rule

    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    # --out never reads the route block, so a scratch sidecar can be built from a config
    # that has none. A relative --out is from the cwd.
    if args.out:
        out = Path(args.out).absolute()
    elif cfg.get("retrieval.route.pointers_file"):
        out = cfg.path("retrieval.route.pointers_file")
    else:
        raise ValueError("route-pointers needs retrieval.route.pointers_file in config.yaml "
                         "(the retrieval.route block), or --out PATH")
    lane_guard.refuse_alias(str(out))
    if out.name.lower().endswith(".jsonl") or out.name.lower() in lane_guard.sidecar_names(cfg):
        raise ValueError(f"{out.name}: the pointer sidecar is one JSON file, never a chunk JSONL "
                         f"(it would join the sparse union) or the parents or HyPE sidecar: "
                         f"name it route_pointers.json")
    if not index_ops.chunk_jsonls(cfg):
        raise ValueError(f"no chunk JSONL at {cfg.path('paths.chunks_file')} or beside it: "
                         f"refusing to write an empty sidecar. Point --config at the config "
                         f"whose data folder holds the corpus")
    vault = cfg.path("parser.vault_path")
    if not vault.is_dir():
        raise ValueError(f"parser.vault_path {vault} is not a folder: the notes' frontmatter "
                         f"cannot be read, so every note would be unrouted")
    data = build_pointers(cfg, provenance_rule(cfg))
    write_pointers(out, data)
    print(f"route pointers: {len(data['pointers'])} routed · {len(data['unrouted'])} unrouted "
          f"(generated rows) -> {out}")
    for why, n in Counter(data["unrouted"].values()).most_common(10):
        print(f"  {n:>6}  {why}")


def _page_range(s: str) -> tuple[int, int]:
    import re

    m = re.fullmatch(r"(\d+)-(\d+)", s)
    if not m:
        raise argparse.ArgumentTypeError(f"{s!r} is not a page range like 140-240")
    return int(m[1]), int(m[2])


def _map_estimate(kcfg, folder):
    """Inventory per PDF, plus a projection from the finished runs under the staging root."""
    import json

    from src.knowledge_map.scout import inventory

    rows = inventory(Path(folder), kcfg)
    if not rows:
        print(f"no PDFs under {folder}")
        return
    for r in rows:
        print(f"{r['file']}  pages {r['pages']}  text {r['text_pages']}  scanned {r['scanned_pages']}  "
              f"toc_chapters {r['toc_chapters']}  captions {r['captions']}  images {r['images']}")
    rates = []                                       # (tokens/page, seconds/page) per ok run
    for f in sorted(kcfg.staging_dir.rglob("run.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec.get("status") != "ok":
            continue
        a, b = rec["source"]["pages"]
        t = rec["totals"]
        rates.append(((t["input_tokens"] + t["output_tokens"]) / (b - a + 1), t["wall_seconds"] / (b - a + 1)))
    if not rates:
        print("no finished runs under the staging root yet: token and time rates come after the first runs")
        return
    tok = sum(r[0] for r in rates) / len(rates)
    sec = sum(r[1] for r in rates) / len(rates)
    print(f"projection from {len(rates)} finished run(s): {tok:.1f} tokens/page, {sec:.1f} s/page")
    for r in rows:
        n = r["text_pages"]
        print(f"{r['file']}: ~{round(tok * n)} tokens, ~{sec * n / 60:.1f} min if all {n} text pages were mapped")


def cmd_map(args):
    cfg = load_config(args.config)
    _bootstrap_logging(cfg)
    from src.knowledge_map.config import load_km_config
    from src.knowledge_map.run import run_map

    try:
        if args.estimate:
            return _map_estimate(load_km_config(cfg), args.estimate)
        if not args.pdf:
            raise ValueError("pass a PDF (or --estimate FOLDER)")
        if (args.chapter is None) == (args.pages is None):
            raise ValueError("pass exactly one of --chapter or --pages")
        rec = run_map(cfg, Path(args.pdf), chapter=args.chapter, pages=args.pages, template=args.template,
                      dry_run=args.dry_run,
                      export_prompts=Path(args.export_prompts) if args.export_prompts else None,
                      import_extract=Path(args.import_extract) if args.import_extract else None,
                      title=args.title, argv=sys.argv[1:])
    except ValueError as e:                          # ScoutError is a ValueError
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
    if rec["status"] == "failed":
        print(f"FAILED: {rec['reason']}", file=sys.stderr)
        print(f"NEXT: checkpoints are kept under {rec['folder']}\\.work; fix the cause and rerun the same command "
              f"to resume. The run record is in {rec['folder']}\\runs", file=sys.stderr)
        sys.exit(1)
    if rec["status"] == "dry_run":
        print("NEXT: rerun without --dry-run to build the map")
    elif rec["status"] == "exported":
        print("NEXT: write each extract-<unit>.json reply, then rerun with --import-extract DIR")
    else:
        print(f"NEXT: the map is in {rec['folder']} (canvas, map.json, run.json); nothing was ingested")
        print("NEXT: to place it by hand, copy the .canvas into a vault folder listed in provenance.generated_paths "
              "(or keep the '(generated)' name), then run ingest-canvas and "
              "index --append data/canvas_chunks.jsonl")


def cmd_serve(args):
    import subprocess

    app_path = Path(__file__).resolve().parent / "app.py"
    print(f"Launching Streamlit app: {app_path}")
    subprocess.run(["streamlit", "run", str(app_path)])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Grounded, cited question-answering over your own documents.")
    p.add_argument("--config", default=None, help="Path to config.yaml")
    sub = p.add_subparsers(dest="command", required=True)

    idx = sub.add_parser("index", help="Build dense+sparse indexes from chunks.jsonl")
    idx.add_argument("--append", default=None, metavar="JSONL",
                     help="Append chunks from this file to the existing index "
                          "(a *_chunks.jsonl in the data folder, e.g. data/pdf_chunks.jsonl) "
                          "instead of rebuilding")
    idx.add_argument("--replace", action="store_true",
                     help="With --append: the file is the WHOLE of every document it holds, so "
                          "their other rows are removed from every collection and chunk file "
                          "(each rewritten file keeps a .bak) once the new ones are indexed. A "
                          "file with only some pages of a PDF drops its other pages")
    idx.add_argument("--drop-appended-lanes", action="store_true",
                     help="Allow a full rebuild while data/*_chunks.jsonl lanes hold rows; "
                          "they drop out of both indexes (refused without this flag)")
    idx.add_argument("--rebuild-into", default=None, metavar="NAME",
                     help="Re-embed the active collection's corpus into a NEW collection NAME "
                          "(ids from the active collection, text from the chunk JSONLs). "
                          "Resumable: run the same command again after an interruption. "
                          "The active collection is never written")
    idx.add_argument("--embedding", default=None, metavar="PROVIDER",
                     help="With --rebuild-into: the embedder to build with, a name from "
                          "embedding.providers (or local); default embedding.provider")
    idx.add_argument("--limit", type=int, default=None, metavar="N",
                     help="With --rebuild-into: embed only N ids, for a smoke test of a "
                          "throwaway collection. The result stays 'building' (unservable)")
    idx.set_defaults(func=cmd_index)

    pdf = sub.add_parser("ingest-pdfs", help="Extract vault PDFs into data/pdf_chunks.jsonl")
    pdf.add_argument("--only-books", action="store_true",
                     help="Only process PDFs inside Books/ folders")
    pdf.add_argument("--skip-books", action="store_true",
                     help="Process everything EXCEPT Books/ folders (for the lecture-notes pass; "
                          "guarantees already-ingested books aren't re-processed)")
    pdf.add_argument("--include-path", default=None, metavar="SUBSTR",
                     help="Only process PDFs whose path contains SUBSTR, e.g. \"Current Courses\"")
    pdf.add_argument("--exclude-path", default=None, metavar="SUBSTR",
                     help="Skip PDFs whose path contains SUBSTR, e.g. \"Current Courses\" "
                          "to avoid re-processing the lecture pass")
    pdf.add_argument("--output", default=None, metavar="JSONL",
                     help="Write chunks here instead of data/pdf_chunks.jsonl "
                          "(e.g. data/lecture_chunks.jsonl)")
    pdf.add_argument("--max-pages", type=int, default=None,
                     help="Cap pages per PDF from page 1 (for huge books / quick tests)")
    pdf.add_argument("--pages", default=None, metavar="SPEC",
                     help="Ingest only an arbitrary 1-based page subset, e.g. "
                          "\"1-50,60,70-80\" (inclusive ranges + singletons). "
                          "Trims front-matter/index/back-matter. Takes precedence "
                          "over --max-pages. Kept pages keep stable doc_ids, so a "
                          "wider re-ingest only ADDS pages (upsert).")
    pdf.add_argument("--no-ocr", action="store_true", help="Disable OCR")
    pdf.add_argument("--ocr-engine", default=None,
                     choices=["auto", "tesseract", "paddle", "vlm", "none"],
                     help="OCR engine for scanned pages: auto (Tesseract-first "
                          "probe, the default), tesseract, paddle (PaddleOCR "
                          "sidecar from pdf.paddle_ocr), vlm (vision endpoint "
                          "from pdf.vlm_ocr), or none")
    pdf.add_argument("--skip-list", default=None, metavar="JSONL",
                     help="Path to dedup_skiplist.json (overrides config pdf.skip_list_file)")
    pdf.add_argument("--vault", default=None, metavar="PATH",
                     help="Override the vault root for this run (e.g. to test the correct path)")
    pdf.add_argument("--no-images", action="store_true",
                     help="Skip figure extraction (faster test runs)")
    pdf.add_argument("--archive-processed", action="store_true",
                     help="After a PDF yields chunks, move it into an _ingested/ "
                          "folder beside it (inbox lane: keeps re-runs from "
                          "re-processing or clobbering previous batches)")
    pdf.add_argument("--force-domain", default=None, metavar="DOMAIN",
                     help="Stamp every chunk's domain (inbox uploads have no "
                          "course path, so they land 'general' otherwise)")
    pdf.add_argument("--include-files", default=None, metavar="NAME,NAME",
                     help="Only process PDFs with these exact filenames "
                          "(comma-separated; file-scoped custom jobs)")
    pdf.add_argument("--chunking", default=None,
                     choices=("heading", "fixed", "document", "none"),
                     help="How oversized sections are split: 'heading' = "
                          "paragraph packing (default), 'fixed' = strict "
                          "sliding window (for OCR/wall-of-text PDFs)")
    pdf.add_argument("--force-tags", default=None, metavar="TAG,TAG",
                     help="Comma-separated tags stamped on every chunk's "
                          "metadata (feeds tag search + the retrieval tag boost)")
    pdf.set_defaults(func=cmd_ingest_pdfs)

    nb = sub.add_parser("ingest-notebooks",
                        help="Ingest native .ipynb/.py/.R/.Rmd into data/ipynb_chunks.jsonl")
    nb.add_argument("--vault", default=None, metavar="PATH", help="Override vault root")
    nb.add_argument("--output", default=None, metavar="JSONL",
                    help="Write chunks here instead of data/ipynb_chunks.jsonl")
    nb.add_argument("--no-outputs", action="store_true", help="Do not include cell outputs")
    nb.add_argument("--save-figures", action="store_true",
                    help="Decode notebook image outputs to data/notebook_figures/ "
                         "and link them via metadata (default OFF)")
    nb.add_argument("--exts", default=None,
                    help="Comma-separated subset, e.g. '.ipynb,.py' (default: all four)")
    nb.add_argument("--include-path", default=None, metavar="SUBSTR",
                    help="Only files whose vault-relative path contains SUBSTR")
    nb.add_argument("--include-files", default=None, metavar="NAME,NAME",
                    help="Only process files with these exact filenames "
                         "(comma-separated; file-scoped custom jobs)")
    nb.add_argument("--force-domain", default=None, metavar="DOMAIN",
                    help="Stamp this domain on every chunk (metadata only)")
    nb.add_argument("--force-tags", default=None, metavar="TAG,TAG",
                    help="Stamp these #tags on every chunk (metadata only)")
    nb.set_defaults(func=cmd_ingest_notebooks)

    code = sub.add_parser("ingest-code",
                          help="Ingest raw source code the notebook loader doesn't "
                               "cover (.js/.ts/.sql/.go/.java/.c/.cpp/.rs/…) into "
                               "data/code_chunks.jsonl")
    code.add_argument("--vault", default=None, metavar="PATH", help="Override vault root")
    code.add_argument("--output", default=None, metavar="JSONL",
                      help="Write chunks here instead of data/code_chunks.jsonl")
    code.add_argument("--include-path", default=None, metavar="SUBSTR",
                      help="Only files whose path contains SUBSTR (also scopes the "
                           "skipped agent-project roots back in)")
    code.add_argument("--exclude-path", default=None, metavar="SUBSTR",
                      help="Skip files whose path contains SUBSTR")
    code.add_argument("--include-files", default=None, metavar="NAME,NAME",
                      help="Only process files with these exact filenames "
                           "(comma-separated; file-scoped custom jobs)")
    code.add_argument("--exts", default=None,
                      help="Comma-separated subset, e.g. '.js,.ts,.sql' (default: all mapped)")
    code.add_argument("--force-domain", default=None, metavar="DOMAIN",
                      help="Stamp this domain on every chunk (metadata only)")
    code.add_argument("--force-tags", default=None, metavar="TAG,TAG",
                      help="Stamp these #tags on every chunk (metadata only)")
    code.set_defaults(func=cmd_ingest_code)

    canvas = sub.add_parser("ingest-canvas",
                            help="Ingest Obsidian .canvas files (nodes + labelled "
                                 "edges) into data/canvas_chunks.jsonl")
    canvas.add_argument("--vault", default=None, metavar="PATH", help="Override vault root")
    canvas.add_argument("--output", default=None, metavar="JSONL",
                        help="Write chunks here instead of data/canvas_chunks.jsonl")
    canvas.add_argument("--include-path", default=None, metavar="SUBSTR",
                        help="Only files whose vault-relative path contains SUBSTR")
    canvas.add_argument("--force-domain", default=None, metavar="DOMAIN",
                        help="Stamp this domain on every chunk (metadata only)")
    canvas.add_argument("--max-chunk-size", type=int, default=None, metavar="N",
                        help="Split node bodies longer than N chars (default: "
                             "canvas.max_chunk_size, null = no splitting)")
    canvas.add_argument("--chunking", default=None,
                        choices=["heading", "fixed", "document", "none"],
                        help="Splitter used when --max-chunk-size applies")
    canvas.add_argument("--context-depth", type=int, default=None,
                        choices=[0, 1, 2], metavar="0|1|2",
                        help="How much of a NEIGHBOUR is inlined into each "
                             "chunk: 0 titles only, 1 neighbour text, 2 also "
                             "second-hop titles. Duplicates text across "
                             "chunks; the run reports the measured cost")
    canvas.add_argument("--force-tags", default=None, metavar="TAG,TAG",
                        help="Stamp these #tags on every chunk (metadata only)")
    canvas.set_defaults(func=cmd_ingest_canvas)

    mdp = sub.add_parser("ingest-md",
                         help="SCOPED markdown parse (inbox md lane) — needs "
                              "--include-path and its own --output, never "
                              "touches chunks.jsonl")
    mdp.add_argument("--include-path", required=True, metavar="SUBSTR",
                     help="Only .md files whose vault-relative path contains this")
    mdp.add_argument("--output", required=True, metavar="JSONL",
                     help="Chunk file to write (e.g. data/inbox_md_chunks.jsonl)")
    mdp.add_argument("--chunking", default=None,
                     choices=("heading", "fixed", "document", "none"),
                     help="How oversized sections split (default: parser.chunking)")
    mdp.add_argument("--vault", default=None, metavar="PATH",
                     help="Override vault root")
    mdp.add_argument("--force-domain", default=None, metavar="DOMAIN",
                     help="Stamp this domain on every chunk (metadata only)")
    mdp.add_argument("--force-tags", default=None, metavar="TAG,TAG",
                     help="Stamp these #tags on every chunk (metadata only)")
    mdp.set_defaults(func=cmd_ingest_md)

    osi = sub.add_parser("ocr-studio-ingest",
                         help="Chunk one document's OCR Studio pages into its own "
                              "chunk file (the console then appends it)")
    osi.add_argument("--doc", required=True, metavar="REL",
                     help="Vault-relative path of the PDF or image")
    osi.add_argument("--output", required=True, metavar="JSONL",
                     help="Chunk file to write (data/ocrstudio_*_chunks.jsonl)")
    osi.add_argument("--pages", default="done", choices=("done", "all"),
                     help="done = pages marked done (default); all = every saved page")
    osi.set_defaults(func=cmd_ocr_studio_ingest)

    fw = sub.add_parser("fetch-web",
                        help="Fetch web pages to markdown (inbox _converted "
                             "staging) via requests/crawl4ai/scrapling/crawlee "
                             "+ markitdown")
    fw.add_argument("--urls", required=True, metavar="URL,URL",
                    help="Comma-separated http(s) URLs")
    fw.add_argument("--backend", default="auto",
                    choices=("auto", "requests", "crawl4ai", "scrapling", "crawlee"),
                    help="Fetch backend (auto = best installed of crawl4ai/"
                         "scrapling/requests; requests always works; crawlee "
                         "runs only when named)")
    fw.add_argument("--format", default="md", choices=("md", "pdf"),
                    help="md = convert to markdown (markitdown); pdf = print "
                         "the rendered page via headless Chromium (keeps "
                         "LaTeX/tables/code exactly as the site shows them)")
    fw.add_argument("--out-dir", default=None, metavar="DIR",
                    help="Output folder (default: <inbox>/_converted)")
    fw.set_defaults(func=cmd_fetch_web)

    cv = sub.add_parser("convert-files",
                        help="Convert inbox files (pdf/docx/pptx/xlsx/html/…) "
                             "to markdown via markitdown, optional PDF-page OCR")
    cv.add_argument("--files", required=True, metavar="NAME,NAME",
                    help="Comma-separated inbox filenames")
    cv.add_argument("--ocr-pages", default=None, metavar="SPEC",
                    help='Also OCR these 1-based PDF pages (e.g. "1-4,9") and '
                         "append the text (Tesseract)")
    cv.add_argument("--out-dir", default=None, metavar="DIR",
                    help="Output folder (default: <inbox>/_converted)")
    cv.set_defaults(func=cmd_convert_files)

    q = sub.add_parser("query", help="Ask one question")
    q.add_argument("question")
    q.add_argument("--top-k", type=int, default=None, dest="top_k",
                   help="Override rerank_top_k for this query (default: config value)")
    q.add_argument("--preset", default=None,
                   help="Retrieval preset from config (code | concept | synthesis); "
                        "omit for auto (code preset fires on code-intent queries)")
    q.add_argument("--profile", default=None,
                   help="Execution profile from config (fast | balanced | strict as shipped); "
                        "an option you give beats it")
    q.add_argument("--max-tokens", type=int, default=None, dest="max_tokens",
                   help="Cap the answer's output tokens for this query "
                        "(default: generation.max_tokens from config)")
    q.add_argument("--audit-mode", choices=AUDIT_MODES, default=None, dest="audit_mode",
                   help="Citation audit for this query: off | deterministic (free checks, no LLM) | "
                        "gated (LLM audit only when a check flags) | full (LLM audit on every "
                        "cited answer) (default: generation.audit_mode from config)")
    q.set_defaults(func=cmd_query)

    sub.add_parser("chat", help="Interactive REPL").set_defaults(func=cmd_chat)

    st = sub.add_parser("stamp",
                        help="Verify which embedder built a collection, then record it")
    st.add_argument("--collection", default=None, metavar="NAME",
                    help="Collection to stamp (default: paths.collection_name; a HyPE "
                         "question collection is verified query-side)")
    st.add_argument("--force", action="store_true",
                    help="Replace an existing fingerprint that disagrees with the "
                         "configured embedder. The sample check still has to pass")
    st.set_defaults(func=cmd_stamp)

    ge = sub.add_parser("graph-embed",
                        help="Rebuild graph mode's seed index <collection>__graph from scratch: "
                             "the graph.file_type chunks embedded by graph.embedding_provider. "
                             "Never writes the main collection or a chunk file")
    ge.add_argument("--limit", type=int, default=None, metavar="N",
                    help="Embed only N graph chunks, for a smoke test. The result stays "
                         "'building' (never served)")
    ge.set_defaults(func=cmd_graph_embed)

    rl = sub.add_parser("relocate",
                        help="Metadata-only move of indexed files to new vault paths from a "
                             "rename_map.jsonl: every chunk JSONL, parents, HyPE, every Chroma "
                             "collection, OCR Studio. Ids, text and vectors untouched. Canvas files "
                             "are refused (REPLACE them). Servers must be down")
    rl.add_argument("--map", required=True, metavar="JSONL",
                    help="The approved rename_map.jsonl (rows with kind file and indexed true)")
    mode = rl.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true",
                      help="Print the plan and change nothing; exit 1 if apply would refuse")
    mode.add_argument("--verify", action="store_true",
                      help="After apply and rebuild_bm25.py: check the result; exit 1 on a failure")
    rl.set_defaults(func=cmd_relocate)

    sp = sub.add_parser("stamp-provenance",
                        help="Metadata-only stamp of provenance: generated on the rows the "
                             "provenance rule calls generated whose stored key says otherwise: "
                             "every chunk JSONL and chunk collection. Ids, text and vectors "
                             "untouched; HyPE and the graph twin are not written")
    mode = sp.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true",
                      help="Print the plan and its totals and change nothing (servers may be up)")
    mode.add_argument("--yes", action="store_true",
                      help="Apply: Chroma first, then the JSONLs (with a .bak). Servers must be down")
    sp.set_defaults(func=cmd_stamp_provenance)

    cs = sub.add_parser("check-stores",
                        help="Read only: name every document whose chunks are in the chunk files and not "
                             "in the active collection, or the other way round; exit 1 when there is one")
    cs.set_defaults(func=cmd_check_stores)

    vs = sub.add_parser("versions",
                        help="Document versioning (versioning.enabled): scan the vault for documents changed "
                             "since indexing, adopt unknown ones, plan and run chunk-level updates that keep "
                             "previous versions, set a document's history depth")
    vsub = vs.add_subparsers(dest="action", required=True)
    v = vsub.add_parser("scan", help="Snapshot every file's state (unchanged, modified, unknown, new, missing, moved)")
    v.add_argument("--scope", default="all", metavar="all|monitored|FOLDER",
                   help="all (default), monitored (versioning.scopes) or a vault-relative folder")
    v.add_argument("--indexed-only", action="store_true", help="Leave new (not indexed) files out")
    v.add_argument("--label", default=None, help="A label for the snapshot")
    v = vsub.add_parser("adopt", help="Record the current bytes of unknown documents (--verify: only when a "
                                      "re-parse equals the indexed rows)")
    one = v.add_mutually_exclusive_group(required=True)
    one.add_argument("--files", metavar="SF,SF", help="Comma-separated source files")
    one.add_argument("--all-unknown", action="store_true", help="Every unknown file of the newest scan")
    v.add_argument("--verify", action="store_true", help="Re-parse and compare (md, canvas, code, notebooks)")
    for action, helptext in (("plan", "Print what an update would do (reads only)"),
                             ("update", "Update documents at chunk level, keeping their previous versions")):
        v = vsub.add_parser(action, help=helptext)
        one = v.add_mutually_exclusive_group(required=True)
        one.add_argument("--files", metavar="SF,SF", help="Comma-separated source files")
        one.add_argument("--all-modified", action="store_true",
                         help="Every modified file of the newest scan (never unknown, never a pdf)")
        v.add_argument("--allow-unknown", action="store_true", help="Also update listed unknown files")
        if action == "update":
            v.add_argument("--confirm-embeds", action="store_true",
                           help="Go ahead past versioning.max_embed_chunks")
    v = vsub.add_parser("keep", help="Set documents' own history depth and prune at once")
    v.add_argument("--files", required=True, metavar="SF,SF", help="Comma-separated source files")
    v.add_argument("--keep", required=True, type=_keep_arg, metavar="N|default",
                   help="Versions to keep, or default (versioning.keep_history)")
    vs.set_defaults(func=cmd_versions)

    rp = sub.add_parser("route-pointers",
                        help="Build route mode's pointer sidecar: each generated chunk's doc_id "
                             "mapped to the primary pages it cites. Reads the chunk JSONLs and "
                             "the vault; never writes a store. Restart :8051 afterwards")
    rp.add_argument("--out", default=None, metavar="PATH",
                    help="Write here instead of retrieval.route.pointers_file (relative = from "
                         "the cwd); the route block is then not needed")
    rp.set_defaults(func=cmd_route_pointers)

    mp = sub.add_parser("map",
                        help="Build a grounded knowledge map (canvas + map.json) of one PDF chapter into "
                             "the staging folder. Never writes the vault or the index")
    mp.add_argument("pdf", nargs="?", default=None, help="The PDF (inside the vault); optional with --estimate")
    mp.add_argument("--chapter", default=None, metavar="TITLE", help="Chapter title from the PDF outline")
    mp.add_argument("--pages", type=_page_range, default=None, metavar="A-B",
                    help="1-based PDF page range, instead of --chapter")
    mp.add_argument("--template", default=None,      # run_map checks it against templates.yaml
                    help="Skip the classifier and use this template (a name in src/knowledge_map/templates.yaml)")
    mp.add_argument("--dry-run", action="store_true", help="Scout, classify, print the plan; write nothing")
    mp.add_argument("--export-prompts", default=None, metavar="DIR",
                    help="Write each extraction unit's rendered prompt to DIR and stop")
    mp.add_argument("--import-extract", default=None, metavar="DIR",
                    help="Read DIR/extract-<unit>.json instead of calling the extract model")
    mp.add_argument("--title", default=None, metavar="SHORT", help="Short book title for the folder and canvas name")
    mp.add_argument("--estimate", default=None, metavar="FOLDER",
                    help="Print a page/scan/outline inventory of every PDF under FOLDER (and a token/time "
                         "projection from finished runs); run nothing")
    mp.set_defaults(func=cmd_map)

    add_bench_parser(sub)

    sub.add_parser("serve", help="Launch the Streamlit app").set_defaults(func=cmd_serve)
    return p


def main():
    force_utf8_console()
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
