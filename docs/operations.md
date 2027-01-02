# Operations

The invariants that keep a large, evolving index correct and cheap to maintain.

## JSONL is the source of truth

The `data/*.jsonl` chunk files are authoritative. The **ChromaDB vector store** and the
**BM25 pickle** are *derived* artifacts — both can be rebuilt from the JSONLs at any
time:

```bash
python main.py index          # rebuild dense (and sparse) from data/*.jsonl
python rebuild_bm25.py        # rebuild ONLY the sparse index (unions every data/*_chunks.jsonl)
```

Readers stream the JSONLs and split on `"\n"` only (never a generic line-splitter), so
exotic Unicode inside chunk text can't shred a record.

## Content-addressed IDs

```
doc_id = sha256(source_file + "::" + text[:500])[:16]
```

Consequences you operate by:

- **Re-ingesting is idempotent** — identical text yields the same `doc_id`.
- **Query evidence is dereferenceable** — `/search`, `/query`, and `/compare` expose
  an evidence id as `sources[].id`; `GET /chunks/{id}` returns the current evidence
  text and metadata for follow-up inspection. Parent-context results use
  `parent:<parent_id>` and retain the child Chroma id as `origin_id`.
- **Changing chunk *text* changes the `doc_id`**, which orphans the old vector. Text
  changes therefore go through the **swap playbook** (below), not an in-place edit.
- **Metadata-only changes keep the `doc_id`** — so retagging (group label, domain,
  tags) updates records in place with **no re-embedding**.

## Metadata changes: retag, don't re-embed

Fixing a group label, domain, or tag is a metadata update. It rewrites the record's
metadata in both the vector store and the sparse index and never touches embeddings —
fast and safe. Do it from the console's Documents tab or the retag endpoint; the sparse
index carries its own metadata copy, so **rebuild the sparse index after any metadata
change or deletion**.

## Text changes: the swap playbook

When chunk text changes (a re-chunk, a re-OCR), the new chunks get new `doc_id`s and the
old vectors become orphans. The safe sequence:

1. Produce the new chunks in a fresh JSONL.
2. Append/index the new chunks.
3. Delete the superseded `doc_id`s from the index.
4. Rebuild the sparse index.
5. Restart the warm query service so it reloads.

Keep a backup of any deleted vectors (id + embedding + document + metadata) so the
operation is reversible.

## Paged maintenance

At this corpus size, every scan / update / delete pages the vector store in bounded
batches so maintenance stays within a modest RAM budget. The maintenance scripts already
do this — follow the same pattern for any new one.

## After any index change

1. `index --append` (auto-rebuilds sparse) **or** `rebuild_bm25.py`. `index --append` refuses a file that would leave rows a REPLACE removes (an edited or relabelled file): delete the source with `POST /api/documents/delete` and `"keep_jsonls": ["<that file>"]` (without it the delete empties the file waiting to be appended too), then run the same append again. Or run it with `--replace`, which removes the old rows itself once the new ones are indexed; only when the file holds the whole document, not a page range. A different document that only shares the stored path is renamed and re-ingested instead: deleting would drop the indexed one. A file renamed or moved in the vault is a different source and passes that check: move its rows with `main.py relocate` before re-ingesting it, then `recalibrate_courses.py --rename-map <the same map>` judges each moved label by the path it was made for.
2. **Restart the query service** (`:8051`) — it loads indexes once at startup and stays
   warm on the pre-restart version until restarted.
   With `retrieval.warm_on_boot: true` (default `false`) the restart also loads the in-process cross-encoder and makes one embedding call before `/health` answers, so the first query is not the slow one. Boot waits for both: with a hosted embedding provider that call is one request to its endpoint, bounded by that client's timeout and retries, and a fresh install downloads the cross-encoder then. A failed cross-encoder load or first embedding call leaves the service ready with the cause in `/health`'s `warm_error` (the warm-up stops at its first failure); a local embedding model that cannot load still fails the boot, as before 0.33.

## `/health` is failed with `UnstampedProvenanceError`

Under `retrieval.generated_mode: drop` (also what a config without the key means) or `route`, the
query service refuses to start while stored rows the provenance rule calls generated are
not stamped `provenance: generated`. An upgraded install whose index holds
agent-instruction files starts this way. `error` names the files. The stamp is
metadata-only: it never re-embeds and never changes an id.

1. Stop the servers (`:8051`, `:8052` and Streamlit); `--yes` refuses while one answers.
2. Back up `chroma_db` and the bm25 index (with its `.meta.json`): the Chroma write keeps
   no `.bak`.
3. `python main.py stamp-provenance --dry-run`, read its plan, then
   `python main.py stamp-provenance --yes`.
4. `python rebuild_bm25.py`.
5. Restart and poll `/health`. If it is still failed, `error` names each row left and
   its fix.

## `/health` is failed with `RouteUnavailableError`

Under `retrieval.generated_mode: route`, the query service refuses to start while the
store holds generated rows and no route pointer sidecar (`retrieval.route.pointers_file`)
exists. With zero generated rows it starts without one. Under `drop` or `off` the same
gap surfaces per call instead: a `generated_mode: "route"` request answers `409`. The fix is
the same. The sidecar is built from the chunk JSONLs and the vault, and never writes a
store or re-embeds:

1. `python main.py route-pointers`, or the console's `route_pointers` job. It prints how
   many generated rows it routed, how many it could not, and the commonest reasons.
2. Restart `:8051` and poll `/health`. `route.sidecar` names the loaded file. The
   console job restarts it for you when `webui.auto_restart_rag` is on.

Rebuild the sidecar, then restart, whenever the set of generated rows changes:

- after an ingest that adds or changes generated content (maps, summaries);
- after a `provenance.generated_paths` edit and the `stamp-provenance` run that follows it;
- after switching to a vault that has never had one built (each vault has its own).

Until then, a generated row the sidecar has not seen is counted as `unrouted` and routes
nothing.

## Rerank pool, ONNX backend and citation audit settings

These keys live in `config.yaml` and are read when the query API starts (a change needs a
`:8051` restart). All but `profiles` are editable from the console's Settings tab. A config
that lacks any of them behaves as shipped. On a `config.yaml` from before 0.33, copy these
keys from `config.example.yaml` first: the Settings writer edits only keys already in the
file.

| Key | What it does |
|---|---|
| `retrieval.rerank_pool` | How many fused candidates, best first, the reranker scores; the rest are cut and cannot be returned. `0` = all, and a call never gets fewer than its `top_k`. A preset or a call can set its own. The shipped value was selected on the dev split for the in-process MiniLM cross-encoder ([Evaluation](evaluation.md#the-reranker-arms-and-the-decision-rule)), but the cap applies to every rerank mode and every preset: `0` keeps the 0.32 ranking, e.g. for `lexical`, `http` or `laya`. |
| `retrieval.cross_encoder_backend` | `torch` (the default) or `onnx`, below. |
| `retrieval.cross_encoder_onnx_file` | The ONNX file inside the cross-encoder's own Hugging Face repo that the `onnx` backend loads. |
| `generation.audit_mode` | The [citation audit](api.md#citation-audit): `null` (shipped), `"off"`, `deterministic`, `gated` or `full`. Write `"off"` quoted: YAML reads a bare `off` as a boolean, and a boolean mode is a startup error. |
| `generation.audit.min_coverage` | For `deterministic` and `gated`: a citation whose citing sentence shares less than this share of its content words with the cited chunk is flagged. |
| `generation.audit.timeout_s` | For `gated` and `full`: the time limit, in seconds, for each attempt of the audit's LLM call. The client's own retries come on top, so a hung endpoint can hold the answer for a multiple of it before the audit gives up; the answer is then kept, `audit.overall` is `UNKNOWN` and `audit.error` names the timeout. With `gated` or `full` audits (or profile `strict`), set `mcp.timeouts_s.query`, and any SDK `timeout`, above retrieval + generation + about twice this value (one attempt plus the client's `max_retries`, 1 by default), and `.compare` above the retrieval of every branch plus one generation with its audit (a query-mode `/compare` retrieves one branch at a time, then generates all of them at once), or the [MCP bridge](mcp.md#configuration) or the SDK gives up before the answers the fail-soft audit keeps. |
| `generation.max_context_chars` | `null` (shipped) sends every retrieved source. A number caps the characters of context in one prompt: sources are kept in rank order and the first is always sent. The answer's `generation.sources_dropped` counts the ones left out. |
| `profiles` | Named [execution profiles](api.md#execution-profiles), one request-field bundle each. Not in the Settings tab: edit `config.yaml`. |

**The legacy switch.** While `generation.audit_mode` is `null`,
`generation.verify_citations` keeps its old meaning: `true` runs `full`, `false` runs no
audit. A mode other than `full` next to `verify_citations: true` is a startup error: set
one or the other.

**The ONNX backend** is opt-in. It scores with onnxruntime on CPU, so
`retrieval.cross_encoder_device` must be `auto` or `cpu`, and it takes only MiniLM-style
cross-encoders, the ones whose config declares an Identity activation; any other model is
refused when it loads. The ONNX file comes from the model's own Hugging Face repo on first
use: a one-time download into the Hugging Face cache. On the development machine it
measured slower than torch: measure on yours before switching.

## Enabling codemode

`noetrix_codemode` (the MCP tool that runs an agent-written Python script against an allowlist of read routes) ships off and is Windows only in this version. To enable it: set `RAG_API_TOKEN` in `.env` and restart both services, set `mcp.codemode.enabled: true` in `config.yaml`, restart the MCP server, then call `noetrix_health`: when the tool is not listed, `tools.not_loaded.noetrix_codemode` names the condition that failed. Read [Codemode](mcp.md#codemode) first, the "Does NOT protect against" list in particular: codemode contains a buggy script; it is not a boundary against a hostile one.

## Utilities

| Script | Purpose |
|---|---|
| `rebuild_bm25.py` | Rebuild only the sparse index after metadata changes / deletions. |
| `build_tantivy.py` | EXPERIMENTAL. Build the tantivy index beside the BM25 pickle (optional `tantivy` package), so `retrieval.sparse_backend: tantivy` can rank the BM25 lanes; restart the query API after switching. While that backend is set, every sparse rebuild rebuilds it too, and a stale index is refused rather than searched. |
| `recalibrate_courses.py` | Re-tag the grouping label in place without re-embedding; changes only labels a machine made (a hand retag is reported, not changed); `--all-files`, `--include-path`, `--where-course`, `--report` list exactly which chunks change. |
| `main.py relocate` | Metadata-only move of indexed files (`rename_map.jsonl`): rewrites path metadata in every JSONL, parents, HyPE, every collection and OCR Studio; `--dry-run` / `--verify`; refuses canvas files (REPLACE them); servers down, then `rebuild_bm25.py`. |
| `main.py check-stores` | Read only. Names every document whose chunks are in the chunk files and not in the active collection, or the other way round, and exits `1` when there is one. A file that was ingested and not appended yet is named too. Run it while no job, delete or retag writes the index. |
| `delete_doc.py` | Preview only: lists what a removal would touch and prints the console's `POST /api/documents/delete` call, which removes it from both indexes. |
| `dedup_jsonl.py` | Drop duplicate `doc_id`s from a chunk file. |
| `build_hype.py` | Build hypothetical-prompt embeddings (HyPE) for a scoped set. |

## Testing

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest tests/ -q
```

The suite covers chunking (a splitter must not drop text, even from a paragraph-less
wall of prose longer than a chunk), the loaders and jobs, both APIs' contracts, the
bench, the MCP server, the deploy assets and archives, and the versioning rule.

Some tests fail on a change rather than on a bug. Each compares the code with a file
beside it:

| Test | Fails when | Compares with | Variable that rewrites it |
|---|---|---|---|
| `test_mcp_surface.py` | something a read-only MCP client relies on changes | `tests/mcp_surface.json` | `NOETRIX_UPDATE_MCP_SURFACE` |
| `test_lint_ratchet.py` | a Python file gains a ruff finding (rules in `ruff.toml`) | `tests/ruff_baseline.json` | `NOETRIX_UPDATE_RUFF_BASELINE` |
| `test_type_ratchet.py` | the MCP bridge or the SDK gains a mypy error (settings in `mypy.ini`) | `tests/mypy_baseline.json` | `NOETRIX_UPDATE_MYPY_BASELINE` |

A new finding is fixed in the code. Rewrite the file only for a change that is meant, or
after fixing old findings: run that one test with its variable set to `1`. That run
rewrites the file and fails on purpose. Check the diff, clear the variable and run the
test again. A change for MCP clients also needs a line in `CHANGELOG.md`, whose
introduction says where.

The lint and type tests compare counts per file and rule: a finding fixed and another of
the same rule added to the same file cancel out, and the test passes. The lint test needs
a git checkout and is skipped without one, as in an unpacked archive.

`tests/test_e2e_console_flows.py` is an opt-in end-to-end test: it starts a real console on
a throwaway copy of the tracked files, with a scratch config, vault and store, and runs the
real ingest and index jobs (Place a dropped canvas, a refused collision, Vault → Ingest,
the full-rebuild guard). The normal run skips it. To run it, set `NOETRIX_E2E=1` and point
the Hugging Face cache variables at a cache that already holds the local embedding model,
as `rag.bat` does (`HF_HOME`, `HF_HUB_CACHE`, plus `HF_HUB_OFFLINE=1`):

```bash
NOETRIX_E2E=1 python -m pytest tests/test_e2e_console_flows.py -v
```

It takes a few minutes, because every index job loads the embedder.
