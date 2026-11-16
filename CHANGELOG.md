# Changelog

What changed in each Noetrix release, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the version
numbers follow [Semantic Versioning](https://semver.org/).

The version itself lives in `VERSION`. A release bumps it and adds an entry
here in the same commit, and the `Noetrix version:` line in each agent skill
(`SKILL.md`, `SKILL_RAGOPS.md`) moves with it; `tests/test_versioning.py`
fails when any of them disagree. The console shows this file under the
version chip in its header, beside what each part of the install is running.

Versions before 0.27.0 were never numbered at the time. Their entries were
reconstructed on 2026-10-14 from the commit history and the session notes,
one per shipped milestone, so read them as a map of when things landed rather
than as release-day notes.

## [0.33.0] - 2026-11-16

### Added
- Execution profiles: `profile: "fast" | "balanced" | "strict"` on `/search`, `/query`, `/answer`,
  `/compare` branches and each `/evidence_pack` sub-search, and `rag query --profile`. A profile is a
  named bundle of request fields: a field you set yourself wins, then the profile, then the preset, then
  the configured default (an explicit null counts as set; the API docs' "Execution profiles" section
  gives the exceptions). `GET /schema` lists them under `profiles`, `GET /compare/options` offers one
  branch per profile, and the echo says what a profile filled. As shipped, `fast` turns off the
  reranker, the automatic preset, the query rewrites (HyDE, decomposition), HyPE, Omnisearch, the
  relevance gate and the audit; `balanced` caps the rerank pool at 40 and adds the deterministic
  citation checks; `strict` reranks the full pool with the full LLM audit. Your own profiles go in the
  top-level `profiles:` block of `config.yaml`, and that block replaces the shipped three: a config with
  no `profiles:` key (every config from before 0.33) gets `fast`, `balanced` and `strict`, but once the
  block exists only its entries load (`profiles: {}` means none), so copy the block from
  `config.example.yaml` and add yours to it. A profile sets only the per-call search fields its startup
  error lists (not `preset`, `source_file` or `pages`, nor `/evidence_pack`'s walk fields or
  `min_score`), plus `audit_mode`; it can turn HyDE off but not on; its name is 1 to 56 letters,
  digits, `_`, `.` or `-`. A profile that breaks these rules, or holds a value every call would refuse,
  fails the query service's startup: `:8051` keeps running but not ready, `GET /health` reports
  `state: "failed"` with an error naming the profile and, where one is at fault, the field, and every
  retrieval route answers 503 until the config is fixed and the service restarted.
- A citation audit with four modes (`generation.audit_mode`; per call `audit_mode`; `rag query
  --audit-mode`): `off`; `deterministic` (free checks: out-of-range markers, an answer with no in-range
  citation that contains neither of the two fixed abstention sentences, and per citation the share of the citing sentence's
  content words found in the cited source); `gated` (the LLM audit runs only on a flagged answer that
  has an in-range citation); `full` (the LLM audit on every cited answer). The result is a new `audit`
  object; `verification` and `citations[].supported` come only from the LLM pass. `generation.audit_mode`
  ships as `null`, which follows the legacy `generation.verify_citations` (`true` means `full`, `false`
  means `off`). A mode other than `full` next to `verify_citations: true`, an unknown mode, or a bare
  `off` (YAML reads it as a boolean: write `"off"`) fails the query service's startup with a message
  naming the fix. `generation.audit.min_coverage` (0.5) is a filter for which answers get the LLM
  audit, not a guarantee. `generation.audit.timeout_s` (45) limits each attempt of the audit's LLM call;
  the client's own retries come on top.
  - Chosen offline on the judged run `20261014-032420-a260f5b` (603 answers), 2026-11-16: with each
    citation re-pointed to another source of the same question (targets from the same file excluded),
    0.5 flags 81.7% of the re-pointed citations (0.3: 58.1%); on the real answers `gated` escalates
    31.7% of them to the LLM audit, and the one known bad citation is flagged; the checks cost
    1.7 ms per answer at the median.
- `retrieval.rerank_pool`, a preset's own `rerank_pool` and the per-call `rerank_pool`: the reranker
  scores only the first N fused candidates, never fewer than the call's `top_k` and counted in each
  decompose branch (0 = all). A call's value (or its profile's) wins, then the preset's, then
  `retrieval.rerank_pool`. The echo adds `rerank_pool` (the cap applied) and `reranked` (pairs scored,
  one count per branch) beside `candidates`.
- An optional ONNX backend for the cross-encoder (`retrieval.cross_encoder_backend: onnx`,
  `retrieval.cross_encoder_onnx_file`), run on CPU by the onnxruntime already installed: with `onnx`, a
  `retrieval.cross_encoder_device` other than `auto` or `cpu` fails the query service's startup, and the
  console refuses it at Save. The file comes from the model's own Hugging Face repository on first use;
  the default, `onnx/model_quint8_avx2.onnx`, is an 8-bit quantized export whose scores are close to
  torch's but not identical (`onnx/model.onnx` is the unquantized one). Only for cross-encoders that
  declare an Identity activation (ms-marco MiniLM does): another model is refused when it first loads,
  so every `cross_encoder` search then fails, and the console's reranker setups switch the backend back
  to torch. The retrieval echo's new `reranker_backend` (`torch` or `onnx`; null when the call's rerank
  mode is not `cross_encoder`) says which backend scored a call.
- `retrieval.warm_on_boot` (off by default): when `:8051` starts, load the in-process cross-encoder and
  make one embedding call, so the first request is not the slow one. `GET /health` reports
  `warm_error` when that warm-up fails; the service stays ready.
- A stdlib-only Python client, `src/sdk/noetrix.py`. `Noetrix(...)` has a method for these read
  routes: `health`, `schema`, `stats`, `search`, `query`, `evidence_pack`, `graph_expand`,
  `get_chunk`, `outline`, `outline_source` and, on the console, `documents` and `vault_search`. Any
  other op, such as `POST /answer`, `POST /compare` or `GET /history`, goes through `call(op, ...)`,
  written as `GET /schema` writes it; a failure raises `NoetrixError`. No method targets a mutating
  route, but `call` sends whatever op it is given: the client is a convenience, not a guard.
- `noetrix_codemode`, an MCP tool that runs a short Python script in a contained child process. The
  script's `nx` client reaches only the read-tier routes listed in `mcp.codemode.allow` (the shipped
  list leaves out the routes that generate: `/query`, `/answer`, `/compare`), with HyDE and query
  decomposition forced off. Off by default (`mcp.codemode.enabled`), Windows only, and listed only when
  `RAG_API_TOKEN` is set for the MCP server and both services demand it; limits on time, memory, calls,
  output, script size and scratch disk use. "codemode contains a buggy script; it is not a boundary
  against a hostile one."
  - Overheads only, measured offline on 2026-11-16 (Intel i5-8400, the test suite's in-process
    services, other processes using 28 to 45% of the CPU, sampled right after the run): starting the
    child and running a one-line script took 156 ms at the median (range 146 to 176 ms, 15 runs); a script
    that overran a 2 s limit was stopped and answered 16 ms after it at the median (range 1 to 24 ms, 5 runs);
    the tool adds 2,855 bytes to the `tools/list` reply. No token, context-size or wall-time comparison
    with `noetrix_search` was made.
- The console's Settings tab edits the new keys (the rerank pool, the reranker backend and its ONNX
  file, the citation audit's mode, minimum coverage and time limit), and refuses at Save a value the
  query service would refuse at its next start, in the startup check's own words. The Settings writer
  edits only keys already in `config.yaml`: on a config from before 0.33, copy these keys from
  `config.example.yaml` first, or a save of one of them is refused ("no such key").
- Bench: `bench run --interleave` runs every arm on a question before the next question (seeded order
  per question), the report adds paired latency ratios with bootstrap intervals, and an arm can carry
  a `reranker:` block (`max_length`, `backend`, `onnx_file`). New arms `rp-40`, `rp-20`, `rp-12`,
  `ml-256`, `rp20-ml256`, `onnx-q8`, `p-fast`.
- From the decision-rerank spike: the bench arms `rr-nanojev-http` and `rr-kev4b-http`, which rerank
  the full pool with `rerank: http`; to run them, point `retrieval.rerank_http` (`base_url`, `model`
  and a longer `timeout`) at a server that answers `/v1/rerank` for those decision models, in a local,
  uncommitted `config.yaml`. The pre-registered spike they served found neither model better than the
  shipped reranker, and nothing in the default pipeline changed.
- From the review fixes after 0.32.1: `/query` and `/answer` return `verification` and `citations[].supported`;
  `requirements-dev.txt`; a test workflow for the public repository.

### Changed
- `retrieval.rerank_pool` defaults to 40: in a search, only the first 40 fused candidates reach the
  reranker (never fewer than the call's `top_k`; counted in each decompose branch), in every rerank
  mode and in every preset that sets no pool of its own, which no shipped preset does
  (`rerank_pool: 0` keeps the 0.32 behaviour). Graph mode's own reranks (the query seeding of
  `/graph/expand` and of a graph-on `/evidence_pack`, and that pack's union rerank of search hits and
  walked chunks) are not capped, and `reranked` does not count them; the search inside a graph-on pack
  is capped as usual. The fused order now decides which candidates reach the reranker, so settings
  that shape that order (lane weights, the metadata boost, and the scope lanes, which also add
  candidates of their own) can change results: a candidate only a zero-weighted lane found ranks last
  and is cut first, where in 0.32 it still reached the reranker. Selected for the
  in-process MiniLM cross-encoder on the dev split by a pre-registered non-inferiority rule, not
  confirmed on the sealed test split; the other rerank modes were not measured.
  - Run `20261116-062711-85f5a22`, 2026-11-16, Intel i5-8400 (6 cores), one interleaved run,
    cache-warm, with about a third of the CPU used by other processes: nDCG@10 +0.0009 (95% CI -0.0137
    to +0.0116, 179 answerable dev questions); on the 40 code-intent questions (those where the
    baseline ran a code lane), total latency paired ratio median 0.46 (0.43 to 0.48); over all 201
    questions, paired ratio median 0.95 (0.90 to 0.98) and total p95 7.5 s -> 3.9 s. Identical rankings
    wherever 40 or fewer candidates exist (130 of 201 questions). The shipped configuration reproduces
    that arm's top 10 on all 201 dev questions (run `20261116-113918-92e12cd`). The caps were tested in
    a fixed sequence (40, then 20), which keeps the error rate at the per-test level inside that
    family; across the cap family, the 256-token arm and the combined arm it is not controlled.
  - Not shown non-inferior on dev, so unchanged: a pool of 20 (nDCG@10 -0.0131, -0.0387 to +0.0092) and
    a 256-token cross-encoder input (-0.0577, -0.0895 to -0.0286).
  - Reported only, never candidate defaults (same run and label): the ONNX backend with its default
    quantized file kept quality (-0.0005, -0.0092 to +0.0079) but was slower than torch on this machine
    (paired total-latency ratio median 1.48, 1.45 to 1.54), so it would not have passed the rule; it
    stays opt-in. The `fast` profile: nDCG@10 -0.0524 (-0.0925 to -0.0135), paired total ratio median
    0.10 (p50 2.7 s -> 0.27 s; a warm, contended run flatters an arm with no rerank stage most).
- BM25 lanes (the bm25s backend) pick their top results with numpy instead of sorting every row in
  Python: identical results on all 201 dev questions in the main sparse lane (with and without the
  generated-row drop) and the code lane; the median time to pick the
  top results from one query's scores fell 116 -> 16 ms (main lane) and 219 -> 17 ms (code lane),
  measured in-process on 2026-11-16, i5-8400. BM25 scoring itself is unchanged.
- A config without `generation.verify_citations` no longer runs the LLM citation pass (the default is
  now off); `verify_citations: true` still means the `full` audit.
- `/compare` query rows keep `verification`, `audit` and `citations[].supported`, as `/query` does (in
  0.32 the rows dropped the verification result, and each citation carried only `n` and `label`).
- The docs describe the citation audit as opt-in (one LLM call over the answer and all its sources)
  and the reranker as ms-marco MiniLM with an optional plain-text instruction, the agent guidance pairs
  widening the candidate pools with lifting the rerank pool cap, and README and the docs index name the
  license: the GNU Affero General Public License.
- From the review fixes after 0.32.1: a mistyped `retrieval.rerank_mode` fails the query service's startup instead of turning
  reranking off (`"off"` still means none); `starlette` is pinned at the tested version; the bench
  report reads a zero-width paired interval away from zero (one question, or every paired difference
  identical) as "indeterminate" instead of a real step, while an interval that spans zero still reads
  "no", and `docs/evaluation.md` states the same rule.

### Fixed
- When the citation audit runs (any mode but `off`; the shipped config runs none), an out-of-range
  citation marker is listed in `audit.dropped_markers` (and `audit.reasons` includes `out_of_range`)
  instead of vanishing;
  it still never becomes a `citations` entry.
- A reasoning (`<think>`) block in the verdict reply no longer breaks the audit parse, and a failed
  audit pass is visible in the response (`audit.error`) while the answer survives.
- A verdict the model quotes (`"supported": "false"`) no longer reads as supported.
- The comment on `generation.verify_citations` said the wrong thing.
- The console's config writer escapes backslashes, so a Windows path saved from the Settings tab reads
  back unchanged; it quotes YAML's boolean words (on, off, yes, no, in any case) in string settings, so
  they no longer read back as booleans; and it refuses a value YAML cannot read back instead of writing
  it.
- From the review fixes after 0.32.1: a citation verdict the model numbers as a string (`"citation": "1"` instead of `1`) is no
  longer lost; before, that citation's `supported` stayed null.
- From the review fixes after 0.32.1: the tests run under pytest 9.2 (fixtures no longer patch `app.state`).

## [0.32.1] - 2026-11-01

### Fixed
- A vault switch works again in a Docker install from the public or cold
  archive. Since 0.31.0 the generated `config.docker.yaml` carried two
  `code:` sections (the example's short one and the generator's full one).
  The server read the last and ran normally, but the console's config writer
  refuses a key that matches two lines, so every switch stopped with
  `code.output_file: found 2 matches` before writing anything. The full
  section now replaces the short one, and the generator fails the build on
  any repeated top-level section. The personal (mac) archive was not
  affected: its config comes from the live one.

## [0.32.0] - 2026-11-01

### Added
- Settings has a Fetch engines panel: crawl4ai, scrapling, crawlee,
  playwright, patchright and markitdown, each with its installed version,
  its `requirements.txt` pin and the latest release. Check asks PyPI and runs
  a dry run of the upgrade that lists every package it would change; Update
  queues an `engine_update` job that upgrades only that package
  (`uv pip install --upgrade-package`, or pip) and installs its browser. In a
  container the panel says an update lasts only until the image is rebuilt.
  `GET /api/fetch-engines` and `POST /api/fetch-engines/{name}/check` serve it.

### Changed
- The embedding settings are one Embedding panel whose model and collection
  move together. Choosing a model (by name, or in the provider or model field)
  switches the collection to one this vault built with it; choosing a
  collection another model built switches the model to it. Fields the
  provider ignores are greyed out, and a verdict line says whether `:8051`
  will start (match, mismatch, or no fingerprint); Save warns accordingly.
  `GET /api/settings` adds `embed_collections`.
- A vault switch settles the target vault on one inbox. A stored inbox whose
  folder holds the vault's own material is kept; a nested path whose top
  folder holds nothing but that inbox (another vault's path, created there)
  has its contents moved into the vault's own `Inbox` and its folders
  removed, and a file clash stops the switch rather than overwrite. A tree
  root that does not exist in the target vault goes back to the vault root.
- The Appearance card scrolls as one region, the Query tab's Answer /
  Compare / Graph switch is a centred segmented control, and the retrieval
  lane toggles are compact, so the Query cards no longer stretch.

### Fixed
- The console could freeze for good: the Ledger's overview rendered recent
  jobs while holding the job lock, and a running job's view takes that lock
  again. The first refresh during any job hung, and every later Jobs list,
  overview and job log waited behind it.
- Fetching a page as PDF waited for the network to go idle, which a page with
  constant background traffic never does, so such pages always failed after
  90 s. It now waits for the page to load, gives late requests 15 s, and
  prints either way.

## [0.31.0] - 2026-10-31

### Added
- Settings picks the embedding model by name. A select before the embedding
  fields lists every known local model and every `embedding.providers` entry,
  each marked when a finished collection in the active vault was built with it
  (read off the fingerprint sidecars). Choosing one fills the provider, model
  and both prefixes. If a matching collection exists, a button points
  `paths.collection_name` at it, so the swap needs no re-embed; if none does,
  the hint gives the re-embed command, since `:8051` refuses vectors from
  another embedder. `embedding.provider` and both prefixes are now editable
  settings (a prefix keeps its trailing space), and `GET /api/settings`
  returns the list as `embedders`.
- The Query tab has Answer, Compare and Graph sub-tabs under the shared
  presets and question box, in place of two fold-out panels. The knobs show
  on Answer and Compare, because the comparison branches start from them;
  Graph keeps its own controls and its tab follows the `graph_rag` switch.
  The chosen sub-tab is remembered.
- The console remembers the open tab across reloads (and in the address bar,
  so a link opens that tab), and the header names the active vault.
- The Ledger's chunk-file list scrolls under a pinned header with a Modified
  column, and sorts newest first, oldest first or by chunk count (remembered).
  `GET /api/overview` adds `jsonl_mtime`. Every other list that grows with use
  (jobs, documents, inbox, converted files, vaults, providers, rerankers,
  experimental features, the theme shelves and the theme designer's tokens)
  scrolls inside its card instead of stretching the page.

### Changed
- Each vault keeps its own files and embedder. Besides the index paths, the
  vault switcher now carries every lane's `output_file`, the PDF and notebook
  figure folders, `canvas.backup_dir`, `knowledge_map.staging_dir`,
  `ocr_studio.upload_dir` and the embedder (`embedding.provider`,
  `local_model`, both prefixes, `dimensions`, `graph.embedding_provider`). A
  new vault gets its files under `data/vaults/<name>/`, its own `Inbox`, and
  the current embedder until it is changed in Settings. A vault registered
  before this release is filled in from its own data folder, with the
  embedder its collection's fingerprint names. List-valued settings (skip
  roots, `provenance.generated_paths`, the taxonomy) stay shared.
- Query history is kept per vault (the existing history moves to the active
  vault once), and jobs record the vault they ran against: the Jobs tab shows
  the active vault's, with an "all vaults" switch.

### Fixed
- After a vault switch, a pdf, notebook, code or canvas ingest run with no
  output file wrote the lane file every vault shared, so its chunks reached
  another vault's corpus.
- A new vault was given the previous vault's inbox folder.
- A vault switch turned a `null` setting into an empty string.

## [0.30.0] - 2026-10-30

### Added
- Generated content (maps and summaries an LLM wrote, agent-instruction files,
  anything under `provenance.generated_paths`) no longer grounds an answer.
  `retrieval.generated_mode` decides what it does, and the shipped default is
  `drop`: generated chunks are kept out of every evidence path, so a citation
  is always authored or source text. `off` lets them compete as evidence and is
  config only; a per-call `"off"` is a `422`. Every returned source carries its
  `provenance`, `/answer` refuses generated ids with a `400`, and `/health` and
  `/schema` report the mode. In the console's graph fork, generated map nodes
  show disabled and unticked.
- `main.py stamp-provenance (--dry-run | --yes)` stamps the rows already stored
  with the same rule (metadata only, no re-embed, a `.bak` of each JSONL), and
  every ingest lane now stamps new rows. Under `drop` or `route` the query
  service refuses to start while generated rows are unstamped: `/health` is
  `failed` and names the fix, so run the stamp once on an existing store.
- Route mode, opt in with `generated_mode: route` in the config or `"route"` on
  a call to `/search`, `/query`, `/compare` and `/evidence_pack`. It keeps
  generated chunks out of the evidence as `drop` does, and lets them find the
  primary pages they cite: those pages are ranked and cited, and a source a map
  brought in carries `found_via`. It reads a pointer sidecar built by
  `main.py route-pointers` or the `route_pointers` job
  (`retrieval.route.pointers_file`), and its caps are `retrieval.route.router_k`,
  `per_target`, `max_targets` and `max_new`. `/health` and `/schema` report
  route coverage, the `/answer` `400` carries `routes_to`, and `/graph/expand`
  returns `routed_ids`. Route needs `retrieval.sparse_backend: bm25s`, and a
  call it cannot serve is a `409`. The example config and the archives stay on
  `drop`; route is available, not the default.
- `GET /outline` lists the primary sources by domain and course, with file
  type, chunk count and page count, and the generated maps apart.
  `GET /outline/{source}` gives one source's chapters with page ranges, or one
  map's concepts with the primary pages each cites. The MCP server gains
  `noetrix_outline` for it, so an agent that does not know the vault can look
  before it searches.
- `source_file` and `pages: [first, last]` on `/search`, `/query`, `/compare`
  and `/evidence_pack` restrict every lane to one file's primary chunks, or to
  a page range of it. The echo's `file_filter` says whether anything matched.
  They are refused with `graph: true` and need `sparse_backend: bm25s`.
- A graph engine for multi-hop questions, all off by default (the `graph.*`
  switches, `canvas.footer_subpath`, `provenance.label_generated` and
  `provenance.generated_only_confidence`). A canvas file node or a `Source:`
  line can resolve to the note section or PDF page it cites (`graph.bridges`),
  a walk can hop between canvases (`graph.cross_canvas`) and follow outgoing
  wikilinks (`graph.wikilinks`), and it can be limited by `graph.edge_types`
  and `graph.direction`. Every node reached carries the labelled path from its
  seed. `POST /evidence_pack` takes several sub-questions and returns evidence
  with provenance, coverage, gaps and the walk paths, and the MCP server gains
  `noetrix_evidence_pack` and `noetrix_graph_expand`.
- `SKILL_NAVIGATOR.md`, a new agent skill that turns a question into the right
  calls: an intent table with graph-on and graph-off rows, how to read an
  evidence pack, and an answer contract with claim-level citations, a
  confidence rubric and "not in the vault" decided from the items returned.
- Index hygiene tools for reorganising a vault. `main.py relocate --map
  rename_map.jsonl [--dry-run|--verify]` moves indexed files across every
  JSONL, sidecar and collection without re-embedding, after checking for
  blockers first. `recalibrate_courses.py` re-derives course labels and leaves
  hand retags alone. `canvas_refresh.py` refreshes the metadata of indexed
  canvas chunks, plan first. `parser.skip_roots` keeps whole top-level folders
  (agent workspaces, for one) out of every lane unless a run scopes them back
  in with `--include-path`.
- `rag map <pdf> --chapter ...` (or `--pages a-b`) turns a PDF chapter or page
  range into a generated Obsidian canvas and a typed graph (`map.json`) in
  which every node and edge carries verbatim quotes, located on real PDF pages
  and checked by a pinned verifier. It writes to a staging folder outside the
  vault and never ingests; a `map` job kind and a `knowledge_map:` config
  section go with it, and `--export-prompts` / `--import-extract` let another
  agent do the extract step. See `docs/knowledge-maps.md`.
- The bench gains arms for the generated modes (`GM-off`, `GM-drop`,
  `GM-route`) and for the graph engine (`--configs graph`), a per-hop recall
  report, and `hop` and `strategy` fields on gold records. `bench validate`
  refuses gold that names a generated source.

### Changed
- Generated chunks are no longer evidence by default (see `generated_mode`
  above). The dense lanes drop them by over-fetching and checking the stored
  `provenance` key rather than by a Chroma `$ne` filter, which slowed the main
  dense lane from milliseconds to hundreds of milliseconds.
- One lane guard, shared by the console, `main.py` and the loaders, refuses a
  scoped md run that would write its lane's canonical file, any run that would
  write another lane's file or a sidecar, and the Windows spellings of those
  paths. `parser.skip_dirs`, which did nothing before, is now pruned by every
  lane.
- Delete reaches every collection, the HyPE sidecar and the parents file, keeps
  a `.bak` of every JSONL it rewrites, and is refused while a re-embed target
  is building. `POST /api/documents/delete` also returns `eval_gold`, the ids
  of the eval questions whose gold names a deleted source; it warns and never
  refuses, and the Documents tab shows it. A sets file that cannot be loaded
  now fails the delete with a `500` before anything is removed.
- Appending to an index refuses rows a replace would remove (stale ids of a
  re-ingested source, or a page whose text changed) and prints the
  delete-then-append recipe that keeps the incoming rows.
- Web imports and md and PDF ingest stamp `provenance`. The parser reads an
  `AI Engineering` course and `Data Science (Books)`, prefers exact folder
  names to abbreviations, accepts frontmatter tags as a scalar, a list or
  `#`-prefixed values, and no longer reads CSS hex colours as tags.
- The archives leave out the working question sets (`eval/graph_sets`,
  `eval/route_sets`) and `eval/test_ledger.jsonl`; git is where the ledger is
  versioned.

### Fixed
- A Windows-only store corruption: chromadb sizes its pool of loaded indexes
  from the C runtime's open-file limit, so a store with only a few
  collections could evict an index, and a small one then failed with "Nothing
  found on disk" while a large one came back without its newest rows. The
  Chroma client now raises that limit before it starts, and raises an error if
  it cannot.
- Console retag updated only the active collection and left the others, and
  the graph twin, on the old metadata until a later rebuild. It now updates
  every chunk collection (the active one last), keeps a `.retag-*.bak` of each
  JSONL, and answers `409` while a collection is building. The response keeps
  its keys and gains `chroma_updated_by_collection`.
- The vault registry is saved whole or not at all, so a crash, a kill or a full
  disk mid-save no longer leaves a truncated file.
- Graph walks were slow on PDF page bridges because the page range was sent to
  Chroma, which compared the pages of every PDF chunk in the store. The page is
  now tested in Python after a lookup by file alone: a walk that took about a
  minute takes a couple of seconds with the same output, and a graph-on
  evidence pack now fits the MCP bridge's timeouts.

## [0.29.1] - 2026-10-19

### Fixed
- `GET /api/vaults` answered 500 on a fresh checkout, before `data/` existed:
  saving the vault registry now creates its folder.
- The console no longer overwrites a vault registry it cannot read. Only a
  missing file means "no vaults yet"; an unreadable one is an error, where it
  used to be read as empty and saved back over every other vault.
- The lane guards refuse other spellings of a chunk file that Windows opens as
  the same file: a case variant (`CHUNKS.JSONL`), a trailing dot
  (`chunks.jsonl.`), an alternate data stream (`chunks.jsonl::$DATA`) and an
  empty path segment (`data//x`, which resolves to the drive root). `Data/`
  is anchored to the data folder like `data/`.

### Changed
- The FreeLLMAPI proxy needs its own key (`FREELLMAPI_API_KEY`, from the Keys
  page of its dashboard) for chat. Without it the query API still starts and
  searches, but every generated answer fails with 401; the example config,
  `.env` templates and setup guides now say so.

## [0.29.0] - 2026-10-19

### Added
- An MCP server (`mcp_server.py`, `rag mcp`) over stdio, or streamable HTTP on
  :8053 bound to loopback, which the container starts. Its tools are built
  from both services' OpenAPI and permission maps, a risky call asks the user
  first, and a call retries a service that is not up yet.
- A request guard on both services: Host and Origin checks, and an optional
  bearer token (`RAG_API_TOKEN`) that the console asks for on a 401.
- Permission tiers (read, mutating, destructive) for every route of both
  services, in `/schema` and `/api/schema`.
- An engines map: `GET /api/engines` shows the backend of each component, and
  `POST /api/engines/set` switches one through the Settings writer where that
  can be done reliably.
- Graph tab label suggestions built from the canvas as it is open, unsaved
  edits included: both nodes (long ones summarised first), the arrow's
  direction, the canvas title, the groups and the other edges at each node,
  on a backend and model picked per request (`canvas.augment.provider`,
  `canvas.augment.model`). The reply carries the label, its relation read
  along the arrow, tags, alternatives, confidence, the reason and the routed
  model; nothing is written until Save. `GET /api/canvas/suggest_options`
  lists the choices.
- `providers.<name>.vision: true` marks a backend whose model reads images;
  suggestions send image nodes only to such a backend.
- `#tags` in edge labels; with `canvas.label_tags: true` they become tags of
  both nodes' chunks the next time that canvas is ingested.
- Removing a canvas from the index from the Graph tab. The vault file stays.
- A graph-mode seed embedder (`graph.embedding_provider`): graph mode seeds
  from a canvas-only collection, `<collection>__graph`, built by
  `main.py graph-embed` or the `graph_embed` job. `GET /api/canvas/embedder`
  says whether it is ready.
- Taking a file out of the OCR queue: `POST /api/ocrstudio/remove` moves an
  import or an inbox document into the vault's `.trash`, and moving it back
  restores it with its OCR Studio work.
- A release-notes page on the docs site, rendered from this file.

### Changed
- HyDE is off by default and in every preset (`retrieval.use_hyde: false`):
  two drafting models measured no gain on the dev split. `"hyde": true` on a
  call still turns it on.
- The cold archive no longer carries the question sets (`eval/sets`,
  `eval/smoke`); only the with-data archive does.
- One design system across the console's tabs and themes: themed dialogs for
  every confirmation and prompt, an icon set in place of emoji, a kicker
  heading on every panel, flat fills, one focus ring, and a theme designer with
  a row per token, radii included, that starts from the theme in use.
- The example config's `synthesis` preset turns on parent and neighbour
  context, as the live config and the docs describe.

### Fixed
- Suggest label failed with a 502 on a model that reasons before answering:
  the reply had too little room, a greedy match took the wrong braces, and the
  console dropped the reply. The cap is now `canvas.augment.max_tokens`, the
  parser takes the last JSON answer, and an error carries the stage that
  failed and the model's raw reply.
- The Ingest tab's × on a staged conversion could permanently delete a
  same-named inbox original. `POST /api/inbox/delete` takes `folder` and
  refuses a name both folders hold without it, it is tiered destructive, and
  that × asks first.

### Removed
- The legacy golden-set eval: `main.py eval`, its runner, metrics, golden set
  and judge prompt, the console's `eval` job kind, and the `eval.judge` and
  `eval.ngram_n` settings. The bench (`main.py bench`) is the evaluation.

## [0.28.0] - 2026-10-15

### Added
- OCR tab imports: upload one or many PDFs or images, keep a working page set
  typed as a range (pages keep their real numbers, so citations stay right),
  see a modified/untouched badge per imported document, and export the
  corrected markdown with page markers and figures as one zip.
- An optional tantivy backend for the BM25 lanes (`retrieval.sparse_backend`,
  default `bm25s`) and the `build_tantivy` job that builds its index. On the
  dev split it changes no metric and makes the sparse lane much faster.
- Install from an archive on any OS: `start.sh` / `start.ps1` check Docker,
  fill `.env`, start the stack, wait until it is ready and install both agent
  skills; `smoke.py` boots an archive end to end; each archive carries
  `BUILD_INFO.txt` and a `.sha256`.

### Changed
- Every archive stages the app from the repo by one allowlist (the personal
  archive no longer ships a hand-kept copy) and carries the agent skills,
  `VERSION` and `CHANGELOG.md`; a root script left off the list fails the tests.
- The agent skills are OS-neutral: `curl` instead of `curl.exe`, and a start
  section per install (archive launcher, Windows launcher, plain uvicorn).
- Inside the container the servers listen on the published port numbers, so a
  remapped port keeps the console's Query tab on its own API; a Windows home
  mounts through `RAG_CONTAINER_HOME`.

## [0.27.0] - 2026-10-14

### Added
- Versions and release notes: `VERSION`, this changelog, a version chip in the
  console header that opens the release notes and shows what each part of the
  install runs against this checkout (console, query API, installed skills,
  packaged bundle), `GET /api/releases`, and `version`/`commit` on `/health`.
- Agent controls: a job record carries `elapsed_s`, `queue_position`, the
  current phase's `progress` read from its log, and an ETA from past runs of
  the same kind; `/api/jobs/{id}/log` takes `tail` and `wait` (a long poll);
  `/stats` reports p50/p95 latency per endpoint and per stage.
- The OCR Studio tab (per-region OCR, clean-up, page store, ingest) and the
  Graph tab (open, edit and save one `.canvas`, then re-index it).
- The container stack versioned in the repo: `deploy/docker`, `deploy/package`,
  Kubernetes manifests, and a CI image build.
- Coverage-aware retrieval switches (a per-file cap, query decomposition) and
  a judged answer tier for the bench, with an LLM pinned by a replay store.
- EmbeddingGemma 2 on a GPU sidecar with a resumable re-embed into a new
  collection.
- Bench ablations for routing and HyDE; the Laya step-0 teacher check served
  over http.

### Changed
- The question sets were reviewed by their owner, 61 hand-written questions
  added, and the 400 verified questions split into dev and a sealed test half.
- Routing is two switches; the scope lanes and the metadata boost ship OFF, on
  the dev evidence.
- The Info tab was rebuilt around the current pipelines.

### Fixed
- Lane counts, a dangling-citation case and wording found in the Atlas
  read-through; the bench's routing factor opens the scope lanes again.

## [0.26.0] - 2026-10-07

### Added
- A component-level eval bench: gold sources with locators, per-source recall,
  configurations generated from six factors, paired bootstrap confidence
  intervals, per-stage timings, `bench validate`, and immutable run records.
- The eval review API and the console's Eval tab; a seeded, stratified sampler
  and `bench draft`, a resumable drafter of validated questions.
- A relevance gate that lets weak evidence abstain; the experimental Laya
  scorer and `laya` rerank mode behind a flag, with a Kaggle fine-tune notebook.
- An embedder provider registry, and a record of which embedder built each
  collection, so a mismatch is refused instead of served.
- A HyDE draft cache on disk, so repeated searches retrieve identically.

### Changed
- Graph mode is gated as an experimental feature; generation goes through
  FreeLLMAPI.

### Fixed
- `delete_doc.py --confirm` deleted only half; it is now preview-only.
- Ingest refuses an output that is another lane's chunk file.

## [0.25.0] - 2026-10-04

### Added
- An experimental-features registry with a Settings panel; graph querying is
  experimental and off by default.
- Console job records: every job's argv and config are persisted beside its
  log, and `/api/jobs/provenance` reports which chunk files have a recorded
  command.

### Fixed
- Five loaders judged files by their absolute path, so a vault under a `.git`
  ancestor found nothing; they now judge vault-relative paths.
- The console served stale HTML; it now sends `Cache-Control`.

## [0.24.0] - 2026-09-17

### Added
- Graph RAG mode (`/graph/expand`, `/answer`) with a human-in-the-loop fork,
  and its console panel.
- Per-lane fusion weights; canvas chunk size and node depth as ingestion knobs;
  a Graph section in the Ingest tab.

### Fixed
- Answers written with `**CONFIDENCE:**` or fullwidth citation brackets parsed
  as UNKNOWN or as uncited; the API and the eval now share one parser.

## [0.23.0] - 2026-09-16

### Added
- The canvas lane: Obsidian canvases ingested with their edges, flattened at
  ingest time, with a command, a config block, a job kind and a console entry.

## [0.22.0] - 2026-07-29

### Added
- A per-request choice of PaddleOCR engine (`ocr` or `vl`) in the OCR sidecar,
  which also names the engine it runs.

## [0.21.0] - 2026-07-29

### Added
- A GPU PaddleOCR sidecar; the sidecar became a repo-owned component.

## [0.20.0] - 2026-07-29

### Fixed
- The rerank criterion was dropped by `/search` and retrieve-only `/query`; it
  is forwarded from every retrieval endpoint.
- The public archive shipped the app folder unsanitized; it is now staged from
  the sanitized checkout.

## [0.19.0] - 2026-07-27

### Added
- Rerank instructions, `/compare/options`, a project site, and the API and
  agent guides.

### Changed
- The product was renamed to Noetrix.

## [0.18.0] - 2026-07-23

### Added
- Query comparison trees; hardened agent APIs and release contracts.

### Fixed
- A second vault works end to end; the Settings panels are wired up; the Vault
  tree is no longer empty for a root-level setting.

## [0.17.0] - 2026-07-22

### Added
- A tiered eval suite, an LLM provider registry and a 100-question golden set.
- A swappable cross-encoder reranker, including an out-of-process http mode.
- An OCR page scanner (which PDF pages need OCR) and a VLM-OCR preset registry.

### Changed
- The console runs cross-platform; the taxonomy is configurable.

## [0.16.0] - 2026-07-21

### Added
- Per-file ingest settings, a fetch-to-PDF lane, a vault switcher, `/history`,
  destination folders, notebook and script routing, and per-file domain and
  tags for every kind of file.

## [0.15.0] - 2026-07-20

### Added
- A Settings tab that edits `config.yaml`, more themes, a description mode,
  one-click and automatic restarts of the query API, a dense/sparse health
  verdict and a query history.

### Changed
- The runtime moved to its own venv and data drive.

## [0.14.0] - 2026-07-06

### Added
- A rewritten README and the MkDocs documentation site.

### Changed
- The repository was cleaned up and a sanitized GitHub snapshot published; the
  Mac bundle was refreshed.

## [0.13.0] - 2026-07-05

Everything from the first commit up to here, in one entry.

### Added
- Hybrid retrieval: dense and BM25 lanes fused with reciprocal rank fusion and
  reranked by a cross-encoder, with code-intent and scope routing, presets and
  per-query knobs.
- Cited answers with a confidence line; `/search` for retrieval without an LLM.
- The management console (Corpus Ledger) with a job queue, the inbox lane,
  small-to-big retrieval, a tag lane, the HyPE lane, the Vault tab, the Info
  tab and its diagrams, and `/api/schema` with the rag-ops skill.
- PDF page ranges, raw code ingestion, chunking-method selection, a VLM OCR
  engine, the Omnisearch lane, a pytest suite and an exam-grounded eval.
