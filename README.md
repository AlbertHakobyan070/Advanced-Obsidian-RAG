# Noetrix

**Grounded, cited question-answering over your own documents.** Point it at a
folder: a notes vault, a research library, a docs tree, a pile of scanned PDFs.
Ask questions in plain language and answers are assembled *only* from
what you indexed, with inline `[n]` citations and a per-answer confidence line.
When your corpus is silent on something, it says so instead of inventing.

<p>
<img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
<img alt="FastAPI" src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white">
<img alt="ChromaDB" src="https://img.shields.io/badge/Vectors-ChromaDB-FF6C37">
<img alt="bm25s" src="https://img.shields.io/badge/Sparse-bm25s-4B8BBE">
<img alt="Docker" src="https://img.shields.io/badge/Deploy-Docker%20Compose-2496ED?logo=docker&logoColor=white">
<img alt="Local first" src="https://img.shields.io/badge/Runs-Free%20%2F%20Local-2ea44f">
</p>

> **Runs on free / local infrastructure.** CPU embeddings, on-disk vector and
> sparse indexes, no managed service. By default generation is the only part
> that calls out to an endpoint, and it is one config line: any OpenAI- or
> Anthropic-compatible endpoint — a cloud API, a free-tier proxy, or a model
> server on your own machine. **Retrieval works with no LLM at all.**

## See it run

[![Noetrix demo: an answer streams in with inline citations, then the evidence behind citation 1 opens on its PDF page](docs/assets/demo/noetrix-demo-preview.webp)](https://github.com/AlbertHakobyan070/Advanced-Obsidian-RAG/releases/download/v0.35.1/noetrix-demo.mp4)

**[Watch the full demo (MP4, with sound)](https://github.com/AlbertHakobyan070/Advanced-Obsidian-RAG/releases/download/v0.35.1/noetrix-demo.mp4).**
One topic end to end, recorded live from the console and the query API on a demo
vault: web articles fetched as Markdown and as a printed PDF, previewed, read by
OCR, ingested, then asked about. The answer is cited and the evidence opened.
After that the question runs in the comparison tree, and one question the corpus
cannot answer gets an honest "not in the corpus". Every answer, citation and
count on screen is a real run.

---

## Who this is for

You have documents that a general chatbot cannot help you with, because it has
never seen them: internal handbooks, research notes, meeting minutes, a
textbook library, product specs, legal files, lab notebooks, a decade of
personal notes. You want answers that cite the paragraph they came from, so you
can check them.

This is a full retrieval pipeline, not a wrapper around an embedding call:
hybrid retrieval, query expansion, intent-aware scope routing, a dedicated code
lane, cross-encoder reranking (ms-marco MiniLM by default, with an optional
plain-text ranking instruction), grounded generation with an opt-in citation
audit (free deterministic checks, and one LLM call over the answer and all its
sources), a management console, an agent-facing HTTP API, and a reproducible
evaluation suite.

It reads Markdown, PDFs (including scanned ones, via OCR), Jupyter/R notebooks,
source code in most languages, and Office documents. Wikilinks and YAML
frontmatter are understood natively, so a Markdown knowledge base drops straight
in, but nothing is required beyond a directory of files.

## How a query flows

```mermaid
flowchart TD
    Q["Question"] --> R{Intent routing}
    R -->|prose, HyDE off| HY["Hybrid retrieval"]
    R -.->|prose, HyDE on| H["Optional HyDE query expansion<br/>(LLM drafts a hypothetical answer to embed)"]
    R -->|code intent| C0["Skip HyDE · widen pool · open code lane"]
    H -.-> HY
    C0 --> HY
    HY --> D["Dense · ChromaDB<br/>bge embeddings"]
    HY --> S["Sparse · bm25s"]
    HY -.-> SL["Scope lanes<br/>domain / path / file-type filters"]
    HY --> CL["Code lane<br/>.ipynb / .py / .R / .sql / …"]
    D --> RRF["Reciprocal Rank Fusion (k=60)<br/>+ optional metadata boosts"]
    S --> RRF
    SL -.-> RRF
    CL --> RRF
    RRF --> RR["Rerank policy<br/>cross-encoder / HTTP / lexical / none<br/>(experimental: Laya)"]
    RR --> GT["Optional relevance gate<br/>drops weak chunks · abstains if none pass"]
    GT --> EX["Optional small-to-big<br/>context expansion"]
    EX --> G["Grounded generation<br/>answer + [n] citations + confidence"]
    G --> V["Optional second-pass<br/>citation verification"]
```

Every stage is swappable from `config.yaml`. Solid path = always on; dotted
path = off by default (HyDE, the scope lanes); the code lane opens only when
the query calls for it.

## What makes retrieval good here

- **Hybrid dense + sparse, fused by RRF.** Dense embeddings catch paraphrase and
  meaning; BM25 catches exact terminology, symbols, identifiers and rare names.
  Reciprocal Rank Fusion combines them with a downstream reranker deciding final
  order — no fragile score normalisation across incompatible scales.
- **Intent-aware scope routing.** A query that names a subject area or a content
  type ("in the compliance policies", "in the textbooks", "the onboarding docs")
  can open *filtered* lanes toward that material. Routing is **soft**: scoped
  chunks get seats in the fused candidate pool, of which only the first
  `retrieval.rerank_pool` reach the reranker (`0` = all), and the reranker makes
  the final call — a wrong hint degrades gracefully and can never empty your
  results. The scope lanes ship switched off (`retrieval.scope_lanes`, or per
  call); the scope is still detected and reported in the retrieval echo, and the
  bench's `routing` configurations measure what the lanes add on your corpus.
  Both dictionaries are config-only; extend them without touching code.
- **A dedicated code lane.** Code and notebook chunks are usually a small
  fraction of a corpus, so a prose-oriented pipeline buries them under prose that
  merely mentions the keyword. Detecting code intent, skipping HyDE, widening the
  pool and reserving a filtered lane for script/notebook chunks brings real code
  back to the top.
- **Generated content is not evidence.** Maps and summaries an LLM wrote,
  agent-instruction files and anything under `provenance.generated_paths` are
  kept out of every evidence path by default (`retrieval.generated_mode: drop`),
  so a citation is always authored or source text, and every returned source
  carries its `provenance`. `route` is optional: generated chunks still never
  count as evidence, but they can find the primary pages they cite, and a source
  found that way carries `found_via`. See [Route mode](docs/api.md#route-mode).
- **Reranking you can choose.** A cross-encoder re-scores the fused candidates
  against the query for precision at the top. The model is swappable, it can run
  on a GPU, out-of-process behind an HTTP endpoint, or be replaced by a
  model-free lexical scorer on hardware that cannot afford one.
  **Bigger is not automatically better on your corpus** — that is what
  `recall@k` and `MRR` in the bench are for, and the default stays the
  cheap, portable model until your own numbers say otherwise. A further method, an
  experimental fine-tuned scorer (Laya), sits behind a flag, off by default; see
  Evaluation below.
- **Grounded, cited generation** answers from the retrieved excerpts only, emits
  inline `[n]` citations and a confidence line, and can run an opt-in citation
  audit: free deterministic checks and, where its mode asks, one more LLM call
  that reads the answer against all of its sources.

## Tuning without restarts

Named retrieval **presets** live in `config.yaml` and are selectable per query —
the warm pipeline is never mutated:

```yaml
retrieval:
  presets:
    code:      {rerank_top_k: 10, use_hyde: false, dense_top_k: 40, sparse_top_k: 40, boost_code: true}
    concept:   {rerank_top_k: 5,  use_hyde: false}
    synthesis: {rerank_top_k: 10, use_hyde: false, dense_top_k: 30, sparse_top_k: 30, parent_context: true, neighbor_context: true}
```

```bash
# CLI
python main.py query "Explain our data retention rules" --preset concept

# Warm HTTP endpoint (no restart, hot pipeline)
curl -s -X POST http://127.0.0.1:8051/query \
     -H "Content-Type: application/json" \
     -d '{"q": "show me a plotting example from my code", "preset": "code", "top_k": 10}'
```

Every response echoes exactly what ran (`retrieval: {preset, rerank_top_k,
hyde_used, …}`), so results are always explainable.

### Look at the vault, then narrow to a file

`GET /outline` lists what the vault holds: the primary sources by domain and
course, with file type, chunk count and page count, and the generated maps apart.
`GET /outline/{source}` gives one source's chapters with their page ranges. Once
you know where the answer lives, `source_file` and `pages: [first, last]` on
`/search`, `/query`, `/compare` and `/evidence_pack` restrict every lane to that
file's primary chunks, or to a page range of it:

```bash
curl -s -X POST http://127.0.0.1:8051/search \
  -H "Content-Type: application/json" \
  -d '{"q": "bias-variance tradeoff", "source_file": "Books/Statistics.pdf", "pages": [40, 55]}'
```

The echo's `file_filter` says whether anything matched. The filters need
`retrieval.sparse_backend: bm25s` and are refused with `graph: true`; the full
rules are in the [API reference](docs/api.md#ask-and-search).

### Say what "best" means

Results can be entirely on-topic and still be the wrong *kind* of thing. A
**rerank instruction** states the ranking criterion in plain language and
applies it after retrieval, so it reorders the pool you already have and can
never remove anything from it:

```bash
curl -s -X POST http://127.0.0.1:8051/search \
  -H "Content-Type: application/json" \
  -d '{"q": "how do I rotate credentials",
       "rerank_instruction": "prefer worked procedures and runnable examples over definitions"}'
```

Set a default in `retrieval.rerank_instruction`, or send it per call. It is
routed per rerank mode and the response echo reports whether it was actually
applied — `lexical` scoring ignores it by design, because folding a sentence of
instruction into a query-term set would dilute the query's own terms.

### Follow the graph, then decide

Obsidian canvases are graphs: nodes, plus edges the author drew by hand and
often labelled. Those labels are the one place in a vault where someone has
already written down *how two ideas relate* — and a plain retriever throws them
away.

The canvas lane flattens each node's edges into its chunk at ingest time, so the
graph is visible to the embedder, the reranker and the model with no
retrieval-time cost. On top of that sits **graph mode**, a separate endpoint
rather than a knob on the main query, and an **experimental feature that ships
switched off** (`graph.enabled: false`; the console's Settings > Experimental
features panel switches it on). It is not part of the default workspace; the
bench can score what it adds on your own question sets
(`python main.py bench run --configs graph`, see
[`docs/evaluation.md`](docs/evaluation.md)):

```bash
curl -s -X POST http://127.0.0.1:8051/graph/expand \
  -H "Content-Type: application/json" \
  -d '{"q": "how does the exam map break down", "depth": 2}'
```

It walks the edges and **stops**. No LLM runs. You get the nodes, the tree it
walked with each edge's label and direction, the edges that loop back — canvas
graphs are cyclic, and drawing one as a tree would hide that — and the name of
whichever cap ended the walk, so a truncated traversal never passes for a whole
graph.

Then a human picks one of three things: take the raw nodes, answer from the
graph alone, or merge the graph with the previous result's evidence. The last
two are the same `POST /answer` call with a different id list, which keeps the
API stateless and leaves "what counts as the previous stack" to the caller. An
unknown id is an error, never a quietly smaller context.

Depth lives here and not on `/query` on purpose: on the main path every ordinary
question would pay for graph expansion it never asked for. The ingest-time twin
of the same idea is `canvas.context_depth`, which inlines a neighbour's text
into a chunk so the chunk is self-contained — opt-in, because it duplicates text
across chunks, and the ingest run reports the measured inflation rather than
assuming it.

For multi-hop questions a further set of `graph.*` switches, all off by default,
widens the walk: a canvas file node or a `Source:` line can resolve to the note
section or PDF page it cites (`graph.bridges`), a walk can hop between canvases
(`graph.cross_canvas`) and follow outgoing wikilinks (`graph.wikilinks`), and
every node reached carries the labelled path from its seed. `POST /evidence_pack`
takes two to four sub-questions and returns the evidence with provenance, which
sub-questions it covers, the gaps, and those walk paths, in one call that writes no
answer. See [Graph mode](docs/api.md#graph-mode) and
[Evidence pack](docs/api.md#evidence-pack); the `noetrix-navigator` skill
(`SKILL_NAVIGATOR.md`) turns a question into the right calls.

### Weight the lanes you fuse

Hybrid retrieval here fuses more than a dense and a sparse lane: their
code-filtered and scope-filtered counterparts, the live-vault lane and the
hypothetical-question lane join them when they open. Reciprocal Rank Fusion
merges them, and `retrieval.lane_weights` scales each one's contribution
([Lane weights](docs/api.md#lane-weights) lists every lane):

```bash
curl -s -X POST http://127.0.0.1:8051/search \
  -H "Content-Type: application/json" \
  -d '{"q": "exact loss function used", "lane_weights": {"sparse": 1.5}}'
```

Every lane defaults to `1.0`, so an untouched config fuses exactly as plain RRF.
Weights merge lane by lane across config, preset and call, an unknown lane name
is an error rather than a setting that does nothing, and the retrieval echo
reports every lane's effective weight — not just the ones you overrode. Tune
them on the bench rather than by feel.

### Compare runs instead of guessing

`POST /compare` runs a bounded tree of preset, reranker, or provider branches
for one question. Retrieval comparisons report common and unique evidence ids,
rank shifts, and pairwise overlap rather than comparing incompatible raw score
scales. Provider-only branches reuse the exact same evidence, so answer
differences come from generation rather than retrieval noise.

`GET /compare/options` hands you branch objects you can post unchanged, with the
live branch caps and the reason any backend is unavailable — so neither an agent
nor a person has to join `/schema` and `/providers` by hand. In the console the
same thing is a collapsible **Query comparison tree** panel under the composer.

## Two services + a console

| Surface | Port | What it's for |
|---|---|---|
| **Query API** (`serve_api`) | `:8051` | Warm FastAPI endpoint — ask, search, compare, inspect evidence, discover capabilities. `GET /schema` is the live agent contract. |
| **Corpus Ledger console** (`manage_api`) | `:8052` | Visual management of the corpus, one tab per job ([below](#the-console-tab-by-tab)). `GET /api/schema` is its machine-readable, permission-tiered capability map. |

Both are documented endpoint by endpoint in the
**[API reference](docs/api.md)**, and every one of them is callable by an agent
without a browser. Each service also publishes its own live contract —
`GET :8051/schema` and `GET :8052/api/schema` — so the authoritative list is
the running server's, not a number in a README.

The console's import lane pulls online sources straight into the corpus
pipeline: fetch a URL as **markdown** or as a **printed PDF** of the fully
rendered page (headless Chromium — LaTeX, tables and highlighted code
preserved), preview the result, then promote it into the normal ingest flow.

### The console, tab by tab

| Tab | What it does |
|---|---|
| **Ledger** | The corpus at a glance: chunk, document and vector counts, disk use, an index-health verdict that compares the dense and sparse indexes, each domain's share, every chunk file (newest first, oldest first or by size), and recent jobs. |
| **Ingest** | Upload files into the vault inbox, each with its own settings (domain, tags, chunking, OCR engine and pages, a destination folder); fetch web pages as markdown or a printed PDF and convert other formats to markdown; review the planned jobs before queueing them; run vault-wide passes and maintenance; preview and queue canvas ingestion. |
| **Documents** | Search and filter everything indexed by file, domain, tag or chunk file; preview a document's chunks; retag its metadata with no re-embedding; delete it from the index. With versioning on, each document shows whether it changed since it was indexed, and how many previous versions it keeps. |
| **Vault** | Browse the vault tree with each file's index status, stage domain and tag edits for indexed files and apply them in one pass, and find any file by name. Vault files are never modified. Document versioning (off by default) scans for files changed since indexing, then updates selected ones at chunk level, re-embedding only what changed and keeping their previous versions. |
| **OCR** | Hand-guided OCR of a PDF or an image from the vault or an import: a working page range, clean-up per page, regions drawn or proposed, each region read by its own engine and language, a quality report per engine, ingest of the finished pages, and an export of the corrected markdown. The × on an imported or inbox row moves that file into the vault's `.trash`, from where moving it back restores it with its work (refused while it is indexed); the Ingest tab's × on an inbox or staged file deletes it for good instead. |
| **Graph** | Obsidian canvases: open one, edit its nodes, edges and labels, save the edits back into the `.canvas` file (refused if the file changed on disk since it was opened, with the previous version backed up outside the vault), and re-index it. **Suggest label** asks a model you pick for an edge's label, from the canvas as edited (both nodes, the arrow, the groups and the labels nearby), fills the label box, and shows alternatives, suggested `#tags` and what the model saw; nothing is written until Save. `#tags` in labels can become chunk tags (`canvas.label_tags`). A canvas can be removed from the index without touching its file, and graph mode's seed index can be built with an embedder of its own. Graph-mode *querying* is separate: an experimental Query-tab panel, off by default (`graph.enabled`, switched in Settings > Experimental features). |
| **Jobs** | The job queue, one job at a time: status, the live log, retry and cancel, for the active vault or all of them. |
| **Query** | Ask or search with per-query controls, fan a question across presets, rerankers or backends in a comparison tree, preview answers and sources as Markdown with LaTeX, and restore recent queries (kept per vault). Answer, Compare and Graph are sub-tabs under one question box. It calls the query API directly. |
| **Eval** | The review queue for the bench's question sets: progress per suite, filters by suite, status and split, and verify, reject or edit each question beside a live retrieval check. |
| **Settings** | Appearance (dark and light theme shelves, and a theme designer with one row per colour, font and radius token that starts from the theme in use), the vault switcher (each vault keeps its own files, indexes and embedder), the editable config surface (paths, an Embedding panel that keeps the model and its collection consistent, other models, defaults), fetch-engine versions with check and update saved into `config.yaml`, generation backends and their keys, reranker and OCR readiness, and the experimental-feature switches. |
| **Info** | Diagrams of the query and ingestion pipelines; each stage says what it does, which `config.yaml` keys control it, and whether it is on in the live config. A workspace map has one card per tab. |

## Built for agents, not just people

Every capability is reachable over JSON, and both services publish a live
schema so an agent discovers what it may call instead of hard-coding a list
that goes stale:

```bash
curl -s http://127.0.0.1:8051/schema     # query capabilities, presets, limits
curl -s http://127.0.0.1:8052/api/schema # management operations + permission tiers
```

`/search` is the primary agent call: retrieval only, no generation backend
needed, no tokens spent. Management operations carry a `read` / `mutating` /
`destructive` permission tier so a toolkit can gate them before calling.

- **An MCP server.** `mcp_server.py` exposes both services as
  [Model Context Protocol](https://modelcontextprotocol.io) tools, over stdio
  (`rag mcp` on Windows) or streamable HTTP (`--http`; the container serves it on
  `:8053`). Named tools cover the frequent calls (search, query, compare, the vault
  outline, an evidence pack, a graph walk, a chunk, a job's progress, the
  engines), and a dispatcher per permission tier
  reaches the other JSON routes. Each tool carries its tier as MCP annotations,
  and the mutating and destructive ones make Claude Code ask before every call.
  It is a plain HTTP client of the two services and never loads the pipeline.
  See **[MCP server](docs/mcp.md)**.
- **A request guard.** Both services, and the MCP server over HTTP, accept only
  a loopback `Host` (or one listed in `security.allowed_hosts`) and refuse a
  state-changing request from a foreign `Origin`; a browser page may read their
  answers only from an origin the guard trusts. Set `RAG_API_TOKEN` and every
  request also needs `Authorization: Bearer <token>`, apart from `GET /health`,
  CORS preflights and the console's page shell. The token decides who may call;
  the tiers say what a caller should confirm first. With
  `security.serve_only: true` the install only answers questions: read routes
  only, and no console. See
  **[Security](docs/api.md#security)**.
- **An engines map.** `GET :8052/api/engines` lists every engine per component,
  with whether it is available now, whether it can be switched, and what a
  switch costs (per call, per job, a restart, a build or a re-embed).
  `POST /api/engines/set` makes a checked, persistent switch and never restarts
  anything itself.

See **[Agent integration](docs/agents.md)**.

## Evaluation — honest by design

**The bench** (`python main.py bench …`) scores retrieval *per pipeline
configuration* against labelled questions, which is what lets it say which
component helps. Its answer tier (`bench run --answers`, then `bench judge`)
grades generated answers for nuggets, citations and abstention.

### The bench: which component helps?

Each question carries its gold as a *locator* (a file, plus an optional page range
or heading) rather than a chunk id, so labels survive a re-chunk or an embedding
swap, which are exactly what the bench exists to compare. Each question gets a
**dev** or a **test** split once, and the split is stored. One in-process pipeline
is then scored under named configurations, each just a set of per-call overrides
(`lanes`, `metadata_boost`, `rerank`, `hyde`, …), so nothing is rebuilt between
rows:

```bash
python main.py bench sample                   # seed packs to draft questions from
python main.py bench validate --write-cache   # gold files exist, locators resolve, nuggets are backed
python main.py bench split                    # assign dev / test, once
python main.py bench run --configs ladder     # also: loo, factorial, or named configurations
python main.py bench report eval/runs/<run>   # re-render a finished run's scorecard
```

- **Ladder, leave-one-out, factorial.** The ladder adds one component per rung
  (BM25, dense, hybrid, scope routing, the code lanes, the cross-encoder, HyDE);
  leave-one-out removes each in turn from the full pipeline; the factorial runs
  every subset, which is the input to an exact Shapley split of each component's
  contribution. The report renders the ladder; the Shapley computation exists in
  `eval/bench/stats.py` but is not yet rendered.
- **Paired statistics.** Every mean carries a bootstrap interval with a fixed seed.
  A-versus-B comparisons are paired on the same questions, and a ladder step is
  called real only when its paired 95% interval excludes zero. A suite with few
  scored questions is marked as a diagnostic, and latency is reported per stage over
  warm calls only.
- **A sealed test split.** `--split test` refuses to run without `--unseal-test`,
  and every opening is appended to a ledger before the first search; reports print
  how many times the test split has been opened.
- **Immutable run records.** Each run writes its own `eval/runs/<id>/`: code and
  config digests, an index fingerprint, one row per question and configuration, a
  summary with intervals, and the scorecard. Question sets and run records quote
  the notes they were built from, so they stay local.

**Measurable options, not claimed improvements.** Optional components ship
**off** and unmeasured. A **relevance gate** drops chunks that score below a
threshold after the rerank and, when none pass, abstains with the fixed "nothing
relevant" answer without calling the LLM. An **experimental Laya reranker**
(`rerank: laya`) is a scorer fine-tuned on the user's own notes. Both have named
bench configurations (`gate-rerank-score`, `gate-laya`, `laya-rerank`) and a rule
fixed in advance: tune on dev, show a paired interval that excludes zero against
the current default, and only then check that it holds on test. This README quotes
no bench results. [`docs/evaluation.md`](docs/evaluation.md) has the details, and
says what the bench cannot do yet.

## Swapping the LLM backend

Generation resolves through a **provider registry** in `config.yaml`, so the
backend is a one-word change:

```yaml
providers:
  my_backend:
    kind: openai                       # the wire protocol, not the vendor
    base_url: "https://api.example.com/v1"
    model: "some-model-id"
    api_key_env: MY_BACKEND_API_KEY    # the NAME of the variable, never the key
generation:
  provider: my_backend
```

The shipped registry covers a spread of hosted endpoints and the local runtimes
(Ollama, LM Studio, KoboldCPP) out of the box; anything exposing an
OpenAI-compatible `/v1/chat/completions` or an Anthropic-compatible endpoint
drops in the same way. **Keys are never stored in `config.yaml`** — a provider
names the environment variable that holds its key, and the console's Settings
tab shows which providers have their key set without ever displaying the value.
Images go only to an entry marked `vision: true`, which is how the Graph tab's
suggest-label can show a model an image node; the client refuses images for any
other entry.

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env                 # add a generation API key (or point at a local server)
cp config.example.yaml config.yaml
# edit config.yaml: parser.vault_path -> your documents folder

# 1. Parse markdown notes -> data/chunks.jsonl
python -m src.ingestion.obsidian_parser "path/to/your/notes" -o data/chunks.jsonl

# 2. Build the dense + sparse indexes
python main.py index

# 3. (optional) add PDFs, notebooks, and code, then append
python main.py ingest-pdfs                       # -> data/pdf_chunks.jsonl
python main.py ingest-notebooks                  # -> data/ipynb_chunks.jsonl
# a SCOPED run replaces whatever file it writes, so it gets its own output:
python main.py ingest-code --include-path "src" --output data/src_code_chunks.jsonl
python main.py index --append data/pdf_chunks.jsonl

# 4. Ask
python main.py query "What does our incident response process require?"
python main.py chat                              # interactive REPL

# 5. Serve
python -m uvicorn serve_api:app --host 127.0.0.1 --port 8051   # warm JSON API
python -m uvicorn manage_api:app --host 127.0.0.1 --port 8052  # Corpus Ledger console

# 6. Measure
python main.py bench run --configs ladder        # per-component scorecard (needs labelled questions)
```

Full local-only setup (no cloud key) is in [`RUN_LOCAL.md`](RUN_LOCAL.md);
day-to-day usage is in [`MANUAL.md`](MANUAL.md); the **documentation site**
(architecture, API reference, agent integration, operations, Docker) is under
[`docs/`](docs/) and builds with MkDocs:

```bash
pip install mkdocs-material
mkdocs serve        # http://127.0.0.1:8000
```

## Run it anywhere with Docker

The container stack is versioned with the code under [`deploy/`](deploy/):
`deploy/docker/` holds the Dockerfile, the Compose files, the entrypoint, the
healthcheck and the generator for the container config, and `deploy/k8s/` holds
the same stack as Kubernetes manifests. From a source clone, with Docker running
(the config generator needs only a Python with PyYAML):

```bash
cd deploy/docker
cp .env.example .env              # set RAG_HOST_HOME and ENCRYPTION_KEY
python make_docker_config.py ../../config.example.yaml config.docker.yaml
docker compose -p noetrix up --build -d   # query API :8051 · console :8052 · MCP :8053 · generation :3001
```

`-p noetrix` names the Compose project, so its volumes are `noetrix_*` rather
than named after the folder; give it to every later command run from
`deploy/docker/`, or set `COMPOSE_PROJECT_NAME=noetrix` in `.env`. Two heavy
extras are **opt-in and independently stoppable**, so a laptop can reclaim their
memory when they are idle:

```bash
docker compose -p noetrix --profile ocr    up -d --build paddleocr   # PaddleOCR for scanned PDFs
docker compose -p noetrix --profile rerank up -d rerank              # external reranker on /v1/rerank
docker compose -p noetrix stop paddleocr                             # give the RAM back
```

A **release archive** carries the same stack in a flat layout for a machine that
has Docker and no checkout, so it needs no Python or venv at all: its config is
already generated, and a launcher checks Docker, fills `.env`, starts the stack
and waits until it is ready. A cold archive holds the code with no corpus, no
indexes and no keys, for a fresh install; the with-data archive also carries a
corpus and its prebuilt indexes. Once unpacked:

```bash
cd rag-docker-bundle
sh start.sh                                          # macOS, Linux
powershell -ExecutionPolicy Bypass -File start.ps1   # Windows
```

On a machine with an NVIDIA GPU, [`ocr-sidecar/`](ocr-sidecar/) holds the same
OCR sidecar built against CUDA, as its **own** compose project — same port,
same contract, but the recognition models live in VRAM instead of system RAM,
and its lifecycle is independent of the query stack:

```bash
cd ocr-sidecar && docker compose -f docker-compose.gpu.yml up -d --build
```

That sidecar serves its engines per request: `ocr` (PP-OCRv6
detect-and-recognise — plain text, seconds per page, the default) and `vl`
(PaddleOCR-VL, a 0.9B document model that returns markdown with LaTeX formulas
and real tables). The default is measured, not assumed: `vl` costs ~30x the
time and 7x the VRAM and transcribes ordinary prose slightly *worse*, so it is
worth choosing only where a page's structure is the information.

See [`deploy/README.md`](deploy/README.md) for how a checkout, the archives and
the cluster manifests relate, [`docs/deployment-docker.md`](docs/deployment-docker.md)
for the archive walkthrough, and [`ocr-sidecar/README.md`](ocr-sidecar/README.md)
for the benchmark behind that choice.

## Versions and release notes

The version is set once, in [`VERSION`](VERSION). A release bumps it, adds its
entry to [`CHANGELOG.md`](CHANGELOG.md) and moves the version line in each
agent skill, all in one commit, and a test fails when any of them disagree. Both
APIs report the running version (`GET /health` adds the commit the query API
started from), and the console's header chip shows what each part of an install
is running beside the release notes. The documentation site renders the
changelog as **[Release notes](docs/release-notes.md)**.

The agent skills ship in the repository root: `SKILL.md` (`personal-rag`,
retrieval and cited answers), `SKILL_RAGOPS.md` (`rag-ops`, corpus operations) and
`SKILL_NAVIGATOR.md` (`noetrix-navigator`, multi-hop evidence packs with
claim-level citations).

## Repository layout

```
VERSION                             # the product version
CHANGELOG.md                        # what each release changed, newest first
config.yaml / config.example.yaml   # every tunable: providers, top-k, presets, paths, routing
.env.example                        # secrets template (real .env is gitignored)
main.py                             # CLI: index, the ingest lanes, query, chat, bench, serve, …
serve_api.py                        # warm query API (:8051)
manage_api.py                       # Corpus Ledger console backend (:8052)
mcp_server.py                       # MCP server: both services as agent tools (stdio or HTTP)
webui/index.html                    # the console front-end
app.py                              # optional Streamlit interface
rebuild_bm25.py, delete_doc.py, …   # maintenance scripts; docs/operations.md lists them
src/
  ingestion/   # obsidian_parser, pdf_loader (OCR-capable), ipynb_loader, code_loader,
               # canvas_loader + canvas_edit + canvas_label (the Graph tab's suggest label),
               # ocr_scan (which pages need OCR), ocr_vlm (vision-model OCR),
               # ocr_paddle (PaddleOCR sidecar), web_import
  embeddings/  # embedder (ChromaDB + bm25s from chunk JSONL), the embedder registry,
               # the record of which embedder built a collection, resumable re-embed,
               # graph_twin (graph mode's own seed index)
  retrieval/   # retriever (hybrid + RRF + code lane), reranker (+ experimental laya_reranker),
               # relevance_gate, hyde (+ disk cache), scope, decompose, diversity,
               # context_expand, graph_expand, route (generated_mode route's pointer
               # sidecar), outline (GET /outline), evidence_pack, omnisearch_client,
               # sparse_tantivy
  generation/  # generator — grounded answers + citation verification
  llm/         # unified OpenAI-/Anthropic-compatible client, and the bench's replay store
  prompts/     # versioned YAML prompt templates + loader
  ocr_studio/  # the console's OCR tab: page state, regions, engines, rendering, ingest
  mcp_bridge/  # the MCP server's route catalog, tools and HTTP client
  utils/       # config_loader (comment-preserving persistence), http_guard (the request
               # guard), release (the version), citations, logger, …
  engines_map.py  # every swappable engine per component, behind /api/engines
  pipeline.py  # wires the query path together
eval/          # bench/ is the per-configuration harness, configs.yaml its named
               # configurations; the question sets are local data
tools/laya/    # the Laya pair export and its Kaggle notebook
tests/         # pytest suite
docs/          # MkDocs documentation site
deploy/        # the container stack: docker/ (Compose), k8s/ (kustomize); see deploy/README.md
ocr-sidecar/   # the OCR sidecar's source: one server.py, CPU + GPU images
embed-sidecar/ # a model on a GPU behind an OpenAI-compatible API: embeddings, or rerank
landing/       # the project site
```

## Design notes

- **Content-addressed IDs.** `doc_id = sha256(source_file + "::" + text[:500])[:16]` —
  re-ingesting is idempotent; changing chunk *text* orphans vectors (there's a
  swap playbook for that), while metadata-only fixes go through an in-place
  retag with no re-embedding.
- **JSONL is the source of truth**; the vector DB and the sparse index are
  *derived* and rebuildable from it. Readers stream and split on `"\n"` only, so
  exotic Unicode inside chunk text can never shred a record.
- **Paged maintenance.** Every scan/update/delete pages the vector store in
  bounded batches, so maintenance stays within a modest RAM budget at any corpus
  size.
- **Failures are reported, never hidden.** If the generation endpoint is down the
  API returns a readable error object (not a 500) and retrieval still works; if
  the pipeline cannot be built at all, `/health` says so with the reason and
  every query answers 503 with the same text instead of a bare refusal.

## License & credits

Noetrix is licensed under the GNU Affero General Public License (AGPL). The exact terms are the `LICENSE` file of the public repository.

Built by [Albert Hakobyan](https://AlbertHakobyan.us.kg).
Project site: **[the landing page](landing/index.html)** ·
Docs: **[MkDocs site](docs/)** ·
Source: **[GitHub](https://github.com/AlbertHakobyan070/Advanced-Obsidian-RAG)**
