# Evaluation

One harness lives in this repo: **the bench** (`eval/bench/`, run with
`python main.py bench …`). It scores retrieval, per pipeline *configuration*,
against labelled questions whose gold is a source locator, and is built to say
which *component* helps, and by how much. Its questions carry gold sources, it
varies the pipeline per call, and every run records which pipeline it measured.
An answer tier (`run --answers`, then `bench judge`) grades generated answers for
nuggets, citations and abstention; see "What exists, and what does not yet" below.

The bench does not certify that an answer is correct. It reports what it
measured and over how many questions.

## The bench

### What it is for

The pipeline is a stack: lanes, fusion, a reranker, optional context expansion,
generation. Each layer's ceiling is set by the one below it, so the bench
measures bottom-up and **per configuration**. A configuration is a set of
per-call overrides to `RAGPipeline.search()`: which lanes run, whether the
metadata boost, the reranker and HyDE are on, and so on. One pipeline is built
in-process and varied per call, so the index and models load once and no HTTP
latency sits in the numbers. (It also means the bench holds a second pipeline in
memory: on a small machine, do not run it beside the warm query API.)

That is what lets it answer what a fixed query list cannot: does a component help
at all, how much of the result is owed to each component, and what does each
cost in latency.

### Suites and tiers

Questions belong to a **suite**, each aimed at one capability, and to a **tier**,
each a rung of difficulty. The suite list and every suite's target size are
`SUITES` in `eval/bench/questions.py`; `bench validate` prints have / target per
suite, so this page does not copy them.

| Suite | Stresses |
|---|---|
| `lexical` | BM25: identifiers, formula names, error strings, acronyms |
| `paraphrase` | The dense lane and HyDE: wording unlike the source |
| `code` | The code lanes and the code preset |
| `scoped` | Scope routing and the metadata boost: the question names a course or area |
| `books` | The PDF lane: page-level precision, OCR'd scans |
| `multihop` | Fusion breadth and synthesis: the answer needs more than one source |
| `canvas` | Canvas chunks and the graph lane |
| `personal` | Daily notes, strategies, the user's own projects |
| `unanswerable` | Abstention: topics adjacent to, but absent from, the corpus |

| Tier | Meaning |
|---|---|
| `T1` | One chunk, close to the source's wording. |
| `T2` | Paraphrased, or the right source must be picked from similar ones. |
| `T3` | Two or more sources or sections. |
| `T4` | Needs iteration: a follow-up search to resolve a reference. |

Every suite is re-run whenever a component changes. A suite aimed at a component
shows where it should help; the other suites catch what it breaks.

### A question record

One YAML record per question, in `eval/sets/<suite>.yaml` (the directory is
`eval.sets_dir`). The schema, its validation and the loader are in
`eval/bench/questions.py`:

```yaml
- id: lex-0007            # lowercase prefix + four digits; never reused
  question: "…"
  suite: lexical
  tier: T1
  split: dev              # dev | test; null until `bench split` assigns it
  answerable: true        # false: the right behaviour is to abstain, and gold is empty
  gold:                   # where the answer lives, as LOCATORS
    - file: "<vault-relative path>"
      pages: [212, 213]             # optional: inclusive PDF page range
      heading: "Ch 4 > Bisection"   # optional: heading-path prefix
      required: true      # multihop: every required source must be found
      hop: 1              # optional: which step of a chain this source answers (1, 2, …)
  nuggets: ["…"]          # atomic facts a complete answer contains
  expect_course: null
  provenance:
    author: draft         # draft | owner (written by the vault's owner)
    status: draft         # draft | verified | edited | rejected
    reviewed_at: null     # drafts also carry drafted_by and seed_chunks
  notes: ""
  strategy: fact          # optional: fact | explain | prerequisites | compare | synthesis | procedure | history
```

These decisions are worth knowing:

- **Gold is a locator, never a chunk id.** Chunk ids change with every re-chunk or
  embedding swap, which are exactly the components the bench exists to ablate. A
  chunk is relevant to a gold entry when its file matches (separators, case and
  Unicode form are normalised) and, where given, its page range overlaps `pages`
  or its heading path starts with `heading`. A chunk with no pages (markdown,
  notebooks, code, canvases) never satisfies a paged gold entry: no page is
  guessed. The rule is `eval/bench/relevance.py`, and a document-level twin (file
  match only) is reported beside every chunk-level number.
- **Some suites' gold is effectively file-level.** A notebook's or a canvas's chunks
  share one heading path (the file's own), so a heading locator there matches every
  chunk of the file: chunk-level scores for `code` and `canvas` (and canvas-based
  `personal` questions) measure finding the right file, not the right cell or node.
  Read them beside the document-level numbers; finer locators (cell ranges, canvas
  node ids) are future work.
- **`hop` and `strategy` are optional, and written back only when set**, so a set
  that does not use them comes out of a rewrite unchanged. `strategy` (the list
  is `STRATEGIES` in `eval/bench/questions.py`) names what the question asks the
  system to do, and the report then breaks results down by it. `hop` on a
  required gold entry gives the step of a chain that the entry answers, and the
  report then shows recall@10 per hop. An alternative shares its entry's hop.
  Both exist for [graph question sets](#graph-question-sets).
- **The split is stored, not computed.** It is assigned once and written into the
  YAML, so adding questions never reshuffles existing ones.
- **One writer at a time.** The drafter, the console's review save and `bench split`
  each re-read and rewrite a sets file under a shared lock file (`<sets>/.sets.lock`),
  so reviewing while a draft run goes on loses nothing, and two drafters never reuse
  an id.
- **Validation is strict and loud.** A bad record raises an error naming the file,
  the question id and the problem; it never scores as a quiet zero. The schema
  check does not know the corpus; whether a gold file exists is `bench validate`'s
  job.

### From corpus to a verified question set

1. **Sample.** `python main.py bench sample [--suites …] [--seed N] [--factor F]`
   draws deterministic, stratified **seed packs** from the chunk files into
   `eval/seeds/<suite>.jsonl`. A pack is spread over domains, courses and files
   instead of clumping in the biggest one, is over-drawn by `--factor` so a
   drafter can skip unusable seeds, and never hands out a seed that an existing
   question already used. `multihop` seeds are related chunks from different files;
   `unanswerable` gets topic neighbourhoods to avoid rather than seeds to draft from.
2. **Draft.** `python main.py bench draft --suite S [--n N] [--provider P] [--model M]`
   drafts from that suite's seed pack with a model from the provider registry
   (`freellmapi` unless `--provider`). The model writes the question, its nuggets,
   a tier and a note. It never writes gold: the locator is read off the seed chunk
   (a PDF's pages, a note's heading path), and twins (the same passage in another
   file) come from the warm query API, so a model cannot invent a file or a page.
   Where a suite fixes the tier by construction the rubric overrides the model
   (`multihop` is T3 or T4, `paraphrase` at least T2). Every record must pass the
   schema and the validator's checks, with one retry that carries the finding back
   to the model; a seed that still fails is skipped, and asked again on the next
   run. Records land in `eval/sets/<suite>.yaml` with `split: null`,
   `author: draft` and `status: draft`, and the run is resumable: it stops when the
   suite holds its quota (or `--n`), and a re-run continues the ids. For
   `unanswerable` the model proposes questions next to a course's topics, and one is
   kept only when `/search`'s best score for it stays below `--max-score`.
   Questions a person writes use the same schema with `author: owner`.
3. **Validate.** `python main.py bench validate [--suites …] [--write-cache]` checks
   every question against the corpus. *Errors* (exit code 1): `gold-file-missing`
   and `locator-empty`, either of which scores zero in *every* configuration and
   would masquerade as a retrieval failure. *Warnings*, which a human decides:
   `nugget-unsupported`, `copied-phrasing` (not for `lexical`, whose point is the
   exact term) and `near-duplicate`. It also prints the quota table.
   `--write-cache` writes `<sets>/.review_cache.json` (gold chunk text plus
   findings) for the review queue; it covers the whole sets directory, so it
   cannot be combined with `--suites`.
4. **Review.** A person verifies, edits or rejects each draft through the
   [review API](api.md#eval-review-queue), and may replace any question with their
   own. Each run row records the question's `author`, so drafted and hand-written
   questions can be told apart.
5. **Split.** `python main.py bench split` gives every live question that has no
   split a `dev` or a `test` one, and stores it. A deterministic balancer works
   within each suite × tier stratum, breaking ties by a hash of the id, so the
   outcome depends only on the ids. Existing splits are never touched, a rejected
   question takes none, and re-running it after adding questions only fills gaps.

Question sets, seed packs, the review cache and run records quote the user's notes
and name their files. They are local data and stay out of the public release
(`eval/runs/`, `eval/seeds/` and the review cache are gitignored).

### Running configurations

```bash
python main.py bench run [--sets DIR] [--suites …] [--split dev|test|all] \
    [--unseal-test] [--configs SPEC] [--limit N] [--out-root DIR] [--verbose]
```

`--configs` takes one of the **generated** sets, or comma-separated **named**
configurations:

| Spec | Runs |
|---|---|
| `ladder` (default) | One rung per added component, cumulative: BM25 alone (`R0-bm25`) and dense alone (`R1-dense`), then hybrid (`R2-hybrid`), then + scope routing and the metadata boost (`R3-routing`), + the code lanes and code preset (`R4-code`), + the cross-encoder (`R5-rerank`), + HyDE (`R6-hyde`; the shipped config leaves it off). |
| `loo` | **Leave-one-out.** The full pipeline (`full`), then the full pipeline minus each factor in turn (`-sparse`, `-dense`, `-routing`, `-code`, `-rerank`, `-hyde`). |
| `factorial` | **Every subset** of the factors, named `F:<factors joined by +>` (`F:none` is the empty set). A subset with neither dense nor sparse has no lane to search and scores 0 without searching. |
| `routing` | **Routing split.** `routing` is two mechanisms, so this separates them at the R5 level (HyDE off): `F-full` (scope lanes + metadata boost), `F-noscope` (boost only), `F-noboost` (scope lanes only), `F-none` (neither). Each variant is paired against `F-full` in the report. Switched by the per-call `scope_lanes` and `metadata_boost` keys. With the reranker on and the pool uncapped (`rerank_pool: 0`), the boost cannot change a result: the cross-encoder re-scores the whole pool and discards the fused order, so `F-noboost` equals `F-full` and `F-none` equals `F-noscope`. These arms follow the shipped `retrieval.rerank_pool`, and under that cap the boost decides which candidates reach the reranker, so `F-noboost` may differ from `F-full` and `F-none` from `F-noscope`. The ladder's `R3-routing` rung, with the reranker off, is where the boost shows. |
| `hyde` | `H-off` (the R5 pipeline) and `H-on` (R5 plus HyDE), paired. |
| `diversity` | **Per-file cap.** The shipped retrieval pipeline with HyDE switched off so no LLM is in the loop (R5, scope lanes and metadata boost off) uncapped (`D-off`), then with `max_per_file` 2 (`D-cap2`) and 3 (`D-cap3`), each paired against `D-off`. The cap targets recall@10 and complete@10; nDCG@10 and hit@1 are its guards. |
| `decompose` | **Query decomposition** over `D-off`'s pipeline: `Q-off`, `Q-on`, and `Q-on-cap2` (decomposition plus the per-file cap at 2), each paired against `Q-off`. It needs an LLM: run it with `--llm replay:<store>` so every sub-query comes from one fixed model (see "Replay stores" below). |
| `graph` | **Graph walks** over `D-off`'s pipeline, with the same final `top_k`: `G-off` (the search alone), `G-legacy` (plus the walk as it was before the walk switches existed: drawn canvas edges only) and `G-e1e4` (plus bridges, cross-canvas hops, wikilinks and the staged knowledge maps, in both directions and with no type filter; `G-legacy` does not walk the maps, so the `G-e1e4` gain over it includes them, and a run records a digest of the staged `map.json` files under `index.knowledge_maps`). All three go through `RAGPipeline.graph_search`, the function behind `POST /evidence_pack`: the search, then (except `G-off`) a walk, then one rerank of the search hits and the walked chunks down to the same `top_k`, so a walk never wins by having more slots. `G-legacy` is paired against `G-off`, and `G-e1e4` against `G-legacy`. The walk's own query seeding (canvas hits the search lacked) also enters that rerank, so the `G-legacy` vs `G-off` delta includes it; the "Graph contribution" table keeps those chunks apart as `seeded` and never credits them to the walk. All three arms switch the relevance gate and `decompose` off and walk in both directions, and a `graph.edge_types` set in `config.yaml` refuses the run (a per-call walk cannot ask for every edge back). `graph.enabled` is not consulted, so graph mode is measured before it is switched on. See [Graph question sets](#graph-question-sets). |
| `generated` | **Generated chunks as evidence** (`retrieval.generated_mode`), over `G-off`'s pipeline, in three arms: `GM-off` (`generated_mode: off`: generated chunks compete as evidence), `GM-drop` (`generated_mode: drop`: kept out of every lane) and `GM-route` (`generated_mode: route`: kept out too, and generated hits bring in the primary pages they cite, see [Route mode](api.md#route-mode)). `GM-off` and `GM-drop` are `G-off` plus the knob. `GM-route` is `G-off` plus the knob plus the `routed` lane: `G-off` names its lanes and a lane outside that list never runs, so without it route would equal drop. All three go through `RAGPipeline.graph_search`, so the run reports each final list's generated share. `GM-drop` is paired against `GM-off`. `GM-route` is paired against `GM-drop` (`paired`) and against `GM-off` as well (`paired_also` in `summary.json`, a second row in the paired table). An arm whose rows carry the retrieval echo's `route` also gets a per-arm `route` block: the mean per question, over the rows without an error, of `router_hits`, `routed`, `unrouted`, `targets`, `targets_missing` and `new`. When every scored question has an `rtc` or `rtu` id prefix and both prefixes occur, each configuration also gets `by_prefix`: per stratum, the metrics over all of its questions (`ALL`) and per suite. The bench sets the mode per call in-process; over HTTP a per-call `off` is refused. With generated rows in the store, `GM-route`'s warm-up fails the whole run unless the route sidecar exists (`python main.py route-pointers`). |
| `name[,name…]` | Hand-written configurations from `eval/configs.yaml`. |

The generated sets are built from the same binary factors (`FACTORS` in
`eval/bench/configs.py`: `sparse`, `dense`, `routing`, `code`, `rerank`, `hyde`) and the
ladder is `LADDER` in the same file, so they cannot drift apart and the YAML needs no
entry for them.

Every configuration is scored on the same footing (`EVAL_DEFAULTS` in the same
file): a fixed final-list depth, with `omnisearch`, `hype`, `parent_context` and
`neighbor_context` off. Omnisearch queries the live vault, hype covers only part
of the corpus, and parent/neighbor context rewrite the very chunks the metrics
judge; leave any on and two configurations stop being comparable. These are the
eval protocol, not pipeline tunables, so they live with the harness and not in
`config.yaml`.

Named configurations are `search()` overrides merged over those defaults. The
file is the authoritative list; add a hand-written variant by adding an entry. The
ones that exist for this page's purposes:

| Name | What it is |
|---|---|
| `default-k10` | The shipped pipeline as configured, scored at the eval depth. |
| `wide-pools` | Bigger candidate pools: does that help the reranker? It sets no `rerank_pool`, so under the shipped cap the reranker still scores only the first `rerank_pool` fused candidates (the wider lanes change which ones); it measures a wider rerank only with `rerank_pool: 0`. |
| `gate-rerank-score` | The [relevance gate](api.md#relevance-gate) on the reranker's own score: the cheap baseline a learned gate must beat. |
| `gate-laya` | **Experimental.** The gate on Laya's P(relevant). Needs `retrieval.laya.enabled`, the `laya` package and a checkpoint. |
| `laya-rerank` | **Experimental.** `rerank: laya`. Same prerequisites. |

How a run behaves:

- The HyDE disk cache is always attached (`retrieval.hyde_cache`), so two runs
  retrieve with identical expansion text; a question's first HyDE draft calls the
  generation backend, and later runs replay it. The row records `hyde_cache`.
- One discarded warm-up search per distinct rerank mode runs before anything is
  timed, because the first embed and the first rerank in a process pay one-off costs.
  When a configuration walks the graph, one discarded walk with every switch on
  also runs first, so the canvas index is built outside the timed rows. A
  configuration with `generated_mode: route` also runs one discarded route-mode
  search with its lanes. With generated rows in the store, that warm-up fails the
  whole run, before any row, unless the route sidecar exists: build it with
  `python main.py route-pointers`.
- `--split dev` is the default. `test` and `all` are sealed, see below.
- `--limit N` keeps the first N questions of the split, for smoke runs. Question
  sets are drawn from the vault, so the public repository ships none: to exercise
  the runner, point `--sets` at a directory holding a few hand-checked questions
  of your own.
- A question that fails is a **row**, not an abort: its `error` is recorded, the
  summary counts it, and the command exits 1. A mistake in the command (an unknown
  suite, a missing sets directory, a sealed split, nothing to run) prints
  `ERROR: …` and exits 2. A component that is switched off is never quietly
  swapped: a run that asks for `laya-rerank` while Laya is disabled fails with the
  refusal text instead of scoring another reranker.

### Latency A/B runs: interleaving and paired ratios

`bench run --interleave` runs every configuration on a question before the next
question, in a seeded random order per question, so a slow minute hits every arm
alike and no arm always runs behind the same neighbour. Use it to compare latency;
each configuration's rows still keep question order.

Every report pairs latency per question, interleaved or not: the median over
questions of `arm_ms / baseline_ms`, with a bootstrap interval over questions, for
the total and the rerank stage. A per-question ratio cancels what machine load does
to both arms, and the median keeps one stalled search from moving it. The absolute
p50 / p95 per arm come from one cache-warm run on whatever else the machine was
doing; never set them beside another run's numbers.

### The reranker arms and the decision rule

These named configurations each pair against `rr-minilm`, the shipped MiniLM
cross-encoder in process:

| Arm | What differs from `rr-minilm` |
|---|---|
| `rp-40`, `rp-20`, `rp-12` | The rerank pool cap: only the first N fused candidates are reranked. |
| `p-fast` | The retrieval fields of the `fast` profile: no reranker. |
| `ml-256` | A reranker that reads at most 256 tokens per pair. |
| `rp20-ml256` | Both: a cap of 20 and 256 tokens per pair. |
| `onnx-q8` | The quantized ONNX file on the `onnx` backend. |

The last three use a bench-only `reranker:` key, which builds that arm its own
reranker from `config.yaml` with the given `max_length`, `backend` or `onnx_file`,
through the Reranker's own checks; each such reranker gets its own discarded
warm-up.

`rr-minilm` and the `rr-*-http` arms pin `rerank_pool: 0`, so they keep scoring
every fused candidate whatever the shipped default is. The generated
configurations (`ladder`, `loo`, `factorial` and the ablation sets) set no
`rerank_pool`, so they follow the shipped `retrieval.rerank_pool`: compare their
runs only across the same default.

A ranking-affecting default (the pool cap, the reranker's max length) changes only
when a pre-registered non-inferiority rule passes on the answerable dev questions,
arm against `rr-minilm`, with the bench's paired bootstrap. All of these must hold:
the 95% interval of the nDCG@10 difference stays above a fixed margin, and its
point estimate above a smaller one; recall@10 barely moves and hit@5 loses no
significant ground (McNemar); the code-intent questions (rows that ran a code
lane) hold up; and the latency gain is material, either as the paired total ratio
over all questions or, for a lever that leaves most questions untouched, as the
paired total ratio over the code-intent questions together with the arm's p95. An
arm that fails is "not shown non-inferior on dev", never "worse", and its lever
stays opt-in. The cap arms are tested in a fixed sequence, the larger cap first,
which keeps the error level inside that family; across families it is not
controlled. Defaults are selected on the dev split, not confirmed on the sealed
test split. The results, with their run id, are in the `CHANGELOG.md` entry of the
release that changed a default (shown in the [release notes](release-notes.md)).

### What an external review got right and wrong

An outside review of the pipeline's latency and citation design made suggestions
that the arms above put to the test on the dev split:

- **Right:** capping the reranker pool cuts latency where the pool is large, the
  code questions (`rp-40` passed the rule and is the shipped
  `retrieval.rerank_pool`; the review's own small cap, `rp-12`, and `rp-20` were
  not shown non-inferior on dev). Deterministic citation checks are nearly free
  next to an LLM call (the `deterministic` audit mode). Named execution profiles
  (`fast`, `balanced`, `strict`).
- **Not borne out here:** the quantized ONNX reranker (`onnx-q8`) measured slower
  than torch on the development machine, so the `onnx` backend stays opt-in. The
  `fast` profile (`p-fast`) was not shown non-inferior on dev: it trades ranking
  quality for speed, so it suits lookups and file discovery, not a default. A 256-token
  reranker input (`ml-256`, `rp20-ml256`) lost ranking quality on dev, so
  `retrieval.cross_encoder_max_length` keeps its shipped value. The reading that
  the citation audit always runs is wrong: it is opt-in. And the token and context
  savings claimed for letting an agent run a script instead of many tool calls are
  unmeasured here; these docs claim none.

The numbers, with their run id, are in that release's `CHANGELOG.md` entry
([release notes](release-notes.md)).

### Graph question sets

Questions for the graph walks live in `eval/graph_sets/*.yaml`, a directory of
their own, so the main sets, the review queue and `bench split` over
`eval/sets` never mix them in. Pass the directory to every command that reads
them:

```bash
python main.py bench validate --sets eval/graph_sets
python main.py bench split --sets eval/graph_sets
python main.py bench run --sets eval/graph_sets --configs graph --split dev
```

A record is the schema above plus `hop` and `strategy`:

```yaml
- id: gph-0001                       # lowercase letters, '-', four digits; unique in the directory
  question: <a question that needs two sources joined by a graph edge>
  suite: multihop                    # multi-hop items; single-hop controls use books|canvas; unanswerable uses unanswerable
  tier: T3
  split: null                        # `main.py bench split --sets eval/graph_sets` fills it once
  answerable: true
  strategy: synthesis                # fact|explain|prerequisites|compare|synthesis|procedure|history
  gold:                              # PRIMARY sources only: book PDF pages, course files, your notes
  - file: <vault-relative path, as stored>
    pages: [210, 212]
    required: true
    hop: 1                           # the first fact the chain needs
  - file: <vault-relative path>
    heading: <H1 > H2 prefix>
    required: true
    hop: 2                           # reachable only by following an edge from hop 1
  nuggets: [<one atomic fact per hop>]
  expect_course: null
  provenance: {author: draft, drafted_by: <agent>, status: verified}   # the QUESTION's provenance, not a chunk's
  notes: <which canvas edge links hop 1 to hop 2>
```

The rules:

- **Gold never names a generated note or canvas.** A generated source may appear
  only as `required: false` context. Otherwise a graph walk could score by
  finding its own summaries. `bench validate` reports a scored gold entry that
  only generated chunks satisfy as a `gold-generated` error.
- **Single-hop controls (`strategy: fact`) must not regress under `G-e1e4`.** They
  are what shows a walk crowding out a direct answer.
- **Unanswerable items** sit next to topics the graphs cover but are absent from
  the vault (`answerable: false`, no gold). They are judged for abstention
  through `run --answers` and `bench judge`.

The report adds three sections, each only when a run has its data, so older
reports render exactly as before. "Graph contribution" gives, per configuration
and over the rows without an error, the mean chunks the walk added by following
an edge, how many of them the rerank kept, the required gold found only through
walked chunks and absent from the search's own top 10 (per answerable question),
the generated share of the final list, and the query seeds its seeding added.
"Recall@10 by hop" appears when gold names hops. A strategy table appears when
questions name strategies.

### Replay stores (a fixed LLM)

A configuration that calls an LLM (HyDE, decomposition, `--answers`) is only as
trustworthy as the provider behind it, and a provider chain that falls back to
another model mid-run changes the system under test. `--llm` answers every LLM call
from a **replay store** instead (`src/llm/replay.py`): a JSONL file of completions
keyed by the exact system and user prompt.

1. `bench run … --llm record:eval/llm/<model>.jsonl` runs normally, but every prompt
   the pipeline sends is appended to `<model>.pending.jsonl` and that call fails.
   The prompts are rendered by the pipeline's own code, so they are the real ones.
2. Write one completion per pending prompt into the store: `{"key", "model",
   "completion"}`, all with the same `model` label.
3. `bench run … --llm replay:eval/llm/<model>.jsonl` answers from the store. A miss
   fails that row, and so does a HyDE fallback to the raw question, which HyDE would
   otherwise absorb silently. `run.json` records the store and its model.

The store's model label is part of HyDE's cache key, so replayed drafts never mix
with a provider's. Stores quote the vault (recorded prompts carry retrieved chunks),
so `eval/llm/` is gitignored like `eval/runs/`.

### Metrics and statistics

Per question and configuration, over the final list: `hit@1`, `hit@5`, `hit@10`,
`recall@10`, `complete@10`, `mrr@10`, `ndcg@10`, `p@5`, and the document-level
`doc_hit@5` and `doc_recall@10` (`eval/bench/metrics.py`). A rank earns one gain when it
satisfies a **required gold source** no higher rank already satisfied: any number of chunks
of one book earn one gain, so a retriever cannot inflate nDCG by filling the list with
near-duplicates. A single chunk that satisfies two required sources also earns one gain at
its rank, though recall counts both as found.
`required: false` marks optional context that does not count toward recall,
completeness or nDCG. Only answerable questions are scored.

- Every mean carries a 95% percentile-bootstrap interval with a **fixed seed**
  (recorded in `run.json`), so re-running the same rows reproduces the interval.
- A-versus-B comparisons are **paired**: the same questions, and the interval is on
  the per-question difference, which has far less variance than two independent
  means. Binary metrics also get an exact McNemar test. A ladder step is called
  real only when its paired 95% interval excludes zero, and the report says so per
  step. A zero-width interval away from zero (one question, or every difference
  identical) reads `indeterminate`: no variance was estimated.
- Each suite reports its `n`. A suite scored on fewer questions than `DIAG_BELOW`
  (`eval/bench/report.py`) is marked *diag*: a diagnostic, not a result.
- Latency is per stage (p50 / p95 / p99), over **warm** rows only. A row that had to
  load the index or a model is `cold`, and is counted beside the table instead of
  averaged into it.

### Attribution: ladder, leave-one-out, factorial

- The **ladder** is one ordering of the components: each rung adds one thing, so the
  paired step between neighbours is that component's gain *at that point*.
- **Leave-one-out** is the converse: what does the full pipeline lose when one
  component is removed?
- The **factorial** scores every subset. Given a value function over subsets (the
  design's is mean dev nDCG@10), `shapley()` in `eval/bench/stats.py` computes each
  factor's **Shapley value**: its marginal contribution averaged over every order
  the factors could be switched on, an order-independent share where the ladder
  gives only one order.

What exists: the runner scores each of these sets and records every
configuration's numbers in `summary.json`, and the report renders the ladder's
paired steps. **`bench report` does not yet render leave-one-out deltas or Shapley
values.** `shapley()` is implemented and tested, and a factorial run's `summary.json`
holds the per-subset scores it needs.

### The sealed test split

Tuning happens on **dev**. The **test** split is sealed: `--split test` and
`--split all` (which contains it) refuse to run without `--unseal-test`, and a
refused run writes nothing. Every opening is appended to `eval/test_ledger.jsonl`
(time, run id, split, configurations, git state) **before the first search**, so
the ledger records that a run started even if it never finished. A run record
stores how many entries the ledger held (`test_ledger_count`), and the report
header prints "test split opened N time(s)", so a reader can see how many looks
the test numbers have had.

The point is procedural. Choose configurations and thresholds on dev, then look at
test once; never add `--unseal-test` to see whether something "holds" before it is
decided what should hold, and never edit the ledger.

### Run records and reports

Every run writes a new directory, `eval/runs/<run_id>/`, where the id is a
timestamp plus the short git sha. It is gitignored because it quotes the vault. A
directory is never reused and a record is never overwritten.
The bench needs a git checkout of the repository, so it cannot run in the Docker image: `bench run` stops there with a message that says so.

| File | Holds |
|---|---|
| `run.json` | What was measured: git sha and a dirty flag, a digest of the effective config, the **index fingerprint** (collection and BM25 counts, build time, models, a digest of the chunk files), a digest of the question set, the split, suites, each configuration with its overrides, the bootstrap seed and timestamps. Written first with status `running`, rewritten at the end as `done`, or as `failed` with the reason; a crash never leaves a stale `running`. |
| `per_query.jsonl` | One row per (question, configuration), flushed as the run goes: the retrieved ids and files, which gold sources each rank matched, the metrics, `timings`, `lanes_run`, `cold`, `hyde_cache`, or an `error`. |
| `summary.json` | Per configuration: `overall`, `by_suite` and `by_tier` metrics (mean, interval, n), warm latency percentiles per stage, cold-row and error counts, and a `paired` comparison against the previous ladder rung where both ran. |
| `report.md` | The scorecard, rendered from `summary.json` and `run.json`. `python main.py bench report <run_dir>` re-renders it exactly, so a layout change never needs a re-run. |

### The relevance gate and the Laya reranker

Both are optional, **off by default** and unmeasured: no result for either is
claimed anywhere in this repo. They are the first components the bench is meant to
judge, under the same rules as any other.

- **Relevance gate.** Whether a cutoff after the rerank helps depends on its
  threshold, and a threshold means something only for one scorer. The named
  configurations `gate-rerank-score` and `gate-laya` carry *starting* thresholds,
  not tuned ones. The intended protocol is a sweep on the **dev** split, with the
  chosen threshold then reported once on test. A sweep is several named
  configurations that differ only in `gate_threshold` (add entries to
  `eval/configs.yaml`), run together so each is scored on the same questions. What
  the bench does not have yet are the metrics a sweep is really about: the share of
  retrieved gold chunks the gate removed, and abstention accuracy on `unanswerable`.
  Until they exist, a gate's cost shows up as lost recall and nDCG on answerable
  questions, its benefit (abstaining correctly) is not measured, and the bench
  scores retrieval only, so the gate's effect on a generated answer is outside it.
  The per-row record does not keep the `gate` echo either.
- **Laya reranker.** Compare it with the default on dev:
  `python main.py bench run --configs default-k10,laya-rerank --split dev`. The
  graduation rule is the design spec's §11 and applies to any experimental
  component (graph mode, a new embedding model, Laya): it graduates only if it beats
  the current default on dev with a paired interval that excludes zero, and then
  holds on test. Until then it stays experimental and off by default. The manual
  for producing a checkpoint is `docs/laya-finetune.md`; this page covers how to
  judge one.

The same section of the spec sets the rule for components that are already on: one
stays on by default only if its leave-one-out delta on test is not negative (its
paired interval not entirely below zero) and no adequately sized suite regresses
beyond the tolerance the spec sets.

### What exists, and what does not yet

Built: `sample`, `validate` (with the review cache), `split`, `run` (generated and
named configurations) and `report`, plus the review API. The answer tier is built
as well: `run --answers` also generates an answer per row, from the first
`retrieval.rerank_top_k` chunks, and `judge <run_dir> --llm record|replay:<store>`
grades those answers through a pinned replay store (use a different model from the
one that wrote them): nugget recall, citation precision, abstention accuracy,
calibration by the stated confidence, and the first layer that lost each
question. Judged numbers are advisory until a labelled sample has measured how
well the judge agrees with the owner.

Specified in the design but **not built**: isolation probes (feeding a component
oracle input from the layer below); an attribution that tells a pool miss from a
rerank miss ("retrieval" covers both); `bench compare`; rendering of leave-one-out and
Shapley results; a stage cache that would make the factorial cheap (each
configuration runs the whole question set); and console dashboards with a job kind
for runs.

The design and the plans behind this live in `docs/superpowers/` (local-only, not
part of the public release).
