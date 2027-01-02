# API reference

Two HTTP services, and **every capability of this system is reachable through
one of them**. Nothing requires the browser UI: the console's web app is itself
just a client of the management API.

| Service | Port | Module | Live contract |
|---|---|---|---|
| **Query API** | `:8051` | `serve_api.py` | `GET /schema` |
| **Management console API** | `:8052` | `manage_api.py` | `GET /api/schema` |

Both also expose FastAPI's own `/docs` (Swagger), `/redoc` and `/openapi.json`.

!!! tip "Read the schema, don't copy this page"
    Presets, branch limits, provider names and job kinds all come from *your*
    config. `GET /schema` and `GET /api/schema` return the live values. This
    page tells you what exists and why; the schema endpoints tell you what your
    install currently accepts.

## Security

Both services bind to `127.0.0.1` and assume a single trusted operator. Every
request passes these checks, in this order:

1. **Host, always on.** The `Host` header must name a loopback address
   (`localhost`, `127.0.0.1`, `::1`) or a name listed in
   `security.allowed_hosts`; anything else gets `400`. This is what stops DNS
   rebinding, which CORS does not.
2. **Origin, always on, for `POST`, `PUT`, `PATCH` and `DELETE`.** A request
   that carries an `Origin` passes only from the console's own origin
   (`http://localhost:<webui.port>` or `http://127.0.0.1:<webui.port>`), the
   service's own, or one listed in `security.allowed_origins`; anything else
   gets `403`. A request with no `Origin` (curl, scripts, agents) passes.
3. **Token, only when `RAG_API_TOKEN` is set** (in `.env`; blank means unset).
   Every request then needs `Authorization: Bearer <token>`, else `401`.
   Exempt: `GET /health`, CORS preflights (`OPTIONS`) and the console's page
   shell `GET /`. `/docs` and `/openapi.json` need the token like any other
   route.
4. **Route, only on `:8051` in [serve-only mode](#serve-only-mode).** A route
   that is not a read gets `403`.

Every refusal is JSON naming the setting to change, with `guard` set to
`host`, `origin`, `token` or `serve_only`.

Cross-origin reads follow the same list: a page may read a response only from
the origins check 2 trusts (the console's own origin and
`security.allowed_origins`), not from any other port on `localhost`.

Reaching a service through a LAN address or a Kubernetes Service name needs
that name in `security.allowed_hosts`. `kubectl port-forward` arrives as
`localhost` and needs nothing. The console asks for the token when a request
returns `401` and keeps it in that tab's session storage only: a new tab, or a
restarted browser, asks again. Do not expose either port to a network: outside
[serve-only mode](#serve-only-mode) the permission tiers (below) are still a
**policy for callers to enforce**, and the token says who may call, not what
they may do. Setting `RAG_API_TOKEN` is
recommended on any machine where other people, or programs you do not trust,
run: without it every local process can call every route.

**What the console renders.** Note content, imported pages, source chunks and
generated answers are Markdown, and every render goes through one sanitiser:
active elements (`script`, `iframe`, `object`, forms, buttons, media),
event-handler attributes, `style`, `id`, `name`, `data-*`, a label's `for`, every
class but code's `language-*`, and `javascript:` / `vbscript:` links are removed,
so rendered text can neither run script nor work one of the console's own
controls. An image is shown only when it is a `data:` raster or a `blob:` URL;
any other image becomes a chip (a link, for an `http(s)` address) that loads
nothing until it is clicked, so an answer cannot make the browser fetch a remote
address while it streams. Task-list checkboxes stay, disabled. A
Content-Security-Policy backs this up: no plugins, scripts only from the page and
the two pinned CDN files (each checked against its hash), and images and media
only from the page itself, `data:` and `blob:`. The MCP server and other
non-browser callers keep the token in their own environment.

### Serve-only mode

`security.serve_only: true` in `config.yaml` makes an install that only answers
questions. Restart the query API, the console and the MCP server after setting
it: each reads it only at startup, so one that keeps running keeps the old
setting. The console's "restart both" does the first two: the console then
closes and stays closed.

- **The query API serves its read routes only**, so `POST /config` gets `403`.
  `security.serve_only_routes` narrows that to the routes it names, written as
  `GET /schema` lists them (`POST /search`, `GET /chunks/{id}`). `GET /health`,
  `GET /schema` and `GET /openapi.json` stay open beside them. With `[]`, or
  without that line, every read route is open. A name that is not a read route,
  or nothing after the setting's name, is an error: it is logged at startup, and
  every request gets it.
- **Other machines need the token.** While `RAG_API_TOKEN` is unset, a request
  from another machine gets `403`, except `GET /health`. To a container, its own
  host is another machine, so there the token is required. Set it behind a
  reverse proxy too: what a proxy on the same machine passes on can look local.
  The token travels in plain HTTP, so on a network you do not trust use a proxy
  that adds HTTPS.
- **HyDE and query decomposition stay off**, whatever `config.yaml`, a preset or
  a profile says: each is a model call made for every search. A request that
  asks for one gets an error that says so.
- **The console does not start.** It says why and exits.
- **The MCP server lists only the tools for those read routes**, and over HTTP it
  refuses other machines in the same way. See
  [MCP server](mcp.md#in-serve-only-mode).

`GET /health` reports the mode as `serve_only`, for the query API alone: it does
not show a console or an MCP server that still runs with its old settings. The
mode does not cover everything: `/query`, `/answer` and `/compare` still call the
language model, the services still write their logs, and the command line and
`app.py` work as before, except that HyDE there keeps no cache. A benchmark run
still keeps one, so that its runs can be repeated.

---

## Query API — `:8051`

The pipeline is loaded once at startup and stays warm, so no call pays index or
model load cost. `GET /schema` returns the live endpoint map — treat that, not
this page, as the authoritative list for a running install.

### Ask and search

| Endpoint | Purpose |
|---|---|
| `POST /search` | **Retrieval only** — chunks, labels, scores, text. No LLM, no tokens, no generation backend required. This is the primary call for agents. |
| `POST /query` | Full RAG: retrieve, then a grounded answer with `[n]` citations and a confidence line. |
| `POST /query/stream` | `/query` as Server-Sent Events: the sources first, then the answer text as the model writes it, then the full `/query` object. See [Streaming answers](#streaming-answers). |
| `POST /compare` | Run one question down a bounded tree of named branches (presets, rerank methods, generation backends) and report how they differ. |
| `GET /compare/options` | **Start here for `/compare`.** Ready-to-post branch sets per dimension, the real branch caps, and the reason any backend is unavailable. |
| `POST /compare/stream` | `/compare` as Server-Sent Events: the branches' answers stream side by side, then the complete `/compare` response. See [Streaming comparison trees](#streaming-comparison-trees). |
| `POST /graph/expand` | **Graph mode** — walk the hand-drawn edges of the graph lane. No LLM. **Experimental, off by default.** See [Graph mode](#graph-mode). |
| `POST /answer` | Generate over a **caller-supplied** document set. No retrieval runs. See [Graph mode](#graph-mode). |
| `POST /evidence_pack` | **Evidence pack**: one search per sub-question, plus an optional graph walk, merged into one evidence list with provenance, coverage and gaps. Writes no answer. See [Evidence pack](#evidence-pack). |

Both `/search` and `/query` accept the same retrieval controls:

| Field | Effect |
|---|---|
| `q` | The question. Required. |
| `preset` | Apply a named bundle from `retrieval.presets`. |
| `profile` | Apply a named **execution profile**: how much work to spend on the call. See `GET /schema` (`profiles`) for the live names and what each sets, and [Execution profiles](#execution-profiles) for the rules. |
| `auto_preset` | `false` suppresses implicit code-intent preset selection, for a config-only baseline. An explicit `preset` still wins. |
| `top_k` | How many reranked chunks reach the answer (1–50). |
| `dense_top_k` / `sparse_top_k` | Candidate-pool width per lane *before* fusion (1–200). Under the `rerank_pool` cap (below) the extra candidates rank low after fusion and are cut first: send `rerank_pool: 0` with them for the reranker to see them. |
| `hyde` / `hype` | Toggle query expansion. HyDE's draft gets one attempt of `retrieval.hyde_timeout_s` seconds; past it the search runs on the raw question ([time limits](usage.md#time-limits-and-retries)). |
| `omnisearch` | Add a live-vault lane (results are not stored index records). |
| `parent_context` / `neighbor_context` | Small-to-big expansion after reranking: swap a chunk for its full section, or append a PDF hit's adjacent pages. |
| `rerank` | Method for this call: `cross_encoder`, `http`, `lexical`, `none`, or `laya` — **experimental**: refused unless `retrieval.laya.enabled`, never swapped for another method. See [Laya reranker](#laya-reranker-experimental). |
| `rerank_instruction` | **Ranking criterion** in plain language (max 2000 chars). See [Rerank instructions](#rerank-instructions). |
| `rerank_pool` | How many fused candidates, best first, reach the reranker (0–500, `0` = all), in every decompose branch. Never below `top_k`. Unset follows the profile's, then the preset's, then `retrieval.rerank_pool`, whose shipped value was selected on the dev split for the in-process MiniLM cross-encoder and applies in every rerank mode. A candidate cut here cannot be returned. The echo's `rerank_pool` is the cap applied and `reranked` the pairs scored per branch. |
| `lane_weights` | Per-lane RRF fusion weights, e.g. `{"sparse": 1.5}`. See [Lane weights](#lane-weights). |
| `lanes` | Restrict the call to a subset of the lanes (names under [Lane weights](#lane-weights)), e.g. `["sparse"]`: a lane outside the list is not run at all. It only restricts — a conditional lane (code, scope, `omnisearch`, `hype`, and `routed` under `generated_mode: route`) still needs its own trigger. An empty list or an unknown name is an error ([below](#when-a-knob-is-wrong)); the echo's `lanes_requested` and `lanes_run` show what ran. |
| `metadata_boost` | `true` / `false` forces the course/domain/tag metadata boost on or off for this call; unset follows `retrieval.metadata_boost`. |
| `scope_lanes` | `true` / `false` forces the scope lanes (`dense_scope` / `sparse_scope`) on or off for this call. The scope is detected and echoed either way; unset follows `retrieval.scope_lanes`. |
| `max_per_file` | At most this many chunks of one source file in the final list (0–50, `0` = no cap), best first. When the cap leaves fewer than `top_k`, the skipped chunks fill the tail. Unset follows `retrieval.max_per_file`. |
| `decompose` | `true` / `false` forces **query decomposition**: one generation-model call (on `/search` too) splits a multi-part question into sub-queries, each retrieved and reranked against its own text, and the branches merge by reciprocal rank so every part keeps a seat. An atomic question runs unchanged. A failed or unparseable split is the call's error, never a quiet fallback to one search. Unset follows `retrieval.decompose.enabled`; the echo's `decompose` says what ran. Its call gets `retrieval.decompose.timeout_s` seconds per attempt plus the client's retries. |
| `gate` / `gate_threshold` / `gate_scorer` | The post-rerank **relevance gate**: drop chunks scoring below a cutoff before generation, and abstain when nothing is left. Off by default; a `gate_threshold` alone turns it on for the call. See [Relevance gate](#relevance-gate). |
| `generated_mode` | `"drop"` keeps generated chunks out of this call's evidence. `"route"` does too, and lets generated hits bring the primary pages they cite into the pool, each such source carrying `found_via` ([Route mode](#route-mode)). `off` is config-only (`retrieval.generated_mode`), so a per-call `"off"` is a `422`. Unset follows the configured mode. `/compare` branches and `/evidence_pack` take it too. |
| `source_file` / `pages` | Restrict every lane to one file's primary chunks, by any stored spelling of its path (`GET /outline` lists the sources), and with `pages: [first, last]` to the chunks whose pages overlap that range. The pages `neighbor_context` adds stay inside them too, and Omnisearch does not run. Under `route`, the routed lane takes only the cited spans inside them, clipped to them; a span outside counts in no `route` field. The echo's `file_filter` repeats them, with `matched: false` when the store holds no primary chunk there: an unknown file, pages outside it, or a map. `pages` needs `source_file`. Needs `retrieval.sparse_backend: bm25s`. `/compare` branches and `/evidence_pack` take them too; `/evidence_pack` refuses them with `graph: true`. |
| `include_text` | Characters of chunk text to return (0–6000). |
| `max_sources` | Cap the number of sources returned, by rank. The cap does not change what the model reads, so the answer can cite one past it: `citations` then names it, but no source in the response carries its id. Leave the field out when you need every cited passage. |

`/query` additionally accepts `provider` and `model` (a **configured** backend
alias — endpoints and secrets can never be supplied per request),
`max_tokens` (64–8192: the answer's token budget; on a provider with a
`thinking_headroom`, that headroom is added for a model that thinks, so its text
alone can run past `max_tokens`), `retrieve_only`, and `audit_mode` (`off`,
`deterministic`, `gated` or `full`): the [citation audit](#citation-audit) for
this answer, beating `generation.audit_mode`; ignored with `retrieve_only`.
`/answer` and query-mode `/compare` take `audit_mode` too.

`/query`, `/query/stream` and `/answer` also take `effort`: the thinking effort for
this answer (`none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`), on the
backend the call uses (`provider`/`model` when given, else the running one). A level
that backend does not take stops the call before any model runs, as an unknown
`provider` does: `/query` and `/answer` answer `ERROR` ("Generation configuration
failed: …", naming the levels it does take) and `/query/stream` ends in `error`. For a
Claude backend the levels follow the model; for an OpenAI-compatible backend they
are its `providers:` entry's `reasoning_efforts` list, sent as `reasoning_effort`.
`GET /providers` lists each backend's levels as `efforts` (empty when it takes none).

!!! warning "`max_tokens` and citations"
    A very small `max_tokens` can truncate the citation footer and drop the
    answer's confidence to `UNKNOWN`. Leave a few hundred tokens of room.

With `generation.verify_citations` on (or a [citation audit](#citation-audit) mode
that runs the LLM pass), `/query` and `/answer` also return the second
pass's result: `verification` (`overall`: `PASS`, `FLAG` or `UNKNOWN`, plus its
`verdicts`) and `supported` on each citation. Off (the shipped default), both are
`null`. The verdict is reported only: it never changes the answer or its confidence.

### Streaming answers

`POST /query/stream` takes the same body as `POST /query`. It sits behind the same
bearer token and Host/Origin checks, and applies profiles and `audit_mode` the same
way. It answers `text/event-stream`, so a client can show the answer while the
model writes it. Each event has an SSE `event:` name and one JSON object as its `data:`.

| Event | When | `data` |
|---|---|---|
| `retrieval` | Once, after retrieval, before generation. | `{"sources": [...], "retrieval": {...}}`, in the shapes `/query` returns. No source is marked `cited` yet. |
| `delta` | Zero or more times, as the model writes. | `{"text": "..."}`: the next piece of display text. The server withholds any `<think>` reasoning block (also one split across pieces, or never closed) and the `CONFIDENCE:` line, and drops no other text. Only what may still turn into one of those is held back: a partial tag, or an unfinished line that starts like the label. It is sent as soon as the next piece shows it is ordinary text. `done` stays the authority. |
| `stage` | Only with `"progress": true` in the body: once, after the last `delta`, when the [citation audit](#citation-audit) starts (never with `audit_mode` off). | `{"stage": "checking"}`. |
| `done` | Once, last. | The complete object `POST /query` would have returned: `answer`, `confidence`, `citations`, `sources`, `retrieval`, `generation`, `verification`, `audit`, `warnings`. `generation.streamed` is `true` when the text arrived as a stream and `false` when it came in one piece. Render the final answer from this event, and mark it unfinished when `generation.truncated` is `true` (it stopped at max_tokens). |
| `error` | At most once, in place of `done`. Nothing follows it. | `{"error": "...", "status": ...}`. `error` is the message `/query` puts in its `ERROR` answer. `status` is `400` for a bad request, `409` for route mode without its sidecar, the provider's own HTTP status for a generation failure that has one (`401` bad key, `429`, ...), `500` for anything unexpected, and `null` otherwise. An error the provider reports inside a stream it already opened (Anthropic's `overloaded_error`, for one) has no HTTP status of its own: `null`, with the provider's error type in the message. A Claude stream that ends before the API finished the message, and an OpenAI-compatible endpoint that answers `stream: true` without streaming (whose error names `stream: false` as the fix), end in `error` too, never in a `done` with a cut-off or empty answer. |

- With `retrieve_only: true`, the stream is `retrieval` then `done`, with no `delta`.
- A backend that cannot stream sends its whole text as one `delta`, then `done`
  with `generation.streamed: false`. That covers a backend with no streaming
  client and a `providers:` entry marked `stream: false`.
- A refusal or provider error that comes after some `delta` events still ends in
  `error`. Drop the partial text you showed.
- A comment line (`: ping ...`) arrives every 15 seconds, between events too, so
  proxies keep the connection open. SSE clients ignore comments.
- Every line ends in CRLF (`\r\n`). A hand-written `fetch()` reader must split
  events on a blank line with either line ending, not on `"\n\n"` alone.
- Failures before the stream opens keep their HTTP status, as on `/query`: the
  guard's `400`/`401`/`403`, `422` for a malformed body, and `503` while the
  pipeline is not ready.
- `EventSource` cannot send a POST body. Read the stream with `fetch()` and its
  body reader, or with `curl -N`:

```bash
curl -N -X POST http://127.0.0.1:8051/query/stream \
     -H "Content-Type: application/json" -d '{"q": "What is ARIMA?"}'
```

### Citation audit

`generation.audit_mode` sets how much checking an answer's citations get. It is
opt-in: the shipped config runs no audit. Free deterministic checks come first;
the LLM pass (one more call that reads the answer against all of its sources and
judges each citation) runs only where the mode says so. A call picks its own mode
with the request field `audit_mode` on `/query`, `/answer` and query-mode
`/compare`, or through a [profile](#execution-profiles) that sets it:

| mode | deterministic checks | LLM pass (`_verify`) | `verification` | `audit` |
|---|---|---|---|---|
| off | no | no | `None` | `None` |
| deterministic | yes | no | `None` | set, `escalated: false`, `overall: None` |
| gated | yes | only if `flagged` and at least one in-range citation exists | set only when escalated | set |
| full | yes | every answer with at least one in-range citation (today's rule) | as today | set, `escalated: true` when it ran |

`None` is JSON `null`. "As today" is the `verification` shape described above.
An answer with no sources returns before any of this, with `audit: null`.

The mode is configured in `generation:`. `audit_mode: null` (the shipped default)
keeps the legacy switch's meaning: `verify_citations: true` runs `full`, `false`
runs `off`. Write `"off"` quoted: YAML reads a bare `off` as a boolean, and a
boolean mode is a startup error, as is an unknown mode or a mode other than
`full` next to `verify_citations: true`.

The deterministic checks, each a `reasons` entry when it fires:

- `out_of_range`: a marker outside `1..` the number of sources. It never becomes
  a citation; `audit.dropped_markers` lists it.
- `uncited`: no marker in range, and the answer contains neither of the two
  fixed abstention sentences ("Your notes don't cover this directly." and the
  no-sources answer).
- `low_coverage`: a citation whose best citing sentence shares less than
  `generation.audit.min_coverage` (ships at 0.5) of its content words with the
  cited chunk. This is a filter for which answers get the LLM audit, not a
  guarantee: a sentence can reuse a chunk's words and still misstate it.

The `audit` object:

| Key | Meaning |
|---|---|
| `mode` | The mode that ran: `deterministic`, `gated` or `full`. |
| `flagged` | `true` when any deterministic check fired. |
| `reasons` | The checks that fired, from `out_of_range`, `low_coverage`, `uncited`, in that order. |
| `checks` | One `{"n", "coverage", "flag"}` per measured in-range citation: `coverage` is the share of the best citing sentence's content words found in source `n`, `flag` is `coverage` below `min_coverage`. |
| `dropped_markers` | The out-of-range marker numbers. |
| `uncited` | Whether the `uncited` check fired. |
| `escalated` | `true` when the LLM pass ran. |
| `overall` | After the LLM pass, computed from its verdicts, never copied from the model's own `overall`: `UNKNOWN` if the pass failed or returned no verdicts, `FLAG` if any in-range citation is judged unsupported, `PASS` if every in-range citation has a verdict and all are supported, else `UNKNOWN`. `null` when the pass did not run. |
| `error` | Why the LLM pass failed, as `<ExceptionType>: <message>`; `null` otherwise. |

`verification` and `citations[].supported` are unchanged and come from the LLM
pass only: `verification` is exactly what the model wrote, and both stay `null`
whenever the pass does not run. A citation's `supported` is also `null` when the
pass gave no readable verdict for it.

The LLM pass is fail-soft: a failed pass (an error from the model call, or a
reply with no parseable JSON object) never costs the answer. `verification` is then
`{"overall": "UNKNOWN", "verdicts": []}`, `audit.overall` is `UNKNOWN`, and
`audit.error` says why.

### Execution profiles

A **profile** is a named bundle of request fields: it says how much work to spend
on a call, where a preset says what shape the question has. `GET /schema` lists
the live names and the fields each one sets (`profiles`); they come from the
top-level `profiles:` block of `config.yaml`, and a config without that block gets
the shipped ones:

| Profile | For |
|---|---|
| `fast` | Lookups and file discovery: no reranker (`rerank: none`), no automatic preset, no HyDE, query decomposition or relevance gate, no Omnisearch or HyPE lane, and no citation audit. |
| `balanced` | The configured defaults plus the free deterministic citation checks on `/query` and `/answer`. It also pins the rerank pool at the shipped cap, which the defaults already apply unless your config sets another. |
| `strict` | An answer that will be quoted: the full rerank pool (`rerank_pool: 0`) and the `full` citation audit. |
| *(none)* | The configured defaults: as shipped, a capped rerank pool and no citation audit. |

- **Precedence**, per call: an explicit request field beats the profile, which
  beats the preset, which beats the configured defaults.
- A profile fills only the fields you omit. An explicit `null` counts as set, so
  for that field the preset's or the configured value applies, not the profile's.
- A profile's `gate` is not filled when the call sends a non-null
  `gate_threshold` or `gate_scorer`: either one turns the gate on by itself, and
  the gate's own rules decide.
- A per-call `lane_weights` replaces a profile's `lane_weights` whole; the call's
  map then merges lane by lane over the preset's and the configured maps, as
  [usual](#lane-weights).
- `fast` suits `/search` and a graph-off `/evidence_pack`. A graph-on pack under
  `fast` is a `400` (see [Evidence pack](#evidence-pack)). While `evidence_pack.min_score` is set, a pack under `fast`
  is a `400`, because that floor needs a scoring rerank mode: send an explicit
  `rerank`, which beats the profile, or leave the profile out.
- Profile names are letters, digits, `_`, `.` and `-`. Quote a name YAML would
  read as a number or a boolean (`"1"`, `"on"`).
- `/search`, `/query`, `/answer`, `/evidence_pack` and each `/compare` branch take
  `profile`. `/answer` runs no retrieval, so only the profile's `audit_mode`
  applies there; in a `/compare` tree a branch takes its profile's retrieval
  fields and the tree's `audit_mode` governs generation.
- The echo's `profile` is `{name, applied}`: the fields the profile filled. On
  `/search`, `/query` and `/answer`, `GET /history` records the same
  (`retrieval.profile.applied`); a `/compare` entry keeps its branches as sent.
- An unknown name is refused as any other bad value is on that endpoint
  ([below](#when-a-knob-is-wrong)); `/answer` answers `400`.

### When a knob is wrong

A per-call retrieval knob with a bad **value** is never a silent no-op, and it
is not a `400` either: `/search`, `/query` and `/compare` answer **HTTP 200**
with the reason in the body, so a caller handles it where it handles any other
retrieval failure.

| Endpoint | How the error appears |
|---|---|
| `POST /search` | A top-level `error` string, with `results: []` and `retrieval: {}`. |
| `POST /query` (generated and `retrieve_only` alike) | `confidence: "ERROR"` and the message in `answer`, with no citations or sources. `Bad request: …` for a bad value, `Reranking failed: …` for a reranker that failed or refused, `Retrieval failed (<ErrorType>: …)` for anything else. |
| `POST /compare` | That branch's `error` — `Bad branch configuration: …`, `Reranking failed: …` or `Retrieval failed (…)` — with `retrieval_error: true`. The other branches still run and report normally. |

A bad value is: an unknown `preset`; an empty or unknown entry in `lanes`; an
unknown lane or a negative weight in `lane_weights`; an unknown `rerank` mode,
or one that is refused (`laya` while `retrieval.laya.enabled` is off); a gate
that cannot work — no threshold anywhere, `rerank: none` under the
`rerank_score` scorer, an unknown `gate_scorer`, or a scorer other than the
configured one without its own `gate_threshold`; `decompose` together with
the gate, which would judge chunks scored against sub-queries;
`generated_mode: "route"` on a server with no `retrieval.route` block or with
the tantivy sparse backend; or `pages` without `source_file`, a `pages` range
that is not `1 <= first <= last`, or `source_file` on the tantivy sparse
backend.

A wrong **type** is different: `top_k: "ten"`, `lanes: "sparse"` (a string, not
a list), a non-numeric `gate_threshold` — or a number outside a field's
documented range — is rejected by request validation before retrieval runs, as
FastAPI's usual `422` with a `detail` list.

An unknown **name** is ignored for now, and the answer says so. A misspelled
field, or one that belongs to another route (`max_tokens` on `/search`), changes
nothing, and `/search`, `/query`, `/query/stream`, `/answer`, `/evidence_pack`,
`/compare`, `/compare/stream` and `/graph/expand` name it in `warnings`, a list of
strings beside the results. A `/compare` tree gets one string for itself and one for
each branch that has such a field, with the branch's `id`. The sent value is not
repeated. When there is nothing to report, `/query`, `/query/stream` and `/answer`
send `null`, and the others leave `warnings` out. An answer with an error status
(`400`, `409`, `422`, `503`) and a stream's `error` event carry no `warnings`. **A
coming release will refuse such a request with a `422`**, so fix the caller when you
see one. `POST /config` still ignores an unknown field without a word.

Two habits follow. Read `error` / `confidence` before reading `results` or
`sources`: an empty list that comes with an `error` is a rejected request, not
a gap in the corpus. And change the knob rather than resending the same body.

The rest keep their real status codes. [`/graph/expand` and `/answer`](#graph-mode)
answer `400` for a bad seed or document list, and `/compare` answers `400` for
duplicate branch ids or too many query-mode branches. A `route` the server
cannot serve is a `409` ([Route mode](#route-mode)). A generation failure on
`/query` is also reported in the body (`confidence: "ERROR"`), but keeps the
`sources` and `retrieval` that were already retrieved.

### Route mode

Under `generated_mode: route`, generated chunks are kept out of the evidence as
under `drop`, and they become routers. The routed lane searches the generated
rows (a dense pass and a sparse pass, plus the generated parents the `hype`
lane found), looks up the primary pages each hit cites, and
brings those pages into the pool, where they fuse and rerank like any other
candidate. Its fusion weight is the `routed` entry of `retrieval.lane_weights`
or a per-call `lane_weights` ([Lane weights](#lane-weights)); in search, a `lanes` list
without `routed` runs route as `drop` (the routed lane does not run), but a graph walk
under route still swaps the walked maps for their routed primaries. The block
`retrieval.route` holds the sidecar
path and the lane's caps: `router_k`, `per_target`, `max_targets` and
`max_new`. Read them from `config.yaml`.

- **`found_via`.** Each source the lane brought in carries
  `[{id, label}]`: the generated chunks whose cites found it. Every other
  source, and every source in another mode, has `[]`. Cite the source, never
  the map.
- **The sidecar.** `retrieval.route.pointers_file` maps each generated chunk id
  to the spans it cites, `{source_file, page_start, page_end}` (null pages for a
  whole-file cite), and lists the unrouted ids with a reason. Build it with
  `python main.py route-pointers` or the console's `route_pointers` job. It
  reads the chunk JSONLs and the vault and writes no store. `:8051` loads it
  once at startup, in every mode, whenever the `retrieval.route` block is set
  and the file exists, so restart `:8051` after a build. Each vault has its
  own.
- **The `409`.** While the store held generated rows at startup and no sidecar
  is loaded, a per-call `"route"` is HTTP **409** with
  `{"detail": {"error": "…"}}`, and the error names the build. This is a real
  status, unlike [a bad knob](#when-a-knob-is-wrong). It applies on `/search`,
  `/query` (with and without `retrieve_only`), `/evidence_pack` and `/compare`.
  On `/compare`, one `route` branch fails the whole request, after the earlier
  branches ran, so their results are lost too. With zero generated rows, route
  runs without a sidecar. Route also needs `retrieval.sparse_backend: bm25s`,
  and tantivy is refused first: on tantivy a per-call route is the knob error
  above, never the `409`, whose sidecar build could not make it route.
- **A configured route** refuses to start under the same condition:
  `/health` is `failed` with `RouteUnavailableError`, and its `hint` names the
  build. A configured route with no `retrieval.route` block, or with the
  tantivy sparse backend, fails to start too.
- **Coverage.** A ready `GET /health` and `GET /schema` (under
  `provenance.generated_mode`) carry `route`:
  `{generated_rows, with_pointers, sidecar}`. These are the rows stamped
  generated, how many of them the sidecar routes, and the loaded sidecar's path
  (null when none is). Agent files and other rows the sidecar cannot read stay
  unrouted, so `with_pointers` below `generated_rows` is normal. The key's
  presence is the capability probe: a server without it predates route mode.
  It shows that the server knows route mode and whether a sidecar is loaded,
  not that a call can route: with no `retrieval.route` block, or on tantivy, a
  per-call route still fails.
- **What routed.** Each call's echo carries `retrieval.route`; see
  [the retrieval echo](#the-retrieval-echo). Generated rows indexed after the
  sidecar was built count as `unrouted` until it is rebuilt and `:8051`
  restarted.

### Inspect and discover

| Endpoint | Purpose |
|---|---|
| `GET /health` | `{ready, state, uptime_s, version, commit, warm_error, generated_mode?, route?, error?}`. `version` is the product version; `commit` the git commit the process started from (null outside a git checkout). `warm_error` is null unless `retrieval.warm_on_boot` is on and its warm-up failed ([Readiness](#readiness-and-failure)). `generated_mode`, present once `ready`, is `retrieval.generated_mode` as the pipeline resolved it. `route`, present once `ready`, is route coverage, `{generated_rows, with_pointers, sidecar}` ([Route mode](#route-mode)). `state` is `ready`, `loading`, or `failed` — see [Readiness](#readiness-and-failure). |
| `GET /schema` | Machine-readable capability map: request fields, branch limits, the live preset registry, the [execution profiles](#execution-profiles) (`profiles`), and the endpoint map. `provenance.generated_mode` describes each mode and carries the same `route` coverage. |
| `GET /config` | Live retrieval defaults, the preset registry, the active reranker, and generation provenance. It omits `retrieval.rerank_pool`, the reranker backend, `retrieval.warm_on_boot`, the citation audit settings and the profiles: read the profiles from `GET /schema`, the cap and backend a call applied from its echo (`rerank_pool`, `reranker_backend`), the configured cap, backend and audit settings from the console's `GET /api/settings`, and `retrieval.warm_on_boot` from `config.yaml`. |
| `POST /config` | Change retrieval defaults on the **warm** pipeline with no restart. `persist: true` also rewrites `config.yaml` and requires operator authorization. |
| `GET /providers` | Configured generation backends: protocol, endpoint, default model, the *name* of the environment variable holding each key, readiness flags, and `efforts`, the `effort` levels each takes. `active` adds the running backend's `effort` and `efforts`. Never returns a secret value. |
| `GET /chunks/{chunk_id}` | Fetch the current evidence record behind a stable id returned by `/search`, `/query` or `/compare`. |
| `GET /stats` | Corpus size with per-domain and per-file-type breakdown, plus `latency`: p50/p95 per endpoint, total and per stage, over the recent in-memory calls, so a caller can price a call before making it. |
| `GET /outline` | What the vault holds, for an agent that does not know it: `groups` of the primary sources by `domain` and `course`, each with `file_type`, `chunks` and `pages`, paged over sources (`limit`, `offset`; `total` counts the matches; `domain` filters exactly, `course` as a substring), and `maps`, the generated files, whole and apart. Built when `:8051` starts. See [Start from the outline](agents.md#start-from-the-outline-when-you-do-not-know-the-vault). |
| `GET /outline/{source}` | One file's outline: a source's `chapters` (`chapter`, `page_start`, `page_end`, `chunks`), or a map's `concepts`, each with the primary spans it cites. `404` for a file the index does not hold and for an agent-instruction file; `503` while no bm25 index is built. |
| `GET /history` | The last `/search`, `/query`, `/answer` and `/compare` calls (newest first, in-memory): question, the knobs the caller set, the call's `retrieval` (the full echo on `/search` and `/query`; on `/answer` the document count and any `profile`; on `/compare` its mode and branch ids), confidence, timing. |
| `GET /omnisearch` | Raw live-vault results, bypassing the index. |

### Evidence ids

Every source carries a **stable evidence id** so results can be dereferenced:

```json
{
  "sources": [
    {
      "id": "<stable-evidence-id>",
      "origin_id": "<indexed-chunk-id>",
      "lookup_available": true,
      "n": 1,
      "label": "<source label>",
      "cited": true,
      "provenance": "source"
    }
  ],
  "retrieval": {"preset": "code", "rerank_top_k": 10, "hyde_used": false,
                "reranker_model": "<resolved-reranker>"},
  "generation": {"backend": "<provider-name>", "protocol": "<wire-protocol>",
                 "model": "<resolved-model>", "usage": {},
                 "served_model": "<model-that-answered>", "fallback": null,
                 "stop_reason": "end_turn", "truncated": false,
                 "sources_dropped": null}
}
```

- On a generated answer (`/query`, `/answer`, the `done` event of `/query/stream`,
  each query-mode `/compare` row), `generation.model` is the model asked for and
  `served_model` the one that wrote the answer. They differ when a routing proxy
  picks the model, or when the server-side refusal fallback answers for a Claude
  model that declined: `fallback` is then `{"from": <asked>, "to": <served>}`,
  else `null`. `served_model` is `null` when no model was called (the fixed answer
  when no source reached the generator). `usage` counts every attempt of the call,
  a declined one included.
- `sources_dropped` is `null` while `generation.max_context_chars` is off. With it
  set, it is how many retrieved sources were left out of the prompt to stay under the
  cap (`0` when all fit). The cap keeps sources in rank order and always sends the
  first, cut to fit if it alone is over.
- `stop_reason` is why the model stopped, in Anthropic's names (`end_turn`,
  `max_tokens`, ...; an OpenAI-compatible `length` reads `max_tokens`), or `null`
  when the provider gave none. `truncated: true` means the answer stopped at the
  max_tokens it was sent (`max_tokens`, plus the provider's `thinking_headroom`
  for a model that thinks): it is cut off, so show it as unfinished. Its
  confidence is usually `UNKNOWN`, because the `CONFIDENCE:` line was never written.
- `lookup_available: true` → `GET /chunks/{id}` resolves it.
- `provenance` is `authored`, `source` or `generated`, by the rule in
  [Evidence pack](#evidence-pack).
- `found_via` is `[{id, label}]` for a source that the
  [routed lane](#route-mode) brought in: the generated chunks whose cites
  found it. It is `[]` for every other source.
- Parent-expanded sections use `parent:<id>` and report the indexed child as
  `origin_id`, so overlap is computed from the text each branch actually received.
- Live Omnisearch excerpts use a content-derived `live:<hash>` id and set
  `lookup_available: false`, because they are not stored index records.

### The retrieval echo

Every `/search` and `/query` response carries `retrieval`: what actually ran, as
opposed to what was asked for. Most keys restate an effective setting
(`preset`, `rerank_mode`, `lane_weights`, `metadata_boost`, …). These report how
the call went:

| Key | Meaning |
|---|---|
| `timings` | Milliseconds per stage of this call: `preset`, `scope`, `hyde`, `embed`, one `lane.<name>` per lane that ran, `fuse`, `boost`, `rerank`, `gate` (only on a call that gates), `parent`, `neighbor` and `total`. A stage that did not run is absent, not zero. On `/query` the generation stages (`generate`, `parse`, `verify`) are in `generation.timings`. |
| `lanes_requested` | The `lanes` list the caller sent, sorted; `null` when none was sent. |
| `lanes_run` | `{lane: candidates it returned}` for every lane that ran. A lane missing here did not run — it was not asked for, or its trigger did not fire. |
| `lanes_failed` | Lanes that errored on this call (the HyPE lane today), listed so a lane that failed is never mistaken for one that found nothing; the search ran without them. A missing HyPE collection is a skipped lane, not a failed one. `hype` itself reports whether the lane ran, not whether it was switched on. |
| `rerank_pool` / `reranked` | The rerank pool cap this call applied (`0` = none; never below `top_k`), and the pairs the reranker scored per branch, the original question's first (`0` under `rerank: none`). `candidates` is the fused pool before the cap. |
| `profile` | `{name, applied}` when the call named a [profile](#execution-profiles): the fields it filled. Absent otherwise. |
| `cold` | `true` when this call loaded the Chroma collection, the BM25 payload, the cross-encoder or the Laya checkpoint. When a BM25 index file exists, the service loads the collection and the payload at startup, before `/health` reports `ready`; the cross-encoder and the Laya checkpoint load on the first search that uses them (the cross-encoder at boot instead when `retrieval.warm_on_boot` is true), so that search's `timings` are a one-off spike, not steady state. |
| `hyde_cache` | Why the HyDE text is what it is: `off` (HyDE not used on this call), `bypass` (a code-intent signal skipped it), `hit` (draft replayed from the cache, no LLM call), `miss` (written fresh and stored), `nocache` (written fresh, no cache attached), `error` (the LLM failed, so the raw query was used). |
| `gate` | What the relevance gate did: `{"enabled": false}` when it did not run, otherwise `{enabled, scorer, threshold, kept, dropped, abstained}`. See [Relevance gate](#relevance-gate). |
| `route` | Under `generated_mode: route` only, and absent otherwise: what the [routed lane](#route-mode) did, summed over every retrieval of the call (a decomposed search runs one for the question plus one per sub-query). `router_hits` counts the generated hits, `routed` those the sidecar has targets for, and `unrouted` those it has none for (or every hit, with no sidecar). `targets` counts the distinct cited spans taken (at most `retrieval.route.max_targets` per retrieval), `targets_missing` the cited spans not in the store: the file is not indexed, or no primary row lies in its pages (such a span takes no `max_targets` slot), and `new` the routed chunks no other lane had found (at most `retrieval.route.max_new` per retrieval). The caps hold per retrieval, so a decomposed call can exceed them, and a span two retrievals took counts in both. Each `/compare` branch's `retrieval` carries its own. On `/evidence_pack` it is `retrieval[i].route`, beside `retrieval[i].graph_route` for the walk. |

`GET /history` keeps each recent call's echo, with its `timings` repeated at the
top level of the entry.

### Comparison trees

`POST /compare` takes a question, `mode: search|query`, and a bounded list of
named branches. Read the live `/schema` for current limits.

The response contains every branch plus `comparison`: common and branch-unique
source ids, per-branch ranks, rank spread, and pairwise overlap. It
**intentionally does not compare raw scores**, because cross-encoder logits,
lexical scores, HTTP reranker scores and fused RRF values are on different
scales and a shared axis would be meaningless.

Branches differing only by provider/model reuse one exact evidence set, which
makes a backend comparison about answer behaviour rather than retrieval noise. A
generation failure stays on its branch; a retrieval or reranker failure marks
that branch as a retrieval error without discarding successful siblings.

Retrieval runs one branch at a time, since the branches share the cross-encoder.
In `query` mode the generation calls then run concurrently, one worker per branch,
so a tree of three models takes about as long as its slowest model. A local server
that answers one request at a time queues them. The rows stay in request order. Each query-mode row's `generation` carries `ms`, its own call's wall-clock
time, beside `usage` (input and output tokens, when the backend reports them).
`ms` is absent when the call never ran (a configuration error).

```bash
curl -s -X POST http://127.0.0.1:8051/compare \
  -H "Content-Type: application/json" \
  -d '{
    "q": "What does the retention policy say about backups?",
    "mode": "search",
    "branches": [
      {"id": "baseline", "label": "Config baseline", "auto_preset": false},
      {"id": "concept",  "preset": "concept"},
      {"id": "lexical",  "rerank": "lexical"}
    ]
  }'
```

### Streaming comparison trees

`POST /compare/stream` takes the `/compare` body and answers `text/event-stream`.
The 400s for duplicate branch ids or too many query branches, and the 503 while the
pipeline loads, come back before the stream opens, as plain HTTP errors.

| Event | When | Data |
|---|---|---|
| `branch_retrieval` | Once per branch, in request order, as its retrieval finishes. Retrieval runs one branch at a time, so every branch's comes before any answer. | `{"branch": id, "sources": [...], "retrieval": {...}}`. No source is marked cited yet. |
| `branch_delta` | Zero or more per query-mode branch, interleaved across branches: they write at the same time. | `{"branch": id, "text": "..."}`: display text, as on `/query/stream` (no `<think>` block, no `CONFIDENCE:` line). |
| `branch_done` | Once per branch: right after its retrieval for a branch with nothing to generate (search mode, or an error), else when its answer is finished. | `{"branch": id, "row": {...}}`: that branch's `/compare` row. A branch's own failure is in its row's `error`. |
| `done` | Once, last. | The complete `/compare` response. |
| `error` | At most once, in place of `done`, for a failure of the whole request. | `{"error": "...", "status": ...}`: `409` when route mode has no sidecar, `500` for anything unexpected. |

A client that hangs up stops each branch at its next piece of text, where it closes
its own LLM stream. A call that sends no text runs to its end first: the audit's
verify pass, and the single call of a backend marked `stream: false`. The stream sends a keep-alive comment every 15 s. `POST
/compare` stays the call for one JSON answer (and the MCP tool).

### Comparison options

Building a valid `/compare` call by hand means reading `presets` and
`rerank_modes` from `/schema` and the backends from `/providers`, joining the
three, and re-deriving the branch caps from a sentence of English.

`GET /compare/options` returns the joined result: per dimension, a list of
branch objects that can be posted to `/compare` unchanged.

```bash
curl -s http://127.0.0.1:8051/compare/options
```

```json
{
  "branch_limits": {"min": 2, "search": 6, "query": 3},
  "dimensions": {
    "preset":   {"mode": "search", "branches": [{"id": "baseline", "auto_preset": false}, ...]},
    "profile":  {"mode": "search", "branches": [{"id": "profile_fast", "profile": "fast"}, ...]},
    "reranker": {"mode": "search", "branches": [{"id": "rerank_lexical", "rerank": "lexical"}, ...]},
    "provider": {"mode": "query",  "branches": [{"id": "provider_x", "provider": "x",
                                                 "available": false,
                                                 "unavailable_reason": "..."}]},
    "model":    {"mode": "query",  "branches": [{"id": "model_claude_claude-haiku-5-5",
                                                 "label": "Claude Haiku 5.5",
                                                 "note": "$0.10 / $0.50 per MTok",
                                                 "provider": "claude",
                                                 "model": "claude-haiku-5-5",
                                                 "available": true,
                                                 "unavailable_reason": null}, ...],
                                   "problems": []}
  }
}
```

The `model` dimension has one branch per entry of each provider's `models:` list
(plain ids or `{id, label, note}` in `config.yaml`), in the list's order. Like the
`provider` dimension, it includes an unavailable provider's models and marks them
`available: false` with the same `unavailable_reason`. A model id's characters that
a branch id cannot hold become `-`. `/compare` ignores the extra keys (`note`,
`available`, `unavailable_reason`, `efforts`) and does not warn about them, so a
branch can be posted as it is. `problems` names any `models:` item that could not be
read, rather than dropping it without a word.

Unavailable backends are **included and marked** rather than dropped, so a
caller can explain why one is missing instead of silently omitting it. The
`baseline` branch (config defaults, `auto_preset: false`) is first in the preset
dimension because a comparison without it has nothing to be measured against.

The `reranker` dimension is built from the rerank modes themselves and, unlike the provider
dimension, carries no `available` flag. It lists the experimental `laya` mode whether or not that
is enabled; while it is off, that branch fails with its `Reranking failed:` error (the siblings are
unaffected), so leave it out unless the feature is on.

### Rerank instructions

A cross-encoder answers "how relevant is this passage to this query" — but
*relevant for what* is left implicit, and the model's answer comes from whatever
it was trained on. Two passages can be equally on-topic while only one is the
kind of thing you wanted: a worked procedure rather than a definition, a primary
source rather than a summary, code rather than prose about code.

`rerank_instruction` states that criterion explicitly and applies it **at
ranking time**:

```bash
curl -s -X POST http://127.0.0.1:8051/search \
  -H "Content-Type: application/json" \
  -d '{"q": "how do I rotate credentials",
       "rerank_instruction": "prefer worked procedures and runnable examples over definitions"}'
```

Two properties worth relying on:

- **It reweights, it never filters.** Retrieval already built the candidate pool
  against your real question. The instruction only changes the text the reranker
  scores against, so it reorders that pool and cannot remove anything from it.
- **It is routed per mode, and the echo tells you which happened.**

| Mode | Effect |
|---|---|
| `cross_encoder` | Joined to the question; the model reads the pair together. This is the lane it is for. |
| `http` | The same joined text goes to the external service — the only channel the `/v1/rerank` shape offers. |
| `lexical` | **Ignored by design.** Lexical scoring is query-term coverage; folding a sentence of instruction into the term set would dilute every real query term. |
| `none` | Nothing is scored at all. |
| `laya` | **Ignored by design.** The query goes into Laya's own question, the exact wording its checkpoint was fine-tuned on; a prepended instruction would change the input it was trained on. |

The retrieval echo reports `rerank_instruction` and `rerank_instruction_applied`,
so a no-op is visible rather than looking like a setting that took effect. Send
`""` to disable a configured instruction for one call.

Config: `retrieval.rerank_instruction` (blank = off) and
`retrieval.rerank_instruction_format` — `prefix` (the instruction, a newline,
then the question; works with any cross-encoder because it simply reframes the
scored text) or `instruct` (the labelled `<Instruct>/<Query>` form, only for a
reranker documented to expect it).

### Lane weights

Fusion is Reciprocal Rank Fusion over every lane that ran. The lanes:

| Lane | When it opens |
|---|---|
| `dense` / `sparse` | Always. Vector and BM25. |
| `dense_code` / `sparse_code` | On code-intent queries, filtered to the configured code file types. |
| `dense_scope` / `sparse_scope` | When `retrieval.scope_lanes` (or a call's `scope_lanes`) is on and the query names a domain or a content type, filtered to that scope. The lanes ship off; the scope is detected and echoed either way. |
| `omnisearch` | When the live-vault lane is enabled and reachable. |
| `hype` | When the hypothetical-question collection exists and the lane is on. |
| `routed` | Under `generated_mode: route`: the primary pages that generated hits cite. See [Route mode](#route-mode). |

A document's fused score is the sum over lanes of
`weight(lane) / (rrf_k + rank_in_that_lane)`. Every weight defaults to `1.0`,
so an untouched config is plain unweighted RRF.

Set defaults in `retrieval.lane_weights`, per preset inside
`retrieval.presets.*`, or per call. All three **merge lane by lane**, so setting
one lane leaves every other lane where it was.

A weight of `0` is not an off switch: the lane still contributes candidates to
the pool, it just stops influencing the fused order. A candidate found only by a
zero-weighted lane ranks last in that order, so the rerank pool cap
(`rerank_pool`) cuts it first and it may never reach the reranker. To drop a
lane, turn the lane off.

An unknown lane name or a negative weight is an error, never a setting that
silently does nothing: it comes back as HTTP 200 with an `error` field (see
[When a knob is wrong](#when-a-knob-is-wrong)), and a non-number is a `422`. The
retrieval echo reports every lane's effective weight, so the ones you did not
override are visible too.

!!! tip "Tune these against an eval, not by feel"
    `main.py bench run` scores labelled questions per named configuration; a
    configuration in `eval/configs.yaml` can set `lane_weights` like any other
    search override. See [Evaluation](evaluation.md).

### Relevance gate

Reranking orders the candidate pool, but it never says "none of these answers
the question": the top-k always reaches the generator, however weak. The
relevance gate is the decision step in between. After the rerank it scores each
chunk against the **original** question (never the HyDE text, which is a
hypothetical answer), drops the ones below a threshold, and, on `/query`,
abstains when nothing is left. It runs before parent/neighbor expansion, so
expansion never pads the context of a chunk the gate rejected.

It is **off by default**: configure it under `retrieval.relevance_gate`, or
drive it per call.

| Field | Effect |
|---|---|
| `gate` | `true` / `false` forces the gate on or off for this call; unset follows `retrieval.relevance_gate.enabled`. |
| `gate_threshold` | The cutoff: a chunk scoring *below* it is dropped. A finite number in the **scorer's own units**. It beats the configured threshold, and sent alone it turns the gate on for this call. |
| `gate_scorer` | `rerank_score` or `laya`; unset follows `retrieval.relevance_gate.scorer`. An unknown name is an error even while the gate is off. |

The scorers are not interchangeable:

| Scorer | Reads | Notes |
|---|---|---|
| `rerank_score` | The active reranker's own score, already on each chunk. | Free, and the baseline any learned gate has to beat. Its unit is that reranker's scale (a cross-encoder emits logits, `lexical` a coverage score), so a threshold means something for **one** reranker only. It needs a scoring rerank mode: `none` scores nothing, and a gate over it is an error, never a pass-through. |
| `laya` | P(relevant) in [0, 1] from the experimental Laya scorer. | **Experimental.** Needs `retrieval.laya.enabled`, the `laya` package and a checkpoint (see [Laya reranker](#laya-reranker-experimental)), and is never quietly replaced by `rerank_score`. |

A scorer other than the configured one must come with its own `gate_threshold`,
because the configured threshold is in the configured scorer's units.

When nothing passes, `POST /query` **abstains**: the fixed "nothing relevant"
answer at `LOW` confidence, no citations, no sources, and **no LLM call**.
`POST /search` returns whatever survived, possibly nothing. Either way the echo's
`gate` key says what happened: `{enabled, scorer, threshold, kept, dropped,
abstained}`, or `{"enabled": false}` when the gate did not run. `abstained` is
`kept == 0`, also when retrieval itself found nothing.

Misconfiguration is an error, never a pass-through. In config, an enabled gate
with no threshold, or an unknown scorer, fails the pipeline build, so
[`/health` reports `failed`](#readiness-and-failure) instead of the service
coming up half-configured. Per call, a gate with no threshold anywhere, a
`rerank_score` gate over `rerank: none`, an unknown `gate_scorer`, or a different
scorer without its own threshold is
[answered with an `error`](#when-a-knob-is-wrong). `gate_threshold` must be
finite, since a non-finite cutoff would keep or drop everything.

`/compare` branches that differ only by the gate do not share an evidence set.
There is no console switch for the gate. Choose its threshold on the dev split of
the [eval bench](evaluation.md#the-relevance-gate-and-the-laya-reranker) first;
the starting values in `eval/configs.yaml` are starting points, not tuned ones.

### Graph mode

!!! warning "Experimental — off by default"
    Graph mode ships behind `graph.enabled: false`. It works and is covered by
    tests, but it is experimental, so it is not part of the default workflow. While the flag is off,
    `POST /graph/expand` answers `503` naming the key to set; `/query` and
    `/search` are unaffected, and the graph lane still competes in ordinary
    retrieval. Turn it on in the management console under **Settings >
    Experimental features** (or set the key directly), then restart the API.

Some corpora carry a graph the author drew by hand — Obsidian canvases, where
nodes are connected by labelled edges. The canvas lane flattens each node's
edges into its chunk at ingest time, and graph mode walks them at query time.

`GET /schema` reports whether the endpoint is available and which indexed lane
holds the graph. Its top-level `experimental.features` block names the flagged
features that own an endpoint, with each one's config key and whether it is
currently on — so an agent can plan around a disabled mode instead of
discovering it through a `503`. An experimental feature that is an option on an
ordinary request, like the [Laya reranker](#laya-reranker-experimental), is
reported by the console API instead: `GET :8052/api/settings`, under
`experimental`.

**`POST /graph/expand`** — traversal, no LLM. Works with the generation backend
down.

| Field | Effect |
|---|---|
| `q` | Seed by searching the graph lane. |
| `seeds` | Seed from chunk ids of a previous result. Supplying both `q` and `seeds`, or neither, is a `400` — not a precedence rule. |
| `depth` | Hops from the seed set (0–5). `0` returns the seeds untouched. |
| `max_per_hop` | Neighbours followed per node (1–50). |
| `max_total` | Nodes in one traversal, seeds included (1–500). |
| `seed_top_k` | Seeds taken from a query-seeded run (1–50). |
| `rerank` | Orders query-seeded seeds. Ignored when `seeds` is given — those already carry the order the caller saw. |
| `include_text` | Characters of node text to return (0–6000). |
| `bridges` | `true` also attaches, to each canvas node, the chunks of the note or PDF page it cites ([below](#widening-and-typing-the-walk)). Null = `graph.bridges`. |
| `cross_canvas` | `true` also hops between canvases. Null = `graph.cross_canvas`. |
| `wikilinks` | `true` also follows the `[[wikilinks]]` of each note in the walk. Null = `graph.wikilinks`. |
| `direction` | `both`, `down` (along the arrowhead) or `up` (against it). Null = `graph.direction`. |
| `edge_types` | 1–20 edge labels; only edges with these labels are followed. Labels are compared ignoring case, with spaces and underscores read as `-`, and an unlabelled edge never passes. `same-as` hops and bridges always pass. Null = `graph.edge_types` (every edge). |

The response carries `nodes` (each with its hop depth and graph metadata),
`tree` (parent → child with each edge's label and direction), `cross_edges`
(edges back onto nodes already reached), and `stats`. A `direction` is the
edge as drawn, seen from the parent: `->` means an arrowhead points away from
it, `<-` one points at it, `--` there are no arrowheads, and `<>` there are
two. A canvas chunk indexed before the loader read arrowheads stores only `->`
or `<-`, taken from the end the edge starts at, until `canvas_refresh.py`
rewrites its metadata. A chunk indexed before edge labels were stored reports
`--`.

With a [route sidecar](#route-mode) loaded, in any `generated_mode`, each node
whose `provenance` is `generated` also carries `routed_ids`. These are the
first `retrieval.route.per_target` primary chunks of each span it cites, in
page order, for at most `retrieval.route.max_targets` spans. A cite with no
pages gives the file's first chunks, in document order. A map the sidecar does not route gets `[]`. Send them to `/answer` in the map's place. Ticking a generated node in the
console's graph view does that. Such a node starts unticked, and one with no
`routed_ids` cannot be ticked.

Two details matter when reading it:

- **Canvas graphs are cyclic.** A knowledge map that loops A → B → C → A is
  ordinary, not pathological. The walk tracks visited nodes keyed on
  `(source_file, canvas_node_id)` — a node id is unique only inside its own
  canvas file — and reports the loops as `cross_edges` instead of dropping
  them, which would draw a cyclic graph as though it were a tree.
- **Caps are reported.** `stats.truncated_at` names the first cap that bit and
  `stats.caps_hit` lists every one, so a truncated traversal never passes for a
  complete graph. `stats.dangling_edges` counts edges pointing at nodes that
  never became chunks — `file` and `group` nodes never do — which is normal,
  not an error.

**A seed embedder of its own.** By default (`graph.embedding_provider: null`)
a query-seeded walk searches the main collection with the main embedder. Set
the key to an `embedding.providers` name (or to `local`, when the main embedder
is not local) and query seeding searches a separate collection,
`<paths.collection_name>__graph`, instead. It holds exactly the main
collection's `graph.file_type` chunks: their ids and metadata, embedded by the
named model. Every seed found there is read back from the main collection, so
the walk and the node text are unchanged, and `/query`, `/search` and seeding by
chunk id never touch it.

- **Building it.** `python main.py graph-embed`, or the console's `graph_embed`
  job. `--limit N` (the job's `limit`) makes a smoke build that is never served.
  `POST /api/jobs` refuses the job with a `400` while the key is null, unknown,
  or names the main embedder. Every build drops the collection and rebuilds it
  from scratch, because a canvas chunk keeps its id when its text is edited. It
  never writes the main collection or a chunk file, and
  `POST /api/canvas/reindex` queues it after its append when the key is set.
  Restart `:8051` after a build.
- **The startup check.** `:8051` checks that the collection exists, was built by
  the configured embedder, is complete, and holds exactly the main collection's
  graph-lane ids. When a check fails, `:8051` still starts, and `/query`,
  `/search` and seeding by id keep working; only a query-seeded
  `POST /graph/expand` fails, answering with an `error` (`Seeding failed (…)`)
  that names the reason.
- **What the check cannot see** is text edited under a kept id. So
  `GET :8052/api/canvas/embedder` also lists the chunk files written since the
  build, beside its verdict (`off`, `missing`, `building`, `mismatch`, `stale`,
  `ready` or `error`) and the reason.

**`POST /answer`** — generation over a document set the caller chose. No
retrieval runs.

| Field | Effect |
|---|---|
| `q` | The question these documents should answer. |
| `docs` | 1–100 chunk ids. An unknown id is a `400`, never a quietly smaller context: an answer grounded on fewer documents than you chose is a different answer. |
| `provider` / `model` / `max_tokens` / `include_text` / `max_sources` | As on `/query`. |
| `audit_mode` | The [citation audit](#citation-audit) for this answer, as on `/query`. Null = `generation.audit_mode`. |
| `profile` | A named [execution profile](#execution-profiles). No retrieval runs here, so only its `audit_mode` applies. |

Evidence ids that are not indexed records — `live:` excerpts and `parent:`
sections — cannot ground an answer and are rejected by name.

Under any `generated_mode` but `off`, ids whose `provenance` is `generated` are
a `400` and nothing is generated. `detail` is `{"error": "generated chunks are
maps, not evidence: answer from the primary pages they cite", "ids": [...]}`,
and `ids` names only the generated ones. An unknown id is reported first.

With a [route sidecar](#route-mode) loaded, in any mode, `detail` also carries
`routes_to`: `{id: [{source_file, page_start, page_end}, …]}` for each
generated id the sidecar routes, leaving out any it does not. It lists only
the spans the store serves: a span whose file is not indexed, or with no
primary row in its pages (what `targets_missing` counts), is left out, and so
is an id left with none. These are the
full spans each one cites, as pages, not chunk ids. The ids to send in a map's
place are a `/graph/expand` node's `routed_ids` (above), which hold at most
`retrieval.route.per_target` chunks of each span. With no walk at hand, `POST /graph/expand` with
`seeds: [<that id>]` and `depth: 0` returns the node with its `routed_ids`
while graph mode is on.

This shape is what makes the human-in-the-loop fork work without server
session state: *answer from the graph alone* and *merge with the previous
result* are the same call with a different id list, so "what counts as the
previous stack" stays with the caller.

#### Widening and typing the walk

`POST /graph/expand` and the [evidence pack](#evidence-pack) take five walk
switches: `bridges`, `cross_canvas`, `wikilinks`, `direction` and `edge_types`.
Each falls back to its `graph.*` key, and those keys ship switched off
(`false`, `both`, `null`). With every switch at that default, the walk and its output are exactly the
canvas-edge walk described above. The caps named below
(`graph.target_max_chunks`, `graph.bridge_max_total`,
`graph.same_as_min_chars`, `graph.same_as_max_canvases`) are config keys only,
not request fields. Setting any switch off its default also extends the output:

- every node carries `kind` (`canvas`, `note` or `bridge`), `file_type`,
  `heading`, `page_start` and `page_end`. `nodes` lists the walk's nodes first,
  then the bridges, and `stats.nodes` counts only the walk's nodes;
- every `tree` and `cross_edges` entry carries `kind`: `canvas` for a drawn
  edge, otherwise `bridge`, `same-as`, `shares-bridge`, `opens-canvas` or
  `links-to`;
- `paths` says how each node was reached, one entry per node:
  `{to, nodes: [seed, …, to], edges: [{label, kind, direction}, …]}`, along the
  first (shortest) route the walk found;
- `stats` adds `bridges` (bridge chunks attached), `filtered_edges` (edges that
  `edge_types` or `direction` rejected; such an edge is neither a hop nor a
  cross edge), `virtual_edges` (hops followed, per kind),
  `virtual_edges_dropped`, the miss counters named below, `options` (the
  switches in effect) and `caps.bridge_max_total`.

**Bridges** (`bridges`) attach to a canvas node the chunks it cites:

- The targets are the node's file nodes (except those on a `.canvas` file,
  which are cross-canvas hops) and its `Source:` lines. A `Source:`
  line is a text-node line `Source: <vault path>.pdf` or `.md`, optionally
  followed by `p. N` or `pp. a-b, c`. At ingest, each line keeps its first two
  page groups and a node keeps six in all, and a page range bridges its first
  page and the page after it.
- A PDF bridges only to a page: a file node with a `#page=N` subpath, or a
  `Source:` line with pages. Any other PDF target bridges nothing, because a
  PDF's first pages are front matter, never evidence, and it is counted in
  `stats.bridge_pdf_without_page`.
- A note bridges its chunks, or with a `#Heading` subpath only that section's
  chunks. A heading the note does not have bridges nothing and is counted in
  `bridge_heading_missing`; the walk never widens to the whole note. A
  `#^block` subpath takes the whole note.
- A target with no indexed chunk (an image, a missing or unindexed file, a path
  that differs only in case) is counted in `bridge_targets_without_chunks`. A
  path that differs only in Unicode form (NFC against NFD, which macOS can
  produce) still matches, and is counted in `bridges_matched_after_normalised`.
- Bridges end the walk at that point. They are never walked further, never
  counted in `max_total`, and never filtered by `edge_types` or `direction`.
  `graph.target_max_chunks` caps the chunks per target and
  `graph.bridge_max_total` the bridges per walk. A bridge's tree entry carries
  the edge's own label, or `source` for a `Source:` line. An edge onto one of
  the node's file nodes is now its bridge, so it no longer counts in
  `dangling_edges`. A cited chunk the walk already holds (a seed, a walk node)
  gets a `cross_edges` entry instead, and a chunk that is both is listed once,
  as a walk node.
- A canvas chunk indexed before `canvas_edge_files` existed bridges nothing.
  The walk counts it in `stats.bridges_unavailable` and never guesses from
  older metadata, and the response's `note` names the fix: run
  `canvas_refresh.py`, then `rebuild_bm25.py`, then restart this API.

**Cross-canvas hops** (`cross_canvas`) join a canvas node to nodes of other
canvases. They come after the node's drawn edges and share its `max_per_hop`
budget:

- `same-as`: a node whose title (its first line of text, ignoring case and
  punctuation) is the same. A title shorter than `graph.same_as_min_chars`
  joins nothing, and neither does a generic title found in more than
  `graph.same_as_max_canvases` canvases.
- `opens-canvas`: a file node on a `.canvas` file leads to that canvas's most
  connected nodes first.
- `shares-bridge`: a node of another canvas with a file node on the same file.
  `Source:` lines do not count here: a book cited on every node would join
  every canvas that cites it.
- `same-as` passes every `direction` and `edge_types` filter. `opens-canvas`
  and `shares-bridge` have no direction, so they are followed only under
  `both`, and under `edge_types` only when the list names them. Both read
  `canvas_edge_files`, so an older chunk takes only `same-as` hops (counted in
  `bridges_unavailable`).
- A hop over the budget is counted in `virtual_edges_dropped`, never as the
  `max_per_hop` cap. The canvases are indexed once per API process, so a canvas
  appended later joins at the restart that the append needs anyway.

**Wikilinks** (`wikilinks`) follow the outgoing `[[links]]` of each note in the
walk. Query seeding (`q`) starts from canvas chunks, so on this route a note
joins the walk only as a seed passed by id. An [evidence pack](#evidence-pack)
also seeds the notes its search returned.

- A link's name must equal a note's file name exactly, case included. Obsidian
  ignores case here and this walk does not: `[[other]]` does not reach
  `Other.md`, and is counted in `wikilinks_unresolved`. A name two notes share
  is counted in `wikilinks_ambiguous` and never guessed. Links to attachments
  (`.png`, `.pdf` and the like) are ignored.
- A link with a folder (`[[A/Note]]`, which Obsidian writes when two notes share
  a name) reaches only the note under that folder. With none indexed there it is
  unresolved, never another folder's note.
- `[[Note#Heading]]` takes only that section, and a heading the note lacks is
  unresolved. A note is one node, taken as up to `graph.target_max_chunks`
  chunks per link: links to two sections of a note reach both, and a link into
  a note the walk already holds adds the section it names.
- A link is followed along its arrow: under `down` or `both`, and under
  `edge_types` only when the list names `links-to`; otherwise each link counts
  in `filtered_edges`. Backlinks are not followed.
- Chroma stores a note's links joined by `, `, which a name holding `, ` itself
  breaks, so a joined list is read back from the sparse index. A note missing
  from it is dense/sparse drift: the walk refuses, and the error names
  `rebuild_bm25.py`.
- The parser stores a note's first `MAX_WIKILINKS` links
  (`src/ingestion/obsidian_parser.py`); `wikilinks_truncated` counts the notes
  that reach that cap.

#### Knowledge maps in the walk

With `graph.knowledge_maps` on (the default), the walk also covers the active
vault's staged [knowledge maps](knowledge-maps.md), which are never indexed:

- **Seeding.** One search over every mapped PDF's indexed chunks ranks their
  pages against the question, so pages from different maps compete in one
  ranking. The map nodes resting on the best pages become seeds, ordered by that
  page rank and then by how close their title and summary are to the question; a
  map whose PDF has no page among the hits gives no seeds. Only when no mapped
  PDF is indexed at all are nodes ranked by that closeness alone.
- **Walking.** The walk follows the map's stated and inferred edges under the
  same `max_per_hop`, `max_total`, `direction` and `edge_types` rules as a
  canvas walk. A map's structural part-of edges are skipped.
- **Bridging.** Each map node reached is bridged to the PDF chunks on the pages
  its quotes cite. Its `routed_ids` are those chunks, so `/answer` and the
  console's graph answer cite the document, never the generated map text.

`seeds` may name map nodes as `km:<map>#<node>` ids from an earlier result; an
id that names no staged node is a `400`. A map node carries `kind: "map"`, its
`map_title`, its pages and its summary. A map whose PDF is not indexed yet still
walks from explicit `km:` seeds, with a note and no bridges. A `map.json` that
cannot be read or has the wrong shape is skipped: the rest of the walk runs, the
log names the file, and `stats.map_walk.maps_skipped` lists it with the reason.

### Evidence pack

**`POST /evidence_pack`** is one call for a multi-part question. The calling
agent splits the question into sub-questions, and the pack runs the `/search`
pipeline once for each, merges the results by evidence id, and reports which
sub-questions came back empty. It writes no answer. As on `/search`, the
generation model is called only for `hyde` or `decompose`. `GET /schema` lists
it under the experimental Graph RAG feature, but it works with graph mode off:
only `graph: true` needs graph mode. The [agent guide](agents.md#multi-hop-questions-evidence-packs-and-graph-walks)
shows a full request and response.

With `graph: true`, each sub-question's search is followed by a walk. It is
seeded by that search's graph-lane (canvas) hits, its note hits when
`wikilinks` is on,
plus a graph-lane query (`seed_top_k`), and the
[walk switches](#widening-and-typing-the-walk) apply. The search hits and the
walked chunks are then reranked together down to the search's own `top_k`, so a
walk never wins by having more slots. A walk that adds nothing leaves the search
result as it was. `parent_context` and `neighbor_context` run after that
rerank, so it scores the child chunks on both sides. `max_per_file` and the
relevance gate are not applied again after it. `graph: true` under `rerank: none`
(set by the call, a preset, `retrieval.rerank_mode`, or a profile such as `fast`)
is a `400`: the walk needs a reranker to merge its chunks with the
search hits, and `none` would only cut the walked chunks. `POST /graph/expand`
is unaffected.

| Field | Effect |
|---|---|
| `q` | The question. It is searched alone when `sub_questions` is null. |
| `sub_questions` | The parts, each searched on its own. At most `evidence_pack.max_sub_questions` entries; an empty entry is a `400`. |
| `top_k` | Evidence per sub-question (1–50). Null = `evidence_pack.top_k`. |
| `include_text` | Characters of text per evidence item (0–6000; `0` sends none). Null = `evidence_pack.include_text`. |
| `min_score` | A floor in the reranker's own units: items below it are dropped and counted. Null = `evidence_pack.min_score`, and when that is null too, everything retrieved counts as coverage. It needs scored items: a floor under `rerank: none` (which scores nothing), or with `neighbor_context` pages (added unscored) in the result, is a `400`. |
| `graph` | `true` walks too, and needs graph mode: when it is off, a `503` names `graph.enabled`. Default `false`. |
| `depth` / `max_per_hop` / `max_total` / `seed_top_k` / the five walk switches | The walk, as on `/graph/expand`, read only with `graph: true`. Null = the `graph.*` key. |
| every other `/search` field | As on `/search` (`preset`, `rerank`, `lanes`, …). These are refused with a `400`: `omnisearch: true`, because a live excerpt is not indexed evidence and `GET /chunks/{id}` could not check it; `max_sources`, because `top_k` is already per sub-question; and `source_file` or `pages` with `graph: true`, because a graph walk leaves the file. |

| Response key | Meaning |
|---|---|
| `evidence` | One item per distinct evidence id, merged across sub-questions: their `sub_questions` are joined and the best `score` is kept. Each item has `id`, `origin_id`, `text`, `source` (the label), `source_file`, `file_type`, `pages` (`[start, end]`, or null), `heading`, `course` (null when unknown), `provenance`, `score`, `via_path`, `found_via` and `sub_questions`. |
| `paths` | The walk paths some evidence uses, in `/graph/expand`'s `paths` shape. |
| `coverage` | `{sub-question: [evidence ids]}`. |
| `gaps` | The sub-questions with no evidence. |
| `generated_only` | The sub-questions whose every evidence item is `generated`. |
| `provenance_mix` | `{authored, source, generated}`: counts over `evidence`. |
| `dropped_below_min_score` | `{sub-question: n}`, `0` for every sub-question when no floor is set. |
| `graph` | Whether a walk ran. |
| `retrieval` | Per sub-question: `q`, `rerank_mode`, `timings` (the `/search` stages, plus `graph_seed`, `graph_expand`, and `graph_rerank` when the walk added chunks), `graph_stats` (the walk's `stats`, null without a walk), `route` (the search's [route summary](#the-retrieval-echo), null outside `route`) and `graph_route` (the same keys for the walk's own routing, where `new` counts the routed chunks neither the search nor the walk had found; null unless a `graph: true` walk under `route` reached generated nodes while a sidecar is loaded). The two are never summed. |
| `question` / `sub_questions` / `ms` | The question and sub-questions as searched (stripped), and the call's time in milliseconds. |

How to read an item:

- **`id`** is what `GET /chunks/{id}` serves: `parent:<id>` when
  `parent_context` swapped in the whole section, otherwise the chunk id, which
  is also `origin_id`. Every pack holds indexed evidence only, so every id
  resolves.
- **`provenance`** is `authored`, `source` or `generated`, decided in this
  order. A stored `provenance: generated` is `generated`. Next, a
  `source_file` the path rule names is `generated` whatever the chunk stores:
  one under a `provenance.generated_paths` prefix, an agent-instruction file
  (its name is in `provenance.agent_instruction_files`, or a directory on its
  path is in `provenance.agent_instruction_dirs`), or a `.canvas` path holding
  one of `canvas.generated_markers`. Then any other stored `provenance` value,
  then the file type's value from `provenance.by_file_type` (which maps `pdf`
  to `source` as shipped), and `authored` otherwise. The note lane stores the
  value from the frontmatter: an explicit `provenance:`, else `generated` for
  `generated: true`, else `authored`. The PDF lane stores `source`. An unknown
  stored value is an error, never a guess.
- **`score`** is the rerank score, or the fusion score under a rerank mode
  that scores nothing.
- **`via_path`** is the node ids of the walk path that reached a chunk the walk
  added, and `[]` for a chunk the search itself returned. It is `[]` for a
  routed page too.
- **`found_via`** is a routed page's trail: `[{id, label}]`, the maps whose
  cites brought it in, joined by id across sub-questions. It is `[]` for every
  other item. Cite the page, never the map.

A bad request is a `400` naming the problem. That covers a bad knob value too:
where `/search` answers `200` with an `error` ([When a knob is wrong](#when-a-knob-is-wrong)),
this route answers `400`. A wrong type is the usual `422`. A reranker that fails
gives `200` with `error` set to `Reranking failed: …`, and any other failure
gives `200` with `Evidence pack failed (…)`. Both come with empty `evidence` and
`retrieval`.

### Laya reranker (experimental)

!!! warning "Experimental — off by default"
    `rerank: laya` is built and covered by tests, but it has never been scored
    on the eval sets, so whether it ranks better than the default is
    unmeasured. It ships behind `retrieval.laya.enabled: false`.

One more rerank method. A Laya model, fine-tuned off-machine on the user's own
notes, gives every candidate passage a probability that it answers the question,
and that probability (`rerank_score`, in [0, 1]) orders the pool. Pick it per
call (`"rerank": "laya"`) or as the default (`retrieval.rerank_mode: laya`). The
same scorer can also back the [relevance gate](#relevance-gate).

- **Refused while off.** A call that asks for it comes back with an error naming
  `retrieval.laya.enabled` (`Reranking failed: …`, see
  [When a knob is wrong](#when-a-knob-is-wrong)), never answered by another
  reranker. The same refusal covers a missing `laya` package or checkpoint.
  `GET /schema` lists `laya` under `rerank_modes`, and `GET /compare/options`
  offers a branch for it, whether or not it is enabled.
- **It ignores `rerank_instruction`**, and the echo says so. `reranker_model` and
  `reranker_max_length` are `null` for it: a checkpoint reads its own length from
  its config.
- **It needs** the optional `laya` package, deliberately not in
  `requirements.txt`, and a checkpoint under `retrieval.laya.model_dir`;
  `docs/laya-finetune.md` is the manual for producing one. The checkpoint loads
  on the first call that uses it (a `cold` call), and one loaded scorer serves
  both the reranker and the gate.
- **Switch it on** from the console's Settings > Experimental features, or with
  `retrieval.laya.enabled` in config, then restart `:8051`. `GET :8052/api/settings`
  reports its state (`experimental`, id `laya_rerank`).
- **Graduation:** [Evaluation](evaluation.md#the-relevance-gate-and-the-laya-reranker)
  says what it has to beat before it stops being experimental.

### Readiness and failure

`GET /health` distinguishes three states, because a service that is still
loading and one that failed to build call for opposite responses:

| `state` | Meaning | What to do |
|---|---|---|
| `ready` | Serving. | — |
| `loading` | Indexes and models are still loading. | Wait. |
| `failed` | The pipeline could **not** be built from the current config. | Act — waiting cannot fix it. `error` names the cause. |

A `failed` service still answers: every retrieval endpoint returns **503** with
the same reason attached, rather than refusing the connection. The usual causes
are a model id that cannot be downloaded, an embedding model with a typo, or an
index path that moved — normally the setting that was changed most recently.
A configured `generated_mode: route` with generated rows and no route sidecar
fails as `RouteUnavailableError`, and its `hint` names the build
([Route mode](#route-mode)).
`GET /api/service/log` on `:8052` returns the startup log.
`warm_error` is `null` unless `retrieval.warm_on_boot` is on and its warm-up failed: it names a failed cross-encoder load or a failed first embedding call, the service stays `ready`, the warm-up stops at its first failure, and the first request that needs the model tries again. A local embedding model that cannot load still fails the boot (`state` `failed`, `error` set), as before 0.33.

!!! warning "Reranker failures are retrieval failures"
    A response beginning `Reranking failed:` never reached generation. Preserve
    the underlying model error and check `GET /config` for the active reranker.
    Do not relabel it as a generation-provider outage.

---

## Management console API — `:8052`

Endpoints covering the whole corpus lifecycle, plus the eval review queue.
`GET /api/schema` returns them with a **permission tier** on every operation; read
the live list rather than counting on this page.

### Permission tiers

These tiers are a contract the **caller** honours; the optional token decides
who may call, not which operation. Any agent toolkit driving this API should
gate on them. The [MCP server](mcp.md) does: it maps each tier to its tools'
annotations and prompts.

| Tier | Meaning |
|---|---|
| `read` | Safe. No confirmation needed. |
| `mutating` | Changes local state, or invokes a potentially billed external action. Confirm with the operator first. |
| `destructive` | Removes content. Always confirm, echo exactly what will be deleted, never run unprompted. |

### Inspect the corpus — `read`

| Endpoint | Purpose |
|---|---|
| `GET /api/schema` | This capability map, with tiers. |
| `GET /api/overview` | Corpus summary: chunk/doc counts, per-domain and per-JSONL breakdown with each JSONL's last-modified time (`jsonl_mtime`, epoch seconds), vector count, disk use, query-API health, recent jobs. |
| `GET /api/documents` | Search / filter indexed documents. |
| `GET /api/facets` | Available domains, group labels, tags, file types. |
| `GET /api/documents/preview` | Preview a document's indexed chunks. |
| `GET /api/vault/tree` | Browse the vault tree, with in-index status per file. Each file row also names the ingest `lane` that reads it (pdf, markdown, notebook, code, canvas). |
| `GET /api/vault/search` | Find files by name in the vault. One walk of the vault; rows carry the same `lane`. |
| `GET /api/browse` | Filesystem folder picker (for choosing paths the container can see). A network or device path (`\\server\share`, `//server`, `\\?\`, `\\.\`, `\??\`, `\\wsl$\`) is refused before any filesystem call. |
| `GET /api/settings` | The editable config surface, provider registry status, reranker suggestions, device capabilities, taxonomy, and `embedders`: each known local model and `embedding.providers` entry with the finished chunk collections in the active Chroma dir that it built. Editable values come back as `config.yaml` spells them: a `${VAR}` shows as written, never as the environment value it expands to. |
| `GET /api/vaults` | Registered vaults and their per-vault settings (index paths, lane chunk files, figure/backup/staging folders, inbox and tree root, the embedder). |
| `GET /api/ocr/status` | What OCR this install can actually do right now, per engine. |
| `GET /api/service/log` | Tail the query API's startup log. |
| `GET /api/releases` | The version on disk (`VERSION`), each part of the install (this console, the query API, the installed agent skills, a packaged bundle) as `current`, `behind`, `missing`, `not running` or `invalid` with what to do, and the release notes from `CHANGELOG.md`. The console's header version chip opens it. |
| `GET /api/jobs`, `GET /api/jobs/{id}`, `GET /api/jobs/{id}/log` | Job queue state and output. A job record carries `vault` (the vault active when it was queued; blank for older records), `elapsed_s`, `queue_position`, `progress` (the current phase's `{done, total, line}`, read from the log) and an ETA (`typical` over past successful runs of that kind, and `eta_s`; both null without history). The log takes `tail` (last N lines) and `wait` (a long poll of up to 60 s that returns as soon as there is new output or a status change). |
| `GET /api/inbox`, `GET /api/import/converted`, `GET /api/import/file` | Staged-file listings and raw fetch. |
| `GET /api/import/ocr_scan` | Which pages of a staged PDF carry no extractable text — run this before OCRing anything. |
| `POST /api/rerank/check` | Preflight a cross-encoder: reachable? already cached (and where)? within its context limit? Downloads nothing. |
| `GET /api/engines` | Every engine per component, with availability and the cost of a switch. See [Engines map](#engines-map). |
| `GET /api/fetch-engines` | Each web-fetch package (crawl4ai, scrapling, crawlee, playwright, patchright, markitdown): installed version, `requirements.txt` pin, status, post-install commands, and the environment an update lands in (Python, venv, container). No internet. |
| `GET /api/eval/progress`, `GET /api/eval/questions`, `GET /api/eval/questions/{qid}` | The eval review queue: per-suite progress, the filtered question list, and one question with its gold texts and validator findings. See [Eval review queue](#eval-review-queue). |
| `GET /api/providers/catalog` | The built-in provider catalog (`src/llm/provider_catalog.py`), grouped, each entry with this install's state: `configured` and its `config` (model, base_url, `models`), and `key` (`present`, and the last four characters only). Configured providers the catalog does not know come last, as group `custom`. The catalog holds no model ids. |
| `POST /api/jobs/preview` | The exact command line `POST /api/jobs` would run for `{kind, params}`, or the same 400 refusal. Queues nothing; the Ingest tab's Advanced job page shows it as you type. |
| `GET /api/index/freshness` | Whether `:8051` started before the last finished index-changing job: `stale: true` means restart it to serve that job's chunks; `stale: null` with an `error` means `:8051` is down, so nobody can tell. |
| `POST /api/ingest/from_vault/plan` | What sending vault files to Ingest would queue, queuing nothing: `{new, refresh, skipped}`. A new file gets a scoped ingest and an append into its own `data/vault_<lane>_…_chunks.jsonl`; a group whose include filter would also catch a file nobody picked is skipped, with that file named. An indexed canvas re-indexes; indexed notes, notebooks and code refresh through document versioning (`allow_unknown` as in `POST /api/versions/update`); an indexed PDF is not refreshable yet. Each canvas is checked against the re-index chain's own refusals at plan time, so one it would refuse is skipped with that reason; so is an indexed note, notebook or code file whose path holds a comma, which the update job cannot take by name. |

### Change things — `mutating`

| Endpoint | Purpose |
|---|---|
| `POST /api/providers/models` | A provider's live model list (`GET {base_url}/models` with its key): `{id, base_url?, kind?, api_key_env?}`, the last three for an endpoint that is neither configured nor in the catalog. An OpenAI-compatible root that answers 404 is tried once more with `/v1`, and `base_url` in the reply is the one that answered. Writes nothing, but it sends a stored credential over the network, so it is `mutating`. The key goes only to the provider's **saved** `base_url`: a different `base_url` override is a `400` unless the provider is keyless (move the provider first: `POST /api/providers/add` with that `base_url` and its key as `api_key`). A custom endpoint's `api_key_env` must be a credential name (`…_API_KEY`, `…_TOKEN`, …) that no known provider uses, and one that already holds a value in the environment is refused (name a variable of its own). `400` when its key is missing, `502` with the provider's error. |
| `POST /api/fetch-engines/{name}/check` | Latest release on PyPI plus a dry run of the upgrade (uv or pip) listing every package it would change. Installs nothing; a failure comes back readable in `error`. `mutating` because it runs a package-manager subprocess against PyPI. The upgrade itself is the `engine_update` job. |
| `POST /api/settings` | Persist whitelisted config values into `config.yaml` in place, comments preserved. Nothing hot-applies; the response says which service to restart. A string or list value that introduces a new `${VAR}` reference is a `400`, because the services expand `${VAR}` from the environment when they load config and the value could read a secret back; re-posting exactly the text already on disk counts as unchanged. A changed `pdf.vlm_ocr.base_url` (or `generation.base_url` with the legacy `openai` provider) is a `400` while the key variable it would send holds a value (`pdf.vlm_ocr.api_key_env`, else the preset's, else `OPENAI_API_KEY`): in `config.yaml` first give OCR a variable of its own, or an empty `api_key_env` for a local server. Re-posting the stored address stays allowed. A `dir` setting (such as `parser.vault_path`) that names a network or device path is refused. Changing `parser.vault_path` and `paths.chunks_file` together opens another vault: its other per-vault files (each lane's chunk file, the sidecars, the figure, backup, staging and eval folders) are written beside the new chunks file and listed in `written`, a lane's own `vault_path` follows, and a chunks file in another vault's data folder is a `400`. `paths.chroma_dir` and `paths.bm25_index` stay as sent: the `note` warns when they still name the index of the vault you left. `POST /api/vaults/switch` is the way to open another vault. |
| `POST /api/engines/set` | Switch one component's engine persistently, after a preflight. See [Engines map](#engines-map). |
| `POST /api/providers/key` | Set or clear one provider key in `.env`. Only variable names the registry or the built-in catalog declare are accepted, and a name only `config.yaml` declares must also be a credential name, never an interpreter, proxy, TLS or package-manager variable (`PYTHONPATH`, `LD_PRELOAD`, `HTTPS_PROXY`, `RAG_API_TOKEN`, …): `config.yaml` is itself writable through this API. `.env` is written atomically and, on POSIX, with mode `0600`. Never returns the value; rejects a declared credential-prefix mismatch, and a key value containing `${` (`.env` would expand it). |
| `POST /api/providers/add` | Write a provider's `providers:` entry into `config.yaml` (`{id, model, base_url?, kind?, api_key_env?, label?, api_key?}`): a catalog entry's facts plus the chosen model, or a custom endpoint's. For a provider already there it sets `model` (and `base_url`) and adds the catalog fields it lacks. Comments are kept and the file is read back before it is written; `:8051` uses it after a restart. A provider whose key variable holds a value moves to a different `base_url` only when the same request carries `api_key`, which is written to `.env` first and the URL after it; without it the move is a `400`. If `config.yaml` cannot be written after that key was stored, the key is put back as it was and the reply says so. A custom endpoint whose `api_key_env` already holds a value in the environment is refused, typed key or not: it needs a variable of its own. A new `${VAR}` reference in `model`, `base_url` or `label` is a `400`. |
| `POST /api/providers/pin` | Add a model to `providers.<id>.models`, the list the Query picker and Compare's Models dimension offer (`{id, model}`; `added: false` when it is already there). A new `${VAR}` reference in `model` is a `400`. |
| `POST /api/service/restart` | Restart the warm query API. Returns the relaunch generation counter; fails loudly if the supervisor does not actually relaunch. |
| `POST /api/service/restart-all` | Restart `:8051`, then the console itself — what a vault switch or a `:8051 + :8052` setting needs. The console exits with code 75 and its launcher (`rag console`, or the container's `docker-entrypoint.sh`, which set `NOETRIX_CONSOLE_SUPERVISOR`) relaunches it. Refuses and restarts nothing (400) when no such launcher started it, or when `config.yaml` cannot be read or has an error under `security:`, and (409) while a job is queued or running or a delete or retag runs. Poll `GET /api/service/console` until its `boot_id` changes; if a job is queued while `:8051` restarts, the console stays up instead of orphaning it and that endpoint's `restart_aborted` says so. With `security.serve_only` on in `config.yaml` the answer's `console.restarting` is `false`: the console closes and no new one comes. |
| `POST /api/jobs`, `.../retry`, `.../cancel` | Queue, retry and cancel jobs. `index_append` takes `replace: true` (a boolean): the file is then the whole of every document it holds, and their other chunks are removed everywhere once its own are indexed. A retry of a job queued for another vault than the one this console runs on is a `409` that names both: switch back, restart the console, then retry. |
| `POST /api/ingest/from_vault/queue` | Builds the plan above again on the server and queues exactly it (a client's plan is never trusted). Answers with `jobs` and `queued_paths`, the files those jobs cover; a file the plan skipped stays out of both. Nothing queueable is a 400. A group refused at queue time (a canvas whose index is busy, say) stops the run: the answer is `ok: false` with that refusal's status, the jobs and `queued_paths` so far, and `refused`. Index-changing: restart `:8051` after. |
| `POST /api/upload`, `POST /api/ingest_inbox`, `POST /api/ingest_custom` | Stage files and run ingest passes. An upload is held to `webui.upload_max_mb` per file (`null`: no cap): over it is a `413`, that partial file is deleted, and files saved earlier in the same request stay and are listed in `saved`. An upload never overwrites an existing name. The cap limits what lands in the inbox: the web server receives the whole request into its temp folder before the route sees it. In `ingest_custom` a group's `output` must be a `*_chunks.jsonl` directly in the data folder and not one lane's own canonical chunk file; a bad one is refused (`400`, under `problems`) before any file moves, and so are a bad `pages` range and, in every group but `md`, a file name with a comma. `ingest_inbox` refuses such a name before the move too, and lists the `files` it did not find in the inbox under `missing`. With the form field `subdir=_canvas`, `.canvas` files are staged in `<inbox>/_canvas` instead, a folder the canvas lane never reads; any other file in that call is refused before anything is written. |
| `POST /api/import/fetch`, `/convert`, `/promote` | Pull a URL as markdown or printed PDF, convert any upload to markdown, promote a staged result into ingest. |
| `POST /api/documents/retag` | Metadata-only update (domain / group label / tags). **No re-embedding.** Refused (`409`, nothing changed) while a job that writes the index is queued or running, or while a collection is being built: wait, then repeat. A running BM25 rebuild only reads and does not block it. Only one delete or retag runs at a time: a second one gets a `409` and changes nothing. A `409` about a chunk file that is held open asks to retag again. |
| `POST /api/ocr/warm` | Load a vision-OCR model now rather than stalling the first ingest page. May bill an external endpoint. |
| `POST /api/vaults/switch`, `POST /api/vaults/forget` | Swap the whole per-vault path set atomically; drop a registration. A `path` that names a network or device path, or holds a new `${VAR}` reference, is a `400`, and so is a file in a stray inbox (a nested one whose top folder holds nothing else) that already exists in the vault's own inbox; a refused switch moves and writes nothing. A `pdf`, `notebooks`, `code` or `canvas` `.vault_path` set in `config.yaml` is pointed at the new vault too, and the `note` names what it held. A new vault's files are named after its folder, plus a short hash when another registered vault already uses that name. Until the console restarts, a job queued for the vault you left ends as `skipped`, with both vaults in its log. |
| `POST /api/eval/questions/{qid}` | Verify, reject or edit one eval question and rewrite its sets file. See [Eval review queue](#eval-review-queue). |

### Remove things — `destructive`

| Endpoint | Purpose |
|---|---|
| `POST /api/documents/delete` | Remove documents from the index: their vectors and their rows in the chunk files, and with `rebuild: true` a queued sparse rebuild. `keep_jsonls` names chunk files whose rows stay (the file a refused `index --append` will append again); a name that is no chunk file is a `400`. Vault files are never touched. A `409` while a job that writes what a delete rewrites is queued or running (`index_append`, `index_rebuild`, `ingest_*`, `ocrstudio_ingest`, `versions_update`, `build_hype`, `graph_embed`), or while a `rebuild_*` or `build_tantivy` job is running, because it would undo the delete (on Windows a running reader also holds the file, so the rewrite would fail after ChromaDB already lost the rows). A rebuild still waiting behind another job does not block, since it reads the files after the delete; but the rebuild a delete queues usually starts at once, so a second delete waits for it. Only one delete or retag runs at a time, and a second one gets a `409` and changes nothing. To remove several documents, select them and delete them in one request. A ChromaDB failure part way through is a `500` that names what may already be gone; repeating the same request finishes the delete. Restart `:8051` afterwards. |
| `POST /api/inbox/delete` | **Permanently deletes** staged files (`names`, plain filenames) from the inbox or its `_converted` folder on disk: no `.trash` copy, and the index is untouched. `folder` (`inbox` or `converted`) says which folder to delete from. Without it, a name that both folders hold is refused with a `400` before anything is deleted. A name it cannot find comes back under `missing`. The console's two × buttons each send their own `folder`. |
| `POST /api/ocrstudio/remove` | Take one document out of the OCR queue by **moving** it into the vault's `.trash`; nothing is deleted. See [OCR Studio](#ocr-studio). |

### Engines map

`GET /api/engines` lists, for each component (generation, reranker, embeddings,
sparse, ocr, fetch, chunking), the active engine, the setting a switch writes,
and every option with:

| Field | Meaning |
|---|---|
| `available` | A fast probe says it can be used now. The probes load no model and call no internet; the local OCR sidecars get short health checks. |
| `swappable` | `POST /api/engines/set` accepts it: a probe can check it, the switch is checked before it is written, and it fails loudly instead of falling back. An option that is not is still listed. |
| `reason` | Why it is unavailable or not swappable; `null` when it is both. |
| `switch` | The cheapest way to use it: `per_call`, `per_job`, `restart`, `build` (a one-off job first) or `reembed`. |

`POST /api/engines/set` takes `{component, engine, model?}`. It refuses an
unknown or unswappable engine with its reason, then runs that component's
preflight: for the reranker, the local cache and then the model's hub entry
(with a timeout) and the context limit; for embeddings, only an already-built
collection whose fingerprint matches the configured embedder; for the sparse
lane, the tantivy index must exist; for OCR, the engine must answer now. It
writes through the same validator as `POST /api/settings`, and a refusal
writes nothing. It never restarts anything: the response is
`{written, takes_effect, next_op, warnings}`. `next_op` is the restart to run:
`POST /api/service/restart` when only `:8051` must restart,
`POST /api/service/restart-all` when the console (`:8052`) must too, and `null`
when nothing needs a restart. restart-all works only when the console was
started by `rag console` or the container entrypoint; `warnings` says so, and
otherwise restart the console by hand. `warnings` also carries the Settings writer's notes, such as a model
carried along with a provider. `model` applies to `generation` (the model id)
and to the reranker's `cross_encoder`.

### Canvases (the Graph tab)

The Graph tab and the Ingest tab's Graph & canvases page are clients of these routes.
`POST /api/canvas/file` writes a canvas only on an explicit save, and `POST /api/canvas/place`
puts a staged or knowledge-map canvas into a vault folder; the others write nothing into the vault.

| Endpoint | Tier | Behaviour |
|---|---|---|
| `GET /api/canvas/folders` | `read` | Which vault trees hold `.canvas` files, with counts: the scope picker of the canvas ingest lane. One cached vault walk; `refresh=1` rescans. |
| `POST /api/canvas/preview` | `read` | Runs the canvas loader for real into a scratch file, then deletes it, and reports the chunks, nodes and edges, the share of chunks that carry edges, the text that `context_depth` duplicates, and one composed sample. Body: `include_path`, `min_chunk_size`, `max_chunk_size`, `chunking`, `context_depth`. Indexes nothing. |
| `GET /api/canvas/files` | `read` | Every `.canvas` in the vault, vault-relative, from the same cached walk. `status=1` adds, per canvas, its indexed chunk count and whether it changed after its newest chunk file was written (`missing` when it is gone since the scan, `excluded` when it sits under `parser.skip_roots` or `canvas.skip_roots`, which a whole-vault canvas ingest leaves out). |
| `GET /api/canvas/staged` | `read` | Canvases dropped into `<inbox>/_canvas`, newest first, with size and time. |
| `POST /api/canvas/place` | `mutating` | Moves a staged canvas (`source: inbox`), or copies a knowledge-map canvas (`source: map`), into an existing vault folder (`dest_dir`, vault-relative), then queues the same chain as `POST /api/canvas/reindex`, plus `route_pointers` for a generated canvas when `retrieval.generated_mode` is `route`. Never overwrites (409); a staged canvas that is already indexed is refused (409); an absolute path or a folder outside the vault is refused (400), a missing folder is a 404. Every refusal the chain can know about (a canvas lane rooted outside the console's vault, a folder the lane never reads, another canvas its include filter would also take, malformed or misshapen JSON, no text node long enough to chunk) comes before the move, and nothing moves. A refusal met after the move (the index busy, say) answers `ok: false` with `placed`: the file stays where it went. |
| `GET /api/canvas/file` | `read` | One canvas (`path`), parsed, with the `sha256` of its bytes that a save must send back and its indexed chunks. |
| `POST /api/canvas/file` | `mutating` | Save edits: `{path, base_sha256, data}`. Refused with `409` when the file changed on disk since it was loaded. The edit is merged onto the file as it is on disk, so only what the editor edits changes (node text, positions and sizes, edge labels, added and deleted text nodes and edges) and everything else stays as Obsidian wrote it. The old bytes are backed up to `canvas.backup_dir`, outside the vault, and the new ones replace the file atomically; a save with no edits writes nothing. |
| `POST /api/canvas/reindex` | `mutating` | Re-index one canvas (`path`): queues a scoped `ingest_canvas` into its own `data/canvas_edit_*_chunks.jsonl` and an `index_append` (with `replace: true` when the canvas is already indexed), and `graph_embed` third when `graph.embedding_provider` is set. The append removes the canvas's old chunks from every collection and chunk file once the new ones are indexed, so a failed or cancelled ingest changes nothing. `will_replace` lists what is indexed now and will go (`source_file`, `chunks`, `jsonls`; empty for a new canvas). An indexed canvas is refused (`409`) while a collection is being built. Restart `:8051` when the last job finishes. |
| `POST /api/canvas/suggest_label` | `mutating` | A suggested label for one edge, from a language model ([below](#suggest-label)). May bill; writes nothing. |
| `GET /api/canvas/suggest_options` | `read` | The suggest-label picker: the default backend and model and which setting they come from, every `providers:` entry with its key status and `vision` flag, the relation vocabulary, the long-node settings, and whether label `#tags` are indexed. |
| `GET /api/canvas/embedder` | `read` | Graph mode's seed embedder: the setting, the seed collection's fingerprint and freshness, a verdict with its reason, and the embedders it can be built with. See [Graph mode](#graph-mode). Reads only. |

To take a canvas out of the index, the Graph tab calls the ordinary
`POST /api/documents/delete` with its `source_files` and `rebuild: true`, then
queues `graph_embed` when a graph embedder is set, then offers the `:8051`
restart. The `.canvas` file stays in the vault.

**Tags in labels.** A label can carry Obsidian `#tags` (`#` and then a letter).
With `canvas.label_tags: true` (default `false`), the next ingest of that canvas
copies them into the `tags` of the chunks of both nodes the edge joins.
Metadata only: chunk ids and text do not change.

#### Suggest label

`POST /api/canvas/suggest_label` asks a language model for one edge's label.
Its body is `path` (an existing canvas), `edge_id`, `data` (the `{nodes, edges}`
the editor holds, unsaved edits included), and optionally `provider`, `model`
and `guidance` (free text appended to the prompt, up to 2000 characters).

What the model is shown is built from the posted canvas, not the file:

- **Both endpoint nodes.** File nodes are read from the vault, read-only: a note
  without its frontmatter, plain text and code as they are, a sub-canvas as its
  node titles, a group as its label and members, a link as its URL (never
  fetched). A PDF or other binary, a missing file, or a path outside the vault
  becomes a placeholder, never an error. An endpoint longer than
  `canvas.augment.node_chars` is summarised by the same model first (one more
  call, reading at most `canvas.augment.summarize_input_chars`), or cut, with
  `canvas.augment.long_nodes: truncate`.
- **The arrow** as drawn (`→`, `←`, `↔` or `—`), the canvas title, each
  endpoint's group and the canvas's groups.
- **The labels around it:** the other edges at each endpoint, and the canvas's
  labels as examples. A label with no letter once its `#tags` are removed (a
  step number, a bare `#p`) names no relation, so it is never an example and its
  edge shows only the neighbour's title.
- **Images**, only for a `providers:` entry marked `vision: true` and up to
  `canvas.augment.max_image_mb`. For any other entry the prompt names the image
  instead; the LLM client refuses to send images to an entry without the flag.

Who answers: the request's `provider` and `model`, else `canvas.augment.provider`
and `canvas.augment.model`, else the generation role's backend and model. A
backend that cannot be built is refused, never replaced by another. The output
cap is `canvas.augment.max_tokens`, sized for a model that reasons before it
answers.

The reply is read robustly: reasoning blocks are dropped and the last JSON
object with a non-empty `label` wins. The response carries `label`, `relation`
(a term of `canvas.augment.vocabulary`, read along the arrow, or `null`, with a
warning, when the model names another), `tags`, `alternatives`, `confidence`
(`high`, `medium`, `low` or `null`), `why` and `warnings`; the `backend`, `protocol`
and routed `model` that answered; `usage` over every call; `prompt_version`;
`label_tags_indexed`; and `context`, exactly what was sent, including how each
endpoint was fitted and which images went or why not. Nothing is written: the
label reaches the file only through a save.

Errors are typed by `stage`, and each `502` names the `backend` and `model`:

| Status | `stage` | When |
|---|---|---|
| `400` | — | The path is not a `.canvas` in the vault; `data` is not `{nodes, edges}`; the edge, or one of its endpoints, is not in `data`; `canvas.augment.long_nodes` is neither `summarize` nor `truncate`. A canvas that does not exist is a `404`. |
| `400` | `client` | An unknown provider (the error names the field that set it), a missing or wrong-type key, or a `vision` value that is not a boolean. |
| `502` | `summary:from`, `summary:to` | A long endpoint's summary call failed or came back empty. |
| `502` | `label` | The label call failed: transport, HTTP or timeout. |
| `502` | `parse` | The reply holds no JSON object with a non-empty `label`; `reply` carries the start of the raw reply. |

### OCR Studio

The OCR tab's routes. Studio work (regions, clean-up, masks, page status) is
kept in `ocr_studio/` beside the chunk files, never in the vault.

| Endpoint | Tier | Behaviour |
|---|---|---|
| `GET /api/ocrstudio/files` | `read` | The OCR queue: imports (`ocr_studio.upload_dir`), the inbox's top-level PDFs and images, other documents with studio work, and with `q` (two characters or more) a filename search of the whole vault. Every row carries its studio state and working page set. |
| `POST /api/ocrstudio/upload` | `mutating` | Import one PDF or image (multipart `file`) into `ocr_studio.upload_dir`, whole and byte for byte. `pages`, a typed range, becomes its working page set, and every page keeps its real number. Never overwrites a name, never indexes; `413` above `ocr_studio.upload_max_mb`. |
| `POST /api/ocrstudio/remove` | `destructive` | Take one document out of the queue ([below](#taking-a-document-out-of-the-queue)). |
| `GET /api/ocrstudio/doc`, `/page`, `/page.png`, `/mask.png` | `read` | One document's pages with the scanner's verdict per page, its progress and its indexed chunks; one page's regions and assembled markdown; the page rendered with its clean-up; its healing mask. |
| `POST /api/ocrstudio/page`, `/mask`, `/pageset` | `mutating` | Save one page's regions, clean-up and status; store or clear its mask; set or clear the working pages (`409` when saved work would fall outside them). |
| `POST /api/ocrstudio/propose` | `read` | Region proposals for one page, from the page layout or the PaddleOCR sidecar's lines. Saves nothing. |
| `POST /api/ocrstudio/ocr` | `mutating` | OCR one region with its own engine and language, and store the result. A failing engine is that region's error, never another engine's output. What was saved on the page during the run is kept; a region deleted during it stays deleted, and the answer says `dropped: true`. May call the sidecar or a vision model. |
| `GET /api/ocrstudio/engines`, `/quality` | `read` | Each engine's availability and languages; the character error rate per engine over the pages marked done. |
| `POST /api/ocrstudio/ingest` | `mutating` | Chunk the done (or every saved) page into the document's own `data/ocrstudio_*_chunks.jsonl` and queue its ingest and append. `append` is refused (`409`) for a document that already has chunks; with `replace` the append removes the old ones, every page of the document, from the index and every chunk file once the new ones are indexed, so a failed ingest changes nothing. `will_replace` lists them (`source_file`, `chunks`, `jsonls`). A replace is refused (`409`) while a collection is being built; `dry_run` only reports. |
| `POST /api/ocrstudio/export` | `read` | A zip of the corrected markdown per document, real page numbers as `<!-- page N -->` markers, with its figure crops. Writes nothing. |

#### Taking a document out of the queue

`POST /api/ocrstudio/remove {path}` accepts exactly what the queue lists as an
import or an inbox document: a top-level PDF or image of `ocr_studio.upload_dir`
or of the inbox (`webui.inbox_dir`). Anything else is a `400`, a missing file a
`404`.

- It **moves** the file into the vault's `.trash` folder, under its own
  vault-relative sub-path, with a ` (n)` suffix when that name is taken. Nothing
  is deleted, and the reply names `moved_to`.
- The studio work and figure crops stay. Moving the file back to its old path
  brings the document back with its work attached.
- It is refused with `409` while the document has chunks in the index. Remove
  those first, with `POST /api/documents/delete` or the Documents tab.

The Ingest tab's inbox delete is a different operation. `POST /api/inbox/delete`
deletes a staged file from disk for good, with no trash copy; the queue's
remove only ever moves.

### Eval review queue

The labelled questions behind the [eval bench](evaluation.md) start life as
drafts that a person has to check. These endpoints are that review queue:
they read and rewrite the question-set files in the directory named by
`eval.sets_dir` (default `eval/sets`; local data, because it quotes the vault).

| Endpoint | Tier | Behaviour |
|---|---|---|
| `GET /api/eval/progress` | `read` | Per suite: its `quota`, its `total`, and how many questions sit in each review status (`draft`, `verified`, `edited`, `rejected`), plus a `totals` row over the suites. The quotas are `SUITES` in `eval/bench/questions.py`; read them here instead of copying them. |
| `GET /api/eval/questions` | `read` | The queue, one row per question: `id`, `suite`, `tier`, `split`, `status`, `author`, `question`, and `n_errors` / `n_warnings` (the validator's cached findings). Filters: `suite`, `status`, `split`; an empty filter matches everything. Rejected questions are listed. |
| `GET /api/eval/questions/{qid}` | `read` | `{record, gold_texts, findings}`: the question as stored, the text of the chunks its gold locators resolve to, and the validator findings. The last two come from the review cache and are empty lists when it does not cover the question. `404` for an unknown id. |
| `POST /api/eval/questions/{qid}` | `mutating` | Body: `action` (`verify`, `reject` or `edit`) and, for `edit`, the whole replacement `record`. Sets `provenance.status` (`verified`, `rejected` or `edited`) and `reviewed_at`, rewrites that question's whole sets file, and returns `{ok: true, record}`. |

Behaviour worth relying on:

- **The cache is a snapshot.** `findings` and `gold_texts` come from
  `<sets_dir>/.review_cache.json`, written by
  `python main.py bench validate --write-cache`, and are as old as that run.
  Without a cache they are empty, which means "not validated", not "no findings".
- **An edit is validated like a load.** `action: "edit"` sends the whole
  replacement `record`, checked by the same schema the bench loads questions with.
  A record that breaks it is a `400` carrying the schema error, and nothing is
  written. `record` is required with `edit` and refused with anything else.
- **Identity is locked.** An edit cannot change `id`, `suite` or `split` (`400`).
  The split is assigned once by `bench split`, and moving a question between dev
  and test would leak the sealed test set. The server sets only
  `provenance.status` and `reviewed_at`; the record keeps whatever
  `provenance.author` it carries, so an edited draft is still a draft unless the
  editor says otherwise.
- **Writes are atomic and serialised.** The sets file is replaced as a whole
  (a temp file, then a rename) under a lock, so a reader never sees half a file and
  two reviewers cannot overwrite each other with stale copies.
- **Real status codes.** Unlike the query API's retrieval knobs, failures here are
  `400` / `404`, with `{"ok": false, "error": …}` on the write path. A sets file
  the loader rejects (a hand edit with a typo) is a `500` whose error names the
  file, the question and the problem.

Verifying is the human check that makes a drafted question trustworthy, so a
client should confirm each verify, reject or edit with the operator rather than
looping over the queue.

### Document versioning

Which indexed documents changed since they were indexed, and chunk-level updates
of them that keep their previous versions. It is off by default
(`versioning.enabled`). Every call below except `status` refuses with a `400`
naming that key while it is off. A failure reading or writing the versioning files is a `500` that names the error. See [Document versioning](versioning.md).

| Endpoint | Tier | Behaviour |
|---|---|---|
| `GET /api/versions/status` | `read` | Settings, the newest scan (`counts`, `by_folder`) and the snapshot list. |
| `POST /api/versions/scan` | `mutating` | `{scope: "all"\|"monitored"\|<folder>, indexed_only, label}` queues `versions_scan`. |
| `GET /api/versions/changes` | `read` | `?scan=latest\|<file>&state=changed\|<state>&path=<folder>`: rows with `state`, indexed and current size and mtime, `basis`, `keep_history`, `history`, `updatable` and `why_not`. |
| `GET /api/versions/compare` | `read` | `?a=<scan>&b=<scan>`: the files whose state, size or mtime differ. |
| `POST /api/versions/adopt` | `mutating` | `{source_files \| all_unknown, verify}` queues `versions_adopt`. |
| `POST /api/versions/plan` | `read` | `{source_files \| all_modified, allow_unknown}`: per file `keep`, `meta_only`, `reembed`, `new`, `vanished`, `label_changes` and `why_not`, plus `totals`, `embeds` and `over_cap`. Synchronous; it embeds nothing. |
| `POST /api/versions/update` | `mutating` | `{source_files \| all_modified, allow_unknown, confirm_embeds}` queues `versions_update`, which changes the index. One refused document refuses the batch. |
| `POST /api/versions/keep` | `destructive` | `{source_files, keep: int \| null}` sets a document's history depth (`null` returns it to `versioning.keep_history`) and prunes at once. The reply names a history file no version lists as `leftovers`. |
| `GET /api/versions/history` | `read` | `?source_file=`: the kept versions. |
| `GET /api/versions/history/version` | `read` | `?source_file=&n=`: that version's chunks. |

When versioning is on, `/api/vault/tree` rows and `/api/documents` rows also
carry a `version` block. The `versioning.*` settings are read per request, so a
saved change needs no restart.

### Which service do I call?

- **Ask, search, compare, inspect evidence, or change warm retrieval defaults**
  → `:8051`.
- **Manage the corpus, persistent settings, jobs, OCR, provider secrets, or the
  eval review queue** → `:8052`.

Pair the two schema maps rather than assuming a copied capability list.

---

## Worked example: an agent's first three calls

```bash
# 1. Is the query API up, and what does this install accept?
curl -s http://127.0.0.1:8051/health
curl -s http://127.0.0.1:8051/schema

# 2. Ground a question — retrieval only, no generation backend needed
curl -s -X POST http://127.0.0.1:8051/search \
  -H "Content-Type: application/json" \
  -d '{"q": "how do we rotate service credentials", "top_k": 6, "include_text": 1200}'

# 3. Pull the full text behind the best hit
curl -s "http://127.0.0.1:8051/chunks/<id-from-step-2>?include_text=4000"
```

Next: [Agent integration](agents.md) for the patterns that make this
token-efficient in a loop.
