# Changelog

What changed in each Noetrix release, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the version
numbers follow [Semantic Versioning](https://semver.org/).

The version itself lives in `VERSION`. A release bumps it and adds an entry
here in the same commit, and the `Noetrix version:` line in each agent skill
(`SKILL.md`, `SKILL_RAGOPS.md`) moves with it; `tests/test_versioning.py`
fails when any of them disagree. The console shows this file under the
version chip in its header, beside what each part of the install is running.

What a read-only MCP client relies on (the `noetrix_search`, `noetrix_get_chunk`
and `noetrix_health` tools, the fields they answer with, `mcp.search_defaults`,
the `retrieval` defaults and `requirements.txt`) is pinned in
`tests/mcp_surface.json`, and `tests/test_mcp_surface.py` fails when it changes.
A change to it updates that file in the same commit and adds a line under
`### Changes for MCP clients`. Between releases that line goes under
`## [Unreleased]`, above the newest entry; the next release turns that heading
into its own.

<!-- --8<-- [start:notes] docs/release-notes.md shows everything below this line -->

Versions before 0.27.0 were never numbered at the time. Their entries were
reconstructed on 2026-10-14 from the commit history and the session notes,
one per shipped milestone, so read them as a map of when things landed rather
than as release-day notes.

## [0.39.1] - 2027-01-02

One fix: a deleted document could come back. Earlier versions have the bug too, so update if you delete or retag documents.
Nothing is re-embedded and no setting changes.

To see whether an earlier overlap left something behind, run `python main.py check-stores` while nothing writes the index. A
document you deleted that is named as "only in the chunk files" is such a leftover: delete it once more.

### Added
- **`main.py check-stores` names the documents on which the chunk files and the vector store disagree.** It reads only, and
  exits with `1` when there is one and with `2` when it could not compare.

### Changed
- **Restart-all refuses while a delete or a retag runs** (`409`, nothing restarted), as it does while a job runs.

### Fixed
- **A deleted document no longer comes back when two requests overlap.** Two deletes, or a delete and a retag, sent at the same
  moment both answered "done", and the later one wrote back the rows the earlier one had removed from the chunk file. The
  next keyword index rebuild then made the document findable again. Now one runs and the other gets a `409` and changes
  nothing, and no job starts inside a delete or a retag.

## [0.39.0] - 2027-01-01

For installs that only answer questions, and for the programs that call them. A new serve-only mode closes everything but
the read routes, and a misspelled search option is named instead of ignored. With the mode off, search and answering work
as in 0.38.0; the smaller changes for every install are listed below. One of them can stop an install that worked: a broken
`security:` block is an error now. Nothing is re-embedded.

### Added
- **`security.serve_only: true` makes an install that only answers questions.** The query API serves its read routes only, or
  only the ones `security.serve_only_routes` names. The console does not start, HyDE and query decomposition stay off, and
  other machines are refused unless `RAG_API_TOKEN` is set. It is off by default. See "Serve-only mode" in `docs/api.md`.
- **A misspelled search option is no longer ignored without a word.** `/search`, `/query`, `/query/stream`, `/answer`,
  `/evidence_pack`, `/compare`, `/compare/stream` and `/graph/expand` still answer, and name every request field they do not
  know in `warnings`, also one inside a `/compare` branch. A coming release will refuse such a request with a `422`, so fix
  the callers that get the warning.

### Changed
- `requests` is 2.34.2 (was 2.32.5) and `python-multipart` is 0.0.34 (was 0.0.20). Both older versions have published
  security flaws. An existing install gets the new ones with `pip install -r requirements.txt`, the container with a rebuild.

### Fixed
- **A mistake under `security:` is easier to find.** The query API logs it at startup. While it answers every request with
  that error, `start.sh` and `start.ps1` stop at once and show it; they used to wait their full time limit and then blame a
  slow download. A `security:` block that is not made of `name: value` lines (a stray dash, a missing colon) is an error
  now; it was read as empty. The query API answers every request with that error, and the console, the MCP server and
  `rag query` do not start. In Docker the container then stops and restarts again and again until the file is corrected;
  `docker compose logs rag` shows the error.
- **An error about a `security:` setting no longer reveals what a variable holds.** It quotes the setting as `config.yaml` has
  it. With a `${VAR}` there it printed the variable's value, which may be a secret, also to callers without a token.
- **"Restart both" reads `config.yaml` first.** When the file cannot be read, or has an error under `security:`, it restarts
  nothing and says why. It used to restart both services into that error. With `security.serve_only` switched on, it says
  that the console closes for good and that the MCP server needs a restart of its own.
- **A query API that never gets ready is no longer always called a crash.** The console also names the other cause: an error
  about `config.yaml` that the page is not allowed to read, and the address that shows it.

### Changes for MCP clients
- `noetrix_health` has a new field, `query_api.serve_only`.
- With `security.serve_only` on, only `noetrix_health` and the query API's read tools are listed, and `noetrix_health` says
  why the others and the console are missing.
- `requirements.txt` pins newer versions of `requests` and `python-multipart` (see Changed). `noetrix_search`,
  `noetrix_get_chunk` and `noetrix_health` take the same arguments as in 0.38.0, and the search defaults are the same.

## [0.38.0] - 2026-12-20

A reliability release: no new pages, but many ways to lose data or get a wrong answer without being told are closed. An
ingest no longer empties or shrinks a chunk file, two vaults no longer share files, and search keeps working while documents
are deleted or rebuilt. Settings cannot leave `config.yaml` unreadable or send an API key to a new address. A blank or
cut-off answer says what it is. Nothing is re-embedded, and the ids of a default install stay as they are
(one exception: notes with an empty `course:` property).

### Added
- The console shows one line under an answer, in Ask, Compare, the graph answer, Copy and the `.md` exports: whether it was
  cut off at `max_tokens`, and what the citation audit found. The command line and the web app say when an answer is cut off.
- The Ledger shows the banner that says `:8051` still serves an older index.
- `GET /api/km/maps` lists maps it could not read under `maps_skipped`, and the Graph tab names them.
- `POST /api/ingest_inbox` lists requested files it did not find under `missing`, and an OCR answer says `dropped` when its
  region was deleted during the run.
- Bench runs record the sources the model received, why it stopped and what it used, and a digest of the knowledge maps a
  walk could follow.

### Changed
- **A job runs only against the vault it was queued for.** After a vault switch such a job ends as `skipped` and names both
  vaults, and retrying it on another vault is a `409`.
- `rag query` prints one audit result, the computed one (`LLM audit:`). The `Citation audit:` line, the model's own claim,
  is gone. A reply without an answer makes it exit with code 1 and print the sources.
- A loader that would empty a chunk file that holds rows exits 3 and leaves the file alone. The message says how to delete
  documents on purpose. A run narrowed by a filter in `config.yaml` needs its own `--output`, as one narrowed by a flag does.
- **A document is replaced only once its new rows are indexed.** Re-indexing a canvas and replacing a document from the OCR tab
  used to remove the old chunks first. Now the append does it at the end, so a failed or cancelled job leaves the document
  searchable, and Retry finishes it. Both answers have `will_replace` instead of `removed` and `replaced`. On the command line:
  `index --append FILE --replace`.
- A retag is refused (`409`) while a job that writes the index is queued or running: repeat it afterwards. It used to go
  through, and the job could undo it.
- `index --append` takes only files the keyword index is rebuilt from: `data/<name>_chunks.jsonl` and the configured chunks file.
- Pages that cannot be read this time (OCR off or down, a cut-off PDF) keep the rows an earlier run made from them, and the
  run names them. So do files that fail to load. A folder that cannot be listed stops the run when the chunk file holds rows
  from it.
- A full build that dies half way is refused by the query service, instead of being served as if it were the whole index.
  Run `main.py index` again.
- A re-embed that finds chunks added or removed while it ran stays unfinished, and the same command goes on from there.
- Mapping a second PDF with the same title and pages is refused until `--title` is given. The model that re-checks a
  shortened summary may not be the one that wrote it under another spelling.
- The built-in course names and skipped headings apply only with the built-in taxonomy: not with `detect_from_path: false`,
  and not with a taxonomy of your own. Such installs get new ids for the notes concerned at their next parse.
- The bench's `G-legacy` arm no longer walks knowledge maps, as its description says; `G-e1e4` does. Compare graph runs only
  when their map digests match.
- `config.example.yaml` sends no key to the local OCR server (`pdf.vlm_ocr.api_key_env: ""`).
- Upgrading: the steps in `INSTALL.md` keep `.env` and `config.docker.yaml`.

### Fixed
- **Settings.** A value with `#` or quotes is replaced whole, and the file is only written when it parses and reads back as
  sent. A new OCR or generation address is refused while any API key could be sent to it, also by a
  provider or preset chosen later. `GET /stats` shows the live defaults.
- **Vaults.** Two vaults with the same folder name get their own chunk files and index. Setting up another vault in Settings
  cannot overwrite the first one's files. A lane's own `vault_path` follows the switch. An inbox outside the vault is left alone.
- **Search.** A document deleted while `:8051` runs no longer makes searches fail. When only a restart helps, the message
  says so. Lexical reranking reads every script, not only Latin.
- **Index.** A full build accepts an id that a parse wrote twice. A re-embedded copy embeds a text again when it changed
  under the same id. An append brings the same chunk up to date in the other chunk files too (each keeps a `.bak`), so a later
  rebuild no longer brings old text back, and a tag a file lost leaves both indexes. Copying from an unfinished index is refused.
- **Answers.** A reply that holds no answer (empty, only reasoning, or only a confidence line) is an error that keeps the
  retrieved sources. A streamed refusal is reported as a refusal.
- **Ingest.** Pages and the OCR engine set for an inbox PDF are used; the plan showed them, and the whole book was ingested.
  Bad page ranges and names with a comma are refused before any file moves. One note with a comma in its path no longer stops
  the refresh of the others. Web import no longer saves a block page or an error page as the article. An empty `course:`
  property is no course (such a note gets new ids at its next parse). A canvas can be placed on another drive.
- **OCR.** Corrections saved while a region is being read are kept. A reply cut off at `max_tokens` is an error in the OCR
  tab and a warning in a book ingest. A server that answers nothing for three pages in a row counts as down. Region
  proposals ask PaddleOCR for its own language.
- **Maps and canvases.** One damaged map no longer breaks the map list or versioning scans. A bookmark without a page no
  longer cuts a chapter short. Links to files ending in `.PDF` work, and canvases with a byte order mark are read.
  Suggest label no longer offers one of the model's alternatives as its answer.
- **Versioning.** The first tag added to an untagged note reaches the index. When a retag
  removed all of a document's tags, its next update brings the file's own back. Scans list no new files from folders every
  ingest skips. Job history names the ingest that made a chunk file, not the append after it.
- **Deploy.** The reranker accepts passages up to its context size. `smoke.py` works on a copy of the folder it is given.
  A build that cannot ask git no longer calls itself clean.
- **Bench.** A rejected question, a folder that cannot be written and a missing git checkout each get a clear message.

## [0.37.0] - 2026-12-17

A console release. Ingest becomes four pages: adding documents, a canvas drop zone that makes new
graphs walkable, an Advanced job form that shows the command it will run, and a page that takes
files chosen in the Vault tab and plans their ingest or refresh. Graph tab rows say whether each
canvas is indexed, and a banner says when the query API is serving an older index. Description
mode gains pictures drawn from the live config. The Ledger tidies up and answers two new questions:
what the corpus is made of, and which documents are missing metadata.

### Added
- Ingest tab sidebar with four pages: **Add documents**, **Graph & canvases**, **Advanced job** and
  **From the vault**. The console reopens the page you left, and a badge counts what waits on a
  page (inbox files, dropped canvases, files sent from the Vault tab).
- **Advanced job**: every job kind as a card, its fields grouped (scope, chunking, OCR, output)
  with the config's own values as placeholders, and the exact command line the job will run,
  refreshed as you type. A value the job would refuse shows that refusal and holds Queue.
  `POST /api/jobs/preview` returns the command line, or the refusal, and queues nothing.
- **Graph & canvases**: a drop zone stages `.canvas` files in the inbox's `_canvas` folder
  (`POST /api/upload` with `subdir=_canvas`; `GET /api/canvas/staged` lists them), a folder the
  canvas lane never reads. **Place & make walkable** moves a staged canvas, or copies a
  knowledge-map canvas, into a vault folder you pick and queues its re-index
  (`POST /api/canvas/place`). It never overwrites and refuses a staged canvas that is already
  indexed, and every refusal it can know about comes before the move. Beside it, every canvas in
  the vault with its status and **Make walkable**, for one canvas or for every unindexed or changed
  one in scope; canvases under `parser.skip_roots` or `canvas.skip_roots` are marked "excluded by
  config" and left out of that bulk action.
- Canvas status chips (indexed, not indexed, changed since indexed) on the Graph tab's file list
  and the Graph & canvases page: `GET /api/canvas/files?status=1`.
- A freshness banner on the Graph tab and the Graph & canvases page when `:8051` was started
  before the last index-changing job finished, with a Restart button: `GET /api/index/freshness`.
- **Vault → Ingest**: tick any files in the Vault tab (tree, search results or the versioning list,
  indexed or not) and **Send to Ingest**. The From the vault page shows the plan before anything
  is queued: a new file gets a scoped ingest and an append into its own chunk file; an indexed
  canvas re-indexes; indexed notes, notebooks and code refresh through document versioning (with
  an *allow unknown* tick); an indexed PDF is listed as not refreshable yet. A file whose ingest
  filter would also pick up a file you did not send is skipped, and the plan names that file.
  `POST /api/ingest/from_vault/plan` and `POST /api/ingest/from_vault/queue`; the queue builds the
  plan again on the server.
- The Vault tab's tree and search list canvases and code files too, each row naming the ingest
  lane that reads it.
- Description-mode pictures, drawn from the live config: how the picked chunking splits a long
  section (Add documents, Advanced job), how a graph walk spreads from a seed (Graph & canvases,
  Query → Graph) and how the lanes fuse into the rerank pool (Query → Ranking & context). They
  play once and stay still when the system asks for reduced motion.
- Ledger → Domains card: **Metadata gaps** (documents with no domain, no course or no tags), then
  **Content mix** (chunks and documents per source type: PDFs, notes, notebooks, code, canvases,
  other). Each gap opens the Documents tab filtered to exactly those documents. `/api/overview`
  reports `by_file_type` and `gaps`; `/api/documents` takes `missing=domain|course|tags` (any other
  value is refused with a 400, not ignored), and the Documents tab has the matching filter.
- Ledger → Chunk files card: above the chunk-file table, the registered vaults, the active one
  marked, with a Switch shortcut (the same confirm, switch and restart flow as Settings → Vaults)
  and a link to Settings → Vaults.
- The chunk-file table's columns resize by dragging a header's edge; the last column takes what is
  left, so narrowing File slides Chunks and Modified toward it. Widths are kept in the browser;
  double-click a grip to reset.
- **View all**: lists that could outgrow their card (the inbox, converted files, job cards, the
  plan preview, the canvas preview, the Vault tab's staged edits and the new Ingest pages' lists)
  are capped, and while one overflows a button opens it in a wide dialog. The list itself moves into the dialog, so it keeps
  refreshing and its row buttons keep working.
- **End-to-end test** (opt-in, `NOETRIX_E2E=1`): a real console on a throwaway copy of the code,
  with a scratch config, vault and store, runs the real jobs for Place, a refused collision,
  Vault → Ingest and the full-rebuild guard. See docs/operations.md, Testing.

### Changed
- Tab order: Ledger, Ingest, Query, Vault, Documents, Graph, Jobs, OCR, Eval, Settings, Info. The
  Info tab's workspace map follows the same order.
- The old Advanced dropdown and the "4 · Graph & canvases" panel are now Ingest pages of their own.
- The Ingest tab's "Maintenance · Quick actions" card is gone and its buttons sit where their work
  is: Rebuild BM25 on the Ledger's Index health card, Recalibrate courses (dry-run) under Vault →
  Draft edits, the VLM OCR prefill in the OCR tab (it switches to Ingest and fills the Advanced job
  page, as before). The Jobs designer spans the full row.
- The canvas lane skips a folder named `_canvas`, wherever it sits, as it already skips `.obsidian`
  and the like: that is the drop zone's staging folder.
- A finished `versions_update` job now also counts as index-changing for the freshness banner (it
  already restarted `:8051`).
- The Ledger's stat cards are compact and their values scale with the window: the detail line is
  its own block, Index health's Rebuild button sits in its label row, and the check date joins
  the detail line.
- Domains and Chunk files split the row evenly, and the chunk-file list fills whatever height the
  row leaves, so neither card ends in a blank band.
- Query composer: the keyboard hints sit on the left and the model pill on the right.
- The selected Answer / Compare / Graph pill is a soft amber tint instead of a bright white glow.

### Fixed
- A second line under the tab bar: the header drew its own border 40px below the tab bar's.
- The Ledger's stat cards sat flush on the cards below them, and the Chunk files card was wider
  than the window, so the page scrolled sideways.

## [0.36.0] - 2026-12-16

A hardening release, from a full code review. The console renders untrusted text safely, stored
keys and `.env` secrets stay where they belong, writes to the data that cannot be regenerated are
crash-safe, and document versioning and the knowledge-map walk recover from the failures the review
reproduced. Answer quality was measured again with Claude Haiku 5.5 and Sonnet 5.5 (below).

### Security
- The console sanitises every Markdown render (notes, imported pages, source chunks, answers).
  Active elements, event handlers, `style`, `id`, `name`, `data-*`, a label's `for`, every class
  but code's `language-*`, and `javascript:` / `vbscript:` links are removed, so rendered text can
  neither run script nor work one of the console's own controls. An image loads only from `data:`
  or `blob:`; any other image becomes a chip that loads nothing until it is clicked, so an answer
  can no longer make the browser fetch an address while it streams. Task-list checkboxes stay, disabled. A Content-Security-Policy backs this up, and the
  CDN files (marked and KaTeX) are pinned by their hashes, so a changed file no longer loads.
- The console keeps the API token for the current tab only: a new tab asks again.
- Sources reach the model as `<source>` elements, and the prompts say their text is data, never
  instructions.
- Settings can no longer read a secret back: `POST /api/settings` refuses a new `${VAR}`
  reference (the services expand them from the environment), and `GET /api/settings` shows values
  as written. Provider fields, picker models, vault paths and `.env` keys refuse one too.
- A stored provider key is sent only to that provider's saved address. Moving a provider whose key
  is set to another address takes the key typed again in the same request (the console's Add sends
  what its key box holds), a custom endpoint's key variable must be credential-shaped and not
  already hold a value, and `POST /api/providers/models` is `mutating` (it sends a credential over
  the network). A typed key holding a control character is refused before `.env` is written (a NUL
  there stopped every later start), and a failed move puts the stored key back.
- Cross-origin reads are allowed only from the origins the request guard trusts (the console and
  `security.allowed_origins`), no longer from any localhost port.
- Network and device paths (`\\server\share`, `\\?\`, `\\.\`) are refused by the folder browser,
  folder settings and the vault switch before anything touches them. A knowledge-map job refuses a
  `pdf` that reads as an option, a custom ingest refuses an output outside the data folder or onto
  a lane's own chunk file, and a fetched file's destination must stay inside the vault through
  links too.
- Uploads are capped by `webui.upload_max_mb`: over the cap is a `413` that keeps the files
  already saved, and an upload never overwrites an existing file.
- OCR Studio figures must lie under the figures folder, and a network or device path is refused
  before anything touches it. The MCP bridge asks before
  `POST /api/fetch-engines/{name}/check`, now `mutating`, and lets read-tier agents post only to
  the routes on its read allowlist.
- Web import refuses a public page that redirects to a loopback, private or link-local address:
  the `requests` backend checks every hop, and the browser backends and the PDF print check the
  address the page ended at.
- `POST /api/versions/plan` gives a path outside the vault one answer whether or not a file is
  there, so it no longer shows which files exist outside the vault.
- The embedding sidecar refuses an oversized request or batch (`EMBED_MAX_BODY_BYTES`,
  `EMBED_MAX_INPUTS`), and the Kubernetes pods no longer mount a service-account token.

### Fixed
- Primary data is written crash-safe. Every loader writes its chunk JSONL to a temporary file and
  swaps it in when the run succeeds, so a failed or cancelled ingest leaves the previous file whole
  (it used to be emptied at the start), and the PDF loader archives its PDFs only after the swap.
  The BM25 index and its count file, `config.yaml` and `.env` are written the same way; where a
  container mounts `config.yaml` and `.env` as single files, the write falls back to rewriting the
  file in place, as before. Chunk files never take that fallback: `dedup_jsonl.py` and every
  rewrite (deletes, retags, document updates) replace them whole, each writer through a temporary
  file of its own (two writers used to share one and could interleave their rows), and a refused
  replace says whether the new content was kept and where.
- Document versioning:
  - an update interrupted after it rewrote the chunk files can be run again to completion; it used
    to fail on every retry and could lose a kept version;
  - each chunk file changes in one step, so an update killed between two files recovers;
  - files whose names only case-folding merged (`Straße.md` and `Strasse.md`, Armenian `և` and
    `եւ`) are separate documents again: updating one deleted the other's rows;
  - a mapped PDF the inbox archived no longer reads as outdated.
- The knowledge-map walk skips and names a `map.json` it cannot read, which used to break every
  graph walk, and ranks map seeds in one ranking across all maps.
- Retrieval: a transient Chroma error no longer switches the HyPE lane off until restart, and the
  echo's new `lanes_failed` names a lane that failed (`hype` now says whether the lane ran). The
  lazy loads are thread-safe (concurrent first requests loaded the cross-encoder twice).
  `top_k: 0` is an error. The metadata boost matches a tag where a word starts: `art` no longer
  matches `particle`, while an Armenian case ending on a tag still counts.
- A graph walk refuses `rerank: none`, which silently cut every walked chunk: under the `fast`
  profile (or any call, preset or vault that sets `rerank: none`), `POST /evidence_pack` with
  `graph: true` is now a `400` that says so. The console's graph view is unaffected.
- Generation: an empty or refused reply is an error, never an empty answer. The `CONFIDENCE` line
  and citations are also read after an Armenian full stop, fullwidth punctuation, a bullet or a
  blockquote, and never inside code. A leading reasoning block is stripped. The knowledge-map step
  retries an empty reply with feedback.
- LLM calls have a time limit and a retry budget: 300 s per attempt and one retry by default. HyDE
  gets one short attempt, query decomposition keeps its retries, and a long Claude reply streams
  when it would outlast the limit.
- Jobs: a cancel takes the jobs lock and ends the job's whole process tree, cancelling a finished
  job is a `409`, and jobs no longer receive the console's Ctrl-C.
- Deleting a document is a `409` while a job that would undo it is queued or running (an ingest,
  an append, a document update, a HyPE or graph build) or while a sparse rebuild is running, and a
  Chroma failure part way is a `500` that says what may already be gone. The rebuild a delete queues
  starts at once, so remove several documents by selecting them and deleting them together.
- The versions timer survives any error, a versions call that cannot read its files answers with
  the reason, and `versioning.scopes` travels with its vault.
- The bench's graph warm-up reranks with the arm's own mode.

### Added
- `generation.max_context_chars`, off by default: a cap on the context sent to the model. The
  answer's `generation.sources_dropped` counts the sources it cut.
- `webui.upload_max_mb`, the console's upload cap.
- The timeout settings are documented in both configs: `generation.timeout_s` and `max_retries`
  (also per provider entry), `retrieval.hyde_timeout_s`, `retrieval.decompose.timeout_s`.
- Four eval questions, two code and two personal, so every suite holds its target.

### Changed
- The HyDE cache key includes the backend and its address, so drafts made through a live provider
  are drafted again once.
- Versioning record keys no longer case-fold. A document whose name holds `ß`, `և`, a final `ς` or a
  ligature reads unknown until it is adopted or updated again.
- Answers parsed by this release can score differently from older run records under the judge
  (more confidence labels read, code skipped). Re-judge an old run before comparing it.

### Measured
- Answer tier on the dev split (201 questions; the shipped pipeline as `default-k10`, answers from
  its first 7 chunks), generated through the `claude` provider and judged by Claude Opus 5.5:
  - Claude Haiku 5.5: nugget recall 0.805 [0.754, 0.854], citation precision 0.979, abstention
    accuracy 0.864 on the 22 unanswerable questions.
  - Claude Sonnet 5.5: nugget recall 0.834 [0.787, 0.880], citation precision 0.998, abstention
    accuracy 0.955.
  - Paired over the 176 questions both runs judged, Sonnet 5.5 recalls more nuggets than Haiku
    5.5: +0.030 [+0.007, +0.055].
  - Retrieval on the same run: nDCG@10 0.759 [0.709, 0.808], recall@10 0.875. It is unchanged
    from 0.35.2: run through the 0.35.2 code, every one of the 179 answerable questions gets the
    same ranked list.
  These are advisory: the judge has not been calibrated against the owner's own grading.

## [0.35.2] - 2026-12-11

### Added
- Document versioning, off by default (`versioning.enabled`). It shows which indexed documents
  changed since they were indexed, and updates selected or all modified ones at chunk level,
  keeping their previous versions. The docs have a Document versioning page.
  - **Scan** on demand: **Scan now** in the Vault tab, `POST /api/versions/scan`,
    `main.py versions scan`, or every N minutes inside the console's own job queue
    (`versioning.scan_every_min`). There is never a resident file watcher. Each file is
    unchanged, modified, new, missing, moved, or unknown (indexed before versioning, with no
    record). A scan reports counts per state and top folder, the indexed and current size and
    mtime, and a saved snapshot (`versioning.keep_scans`); two snapshots can be compared.
    `versioning.scopes` names the monitored folders.
  - **Adopt** gives documents indexed earlier a baseline. With verify, a document counts as
    verified only when a re-parse equals its indexed (id, text) rows exactly.
  - **Plan and update** compare a re-parse with the index by (id, text). An edit past a
    chunk's first 500 characters keeps its id and is re-embedded. A metadata-only change is
    written without embedding. Vanished chunks leave every collection and sidecar, the chunk
    JSONLs are rewritten, and BM25 is rebuilt once per batch. Labels from a retag carry over
    (`versioning.carry_labels`), and an update that would embed more than
    `versioning.max_embed_chunks` asks first. PDFs are detect-only in this release.
  - **History**: `versioning.keep_history` previous versions per document, 1 by default (0
    keeps none). A document's own number can be set in the Vault tab, the Documents tab,
    `POST /api/versions/keep` or `main.py versions keep`. A kept version's chunks open
    read-only from the History view or `GET /api/versions/history/version`.
  - `index --append` records the files it indexed, so a new ingest starts with a baseline.
  - The Settings tab has a Versioning group. Its keys apply without restarting the console.
- The graph walk covers knowledge maps. Graph mode (`POST /graph/expand`,
  `POST /evidence_pack` with `graph: true`, the console's graph view) now also walks the
  active vault's staged knowledge maps (`graph.knowledge_maps`, on by default):
  - It seeds from the map nodes on the mapped PDF's best-matching pages.
  - It follows the map's edges.
  - It links each node to the PDF chunks on its quoted pages, so a graph answer cites the
    document and never the generated map.
  - `km:<map>#<node>` ids seed a walk directly.

  A vault whose only graph is a map used to walk nothing.
- Knowledge maps from the console: the fetched list and the inbox can send a PDF to a map run.
  A dialog sets the page range, the title, and whether the document is also indexed. The run
  is a console job with a progress card on every tab, and the Graph tab lists the vault's
  staged maps, with a read-only view and **Remove map**. The map form in Custom jobs takes the
  same options.
- Knowledge maps of laws:
  - A page range with chapter headings is cut into its chapters
    (`knowledge_map.scout.section_patterns`).
  - A `statute` template makes articles the nodes.
  - Flattened superscript article numbers come back as `Art. 18.1`.

### Changed
- Each vault keeps its own eval sets: `eval.sets_dir` joined the per-vault keys, so one vault's
  Eval tab no longer lists another vault's questions.

### Fixed
- `index --append` rebuilt BM25 from token strings, which could run a container out of memory
  with a few GB free. It now builds from token ids: about half the peak, identical scores. A job
  the operating system kills now ends its log with a line that says so and suggests Retry.
- The Mac demo build reads its eval sets from the data volume, so refreshing the container no
  longer empties the Eval tab.

## [0.35.1] - 2026-12-07

### Added
- A demo video. The README and the docs home page now have a "See it run" section. It shows one
  topic end to end, recorded live from the console and the query API on a demo vault: fetch,
  preview, OCR, ingest, a cited answer with its evidence, the comparison tree, and a question the
  corpus cannot answer. The MP4 is attached to this release. The README shows an animated preview
  and the docs page a poster image, and both live in `docs/assets/demo/`.
- Four animated background styles in Settings > Appearance > Animated background: aurora
  curtains (the new default), grain gradient, silk, and soft liquid with a fixed grain layer. The
  pick is local to the browser and kept beside the sliders. Reset returns to aurora, and a saved
  style this build no longer ships also falls back to aurora. All four shaders compile when the
  context is made, so a GPU that rejects one turns the background off with the usual note
  instead of failing on a later pick. Every style brightens a theme colour by at most 1.24×, the
  factor the contrast cap tests against, so text keeps 4.5:1 in every style.

### Changed
- Console corners are continuous squircles (`corner-shape: squircle`, Chromium 139+; other
  browsers draw the same radii as round arcs). Circles and capsules keep round ends. Radii follow
  one concentric scale, 7 / 10 / 14 / 32 px (`--r-sm` / `--r` / `--r-lg` / `--r-xl`): panels,
  stat cards and the modal use the largest, with a softer edge and a faint top sheen.
- Every theme's background colours (`--liq-1..3`) are more vivid. Chroma is raised in OKLCH at
  the same hue and lightness, inside sRGB and the contrast rule.
- The app image installs torch and the requirements with uv 0.11.21 (pinned) instead of pip.

### Fixed
- Fetch engines: **Update** is refused inside a container. There the non-root user cannot write
  site-packages or `/ms-playwright`, so pip fell back to `~/.local`. That shadowed the pinned
  engine packages, skipped their browser installs and broke every Chromium launch until the
  container was recreated. The rules now:
  - `POST` of an `engine_update` job answers 400 at queue time and names the lasting fix: bump
    the pin and rebuild.
  - `src/fetch_engines.py` reports `update_allowed` and refuses before running anything.
  - The console disables the button and shows the reason as its tooltip.

## [0.35.0] - 2026-12-04

### Added
- Restart both services from the console. A **restart both** button in the header (beside
  **restart :8051**) restarts the query API and then the console itself, which is what a vault
  switch or a setting marked `:8051 + :8052` needs. A vault switch now offers to do this at once.
  The page waits for the new console (a changed `boot_id` from `GET /api/service/console`), then
  for `:8051` to report ready, then reloads. Under the button is `POST /api/service/restart-all`:
  it restarts `:8051` as `POST /api/service/restart` does, then the console exits with code 75
  and whatever launched it starts it again. `rag console` loops in the same window, so the log
  stays there and Ctrl+C still stops it. In Docker (the Mac bundle, the public and cold archives,
  Kubernetes) `docker-entrypoint.sh` now runs the console under a supervisor loop instead of
  `exec`. Any other console exit still stops the container, and the shell passes `docker stop`'s
  SIGTERM on to the console. The endpoint refuses and restarts nothing when the console was not
  started by one of those launchers (`NOETRIX_CONSOLE_SUPERVISOR` unset, so restarting would
  only stop it), while a job is queued or running, or while a restart is already under way. A
  failed `:8051` restart leaves the console running, and so does a job queued while `:8051`
  restarts (the page then says so instead of waiting). It sits behind the same host, origin and
  token guard as every other console POST.
- A model picker in the Query composer. A pill under the question shows the model that answers
  and, as bars, the effort picked; it opens a panel with the providers `:8051` reports on a rail,
  one search across all their models, and the effort levels the picked model takes. A pick
  applies to this browser tab's Asks at once (sent as `provider`, `model` and `effort`, no
  restart) and is remembered per browser; a pick that stops being usable is dropped. A model
  whose key is missing links to its card in Settings. **Set as default** writes
  `generation.provider` / `generation.model` to `config.yaml` (as Settings does) and offers
  **restart :8051 now**, since `:8051` reads them at boot; the effort stays a per-tab choice.
  The panel is a native popover and works from the keyboard (arrows, Home/End, Enter, Escape).
- A provider catalog in Settings (`src/llm/provider_catalog.py`): one card per built-in provider,
  grouped as local servers (FreeLLMAPI, Ollama, LM Studio, llama.cpp, vLLM, KoboldCpp), model
  makers (OpenAI, Claude, Gemini, DeepSeek, Kimi, Grok, Mistral, MiniMax, Z.ai) and routers or
  hosts (OpenRouter, OpenCode Zen, Hugging Face, Groq, NVIDIA NIM, Together, Fireworks,
  Cerebras), plus a custom endpoint card for any OpenAI- or Anthropic-compatible server. A card
  saves the key to `.env` (only its last four characters are ever shown), changes the endpoint
  under Advanced, **Test** lists the provider's live models, **Add to config** writes its
  `providers:` entry into `config.yaml` with comments kept, and **Add to picker** appends a model
  to `providers.<id>.models`. The catalog ships no model ids: they come from each provider's
  live list. Behind it: `GET /api/providers/catalog`, `POST /api/providers/models`,
  `POST /api/providers/add` and `POST /api/providers/pin`.
- `effort` on `/query`, `/query/stream` and `/answer`: the thinking effort for one answer, on the
  backend the call uses. Claude takes its model's levels as before; an OpenAI-compatible
  provider takes the levels its `providers:` entry lists as `reasoning_efforts` (the catalog
  fills them for the providers whose docs name them), sent as `reasoning_effort`. A level the
  backend does not take stops the call before any model runs, with an `ERROR` answer (or a
  stream `error`) naming the ones it does. `GET /providers` and the Models
  dimension of `/compare/options` list each backend's levels as `efforts`.
- `max_tokens_param` on a `providers:` entry: `max_completion_tokens` for OpenAI's own API.
- Live progress steps for an Ask: **Retrieving**, **Writing**, **Checking citations**, each with
  its time once done, in place of the busy text. `/query/stream` sends a `stage` event
  (`{"stage": "checking"}`) when the citation audit starts, only to a client that sends
  `"progress": true`, so existing clients see the same events as before.
- The empty question box types this vault's recent questions as its placeholder (a static
  example under reduced motion, nothing new without history), and **Ask** glows once there is
  a question to send.
- A comparison tree exports as `.md` (answers, evidence, overlap and the model table) and `.json`
  (the raw `/compare` result, for logs). The model table exports as `.csv` and copies as a markdown
  table.
- The OCR tab has an engine **guide**: how Tesseract, the PaddleOCR sidecar and any OpenAI-compatible
  vision model are switched on, and three ways to plug in an outside OCR engine (a `vlm` preset, an
  adapter that speaks the sidecar's `/health` + `/ocr` contract, or a new engine in code).

### Changed
- `POST /api/engines/set` (and the MCP `noetrix_set_engine`): when the console must restart
  too, `next_op` is now `POST /api/service/restart-all`. It used to be `POST /api/service/restart`
  (which leaves the console on the old value), or `null` when only the console needed it, with a
  "restart :8052 by hand" warning.
- The console header groups its controls: the two service dots share one status pill,
  **restart both** moved into a menu on the **restart :8051** split button (which shows its
  progress), and descriptions and theme are icon buttons whose names are in their labels.
- In a comparison tree the model table ("Branches at a glance") now sits below the overlap pairs,
  and the Output select shows **· fixed** with a disabled look when a Models or LM backends tree
  pins it to generated answers.
- The Settings tab shows one group at a time, picked from a left bar (remembered per browser):
  Appearance, Vaults, Models & providers, Retrieval & reranking, Embedding, OCR & PDFs, Paths &
  console, Fetch engines, Experimental. Each server-side group holds its own fields, and one
  save bar under them writes every group's edits.
- A preset, profile or reranker comparison tree answers with the model picked in the composer.
  A Models tree still names its own; a branch takes no effort.
- `POST /api/providers/key` also accepts the key variables the built-in catalog names, so a key
  can be saved before its provider is added.

### Fixed
- A Models or LM backends comparison never showed its shared evidence list. It was built as a
  `<section>`, which the console's tab rule (`section{display:none}`) hides, so it rendered with
  zero height.

## [0.34.0] - 2026-12-03

### Added
- Claude on current models. `config.example.yaml` ships a `claude` provider entry (`kind: anthropic`,
  `model: claude-opus-5-5`, `api_key_env: ANTHROPIC_API_KEY`, `thinking_headroom: 8000`) whose
  `models:` list holds Claude Haiku 5.5, Sonnet 5.5, Opus 5.5 and Fable 5.2, while
  `generation.provider` still ships as `freellmapi`, so a fresh install needs no Anthropic key. To
  answer with Claude, put the key in `ANTHROPIC_API_KEY` (the console's Settings tab writes it to
  `.env`), set `generation.provider: claude` and a `generation.model` from that list, and restart
  `:8051`. A `config.yaml` written before 0.34 has no `claude` entry: copy it from
  `config.example.yaml` into `providers:` first, or the query service fails at startup because
  `generation.provider = 'claude'` is not in the `providers:` registry. The pinned `anthropic` 0.87.0
  needs no upgrade.
  - `generation.effort` (`null`, `low`, `medium`, `high`, `xhigh` or `max`; ships as `low`; absent or
    `null` leaves the model's own default) goes out as `output_config.effort`, and only to a Claude
    model on an `anthropic`-kind provider that takes that level (Claude Haiku 4.5 and Sonnet 4.5, for
    example, take none, and Opus 4.6 and Sonnet 4.6 no `xhigh`). Otherwise the call runs without it and
    the log says so, so `low` changes nothing for other models.
  - `generation.refusal_fallback` (ships as `true`; absent means `true`): on an `anthropic`-kind
    provider, for `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-fable-5-2`, `claude-opus-5` and
    `claude-fable-5-1`, a question a safety classifier declines is re-run inside the same call on the
    model Anthropic recommends for that refusal category (the beta `server-side-fallback-2026-07-01`,
    with `fallbacks: "default"`). Not every category has a fallback model, and Claude Haiku has none;
    `false` turns it off. A decline that no fallback answers is a generation error naming the model
    and, when the API gives it, the refusal category, never an empty answer.
  - Either key with a value outside its allowed values fails the query service's startup, naming the
    key.
  - A `providers:` entry's `thinking_headroom` (a whole number of tokens, 0 or more; absent or `null`
    means 0) is added on top of each call's own `max_tokens`, since a Claude model's thinking counts
    against it: the answer's `generation.max_tokens` (or the request's `max_tokens`), and the fixed
    budgets of the audit's verify pass (500), query decomposition (300) and HyDE (200). A Claude model
    before Opus 5, Sonnet 5 and Haiku 5.5, which never thinks here, gets none. Effort `xhigh` or `max`
    needs a headroom of 64000 or more. On an `anthropic`-kind provider, a reply that spends the whole
    budget before writing any text is a generation error that names the budget; an answer cut off
    after some text comes back with `generation.truncated: true`.
  - The reserved legacy provider `anthropic` (`generation.provider: anthropic`, which an unset
    `generation.provider` also means) follows the same request rules: no sampling parameter on
    current Claude models, and `generation.effort` and the refusal fallback on the models that take
    them. Its default model, `claude-sonnet-4-20250514`, takes neither, so set `generation.model`;
    and it gets no thinking headroom, which only a `providers:` entry carries. Use the `claude` entry.
  - `openai_api` (the OpenAI API) and `gemini_api` (Google AI Studio's OpenAI-compatible endpoint)
    entries, each with a `models:` list. Neither has been tried against its endpoint, and the comment
    on `openai_api` says the endpoint may refuse it: OpenAI's docs say to leave `temperature` out on
    its current models and to use `max_completion_tokens` instead of `max_tokens`, and this client
    still sends both.
- `POST /query/stream`: `/query` as Server-Sent Events, with `/query`'s body, bearer-token and
  Host/Origin guard, profiles and `audit_mode`. Events: `retrieval` once (`{sources, retrieval}`, no
  source marked cited yet), `delta` (`{text}`) as the model writes, then `done`, the complete object
  `/query` returns plus `generation.streamed` (`false` when the text came in one piece); or a terminal
  `error` (`{error, status}`) in place of `done`. A `delta` is display text: the server withholds
  `<think>` blocks and the `CONFIDENCE:` line, and holds back only what may still become one of them;
  `done` stays the authority on the answer. `status` is 400 for a bad request, 409 for route mode
  without its sidecar, the provider's own HTTP status when a failed generation has one, 500 for
  anything unexpected, and `null` otherwise, an error the provider sends inside a stream it already
  opened included. A failure after some `delta` events still ends in `error`, never in `done`: the
  text already shown is not an answer. With `retrieve_only: true` the stream is `retrieval`, then
  `done`. A comment line every 15 s keeps proxies from closing a quiet stream, and failures before
  the stream opens keep their HTTP status, as on `/query` (503 while the pipeline is not ready). The
  route has the `read` tier, `GET /schema` describes it, and MCP does not expose it (`noetrix_query`
  gives the same answer in one piece). A client that hangs up closes the upstream LLM stream at the
  next piece of answer text, not at once: a worker waiting on the provider (Claude thinking before
  its first word, the audit's LLM pass) finishes that wait first. Once the stream opens, every line
  ends in CRLF, so a hand-written `fetch()` reader must split events on a blank line with either
  line ending, not on `\n\n` alone. `GET /history` records a call that reaches `done` as
  `/query/stream` (`/query/stream(retrieve_only)` without generation); one that ends in `error` is
  not recorded.
  - A `providers:` entry marked `stream: false` (absent means `true`) answers through one plain call,
    sent as one `delta`. The OpenAI-compatible client asks for `stream_options.include_usage`, so an
    endpoint that refuses that field needs `stream: false`; one that answers a stream request without
    streaming ends in `error`, naming that fix. A Claude stream that ends before the message is
    finished also ends in `error`, never in a `done` with a cut-off answer.
  - `requirements.txt` pins `sse-starlette==3.5.0`, which `serve_api.py` imports at startup: install
    it before restarting `:8051`.
- `POST /compare/stream`: `/compare` as Server-Sent Events. Events: `branch_retrieval`
  (`{branch, sources, retrieval}`) per branch, in request order, as its retrieval finishes;
  `branch_delta` (`{branch, text}`, display text as on `/query/stream`), interleaved across the
  query-mode branches as they write; `branch_done` (`{branch, row}`, that branch's `/compare` row) per
  branch; then `done`, the complete `/compare` response. `error` takes the place of `done` only for a
  failure of the whole request (409 for route mode without its sidecar, 500 for anything unexpected);
  a branch's own failure is in its row. The 400s for duplicate branch ids or too many query branches,
  and the 503 while the pipeline loads, come back before the stream opens. A client that hangs up
  stops each branch at its next piece of text, where it closes its own LLM stream; a call that sends
  no text (the audit's verify pass, the one call of a `stream: false` backend) runs to its end first.
  `read` tier, a comment line every 15 s, CRLF line endings as on `/query/stream`, not exposed over
  MCP. `GET /history` records a call that reaches `done` as `/compare/stream`.
- `GET /compare/options` has a `model` dimension (query mode): one branch per entry of each
  provider's `models:` list, in list order, as `{id: "model_<provider>_<model>", label, note,
  provider, model, available, unavailable_reason}`, ready to post. A provider without its key has its
  models listed with `available: false` and the `provider` dimension's reason. Characters a branch id
  cannot hold become `-`, ids are cut to 64 characters and labels to 100, and `problems` names each
  `models:` item that could not be read, and each model whose branch id another already took, instead
  of dropping it without a word. A `models:` item is a plain id or `{id, label, note}`. The lists come
  only from the registry: a `config.yaml` without the `claude` entry lists no Claude models.
- On every generated answer (`/query`, `/answer`, the `done` event of `/query/stream` and each
  query-mode `/compare` row), `generation` adds `served_model` (the model that wrote the answer, while
  `model` stays the model asked for; `null` when no model was called, as for the fixed answer when no
  source reaches the generator), `fallback` (`{from, to}` when the refusal fallback answered, else
  `null`), `stop_reason` (the provider's reason, where an OpenAI-compatible `length` reads
  `max_tokens` and `stop` reads `end_turn` and any other finish reason passes through as sent; `null`
  when the provider gave none) and `truncated` (`true` when the answer stopped at `max_tokens`: it is
  cut off). `generation.usage` counts every attempt of the call, a declined one before a fallback
  included. Each query-mode `/compare` row's `generation` also carries `ms`, that call's own
  wall-clock time (absent when the call never ran).
- `embed-sidecar/Dockerfile.cpu`, with `requirements-cpu.txt`: the EmbeddingGemma 2 sidecar's
  `server.py` on CPU torch wheels, to embed queries on a host with no NVIDIA card. It has been built
  and run on arm64 (Apple silicon); the amd64 build is untested, and CI does not build this image.
  Its tokenizer and loading pins (`tokenizers`, `huggingface-hub`, `safetensors`, `numpy`) are those
  of the GPU environment that built the stored vectors, the weights are mounted, never baked in, and
  the image runs as a non-root user.
- Live answers in the console's Query tab. With Settings › Appearance › **Live output** on (the
  default, kept in this browser), **Ask** reads `POST /query/stream`: the sources show first, then the
  text grows with a caret while a meter shows the time to the first token, an estimated rate (tokens
  per second, or characters per second when the text is mostly in another script, such as Armenian)
  and the elapsed time (with **Preview (md + LaTeX)** ticked the text renders as markdown, and LaTeX
  is typeset once the answer is final). The cited answer from `done` then replaces it, with a summary
  line. An `error` event shows an alert with its message, and its status when the event carries one,
  and keeps the text that arrived. A query API without the route (404 or 405), a reply that is not an
  event stream, or a stream that ends or breaks before `done` falls back to `POST /query`, whose
  answer is typed out (not under reduced motion or in a hidden tab) and labelled as a replay, with the
  reason. **Search only** does not stream (it still posts `/search`), and with Live output off **Ask**
  waits for `/query` as before. **Copy** and **.md** appear once an answer has finished arriving,
  not while it streams or types out, nor after an `error` event; **Search only** results never offer
  them.
- The console's **Compare** menu adds **Models** and **Profiles** from `GET /compare/options`, offered
  only when the query API lists them: a 404 from an older one hides them, and any other failure shows
  in the catalog line. A model branch posts `{provider, model}` and always generates answers; an
  unavailable model stays listed, disabled, with its reason beside its name, an available one shows
  its `note` there (its model id when it has no note), and the items `/compare/options` reports under
  `problems` are listed. A tree with generated answers opens with a table of its branches (model,
  confidence, **Generation**, the LLM call's own time from `generation.ms`, the first token when it
  streamed, timed like Generation from the end of the last branch's retrieval, tokens in / out from
  `generation.usage`, and an **est.** cost), sets the answers side by side under each branch's model
  id, lists the evidence once when every branch retrieved the same chunks (each source naming the
  branches whose answer cited it), and shows "—" in the table for any number the server did not
  send. The table's footer adds the whole tree's time, retrieval included, and the estimate summed
  over the branches it can price (saying how many when only some can be); each answer's card repeats
  the figures it has as chips, leaving out any it lacks. The estimate
  is tokens × list prices from a table in the page covering Claude Haiku 5.5 (with its own rate for
  prompts over 100K tokens), Sonnet 5.5, Opus 5.5 and Fable 5.2; a model not in it gets no estimate,
  and the page labels the figure "list prices × tokens; not a bill". With Live output on, a generated
  tree streams `POST /compare/stream`, each branch typing into its own column at the same time; a
  column keeps following its text unless the reader has scrolled up in it. Without the route, or when
  the stream ends before `done`, it falls back to `POST /compare` with a spinner per branch and says
  why; an `error` event keeps what arrived under an alert.
- A **Profile** select on the console's Query tab, beside Query preset: **Config default**, then the
  profiles `GET /schema` lists, each option's tooltip showing the fields it fills. The profile and
  preset lists load the first time the Query tab is shown, in any mode; a failed load is retried
  while the tab is open (after 5 s, doubling to a minute, eight times in all), and the lists reload
  after a vault switch and when a `:8051` restart reports ready. While no list is known the select
  says "Profile list unavailable". The choice goes out as `profile` with Ask, Search only, Compare (in
  every branch's shared fields; a Profiles tree sends each branch its own) and the graph's `/answer`,
  and is remembered per vault in this browser: a vault switch, or a finished `:8051` restart, re-reads
  the active vault and brings back its profile. Since a branch's profile fills only its retrieval, a
  generated Compare tree also sends the selected profile's `audit_mode` (as `GET /schema` lists it)
  as the tree's `audit_mode`, and says so above the columns; a Profiles tree sends none and says that
  every answer gets the configured audit. A remembered profile the query API no longer lists is not
  sent: the config default answers, the name stays remembered and shown, disabled, as "not offered by
  this query API", and the page says so once. The echo under a result, and each compare branch's
  request and ran lines, name the profile.
- A model picker in the console's Settings tab, on each provider row whose entry has a `models:`
  list: each model with its note, plus **custom model id…**. A pick stages `generation.model`, and
  `generation.provider` (with `generation.base_url`) when the model belongs to another backend, for
  **Save changes**. `GET /api/settings` gives each provider's `models` and `models_problems`; a
  malformed item, such as an unquoted id YAML reads as a number, is left out of the picker and listed
  on its row, never dropped without a word.
- A liquid background behind the console: a WebGL noise field in the theme's own colours, drawn at a
  third to a twelfth of the window's size at about 30 frames a second. It stops while the tab is
  hidden, holds one still frame when paused or when the system asks for reduced motion, keeps panels
  solid, and caps its strength so body text keeps 4.5:1 contrast (or what the theme itself reaches,
  when that is less). Without WebGL the static background stays and the Appearance card says why.
  Settings › Appearance › Liquid background has **pause motion**, **reset background** and sliders
  for Speed, Circulation, Intensity and Softness (30, 55, 70 and 50 by default), kept in this
  browser; Intensity 0 gives the plain theme background. It is on by default where the browser
  offers WebGL.
- Eight dark console themes after Sanzo Wada's *A Dictionary of Color Combinations*, vol. 1, each
  named for its combination: Wada 141 · Tyrian blue, Wada 149 · Slate green, Wada 155 · Deep indigo,
  Wada 189 · Slate olive, Wada 192 · Vandyke brown, Wada 232 · Indigo and carmine, Wada 255 · Black
  and calamine, and Wada 340 · Black and sea green. Each uses its combination's colours, whose hex
  values come from mattdesl/dictionary-of-colour-combinations (MIT, © 2020 Matt DesLauriers):
  verbatim for the accent and, where they pass contrast, for links and status colours, while
  surfaces, ink and the liquid-background colours are derived from them. The source is credited in a
  comment beside the theme CSS. Every built-in theme now has three liquid-background colours
  (`--liq-1` to `--liq-3`), which the custom-theme editor and Export carry.
- Footer links on the console's Info tab, from `webui.footer_links` (`{label, url, group}` entries in
  order, gathered under their `group`), opened in a new tab with `rel="noopener noreferrer"`. Only
  absolute http(s) URLs become links: `GET /api/settings` (new `footer: {links, problems}`) refuses
  any other entry, the page checks again, and refused entries are listed rather than dropped.
  `config.example.yaml` ships the public GitHub repository and documentation links.

### Changed
- The generation prompt (`src/prompts/generation.yaml`) asks for the answer in the language of the
  question (rule 6), even when the sources are in another language: names, acronyms, technical terms
  and quoted text do not decide it, and numbers, amounts, dates, formulas and code are copied as the
  sources write them. The `[n]` markers and the `CONFIDENCE:` line keep their fixed English form
  (`CONFIDENCE: HIGH`, `MEDIUM` or `LOW`, with an ASCII colon), so parsing and the citation audit read
  them as before; a translated level word, or the Armenian full stop (U+0589) in place of the colon,
  reads `UNKNOWN` and the line stays in the answer text. When a non-English answer's sources do not
  cover the question, rule 7 asks for a line in the question's language, then exactly "Your notes
  don't cover this directly." on the next line. The fixed answer when no source reaches the generator
  stays English, since no model is called. The citation verifier's prompt says an answer may be in a
  different language from its sources and to judge meaning, not wording. Prompts are read once per
  process: restart `:8051` for the new wording.
- The citation audit's `uncited` check (every `audit_mode` but `off`; the shipped default,
  `audit_mode: null` with `verify_citations: false`, runs none, while the shipped `balanced` and
  `strict` profiles, or a request's own `audit_mode`, run it): an answer with no in-range citation
  counts as an abstention only when a sentence or line of its own is one of the two fixed abstention
  sentences, compared after normalisation. Markdown emphasis, a blockquote marker or quote marks
  around it still count, as in 0.33, and a curly apostrophe, a different letter case, an Armenian
  full stop or no closing period at all now count too. The exact sentence inside a longer sentence,
  which 0.33 accepted, is now flagged `uncited`. The coverage check is unchanged and keeps only ASCII
  letters and digits, so it cannot measure a citing sentence in Armenian script (one that holds Latin
  terms or digits is scored on those alone, so its pass or flag is noise): use `audit_mode: full` for
  such answers.
- `/compare` in query mode: retrieval still runs one branch at a time (the branches share the
  cross-encoder), but the generation calls then run at the same time, one worker per branch (at most
  three query-mode branches), also on one shared backend; 0.33 ran the branches one after another.
  The rows keep request order, and a tree of models (one shared retrieval) takes about as long as its
  slowest model rather than the sum; a local server that answers one request at a time queues the
  calls. With `gated` or `full` audits (or profile `strict`), the timeout guidance for
  `mcp.timeouts_s.compare` (`docs/mcp.md`, `docs/operations.md`, `SKILL_RAGOPS.md`) is now the
  retrieval of every branch plus one generation with its audit, no longer one generation per branch.
- `python main.py index`, the full rebuild that indexes `chunks.jsonl` alone, exits 2 while any
  `*_chunks.jsonl` lane file beside it (PDFs, notebooks, code, canvases, inbox, OCR Studio) is not
  empty, and names those files, instead of rebuilding without them, which dropped their rows from
  both indexes. Use `index --append <file>` or `rebuild_bm25.py`, or pass `--drop-appended-lanes`
  when the loss is intended. An `index_rebuild` job sent to `POST /api/jobs` takes it as
  `params: {drop_appended_lanes: true}`; the console's job form has no control for it, so a full
  rebuild queued there fails while any lane file holds rows. An empty lane file does not block, and
  `--append` and `--rebuild-into` are unaffected.
- Console job chains: a job that one of these routes queues to run after another (the
  `index_append` behind `POST /api/ingest_inbox`, behind each `POST /api/ingest_custom` group's ingest
  (each file's, in an md group) and behind `POST /api/ocrstudio/ingest`, and the `index_append` and
  `graph_embed` behind `POST /api/canvas/reindex`) runs only when the job before it ended `done`.
  Otherwise it is marked `skipped`, also in its on-disk job record, and its log says why: the
  predecessor's id and how that job ended. The job as `GET /api/jobs` and `GET /api/jobs/{jid}` return
  it now carries `after`, the predecessor's id; the on-disk record keeps neither `after` nor the
  reason, so a job restored after a console restart shows no `after`. The Jobs tab's **retry** button
  and `POST /api/jobs/{jid}/retry` accept a skipped job and queue it again on its own. Jobs the page
  queues one at a time through `POST /api/jobs` are not chained: the Ingest tab's canvas ingest with
  "append to the index" ticked still runs its `index_append` after a failed ingest.
- The docs: `docs/usage.md` has a Claude (Anthropic API) setup section, `docs/api.md` documents the
  two stream routes, the `model` dimension and the new `generation` fields, and `docs/mcp.md` lists
  both stream routes among the routes MCP does not expose.

### Fixed
- Generation on a current Claude model through an `anthropic`-kind provider failed on every call: the
  client always sent `temperature`, which Claude models from Opus 4.7, Sonnet 5 and Haiku 5.5 on
  refuse with a 400. Those models, and any Claude id the client does not list as older, now get no
  sampling parameter; older Claude models keep the temperature, and any other model on that
  protocol, such as MiniMax, gets the request it got before.
- A citation verdict reply cut off at `max_tokens` is reported as such in `audit.error`, naming the
  budget it ran out of, instead of "no parseable JSON object in the verdict reply"; a whole verdict
  is kept even when the reply ran on past it.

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
