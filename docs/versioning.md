# Document versioning

Notes change after they are indexed. Versioning answers two questions:

- **Which indexed documents changed since they were indexed?** It gives before and after sizes
  and times, and counts per state and folder.
- **How do I bring them up to date without re-ingesting?** It updates selected documents at chunk
  level, and keeps their previous versions.

It ships **off** (`versioning.enabled: false`). While it is off, nothing is recorded and every
versioning endpoint and command refuses with a message naming that key. Everything else behaves
as before.

## Turning it on

Set `versioning.enabled: true` in **Settings > Versioning** (or in `config.yaml`). The versioning
keys apply at once: the console reads them per request and the jobs start fresh processes, so
there is nothing to restart.

| Key | Default | What it does |
|---|---|---|
| `versioning.enabled` | `false` | Record, scan and update. Off is today's behaviour. |
| `versioning.keep_history` | `1` | Previous versions kept per document. A document's own number overrides it; `0` keeps none. |
| `versioning.scopes` | `[]` | Monitored folders (vault-relative) for a "monitored" scan. Empty means the whole vault. It travels with its vault in the vault switcher; a vault registered earlier gets `[]`. |
| `versioning.keep_scans` | `30` | Saved scan snapshots. The oldest are pruned. |
| `versioning.scan_every_min` | `null` | `null` scans only when asked. `N` has the console queue a monitored scan every N minutes. |
| `versioning.max_embed_chunks` | `2000` | An update that would embed more chunks than this asks for confirmation first. |
| `versioning.carry_labels` | `true` | An updated document keeps the domain, course and tags its indexed chunks carry, so a retag survives an update. |

Its files live beside the active vault's chunk files, in `versions/`:

| File | What it holds |
|---|---|
| `state.json` | One record per document: the bytes it was indexed from (size, mtime, sha256), when, its basis, its own history depth and its history list. |
| `scans/` | Scan snapshots. |
| `history/` | Previous versions: each document's old chunk rows, one file per version. |

Each vault has its own.

## Scanning

A scan compares the vault with the index and with the records. It runs on demand, never as a
resident file watcher:

- **Scan now** in the Vault tab, which can cover the whole vault, the monitored folders or the
  folder you are browsing, with an optional label;
- `POST /api/versions/scan` (`{scope, indexed_only, label}`) for an agent;
- `python main.py versions scan [--scope all|monitored|<folder>] [--indexed-only] [--label L]`;
- with `versioning.scan_every_min` set, a monitored scan queued by the console on a timer.

Every file in scope gets one state:

| State | Meaning |
|---|---|
| `unchanged` | It has a record and the file still matches it (same size and mtime, or the same hash). |
| `modified` | It has a record and its bytes changed since. |
| `new` | It is on disk but not indexed. Files in a folder listed under `parser.skip_roots`, which every ingest skips, are left out unless the scan covers named folders. |
| `missing` | It is indexed or recorded but no longer on disk. |
| `moved` | It is missing, and a new file carries its recorded hash. `main.py relocate` moves an indexed file. |
| `unknown` | It was indexed before versioning was on, so there is no record of the bytes it came from. A file whose mtime is later than the chunk files that hold it is also flagged *touched since ingest*. |

A scan is cheap. It hashes a recorded file only when its size or mtime moved, and a new file only
when a recorded one is missing, to find where it went. Each scan is saved as a snapshot, and the
Vault tab's **Compare** lists the files whose state, size or time differ between two snapshots.
An update or adopt after a scan shows at once: the document's row reads unchanged without another
scan.

## Giving indexed documents a baseline

Documents indexed before versioning was on are `unknown`. **Adopt** records their current bytes
as the baseline:

- **Adopt (verify)** re-parses each document with the loader and settings its ingest used, and
  records it as `verified` only when the result equals its indexed chunks exactly, id for id and
  text for text. A document that differs stays unknown. Either it was edited since, or its
  chunks came from somewhere a re-parse cannot reproduce (another machine's path spelling, a
  converter, other chunk sizes).
- **Adopt** without verify records the current bytes as `adopted`, which the console shows as
  *unverified*.
- PDFs are never verified, because a page-range ingest cannot be reproduced. Adopt them without
  verify.

From then on, `index --append` records every file it indexes (`recorded`), so new ingests start
with a baseline. A known gap: the record is taken against the `index --append` run's own start,
not the ingest's, so a file edited while its ingest was running can be recorded as unchanged.
Re-scan after editing a file that was being ingested. A file that could not be read in an ingest
keeps the chunks of the run before and gets no new record from the append. The same holds for a PDF
some of whose pages could not be read (a scan while OCR is off or down).

## Planning and updating

**Plan** (`POST /api/versions/plan`, or **Plan selected** in the Vault tab) re-parses each
selected document and compares the result with its indexed chunks by id *and* text. A chunk id
hashes the file path and the first 500 characters of the chunk, so an edit further in keeps the
id. Ids alone would miss it.

| Class | Condition | What the update does |
|---|---|---|
| keep | same id, same text, same metadata | nothing |
| meta_only | same id, same text, other metadata | rewrites the metadata, no embedding |
| reembed | same id, other text | embeds and upserts |
| new | an id that is not indexed | embeds and upserts |
| vanished | an indexed id the new parse lacks | deletes it everywhere |

**Update** (`POST /api/versions/update`, **Update selected** or **Update all modified**) runs that
plan as one console job:

1. It saves each changed document's old chunk rows as a new history version and records that
   version at once, so an interrupted update never loses or overwrites one. Pruning to the
   document's depth waits for the end: until an update finishes, a document can list one version
   more than its depth.
2. It removes the stale ids from every other collection of the store and from the HyPE sidecar,
   and reports what those now lack: a re-embed, `build_hype` or `graph_embed` restores it.
3. It writes the active collection: embeds `reembed` and `new`, updates `meta_only`, deletes
   `vanished`.
4. It rewrites the chunk JSONLs and the markdown parents sidecar, one whole file at a time (a
   temporary copy swapped in), so a crash between two files leaves each of them complete.
5. It rebuilds BM25 once for the whole batch.
6. It records each document's new bytes.

Restart `:8051` afterwards (it restarts by itself when `webui.auto_restart_rag` is on).

What an update will not do:

- **Unknown documents** are refused unless you pass `allow_unknown` (or tick *allow unknown*). Adopt
  them first.
- **New, missing and moved files** are not updates: ingest, delete or relocate them.
- **PDFs** are detect-only in this release.
- **Documents indexed under another path spelling** are refused with the reason. An index built on
  one machine (`Notes\a.md`) and updated on another (`Notes/a.md`) would change every id.
- **Converter-made sources** are refused: a JSON a converter turned into notes is never re-parsed
  as markdown. Re-ingest it the way it was made.
- **Two files whose names differ only in letter case or Unicode form** (possible on a
  case-sensitive disk, or with differently normalised names on NTFS) share one record: an update
  of either is refused naming both, and the scan lists both. Names that only case-folding merged
  (`Straße.md` and `Strasse.md`, Armenian `և` and `եւ`) are separate documents.
- **One bad document refuses the batch.** If any selected document is refused, nothing is
  written.

Re-running an interrupted update converges: the plan is recomputed from the store, the history
version the first run saved is reused rather than saved again, and the run finishes what the first
one left. Each chunk file it rewrites is first copied beside it as a `.bak`, as every other rewrite
does.

**Upgrading from 0.35.2.** Record keys no longer case-fold. A document whose name holds a character
that only case-folding merged (`ß`, Armenian `և`, a final `ς`, a ligature) gets a new key: it reads
*unknown* until it is adopted or updated again, and its old record and history are left in place
untouched. Every other name keeps its key.

## History

Each document keeps `versioning.keep_history` previous versions (1 by default). Its own number
overrides that:

- the **Keep** box on its row in the Vault tab's Changes table;
- the history-depth box in the **Documents** tab;
- `POST /api/versions/keep` (`{source_files, keep}`; `keep: null` returns it to the default);
- `python main.py versions keep --files <a,b> --keep N|default`.

Lowering the number prunes at once, and `0` deletes the kept versions. A history folder that still
holds a file no version lists is kept, and the reply names it (`leftovers`), instead of failing the
change. The **History** button
lists a document's versions with their dates, sizes and chunk counts, and opens a version's chunks
read-only (`GET /api/versions/history` and `GET /api/versions/history/version`).

## For agents

| Endpoint | Tier | What it does |
|---|---|---|
| `GET /api/versions/status` | `read` | Settings, the newest scan's counts and the snapshot list. Answers when versioning is off, with `enabled: false`. |
| `POST /api/versions/scan` | `mutating` | Queue a `versions_scan` job. |
| `GET /api/versions/changes` | `read` | The newest (or a named) scan's rows, filtered by `state` and a folder `path`, each with `updatable` and `why_not`. |
| `GET /api/versions/compare` | `read` | The files that differ between two snapshots. |
| `POST /api/versions/adopt` | `mutating` | Queue a `versions_adopt` job (`source_files` or `all_unknown`, `verify`). |
| `POST /api/versions/plan` | `read` | The plan, synchronously. It embeds nothing. |
| `POST /api/versions/update` | `mutating` | Queue a `versions_update` job (`source_files` or `all_modified`, `allow_unknown`, `confirm_embeds`). |
| `POST /api/versions/keep` | `destructive` | Set documents' history depth. Lowering it deletes kept versions. |
| `GET /api/versions/history` | `read` | A document's kept versions. |
| `GET /api/versions/history/version` | `read` | One version's chunks. |

Plan before updating, show the user the plan, and confirm before an update or a lowered
`keep`. `GET :8052/api/schema` lists the same endpoints and the job kinds.
