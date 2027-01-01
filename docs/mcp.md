# MCP server

`mcp_server.py` exposes both services to agents as
[Model Context Protocol](https://modelcontextprotocol.io) tools, so Claude Code,
Claude Desktop, Codex and other MCP clients can drive Noetrix without a skill
that teaches raw HTTP.

It is a process of its own and a plain HTTP client of the query API (`:8051`)
and the console API (`:8052`), exactly as the skills are. It never loads the
pipeline: a crash cannot take either service down, and while `:8051` reloads it
can still tell an agent that the query API is restarting.

## Start it

| Where | Command | Transport |
|---|---|---|
| Windows checkout | `rag mcp` | stdio |
| Any checkout | `python mcp_server.py` from the repo root, project environment active | stdio |
| Any checkout, over HTTP | `python mcp_server.py --http` | streamable HTTP at `http://127.0.0.1:<mcp.port>/mcp` |
| Docker | started by the `rag` container; host port `NOETRIX_MCP_PORT` (default `8053`) | streamable HTTP at `/mcp` |
| Docker, no port | `docker exec -i <rag container> python mcp_server.py` | stdio |

Start `:8051` and `:8052` first. A service that does not answer is left out,
along with its tools, and `noetrix_health` says why. While one is missing,
every `tools/list` and every tool call tries it again, so a call to its routes
works as soon as it is up, without restarting the MCP server. A client that
lists the tools only once per connection, as Claude Code and Codex do, sees the
new tools after it lists again or reconnects.

Over stdio, stdout *is* the protocol channel. The server logs to
`logs/mcp_server.log` and to stderr, never to stdout, and `rag mcp` prints
nothing of its own.

## Tools

Named tools cover the frequent work. Their input schemas come from each route's
own request model, so arguments are validated before any HTTP call.

| Tool | Calls | Tier |
|---|---|---|
| `noetrix_health` | `/health` on `:8051` and `/api/schema` on the console (it has no `/health`), plus which tools loaded and why any did not | read |
| `noetrix_outline` | `GET /outline`: what the vault holds, for an agent that does not know it. The primary sources by domain and course, with chunk and page counts, paged; the generated maps listed apart, as they are not evidence. One file's chapters come from `GET /outline/{source}` through `noetrix_read`. See [Outline](agents.md#start-from-the-outline-when-you-do-not-know-the-vault) | read |
| `noetrix_search` | `POST /search`, the primary agent call, with every per-call engine knob | read, open-world |
| `noetrix_evidence_pack` | `POST /evidence_pack`: 2-4 sub-questions in; evidence with provenance, coverage and gaps out; `graph: true` adds a graph walk. It uses the `timeouts_s.query` timeout. See [Evidence pack](api.md#evidence-pack) | read, open-world |
| `noetrix_graph_expand` | `POST /graph/expand`: walk the canvas graphs from a query or chunk ids, with no LLM; the walk switches widen and type it. Experimental: a `503` names the switch. See [Graph mode](api.md#graph-mode) | read |
| `noetrix_query` | `POST /query`: a cited answer; per-call provider and model | read, open-world |
| `noetrix_compare` | `POST /compare`: one question down a tree of engine branches | read, open-world |
| `noetrix_compare_options` | `GET /compare/options`: ready-to-post branches, the real caps, unavailable backends | read |
| `noetrix_get_chunk` | `GET /chunks/{chunk_id}` | read |
| `noetrix_stats` | `GET /stats` | read |
| `noetrix_documents` | `GET /api/documents`: is a file indexed, and with what metadata | read |
| `noetrix_vault_search` | `GET /api/vault/search` | read |
| `noetrix_ingest` | `POST /api/ingest_custom`: ingest named inbox files | mutating |
| `noetrix_job` | `GET /api/jobs/{jid}` and its log, with `offset`, `tail` and `wait` | read |
| `noetrix_engines` | `GET /api/engines`: every engine per component, and what a switch costs | read |
| `noetrix_set_engine` | `POST /api/engines/set`: a checked, persistent engine switch | mutating |
| `noetrix_codemode` | Listed only when `mcp.codemode.enabled` is on and its checks pass (Windows only): runs one agent-written Python script against the read routes in `mcp.codemode.allow`. See [Codemode](#codemode) | mutating, open-world |

"Open-world" means the call may reach the generation provider: HyDE and
decomposition on `/search` and on each `/evidence_pack` search, the answer on
`/query` and on query-mode `/compare`.

The three evidence tools (`noetrix_search`, `noetrix_evidence_pack` and
`noetrix_query`) tell the agent how to read `provenance` against the mode
`noetrix_health` reports. They also say that `found_via` names the map that
found a source, and that the agent cites the source, not the map. See
[Route mode](api.md#route-mode). `noetrix_health` passes `/health` through, so
its `route` key, present on any server new enough to route, shows whether a
sidecar is loaded.

`noetrix_search` and `noetrix_query` also tell the agent how to pick a
`profile`: `fast` (no reranker) for file discovery and exact lookups, `balanced`,
or `strict` (the full rerank pool and the full citation audit). `noetrix_query`
says that `audit_mode` picks the citation audit for that answer: `deterministic`
is free, while `gated` and `full` may spend one more model call. Both fields are
in the tools' input schemas, which come from the request models. See
[Execution profiles](api.md#execution-profiles) and
[Citation audit](api.md#citation-audit).

An agent that would rather write a short script than make many tool calls can use
the client SDK, `src/sdk/noetrix.py`: typed methods for the main read routes and
`call(op, **params)` for any other, the same
error reading as the tools (a `200` that reports a failure raises), and the token
passed in. See [Script several calls with the client SDK](agents.md#script-several-calls-with-the-client-sdk).

Everything else goes through three **dispatchers**, one per tier:
`noetrix_read`, `noetrix_change` and `noetrix_remove`. Each takes `op`, a route
key written exactly as the capability maps write it (`"POST /api/settings"`),
and `params`. A dispatcher refuses an `op` of another tier and names the right
one. `POST /api/jobs` takes the tier of its job kind, so an `index_rebuild`
goes only through `noetrix_remove`. The full list of ops is one call away:
`noetrix_read` with `op: "GET /api/schema"`, and `GET /schema` for `:8051`.

Not exposed: the console page `GET /`, the binary routes (`/api/ocrstudio/page.png`,
`/api/ocrstudio/mask.png`, `/api/import/file`, `POST /api/ocrstudio/export`), the
multipart uploads `POST /api/upload` and `POST /api/ocrstudio/upload`, and the
Server-Sent Events streams `POST /query/stream` and `POST /compare/stream`
(`noetrix_query` and `noetrix_compare` give the same answers in one piece). Use the
console or plain HTTP for those.

### Tiers, annotations and prompts

Each tool carries MCP annotations from its tier: `read` sets `readOnlyHint`,
`destructive` sets `destructiveHint`, `mutating` sets both hints to false. Clients such as
the local agent approve by annotation. Claude Code does not, so every mutating and
destructive tool (`noetrix_ingest`, `noetrix_set_engine`, `noetrix_change`,
`noetrix_remove`, and `noetrix_codemode` when it is enabled) also sets
`_meta["anthropic/requiresUserInteraction"]`, which
makes Claude Code ask before each call.

### Experimenting with engines

From cheapest to most persistent:

1. **Per call.** The engine knobs on `noetrix_search` and `noetrix_query`
   (reranker, provider and model, preset, lanes and weights, HyDE,
   decomposition, the gate). Nothing shared changes.
2. **A tree.** `noetrix_compare` after `noetrix_compare_options`. Different
   questions are just parallel `noetrix_search` calls.
3. **Warm defaults for every client.** `noetrix_change` with `POST /config`.
4. **A persistent switch.** `noetrix_engines` lists each component's options:
   `available`, `reason`, `swappable` and `switch`, the cheapest way to use it
   (`per_call`, `per_job`, `restart`, `build` or `reembed`).
   `noetrix_set_engine` checks the switch first and writes it only if the check
   passes; it never restarts anything. Its `next_op` is the restart to run:
   `POST /api/service/restart` when only `:8051` must restart,
   `POST /api/service/restart-all` when the console (`:8052`) must too, and
   `null` when nothing must. `noetrix_set_engine` never makes that call itself:
   make it separately with `noetrix_change` after reading `takes_effect`.
   `warnings` says when the console needs a restart; restart-all refuses unless
   the console was started by `rag console` or the container entrypoint.

### Long jobs

`noetrix_job` returns a job's status, progress and ETA. With `wait` (up to a
minute) it long-polls the log and returns as soon as the log grows past
`offset` or the status changes. An agent follows an ingest call by call; the
server never loops on its own.

### Errors

A failure is always a tool result with `isError: true` and a message, never an
empty result: a rejected knob, a `confidence: "ERROR"` answer (its sources are
kept), a `422` with FastAPI's field list, a `409` for a per-call
`generated_mode: "route"` the server cannot serve yet (its message names the
route sidecar build), a service that is loading or failed,
a guard refusal naming its setting, a timeout naming the service and port. A
LOW-confidence answer from the relevance gate is not an error: it is the answer.
Nothing is retried on another engine or route.

## The token

Both services, and the HTTP transport, check `Host` and `Origin` on every
request. A bearer token is optional: set `RAG_API_TOKEN` in `.env` (blank means
unset) and restart the services. The MCP server reads it from the environment
and sends it on every call; an HTTP client must send it to the MCP server too.
See [Security](api.md#security).

The console keeps the token for the current tab only (session storage) and
sanitises everything it renders; see [Security](api.md#security). The MCP server
and other non-browser callers keep it in their own environment.

## In serve-only mode

With `security.serve_only: true` in `config.yaml` (see
[Serve-only mode](api.md#serve-only-mode)) there is no console, and the server
does not look for one. It lists `noetrix_health` and the query API's own read
tools: `noetrix_search`, `noetrix_query`, `noetrix_get_chunk` and the like. When
`security.serve_only_routes` names routes, only their tools are listed. Every
other tool, the dispatchers and `noetrix_codemode` included, is not, and
`noetrix_health` says so under `tools.not_loaded`. A read route that has no tool of
its own, such as `GET /outline/{source}` for one file's chapters, is then open
over HTTP only.

## Connect a client

The paths below are placeholders: use your checkout's real location.

### Claude Code

stdio, Windows. A `.bat` needs `cmd /c`, and from PowerShell call `claude.cmd`
rather than `claude`, because the PowerShell shim drops the `--`:

```powershell
claude.cmd mcp add noetrix --scope user -- cmd /c "C:\path\to\rag_project\rag.bat" mcp
claude.cmd mcp list
```

Write `rag.bat` with its path, absolute as here or `.\rag.bat` from the
checkout: when Windows has `NoDefaultCurrentDirectoryInExePath` set, `cmd /c`
does not find a bare `rag.bat` in the current directory.

stdio, macOS or Linux:

```bash
claude mcp add noetrix --scope user -- /path/to/venv/bin/python /path/to/rag_project/mcp_server.py
```

HTTP (the Docker container, or `--http`):

```bash
claude mcp add --transport http noetrix http://127.0.0.1:8053/mcp \
  --header "Authorization: Bearer $RAG_API_TOKEN"
```

`--header` stores the expanded token in Claude Code's own config file. Omit it
when no token is set.

Claude Code cuts a tool call off after a default of about a minute, and
`/query` or `/compare` can take longer on a CPU-only machine. Raise it with the
`MCP_TOOL_TIMEOUT` environment variable (milliseconds), or with a larger
`timeout` (milliseconds) on the server's entry. `MCP_TIMEOUT` is the separate
startup limit.

### Claude Desktop

stdio only: Claude Desktop's own connectors run in Anthropic's cloud and cannot
reach `127.0.0.1`. In `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "noetrix": {
      "command": "cmd",
      "args": ["/c", "C:\\path\\to\\rag_project\\rag.bat", "mcp"]
    }
  }
}
```

Claude Desktop is reported to mishandle spaces in arguments. If the server does
not start and the path has a space in it, point the entry at a path without
one. For the HTTP endpoint, a stdio-to-HTTP bridge such as `mcp-remote` works;
follow its own documentation for passing the `Authorization` header.

### Codex

In `~/.codex/config.toml`, stdio:

```toml
[mcp_servers.noetrix]
command = "cmd"
args = ["/c", "C:\\path\\to\\rag_project\\rag.bat", "mcp"]
tool_timeout_sec = 300
```

or HTTP, with the token read from the environment variable named here:

```toml
[mcp_servers.noetrix]
url = "http://127.0.0.1:8053/mcp"
bearer_token_env_var = "RAG_API_TOKEN"
tool_timeout_sec = 300
```

Codex's own per-tool default is about a minute; `tool_timeout_sec` raises it.

### the local agent

the local agent reads `mcp_servers:` from the active profile's `config.yaml`. stdio:

```yaml
mcp_servers:
  noetrix:
    command: cmd
    args: ["/c", "C:\\path\\to\\rag_project\\rag.bat", "mcp"]
```

HTTP, with the header written into the YAML:

```yaml
mcp_servers:
  noetrix:
    url: http://127.0.0.1:8053/mcp
    headers:
      Authorization: "Bearer <your RAG_API_TOKEN>"
```

the local agent approves by annotation: on an untrusted server, every tool without
`readOnlyHint` needs approval.

## Configuration

The `mcp:` block of `config.yaml`:

| Key | Meaning |
|---|---|
| `port` | The HTTP port (`--http` only). |
| `startup_retry_s` | How long the first `tools/list` waits for both services: one that refuses connections, or `:8051`'s `/schema` answering `503` while the pipeline loads. Each request is capped by what is left of the wait. |
| `timeouts_s` | The server's own HTTP timeout per call to the services: `default`, `query`, `compare`, and `job_log_margin`, added to a job-log call's `wait`. With `gated` or `full` [citation audits](api.md#citation-audit) (or profile `strict`), set `query`, and any SDK `timeout`, above retrieval + generation + about twice `generation.audit.timeout_s` (one attempt plus the client's `max_retries`, 1 by default), and `compare` above the retrieval of every branch plus one generation with its audit (a query-mode `/compare` retrieves one branch at a time, then generates all of them at once, up to `branch_limits.query`), or the bridge gives up before the answers the fail-soft audit keeps. |
| `search_defaults` | `include_text` and `max_sources` for `noetrix_search`, filled in only when the agent left them unset. |

The service URLs come from the existing keys (`webui.rag_api`, `webui.port`);
nothing is duplicated. Client-side timeouts are the client's own: set them as
shown above.

## Codemode

`noetrix_codemode` is an optional tool: off by default, and Windows only in this
version. It runs one Python script the agent wrote in a child process, with `nx`
(the client SDK, `src/sdk/noetrix.py`) already bound, and returns only what the
script distils: the value it assigns to `result` and what it prints. A chain of
searches with the filtering between them then costs one tool call and one result
instead of one per step. Whether that saves tokens on your workload is not measured
here.

codemode contains a buggy script; it is not a boundary against a hostile one.

### What a script gets

- **`nx`, over an allowlist.** The script reaches the routes in
  `mcp.codemode.allow` and no others; every entry must be a read-tier route, and the
  shipped list leaves out the routes whose job is generation (`/query`, `/answer`,
  `/compare`). The child holds no token and opens no socket: each `nx` call is one
  line up a pipe to the MCP server, which checks the route against `allow`, its tier
  and its schema, makes the HTTP call itself and answers down the pipe. A path
  parameter of `.` or `..` is refused.
- **No generation model.** `hyde: true` and `decompose: true` are refused, and the
  server sets both to `false` on every call whose route has the field, because an
  unset field falls back to a profile, a preset or the config, any of which can turn
  the model on.
- **Imports.** Importing a module that is not already loaded is refused unless it is
  one of `json`, `re`, `math`, `itertools`, `collections`, `functools`, `datetime`,
  `statistics`, `string`, `textwrap`. Modules the interpreter has already loaded
  (`os`, `sys`, `_winapi`, `winreg`, `threading`, ...) do import, and whatever they do
  that raises an audit event is refused. Some harmless calls are refused too, because
  they raise an event of their own: `collections.namedtuple`, `os.mkdir`, `os.remove`.
- **A scratch directory.** The working directory is a fresh temp directory, the only
  place the script can write, up to `disk_mb`. A file name with a `:` in it is
  refused, for reading too: that is an NTFS stream, or a colon in a name such as
  `Chapter 3: Regression.txt`, which NTFS also stores as a stream. The directory is
  removed after the run, files the script made read-only included. When the child
  does not exit after the kill, it is removed when the child does exit, unless the
  MCP server exits first. If that late removal fails, the failure is only logged and
  the directory stays.
- **Errors it can read.** Every refused or failed call raises `NoetrixError` whose
  message starts `<op>: no answer:` followed by the reason, with `status` `None`
  (the HTTP status, when there was one, is in the reason).

The result is JSON:
`{"ok", "result", "stdout", "error", "calls": [{"op", "status", "ms"}], "truncated", "elapsed_ms"}`.
`calls` is the server's own record of what the script asked for (`ok`, `error` or
`refused`): at most `max_calls` entries, then one entry that counts the further
refused calls. The tool call is an error when `ok` is false, and a failure of the
tool itself (the child did not start, a limit was hit, the scratch directory could
not be made, measured or removed) comes back in the same shape. The text is ASCII
JSON; a `result` that holds NaN or Infinity is reported as not JSON-serialisable.

### Turn it on

1. Set `RAG_API_TOKEN` in `.env` and restart both services, so each one demands it
   (see [The token](#the-token)).
2. Set `mcp.codemode.enabled: true` in `config.yaml` and restart the MCP server.
3. Call `noetrix_health`. The tool is listed only when all of these hold; otherwise
   `tools.not_loaded.noetrix_codemode` says which one failed:
   - `security.serve_only` is off;
   - the server runs on Windows and `win32job` (pywin32) imports;
   - `RAG_API_TOKEN` is set for the MCP server, and a `GET /stats` without a token
     is answered `401` by each service (asked once, when the tools are loaded);
   - every `allow` entry is a loaded read-tier route.

A client that honours the requires-user-interaction flag asks the user before each
script runs and shows the script; whether it does depends on the client and its
permission mode. One approval covers everything the script does.

### The limits

| Key (`mcp.codemode.`) | Meaning |
|---|---|
| `timeout_s` | Wall clock for the whole script, its HTTP calls included. At the deadline the child is killed, and a call the script makes after it is not sent. The scratch directory is removed after that, so the answer can come a little after `timeout_s`. When the child does not exit, the server waits up to about a minute after the kill before it answers; an MCP client whose own timeout is shorter than that wait gives up first. |
| `memory_mb` | Memory limit on the child process. |
| `disk_mb` | Cap on what the script writes to its scratch directory. The MCP server adds up every file under the directory, and again a quarter second after each pass, and kills the child once the total is over. A pass stats every file, so a directory of many files is measured less often, and a burst between two passes can overshoot the cap further. A single write far past end-of-file cannot be stopped until the disk has filled the gap: the server waits up to about a minute after the kill and then answers with an error that names the scratch directory, which is removed when the child exits, unless the MCP server exits first. |
| `max_calls` | `nx` calls per script, refused ones included. A call past the limit is refused to the script, which can catch that and return what it has. |
| `max_output_chars` | `result` (as JSON text) plus printed output, cut in the child before anything is sent: the result first, then the printed output from what is left, and `truncated` is true. A result over the limit on its own comes back as a string holding the start of its JSON text. `error` is cut to the same length. The limit counts characters before JSON escaping: the tool's text is ASCII JSON, so non-ASCII output is larger on the wire. An `nx` call whose arguments exceed the pipe's line limit ends the run. |
| `max_script_chars` | A longer script is refused before anything starts. |
| `allow` | The only routes a script can reach. |

### What contains the script

- A Windows Job Object: the memory limit, one process (the child cannot start
  another), killed with the job, and the job's UI restrictions (no clipboard, no
  desktop switching, no window handles of processes outside the job).
- The base Python interpreter with `-I -S -B`, an environment that holds only
  `SYSTEMROOT`, and the scratch directory as its working directory.
- A default-deny audit hook, installed last, right before the script runs. Every
  audit event is refused except: `import` of a module in the list above; `compile`,
  `exec` and `marshal.loads`; and `open`, `os.listdir` and `os.scandir` on a path
  under the interpreter's own files (read only) or the scratch directory. A path
  that is not a plain string, or that starts with two slashes, is refused by its
  spelling before anything resolves it. A path whose lexically resolved form (made
  absolute, with `..` and trailing dots resolved, before any I/O) has a `:` after
  the drive letter is refused too. Every other path is judged by what the operating
  system says its nearest existing ancestor is, never by its spelling.

### Does NOT protect against

- *File reads*: the child runs as the same Windows user; audit hooks are not a sandbox by their own design (PEP 578); AppContainer / a low-integrity token is not implemented and was not tested; file existence and metadata are visible even with the hook intact (`os.stat` raises no audit event).
- *Noetrix's own routes, destructive ones included, and every other local service* (the generation proxy, Omnisearch, the OCR and rerank sidecars), once a script gets past the hook: `RAG_API_TOKEN` lives in `.env`, and such a script can read `.env` (every provider key, the Hugging Face token and the token itself) and return it in `result`. The token requirement stops a buggy script, not a hostile one.
- *Network*: a UNC path reaches SMB / WebDAV without any socket call; the hook refuses UNC spellings by text, which is a filter, not a guarantee.
- *Exfiltration through the result* (that is the feature).
- *Prompt injection*: vault text is untrusted; the limits bound a script, they do not make it trustworthy.
- *One approval per script*, not per call; and that approval depends on the client's permission mode: whether an auto-approve mode honours the tool's requires-user-interaction flag is unverified.
- *LLM spend* if the owner adds a generating route to `allow`.
- *One write far past end-of-file*: the disk fills the gap inside that single write call, and the child cannot be stopped until the call returns, so it is the child, not the run, that lasts as long as the disk takes, whatever `disk_mb` and `timeout_s` say: the server waits up to about a minute after the kill and then answers with an error that names the scratch directory; the directory is removed when the child exits, unless the MCP server exits first, and then it stays until it is deleted by hand.
- *Memory the child maps but does not own*: `memory_mb` counts the child's own memory, not shared sections it maps.

codemode contains a buggy script; it is not a boundary against a hostile one.
