# Recipe: routing the engine's log (optional)

The engine never prints. What it has to say while it works (a start-up notice, a lane
that failed and carried on, a refusal that latched) is a log record, made with Python's
`logging` module under a logger named after the module that made it. This recipe says
where those records go in an application that imports the engine, where they go in the
commands the packages install, and what the two variables `KB_LOG_FORMAT` and
`KB_LOG_LEVEL` change.

An install that sets nothing does not need this recipe: every command writes the lines it
always wrote, on the stream it always wrote them on.

## The loggers

Each package is one root. A handler or a level set on a root covers every module of that
package:

| Root | Package |
|---|---|
| `kb_core` | the engine: storage, ingestion, enrichment, re-analysis, the daemons |
| `kb_retrieval` | the retrieval strategies |
| `kb_connectors` | the connectors that ship with the engine |
| `kb_mcp` | the MCP server |
| `ego_os` | the `kb` command |
| `dashboard` | the dashboard API |

The six roots are public and stay. The names below a root follow the modules
(`kb_core.ingest.daemon`, `kb_core.knowledge_base`) and are not public: a module that is
renamed takes its logger with it. Set a level on a name below a root when you want to,
and expect to revisit it after an upgrade.

Importing the engine installs no handler and sets no level, on these loggers or on the
root logger.

## In an application that imports the engine

Give the root a handler and a level, as for any library:

```python
import logging

engine_log = logging.getLogger("kb_core")
engine_log.addHandler(logging.StreamHandler())      # or your application's own handler
engine_log.setLevel(logging.INFO)
```

- **With nothing configured** Python's last-resort handler writes records at WARNING and
  above to stderr, as the message only. The notices at INFO (which policy file is in use,
  which preferences are set) are not shown.
- **With logging configured on the root logger** (`logging.basicConfig(...)`, or your
  framework's own setup) the engine's records arrive there like any other library's, at
  the level the root logger has.
- **One module louder or quieter** than the rest is a level on its logger:
  `logging.getLogger("kb_core.ingest.daemon").setLevel(logging.WARNING)`.

For one JSON object per line, put `JsonFormatter` on your handler. It is exported by
`ego_os`:

```python
import logging

from ego_os import JsonFormatter

handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logging.getLogger("kb_core").addHandler(handler)
logging.getLogger("kb_core").setLevel(logging.INFO)
```

Each line holds exactly four keys, and a fifth for a record that carries an exception:

| Key | Value |
|---|---|
| `time` | when the record was made, UTC, ISO-8601 with milliseconds |
| `level` | the level's name |
| `logger` | the logger's name |
| `message` | the message |
| `exc` | the traceback as text; present only when the record carries an exception |

Nothing else is written. A field passed with `extra=` is not read, so a line holds what
the message holds and no more.

The messages are the lines the commands always printed, prefix included
(`[ingestd] scheduler up ...`, `policy: shipped defaults (no policy.toml)`). The text of a
message is not public.

## In the commands the packages install

Every installed command and every module run with `python -m` sets its logging up first
thing: `kb`, `kb-mcp`, the four daemons that `kb serve` starts, the dashboard API, the
agent gateway and the maintenance commands. Two commands are left out because nothing of
the engine runs in them: `kb-library`, and the commands that publish the repository.

### With neither variable set

The lines that used to be printed are written exactly as before: the message and a
newline, on the same stream, in the same order.

| Stream | Loggers |
|---|---|
| stdout | `kb_core.ingest.daemon`, `kb_core.analysis.daemon`, `kb_core.analysis.reanalysis`, `kb_core.consolidate_daemon`, `kb_core.entity_resolve_daemon`, `kb_core.ingest.enrichment`, `kb_core.inference_routing`, `kb_core.inference_limits` |
| stderr | `kb_core.engine`, `kb_core.knowledge_base`, `kb_core.embedder`, `kb_core.policy`, `kb_core.tenants`, `kb_core.backup` |

A traceback that goes with one of these lines follows it on stderr. Every other logger is
left alone and goes where it went in that command: to stderr through Python's last-resort
handler in a daemon, to the handler the MCP library installs in `kb-mcp`, and to the
gateway's own handler in `kb-agent-gateway`, whose lines open with a time, a name and a
level.

That list is closed. A line added to the engine from now on is an ordinary log record at
WARNING or above, or at DEBUG, and is not added to it.

One difference from before: these lines are flushed as they are written. A daemon whose
stdout is a file used to hold some of them in a buffer; they now reach the file when they
happen. The text and the order on each stream are unchanged.

### `KB_LOG_FORMAT`

`text` (the default) or `json`.

With `json`, each of the six roots writes one `JsonFormatter` line per record to stderr,
at INFO and above, and nothing the engine logs goes to stdout. The old line shapes are
not written. Records from other libraries (the web server's, the MCP library's) are not
the engine's and keep their own format.

```bash
KB_LOG_FORMAT=json kb-mcp-ingestd
```

Under `kb serve` (and `kb-run`) the records do not stay on stderr: the supervisor merges
each service's stderr into its own stdout and writes every line as `[<service>] <line>`.
So a record of a service that `kb serve` runs arrives on the stdout of `kb serve` as
`[ingest] {"time": ..., "level": "INFO", ...}`. A collector that reads JSON lines either
strips that prefix or reads the services' own stderr by running them one by one.

What a command answers the person who ran it is not a log record and is printed as
before: a listing, a result such as `[tickets] upserted=2 deleted=0 errors=0`, a usage
line, a refusal before the command exits.

### `KB_LOG_LEVEL`

A level, or a comma-separated list of `logger=LEVEL`, or both, with at most one level
that stands without a logger. A level is `DEBUG`, `INFO`, `WARNING`, `ERROR` or
`CRITICAL`, in either case. A logger is one of the six roots or a name below one.

```bash
KB_LOG_LEVEL=WARNING kb serve                              # no status lines
KB_LOG_LEVEL=kb_core.ingest.daemon=WARNING kb serve        # the ingest daemon's only
KB_LOG_LEVEL=WARNING,kb_core.policy=INFO kb serve          # both
```

Unset, the lines listed above are written at INFO and above, and with `json` so is every
record. No module logs at DEBUG today, so `DEBUG` shows nothing more yet.

With `json`, the variable sets levels and changes nothing else: a level without a logger
replaces INFO on the six roots, and each `logger=LEVEL` sets that logger.

In text mode, setting the variable does two more things, so that a level you ask for is a
level you see, once:

- The lines listed above stay on their streams. A level without a logger replaces INFO
  for them.
- Each of the six roots gets a handler of its own that writes the message, and nothing
  else, to stderr, and stops passing its records on to the root logger. The roots are at
  the level given without a logger, and at WARNING when there is none.

That second point has a cost. A record that used to reach a handler on the root logger is
now written by the plain handler instead:

- In `kb-agent-gateway`, the engine's records, the gateway's own among them, lose the
  `time name level` prefix, and the gateway's lines at INFO are shown only when INFO or
  lower is asked for, for everything or for `kb_core.gateway.app`.
- In `kb-mcp`, the engine's records are no longer written by the MCP library's handler.

Leave `KB_LOG_LEVEL` unset where that matters, or use `KB_LOG_FORMAT=json`, where every
record carries its time, level and logger.

### A value that cannot be read

The command stops before it does anything, with exit status 1 and one line on stderr that
names the variable and says what it takes. The line never repeats the value.

```text
KB_LOG_FORMAT must be text or json
```

## What is logged, and at which level

| Level | What | Loggers |
|---|---|---|
| INFO | status: a daemon is up, a pass finished and what it counted, which policy file and which preferences are in use, an embedding identity recorded or adopted; one line for each request the HTTP API answered (method, route, status, time taken, kind of caller), which a default run of that listener does not print | the four daemons, `kb_core.engine`, `kb_core.policy`, `kb_core.knowledge_base`, `kb_core.analysis.reanalysis`, `kb_core.gateway.app`, `kb_core.httpapi` |
| WARNING | something failed and the process carried on: a lane or a tick that raised, a pause check that could not be read, a retired variable that is still set, a second concurrency limit for one provider, merge-judge calls that were skipped, a tenant registry that could not be reloaded, a request that was refused, a source's sync error and a failed retry sweep in the ingest daemon, a model reply whose token count could not be recorded, `pg_restore`'s own messages during a `kb-backup restore`, a provider paused by its daily token ceiling, a telemetry attribute or an OpenTelemetry call that failed | the four daemons, `kb_core.analysis.reanalysis`, `kb_core.ingest.enrichment`, `kb_core.inference_routing`, `kb_core.inference_limits`, `kb_core.llm_usage`, `kb_core.telemetry`, `kb_core.backup`, `kb_core.knowledge_base`, `kb_core.tenants`, `kb_core.gateway.app`, `kb_core.cf_access`, `kb_core.ingest.receiver`, `kb_core.ingest.drain`, `kb_core.httpapi`, `kb_mcp.server`, `kb_mcp.auth`, `ego_os.attach`, `dashboard.api.app` |
| ERROR | a refusal that latches until the process is restarted: an embedder whose vectors have the wrong width, a database whose stored vectors come from another embedder; an exception the dashboard API, the HTTP API or the MCP auth wall caught; and a database whose `kb-backup` dump failed | `kb_core.embedder`, `kb_core.backup`, `kb_core.knowledge_base`, `kb_core.httpapi`, `dashboard.api.app`, `kb_mcp.auth` |

The table describes this release. Which module logs what is not public and can change in
any release; the six roots and the meaning of the levels are what to build on.
