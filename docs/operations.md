# Operating ego-OS

How the services fit together once the Quickstart of the [README](../README.md)
works: what runs where, how to keep it running, how to run a second isolated instance,
and the knobs that change behaviour. Commands run from the repository root unless a
step says otherwise.

- [Services and ports](#services-and-ports)
- [kb-run](#kb-run)
- [kb serve](#kb-serve)
- [Running at boot](#running-at-boot)
- [Running a second instance](#running-a-second-instance)
- [Running without models](#running-without-models)
- [Notes an agent writes](#notes-an-agent-writes)
- [When enrichment fails](#when-enrichment-fails)
- [Adding your own sources](#adding-your-own-sources)
- [Per-install policy](#per-install-policy)
- [Migrations](#migrations)
- [Embedder](#embedder)
- [Health checks and backups](#health-checks-and-backups)
- [Tests and CI](#tests-and-ci)

## Services and ports

| Service | What it runs | Port |
|---|---|---|
| `backend` | `kb-dashboard-api` (FastAPI) | 8000 (`KB_DASHBOARD_PORT`) |
| `frontend` | `vite preview` serving the built dashboard (`KB_Frontend/dist`) | 8091 (`KB_FRONTEND_PORT`) |
| `inference` | `KB_Inference/server.py`: Ollama chat + embeddings | 8001 (`KB_INFERENCE_PORT`) |
| `ingest` | `kb-mcp-ingestd`: adapters, scheduler, push receiver | 8030 (`KB_INGEST_PORT`) |
| `reanalyze` | `kb-mcp-reanalyzed`: background re-analysis | — |
| `resolve` | `kb-mcp-entity-resolved`: describes new entities, re-embeds changed ones, stages merge suggestions | — |
| `consolidate` | `kb-mcp-consolidated`: rebuilds derived concepts once writes go quiet | — |
| `mcp` | `kb-mcp`, streamable HTTP: the local, unauthenticated MCP surface (`/mcp`) | 3000 (`KB_MCP_PORT`) |
| `mcp-public` | the same `kb-mcp` with mandatory auth, for a tunnel ([exposure](exposure.md)) | 3100 (`KB_MCP_PUBLIC_PORT`) |
| `healthcheck` | `kb-healthcheck`: a periodic one-shot probe with alerts | — |
| `backup` | `kb-backup run`: a periodic one-shot, `age`-encrypted `pg_dump` | — |
| `agent-gateway` | `kb-agent-gateway`: the surface for hosted `kb-agent`s (not needed for a single user) | 8040 (`KB_GATEWAY_PORT`) |
| `http` | `python -m kb_core.httpapi`: the read and search HTTP API. Off by default, and a service of `kb serve` only: `kb-run` and `kb-svc.sh` do not know it ([recipe](setup/recipes/http-api.md)) | 8050 (`[http] port`) |

Every service binds `127.0.0.1`. Postgres runs under Docker Compose (service `db`) and
Ollama runs as its own process. Both are prerequisites the scripts wait for; they never
start or stop them.

Each service is `bash KB_Core/scripts/kb-svc.sh <name>` with its environment sourced
from `KB_Core/.env`. On first start a service creates its own environment (`uv sync`,
`npm install` + `npm run build`). The frontend builds `dist/` only when it is missing, so
after pulling frontend changes run `(cd KB_Frontend && npm run build)`.

## kb-run

`kb-run` is the foreground supervisor: it starts services, prefixes their output,
restarts any that exit (backoff capped at 30 s) and stops all of them on `Ctrl-C`.

```bash
uv run --project KB_Core kb-run                           # the default eight
uv run --project KB_Core kb-run --except frontend,mcp     # default set minus these
uv run --project KB_Core kb-run --only backend,mcp        # ONLY these: --only replaces the default set
```

The default eight are `backend frontend inference ingest reanalyze resolve consolidate
mcp`. `mcp-public` and `agent-gateway` are opt-in and need configuration first. Keep
`healthcheck` and `backup` out of `kb-run`: they are one-shots, and `kb-run` would re-run
them every few seconds (and `backup` retention keeps only the newest 14 dumps).

Before starting `inference`, `kb-run` pulls any missing Ollama model: the chat model
(`OLLAMA_MODEL`, default `gemma4:12b-it-q8_0`) and `qwen3-embedding:0.6b`. It asks the
Ollama at `OLLAMA_BASE_URL` (default `http://localhost:11434`). Set
`KB_RUN_SKIP_PREFLIGHT=1` to skip the check and the pulls.

## kb serve

`kb serve` is the foreground supervisor of an installed package. It belongs to the `kb`
command of the `ego-os` distribution ([`KB_SDK/`](../KB_SDK/README.md)), which a host
application installs without a checkout.

**Which of the two to use.** `kb-run` is for a checkout: it starts each service through
`kb-svc.sh`, with the environment of `KB_Core/.env`, and its default set includes the
dashboard and the local inference server. `kb serve` is for ego-OS installed as a
package: it needs no script and no repository, reads a `kb.toml`, and runs every service
with the Python that runs `kb`. Outside a checkout `kb-run` exits with status 2 and names
`kb serve`.

```bash
kb serve                          # every service, with ./kb.toml
kb serve --only ingest,mcp        # only these
kb serve --except consolidate     # all but these
```

**The five services** are `ingest`, `reanalyze`, `resolve`, `consolidate` and `mcp`: the
same programs as the rows of those names in
[Services and ports](#services-and-ports), each a child process with its output prefixed
by its name. `--only` and `--except` take those names, comma-separated; an unknown name
or an empty selection is a usage error. The dashboard API and the local inference server
are not started, and neither are `frontend`, `mcp-public`, `agent-gateway`, `healthcheck`
or `backup`. An install whose routing uses a local inference server runs that server
itself and names it in `KB_INFERENCE_URL`.

**A sixth, only when the config asks for it.** `http`, the read and search HTTP API
([recipe](setup/recipes/http-api.md)), is a service only where the `kb.toml` says
`[http] enabled = true`. No variable switches it on, so an install with no `kb.toml`,
and every config that leaves the table out, starts the five above and nothing else.
Enabled, it joins the default selection, `--except http` leaves it out, and
`--only http` runs it alone; `--only http` with the setting off is refused in one line
with exit status 1. It makes no model call of its own, so it keeps running when the LLM
passes are off.

**With `[enrichment] llm_passes = false`** (see [Configuration](#configuration-kbtoml)),
which is also what a `kb.toml` that leaves the key out has,
`reanalyze`, `resolve` and `consolidate` do not run: they only make model calls. Plain
`kb serve` starts `ingest` and `mcp`, `--except` may still name the three, and `--only`
naming one of them is refused in one line with exit status 1.

**The config.** The file given with `--config`, else the one `KB_CONFIG` names, else
`kb.toml` in the working directory, else none (the environment and `sources.toml`). No
`.env` file is read: the environment is the one the command was started in. Every service
is handed that environment, with `KB_DATABASE_URL` set to the URL `[database] url` points
at and `KB_CONFIG` set to the file in use.

**Checked before anything starts.** A service that cannot start would be restarted for
ever, so the command first checks what would stop one and refuses with one line on stderr
and exit status 1:

1. the optional packages the selection needs are installed: the `graph` extra when
   `consolidate` runs, the `server` extra when `mcp` or `http` runs or when `ingest` runs
   with the receiver enabled. A service is never left out because its packages are
   missing: the line names the extra and how to run without the service
   ([Installing](../KB_SDK/README.md#installing));
2. the config and every enabled source, as `kb config check` judges them;
3. the variable the config reads the database URL from is set;
4. the receiver's key is set and not guessable, when `ingest` runs and the receiver is
   enabled;
5. `[mcp] host` is `127.0.0.1`, `localhost` or `::1`, when `mcp` runs. The listener is
   unauthenticated, and for those three names it turns away a request whose `Host` header
   does not name this machine. The settings of the authenticated listener (`KB_MCP_AUTH`,
   `KB_MCP_PUBLIC_HOSTNAME`) are not passed on to it. When `http` runs, `[http] host` is
   one of those three names unless `[http] secret` is set, and a secret that is set
   resolves to a value that is not guessable;
6. nothing already listens on the listener's port, the receiver's or the HTTP API's;
7. the inference routing file validates, and the key variable of its OpenAI-compatible
   endpoint is set, when, with embedding on, the embedder is that endpoint or, with the
   LLM passes on, a completion task routes to it. Off means nothing is asked for;
8. the policy file loads, and so does what a selected service reads from the enrichment
   file and the prompt directory as it starts (the passes, the meaning judge's prompt,
   the concept and area labellers' prompts). A prompt or schema that is not beside the
   enrichment file in use is read from the ones shipped with the package. With the LLM
   passes off, `ingest` reads neither its passes nor the meaning judge's prompt, and
   neither is checked;
9. the config's `[preferences]`, when any is set: each must have a place to render in the
   prompts the install sends (see
   [`setup/recipes/preferences.md`](setup/recipes/preferences.md)).

Then, when `embed` routes to a remote embedder and embedding is on, it sends that embedder
one real embed of one fixed text (never a note), within the probe's five seconds. An
endpoint that rejects it (HTTP 400, 401, 403 or 404), or answers with a vector of another
width than the 1024 every stored vector has, refuses the start in one line naming the
endpoint and the status or the width; the key and the text are never in it. A model of
the right width that is not the one the stored vectors were made by is not caught here:
the first real embed refuses it. An endpoint that does not answer stays a warning (below).

Then it opens the database and applies the pending migrations itself, once. A database
that does not answer, or one the engine must not install itself in, is a refusal too.
With `[database] migrate = "manual"` it applies nothing, and neither does any service it
starts: a schema that lacks a migration is a refusal that names the missing versions and
`kb migrate` ([Migrations](#migrations)).

**A warning, not a refusal.** An inference provider that the routing sends a task to and
that does not answer is reported on stderr as `kb serve: warning: ...`, with the tasks
that fail until it does, and the services start anyway. The providers asked are the local
inference server and an OpenAI-compatible endpoint, each with one request that carries no
text. With the LLM passes off the completion tasks are not in use: a provider that only
they route to is not asked, and no warning names them. With `[embedding] enabled = false`
the same holds for `embed`: the install has no embedder, so the local inference server
the shipped routing names for it is not asked and not warned about.

The `claude` command-line tool has no address to ask, so it is asked another way. With
the LLM passes on and a completion task routed to `claude-cli`, `kb serve` runs `claude
auth status` (which sends nothing to a model) with the environment the services get, and
prints one `kb serve: warning: the claude-cli inference provider is not ready (...)` line
when the command is not found, its sign-in cannot be read, or it is signed out. The line
names the tasks that fail until then and the two ways to sign in (`claude auth login`, or
`CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token`). When the command is signed in and
gives an end of its sign-in within seven days, the tasks run, and the line reads `kb
serve: warning: the claude-cli inference provider is signed in, with an end in sight
(...)`: it names the tasks that run until the sign-in ends and the same two ways to sign
in again. Neither line holds a token or an address. The services start anyway, and
signing in needs no restart. With the LLM passes off the command is never run.

**While it runs.** A service that fails is restarted, after a delay that doubles up to
thirty seconds, and so is one that could not be started at all (`cannot start <name>:
...`; `kb-run` reports and retries that the same way). Unlike under `kb-run`, a service
that exits with status 0 has finished and is left alone: `reanalyze` does that when the
enrichment file names no pass for it. Ctrl-C or SIGTERM stops every service.

**What a service imports.** Each service is started with Python's `-P`: it keeps the
working directory of `kb serve` and does not import from it, so it imports exactly what
the `kb` command can. A file in that directory named like an installed module cannot
stand in for the module, and a connector kept there has to be on `PYTHONPATH`.

| Exit status | Meaning |
|---|---|
| 0 | stopped by a signal, or every service finished |
| 1 | the start was refused, or no service is left running and one of them did not finish cleanly |
| 2 | usage error: an unknown service name, an empty selection, or a tenant process |

`kb serve` runs the owner's services only; a tenant's are started from a checkout with
`kb-run --tenant <slug>`. An agent is attached to the running listener with
`kb mcp --attach`, which opens no database. Step by step, for a host application:
[the SDK quickstart](setup/sdk-quickstart.md).

## Running at boot

**macOS (launchd).** `KB_Core/scripts/kb-dev.sh` manages one LaunchAgent per service:

```bash
KB_Core/scripts/kb-dev.sh install     # write + load the agents (RunAtLoad + KeepAlive)
KB_Core/scripts/kb-dev.sh status      # state + health probe per service
KB_Core/scripts/kb-dev.sh logs [name] # tail ~/Library/Logs/kb/
KB_Core/scripts/kb-dev.sh restart [name…]
KB_Core/scripts/kb-dev.sh stop        # the database container and Ollama keep running
KB_Core/scripts/kb-dev.sh uninstall
```

Labels are `${KB_SERVICE_PREFIX:-com.kb}.<name>`. `install` loads all twelve services,
the opt-in ones included: `healthcheck` and `backup` as periodic one-shots
(`StartInterval`). A `mcp-public` without its auth settings exits at once and launchd
relaunches it every 10 seconds, so configure it first or boot it out:

```bash
launchctl bootout gui/$(id -u)/${KB_SERVICE_PREFIX:-com.kb}.mcp-public
```

The scripts default `KB_REPO`, `KB_FRONTEND`, `KB_INFERENCE` and `KB_MCP_DIR` to the
checkout they live in, so the agents work from any clone path. Set those only to point a
service at a directory outside its checkout; launchd does not read your shell's
environment.

**Linux (systemd).** There is no bundled installer. The simplest option is `kb-run`
inside `tmux`/`screen`, or as the single `ExecStart` of one plain unit. If you want
systemd to restart services one by one, use a template unit at
`/etc/systemd/system/kb@.service`:

```ini
[Unit]
Description=ego-OS KB service (%i)
After=network-online.target docker.service
Wants=network-online.target

[Service]
Type=simple
# Run as your own user, never root: kb-svc.sh reads $HOME (PATH, the claude CLI login).
User=youruser
Environment=HOME=/home/youruser
WorkingDirectory=/path/to/KB_Core
# kb-svc.sh defaults these four to its own checkout; spelling them out keeps the
# unit independent of where the script is invoked from.
Environment=KB_REPO=/path/to/KB_Core
Environment=KB_FRONTEND=/path/to/KB_Frontend
Environment=KB_INFERENCE=/path/to/KB_Inference
Environment=KB_MCP_DIR=/path/to/KB_MCP
ExecStart=/usr/bin/env bash /path/to/KB_Core/scripts/kb-svc.sh %i
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

then `systemctl enable --now kb@backend kb@frontend kb@inference kb@ingest kb@reanalyze
kb@resolve kb@consolidate kb@mcp`. For `healthcheck` and `backup`, use a systemd timer
that runs `kb-svc.sh healthcheck` / `kb-svc.sh backup` on an interval.

## Running from an installed engine

`kb-svc.sh` normally runs each Python service from the checkout it lives in: `KB_Core/.venv`
and `KB_MCP/.venv` are editable installs, so the code that runs is the source beside the
script. To run the same services from an installed engine instead (a release, or the
engine's repository at a pinned commit), build an environment that holds it and name it in
`KB_Core/.env`:

```bash
uv venv /path/to/engine/.venv
uv pip install --python /path/to/engine/.venv/bin/python \
  "ego-os[graph,server] @ git+<the engine repository>@<tag or commit>#subdirectory=KB_SDK"
```

Both extras are named because these services need them: `graph` for consolidation, and
`server` for the dashboard API, the agent gateway, the push receiver and `kb-mcp`.
Without them the install is the headless engine, and each of those services stops at
start with one line that names the extra it needs.

```
KB_VENV=/path/to/engine/.venv
```

Then restart the services. What changes and what does not:

- The dashboard API, the daemons, both MCP listeners, the agent gateway, the backup and
  the health check run `$KB_VENV/bin/python $KB_VENV/bin/<command>`. The inference server
  and the frontend keep their own directories. A relative `KB_VENV` resolves against
  `KB_Core`.
- `kb-svc.sh` never installs into `KB_VENV`. A service whose command the environment does
  not hold logs `refusing to start` and exits; it does not fall back to the checkout.
  `KB_SVC_DRY_RUN=1 kb-svc.sh <service>` prints the command a service would run.
- The services still run from `KB_Core` (the MCP listeners from `KB_MCP`), so `.env`,
  `policy.toml`, `sources.toml` and `tenants.toml` are read where they always were.
- An installed engine carries its own `inference.toml`, `enrichment.toml`, `prompts/` and
  `schemas/`, but a copy in the working directory is found first, and `KB_Core` holds one.
  When the code and those files must come from the same install, name the installed ones:
  `KB_INFERENCE_ROUTING` and `KB_ENRICHMENT_CONFIG`, each an absolute path under
  `$KB_VENV/lib/python3.*/site-packages/kb_core/_defaults/`. The prompts and schemas are
  read from beside the enrichment file that was named.
- A relative `KB_HEALTHCHECK_EXTENSIONS` entry resolves against the checkout root only for
  an editable install. With `KB_VENV`, write it as an absolute path.

Unset `KB_VENV` and restart to go back to the checkout's environments.

## Running a second instance

To run another ego-OS next to an existing one on the same machine (for example, the
demo of the [README](../README.md) beside your real notes),
give the second checkout its own `KB_Core/.env` with:

- `KB_COMPOSE_PROJECT`: the Docker Compose project name (default `kb_mcp`). A different
  value gives it its own Postgres container and data volume. Without it, a second
  checkout reattaches to the first one's database.
- `DB_HOST_PORT`, plus `KB_DASHBOARD_PORT`, `KB_FRONTEND_PORT`, `KB_INFERENCE_PORT`,
  `KB_INGEST_PORT`, `KB_MCP_PORT`: ports not used by the first instance.
- `KB_SERVICE_PREFIX` (macOS launchd only): a different label prefix, so the two sets of
  LaunchAgents don't replace each other.

The test suites default to `localhost:5433`. Point `KB_TEST_DATABASE_URL` at the second
instance's port before running them there (see [Tests and CI](#tests-and-ci)).

`(cd KB_Core && docker compose down -v)` deletes only the volume of the compose project
that `.env` names.

## Running without models

ego-OS ingests notes and answers keyword search with no Ollama and no Claude login. This
is what the demo of the [README](../README.md) uses:

- In `sources.toml` (`KB_SOURCES_CONFIG` points at another copy), `is_enrichable = false`
  for a source means its notes are never queued for enrichment: no LLM passes and no
  embeddings. [`examples/demo-sources.toml`](../examples/demo-sources.toml) does this.
- `KB_EMBED_ENABLED=0` means the install has no embedder, and keeps the LLM passes: no
  vector is made for a note, an entity, a concept or a search query, and no embedding
  provider is asked anything, whichever [embedder](#embedder) the routing names. Entities
  are still described and judged for merging, by name, and concepts are still formed
  from the entities notes share. In a `kb.toml` the same switch is `[embedding] enabled =
  false` (see [Configuration](#configuration-kbtoml)). `kb-embed-backfill` is the one
  command that embeds all the same: it is run to do exactly that.
- `[enrichment] llm_passes = false` in a `kb.toml` is the other way round: notes are
  embedded and searched by meaning, and no LLM pass runs (see
  [Configuration](#configuration-kbtoml)). With `[embedding] enabled = false` as well, the
  install searches by keyword only.
- A note an agent writes (`add_memory`, the dashboard's new note) is queued for
  enrichment by the write itself, whatever the sources say (see
  [Notes an agent writes](#notes-an-agent-writes)). What keeps an install free of model
  calls once an agent writes is the enrichment itself switched off: an enrichment file
  with no pass named by `KB_ENRICHMENT_CONFIG`, together with `KB_EMBED_ENABLED=0`, as
  the demo does with
  [`examples/demo-enrichment.toml`](../examples/demo-enrichment.toml); in a `kb.toml`,
  `[enrichment] llm_passes = false` with `[embedding] enabled = false`. The ingest daemon
  then builds no enricher and settles such a note at once.
- Start without inference: `kb-run --only backend,frontend,ingest,mcp`.

What still works: ingest, the tree, the dashboard, and the MCP tools. `search_memories`
falls back to keyword-only results (`"confidence": {"level": "keyword"}`). Entities,
concepts and semantic search need enrichment. A different level, `"uncalibrated"`, is not
a fallback: it is what semantic search reports when the install's [embedder](#embedder)
is a remote one with no confidence thresholds of its own.

## Notes an agent writes

A note an agent writes (the MCP `add_memory` tool, the dashboard's new note) is stored
with source `agent`.

No source stage queues such a note, so the write does: a new agent note, and one whose
title or text changes (`update_memory`, or `add_memory` sent again with the same id and
new text), is queued for enrichment in the same statement that stores it. A move (other
than one out of a folder excluded from analysis, which queues any note), a change of the
summary, tags or link alone, and the same text sent again queue nothing. A
note the lane is working on when it is edited stays in the lane's hands and is queued
again when that run ends (see [When enrichment fails](#when-enrichment-fails)).

What then runs is the enrichment any note gets: the embedding, and every pass but the
triage gate described below (class discovery, classification, entity extraction, the
document kind). A note under a folder excluded from analysis gets the document kind and
the vector only. It runs at the lane's next poll (`KB_ENRICH_PERIOD`, 120 seconds by
default), and not while a provider the lane rides is paused; the note is found by its
words as soon as it is written. While it waits it counts in the enrichment backlog that
holds a consolidation pass back, as any waiting note does.

What it costs: up to four completion calls and one or two embed calls per new or changed
note, the same again for each retry, up to two more whenever the class or document-kind
vocabularies move and re-analysis visits it, and the follow-on calls any analysed note
causes (entity descriptions and merges, concept labels). A remote embedder is sent the
text of every note an agent writes or edits. To keep agent notes away from every model,
see [Running without models](#running-without-models).

With `[enrichment] llm_passes = false`, or an enrichment file that has no pass, no pass
runs for any note, so a note an agent writes is embedded only, like every note. An agent
note analysed earlier and edited meanwhile keeps the document kind and entity links of its
earlier text, and since the lane completed a text other than the one it last completed,
its record of extraction and the document kind is cleared. A note completed again on
unchanged text keeps that record. A note of any other source edited while the passes are
off keeps its record, so re-analysis does not run extraction or the document kind for its
new text until its next edit or a vocabulary change. Once the passes are back on,
re-analysis picks up extraction and the document kind of the agent notes written or edited
meanwhile; class discovery and classification, which re-analysis does not run, come with
each note's next edit or with `kb-embed-backfill --queue-agent-notes` (below), which
queues every agent note whose latest completion records no model call for its current
text.

Notes stored before this version are left as they are until they are edited: an agent note
that was never queued stays unenriched, and the bare `kb-embed-backfill` gives it a vector
(see [Embedder](#embedder)). To have them treated like new ones instead, run
`kb-embed-backfill --queue-agent-notes` once after updating, once every service has been
restarted on the new version, the ingest daemon in particular: an ingest daemon of an
older version still asks the triage gate about the notes the flag queues, and a note it
retires then is not brought back, because the migration has already run. The services'
start applies the migration described in [Agent notes an earlier version
retired](#agent-notes-an-earlier-version-retired), which recognises a note the gate
retired in re-analysis only while it has not been queued since, and runs once; so on a
database that has not applied it the flag refuses, queues nothing and exits non-zero. It
embeds nothing itself: it queues the stored notes with source `agent`, prints how many,
and the ingest daemon's enrichment lane embeds and analyses each one from its next poll,
at the cost of a new note per note (above). It leaves two kinds: the notes already
waiting, and the ones whose latest completion records a model call for their current text
since agent notes stopped going through the triage gate (the lane records the passes it
ran on each note's completion). So running it again queues none of what an earlier run had
analysed. A note the lane last settled without asking any model (with no passes or on the
quickstart's first two levels) is queued, including one analysed earlier and edited while
no pass ran, and one analysed earlier and completed again on the same text with no pass
(queued without an edit, by a class block, a class merge, an exclusion change or this
flag, while the passes were off). Run the flag after turning the passes on, and such notes
are analysed too. It does not matter whether re-analysis reached them first: it runs their
extraction and document kind, never class discovery or classification, and the flag still
queues them. A note the lane completed before this version recorded its passes is queued
once. While the passes stay off, each run queues those notes again, which costs nothing:
no model is asked and their vectors are current. With the LLM passes off, the queued notes
are embedded only; with a remote embedder their text goes to the provider. A tenant's
agent notes are analysed by the tenant's own agent, like the rest of the tenant's
enrichment.

The first enrichment pass of an ingested note is a triage gate: a model reads the note
and says whether it is noise (mashed keys, accidental input), which keeps it out of the
entity system, or stale (a passed event, an outdated status), which retires it.
Re-analysis asks the gate again every 30 days.

The gate is never asked about a note with source `agent`, at its first enrichment or
later: not by the enrichment lane, not by re-analysis, not by a manual re-crawl or the
re-analysis backfill. Such a note is therefore never marked noise or retired by a model;
it holds what its writer chose to keep. A noise mark an earlier version's gate left on one
is cleared the next time the note is analysed, and its entity passes run from then on. A
retired one stays retired until you revive it (dashboard, Settings, the list of retired
memories), and a note under a folder excluded from analysis gets no entity pass, as for
any source.

### Agent notes an earlier version retired

Updating applies a migration (`0064_revive_gated_agent_notes.sql`) once per database, each
tenant's included, at the next start of a daemon that migrates. It brings back the notes
an agent wrote that the gate retired. `kb-embed-backfill --queue-agent-notes` refuses to
run on a database it has not reached yet, because a note the gate retired in re-analysis
that the flag queued first would no longer be recognised. Nothing records who retired a
note, so such a note is recognised by its stamps: it died inside a run that asked the
gate, and that run recorded the gate as asked when it ended, in the enrichment lane or in
re-analysis. A note retired by hand, a note of any other source and a deleted note are
left alone. A note the gate retired and a person then retired again through the API keeps
the gate's stamps (a second retire leaves the first death time and replaces only the
reason), so it is revived; the first query below lists it. The one case the stored data
cannot tell apart is a note retired by hand (the dashboard API's
`POST /api/node/{id}/retire`, which no shipped client calls) while its own run was open,
and that is longer than the gate's call: the lane claims a batch of notes at once, with
one start time for all of them, and then processes them one after another, minutes each
on a command-line model, and re-analysis selects its batch once in the same way. A note
retired at any moment from the claim or selection of its batch to the end of its own run,
also while it was only waiting behind the notes before it, is revived. If you retired
agent notes through that route, run the first query below (what will be revived) before
you update, and note which of the notes it lists you retired yourself, so you can retire
them again once the migration has run.

A revived note keeps everything it had: its status, its document kind, its entities and
its clocks. It is not queued; re-analysis looks at it next, as at any live note. A note
the gate retired that the migration does not recognise stays retired: one whose run in the
enrichment lane ended in a failure or was deferred, or whose re-analysis run was stopped
by a provider outage, one processed again since, which includes every note retired before
a `kb-reset-entities` run that queued the notes again, and one retired before the engine
recorded when a run started (migration `0022_node_processing.sql`; only a database older
than that has such notes, and an install that started from a published release has none).
A note whose re-analysis run failed after the verdict (an error, or a reply that could not
be used on a later pass) is recognised and revived: re-analysis records a failed run with
the same stamps as a finished one. You can revive a note left retired from the dashboard
(Settings, the list of retired memories).

Two queries, run against the engine's tables before you update, show what the migration
will do; both print ids, paths and dates only. What it will revive (the migration's own
condition):

```sql
SELECT n.id, n.path::text AS path, n.dead_at
FROM nodes AS n
WHERE n.source = 'agent'
  AND n.type = 'note'
  AND n.dead_at IS NOT NULL
  AND n.last_gate_analyzed_at >= n.dead_at
  AND (
        (n.enriched_at = n.last_gate_analyzed_at
         AND EXISTS (SELECT 1 FROM node_processing p
                     WHERE p.node_id = n.id AND p.task = 'enrichment'
                       AND p.started_at <= n.dead_at))
     OR (n.enrichment_status = 'done'
         AND n.enriched_at < n.dead_at
         AND EXISTS (SELECT 1 FROM node_processing p
                     WHERE p.node_id = n.id AND p.task = 'recrawl'
                       AND p.last_done_at = n.last_gate_analyzed_at))
      );
```

The retired agent notes it will leave, for you to look through (`IS NOT TRUE` also lists a
note with a clock that was never stamped):

```sql
SELECT n.id, n.path::text AS path, n.dead_at
FROM nodes AS n
WHERE n.source = 'agent'
  AND n.type = 'note'
  AND n.dead_at IS NOT NULL
  AND (n.last_gate_analyzed_at >= n.dead_at
       AND (
             (n.enriched_at = n.last_gate_analyzed_at
              AND EXISTS (SELECT 1 FROM node_processing p
                          WHERE p.node_id = n.id AND p.task = 'enrichment'
                            AND p.started_at <= n.dead_at))
          OR (n.enrichment_status = 'done'
              AND n.enriched_at < n.dead_at
              AND EXISTS (SELECT 1 FROM node_processing p
                          WHERE p.node_id = n.id AND p.task = 'recrawl'
                            AND p.last_done_at = n.last_gate_analyzed_at))
           )) IS NOT TRUE;
```

On an engine in a schema of its own, run them on a connection whose search path is that
schema. After the update the engine keeps no list of what it revived.

## When enrichment fails

The dashboard's **Ingestion** page groups failures by cause. The **Retry *N* retryable**
button re-queues the ones a retry can fix; the API equivalent re-queues every failed
note:

```bash
curl -X POST http://127.0.0.1:8000/api/ingest/retry-failed
```

A provider that is not ready is a pause, not a failure: `inference` still starting,
Ollama stopped behind a running `inference` (it answers 503), a quota window, a
signed-out CLI, or a daily token ceiling that was reached ([LLM spend](#llm-spend)).
Enrichment resumes by itself (`/api/ingest/status` lists active pauses).

A note whose title or text changes while the lane is working on it, from any source, is
left queued and processed again on the new text. The run on the old text is recorded as
neither a completion nor a failure: it writes no `enrichment_done` or `enrichment_failed`
row and stamps no clock, so it never counts as one of the new text's tries. An edit that
touches only the summary or the tags, or that puts the text back as it was before the run
ends, does not count as a change.

### Bad replies from a model

A reply that is not what a pass asked for (not JSON, or missing a key the engine reads, or
holding a value of the wrong type) is a failure of that try, not of the note. The note is
embedded anyway: the passes after the failed one wait for the next try, but the
enrichment steps after the model's passes, embedding among them, still run. The note gets three tries in
all for each version of its text, 10 and 40 minutes apart (`KB_ENRICH_MAX_ATTEMPTS`,
`KB_ENRICH_RETRY_BACKOFF_MINUTES`, the same settings as for a timeout). The tries are
shared by every provider and model the passes use now, so passes on two models share the
note's three tries; a failure on a model no pass uses any more is not counted, so a note
whose model was changed starts again, and a timeout counts whichever model answers next.
The ingest daemon's retry sweep counts the tries the same way, so two failures on two
models wait 40 minutes before the third try, as two on one model do. `kb-healthcheck`
runs on its own and does not know the models, so before it calls such a note stuck it
allows the longest wait the sweep could apply.
After the last try the note is done, with the failed pass named on its `enrichment_done`
row in the ingest log: the failed pass runs again when the note changes, or, for entity
extraction and the document kind, when their vocabulary moves, and a failed gate is asked
again by re-analysis. The passes after the failed one never ran on that text: re-analysis
runs the ones it can (entity extraction, the document kind, the gate), also for a note
that was enriched before and then edited. A reply cut off at the token limit is not
retried, since the same note is cut the same way, and ends the note as done at once. Bad
replies are not counted in the
"provider may be down" alarm of `kb-healthcheck`, which reports them on their own as
`enrichment_failed_bad_reply_last_1h`.

What counts as a bad reply: text that is not JSON (a code fence around it is fine), a key
the engine reads that is missing or null (inside a list too: an extracted entity or a
discovered class without its `name`), and a value of the wrong JSON type, including the
texts `"true"` and `"false"` where a flag is asked for (the gate needs both `noise` and
`stale` as true or false). A value of the wrong JSON type that used to be skipped or
defaulted (a class name that is not text, a discovery item given as a bare name, `types`
that is not a list, a role or a date that is not text) now fails the reply under a shape
that declares the type, as every shipped shape does. Enums, lengths, counts and extra keys
are not checked: a reply that breaks only those is used as before. A pass's own reply
shape (its `schema_file`) whose type contradicts what the engine reads for the pass's
target, such as class discovery items declared as text where the engine reads objects
with a `name`, is refused when the passes load, naming the pass, the file and the place in
the shape: every reply that names anything there would be a bad reply. A bad reply deletes
nothing itself: each pass checks its reply before it writes, so an extraction reply without
its `entities` list, or whose entities have no names, keeps the note's entity candidates,
and a note's earlier class votes and class links stay until a valid reply replaces them.
One limit: a note's earlier class votes are cleared together by the first valid reply of a
pass that votes, the class discovery in the shipped order, which includes the votes the
note's last entity extraction cast for the types it coined; if the extraction then fails
on every try, those votes stay away, and do not count toward their classes' recurrence
(a class just at its vote floor can be deactivated meanwhile), until extraction gives a
valid reply again: when the note changes, or when re-analysis asks extraction again after
the class vocabulary moves. The votes the discovery reply itself named are staged again at
once. Each bad reply is one
`reply_malformed` row in the ingest log, naming the pass, the provider and model, and the
place in the reply that was wrong, never the reply's text.

Re-analysis treats a bad reply as any failed re-analysis: the enrichment steps after the
model's passes still run, the note waits until its vocabulary moves (or the gate's interval passes), and the daemon
prints one line naming the pass, the provider and model, and what was wrong, with no
traceback.

The model calls that run on every daemon tick handle a bad reply the same way, without
acting on it. The meaning judge, which decides whether a recurring name becomes an entity,
holds the name on a bad reply or on any error that is not a provider outage: it is neither
promoted nor blocked. The merge judge skips the pair and goes on with the next one; when
calls failed in a sweep for a reason other than a bad reply (a timeout), it prints one
line with the number of pairs skipped and the error types, and an error while it reads the
entities, before any call, ends the pass as before (the resolve daemon prints `pass
failed`) and holds no pair back. The
describer leaves the entity blank; a draft it cannot store (blank, or too long) counts as a
bad reply and one of the entity's tries, but not toward the pause below: the provider
answered with what it was asked for, so such a draft clears the count of bad replies in a
row like any usable reply. Each name, pair or entity gets three tries with the same waits as a note (10 and
40 minutes apart, `KB_ENRICH_MAX_ATTEMPTS`, `KB_ENRICH_RETRY_BACKOFF_MINUTES`), counted per
provider and model in the `llm_call_attempts` table, and is then left alone for 30 days or
until its provider or model changes. A reply cut off at the token limit uses up all three
tries at once. A row 30 days past its last failure holds nothing any more and is deleted
the next time any failure is written, so a subject that is gone (a name whose notes were
deleted, a pair merged away) does not stay in the table, and a subject whose count is
that old starts again at one. `KB_INSTANCE_MEANING_GATE=off` runs with no meaning judge at all, promoting
every recurring name unjudged. `kb-denoise-instances` never demotes an
instance on a bad reply and records it. On every call, ten bad replies in a row on one
provider and model, each within an hour of the one before, pause that provider for an
hour, as an outage would; the ingest log's `reply_malformed` row for the tenth says so
(`brake`). A bad reply more than an hour after the one before starts the count again. The
concept curation box is the exception: a person types into it, so its bad replies never
count toward a pause, and its good ones never clear another call's count. A consolidation
preview is kept out of the count the same way, since it records nothing.

A failure stamped with an unknown model (`local:?`: the local server's model name could
not be read at that moment) counts as one on that provider's model, for a note's tries,
for a name's, pair's or entity's tries and for the count of bad replies in a row. A name,
pair or entity whose three tries all failed with an unknown model is the exception to the
change of model above: it is not asked again, so its count never learns the model, and it
waits the 30 days whatever model the provider reports meanwhile. The three calls that run
on every tick read their provider and model only when there is a name, pair or blank
entity to consider, so a tick with none sends no request to the local server; a tick
whose only ones are held back by their tries still reads it, once.

The concept and area labellers of the consolidation pass treat a bad reply as any failed
call: a carried concept keeps its name and a new one gets a placeholder built from its
strongest entities, an area gets a placeholder built from its largest concepts, and the
pass counts the failures (`label_failures`, `lobe_label_failures`). A new cluster with no
entity has nothing to be named after, so it is left out of that pass: no concept is
created, its notes stay in no concept, and the pass counts it (`left_unlabeled`). A pass
run with `kb-consolidate --no-label` leaves such a cluster out too. There is no limit of
tries: the next pass asks again. An applied pass logs each bad reply as a
`reply_malformed` row; a preview logs nothing. A concept label needs `coherent` as true or
false and, when the cluster is coherent, a `name` as text; an incoherent cluster needs no
name. The concept curation box answers a bad reply (no `ops` list, or an op without its
`op`, included, where it used to be read as "no ops") with the same 503 as any other failure
there, and logs it as one `reply_malformed` row; an op it does not know is a 503 and is not
logged.

Where to read the counts: `kb-healthcheck` lists them under `bad_replies` in its
information (see [Health checks and backups](#health-checks-and-backups)), the dashboard
API's `GET /api/ingest/status` carries the same summary under `bad_replies`, and the
Ingestion page lists each `reply_malformed` event in the ingest log.

## LLM spend

The engine counts the tokens of every model and embedding call it makes, as the provider
reports them, and can stop its daemons for the day once a provider has used more than you
allow. Counting is always on and costs one small write per call. No ceiling is set unless
you set one.

### What is counted

Each reply the engine receives adds to one row of the `llm_usage` table (migration
`0065_llm_usage`), keyed by UTC day, provider, task and model: the calls, the calls whose
tokens are unknown, and four token counts (input, output, cache read, cache write). The
task is the routing task of `inference.toml` (`extract_entities`, `doc_kind`, `embed` and
so on); a completion made under a name that is no routing task is counted as `other`.

The counts are the provider's own. Nothing is estimated: a reply that carries no usable
count is a call with unknown tokens, and it adds none.

| Provider | What is recorded |
|---|---|
| `anthropic` | the `usage` of each Messages API response: input, output, cache read and cache write |
| `openai-compatible` | the `usage` object of each response: `prompt_tokens` as input and `completion_tokens` as output; for an embedding, `prompt_tokens` alone. An endpoint that sends no `usage` is recorded as unknown |
| `claude-cli` and `claude-p` | unknown, until counting is switched on (below): as the engine runs it by default, `claude -p` prints the reply and no count |
| `local` | unknown: the local inference server reports no count. The calls are still counted |
| `agent` | unknown: the tokens are spent on the tenant's own login, by the tenant's agent |

A call that got no reply (a refusal, an outage, a timeout) is not counted. A reply that
was cut off, or that the engine then rejects as malformed, is: it was answered.

**Counting the claude CLI.** `claude -p` reports its tokens only when it is run with
`--output-format json`. The engine runs it that way when the routing file says so:

```toml
[provider.claude-cli]
count_tokens = true
```

Without the key the command line is what it always was, and each call is recorded as
unknown. A ceiling for `claude-cli` (below) switches counting on by itself.

Not counted at all: the one-text embed that `kb serve` and `kb init` send to prove a
remote embedder, and whatever a script outside the engine's services sends to a model
directly.

### Reading it

```bash
kb usage              # the last 7 UTC days
kb usage --days 30
kb usage --json
```

```text
2031-03-10 anthropic extract_entities claude-example calls=412 unknown=0 input=618000 output=40200 cache_read=0 cache_write=0
2031-03-10 local embed - calls=950 unknown=950 input=0 output=0 cache_read=0 cache_write=0
today 2031-03-10 UTC: anthropic 658200 of 2000000 tokens (calls=412 unknown=0)
today 2031-03-10 UTC: local 0 tokens, no ceiling (calls=950 unknown=950)
```

One line per day, provider, task and model, newest day first; then one line per provider
with today's total against its ceiling; then a `paused:` line for every provider pause in
force, with its reason. A model shown as `-` is one the engine did not know when it
recorded the call. An `unknown` above zero means the token columns undercount: those
calls were made, and what they used is not known.

The command only reads, and it applies no migration. On a database that has no
`llm_usage` table yet it exits with status 1 and names the migration; `kb migrate`
creates the table, and so does the next start of a service under `migrate = "auto"`.

### A daily ceiling

```toml
[provider.anthropic]
daily_tokens = 2000000
```

`daily_tokens` in a `[provider.<name>]` block of the routing file is a ceiling on the
tokens that provider reports in one UTC calendar day: input, output, cache read and cache
write added together, over every task and model, in this database. It takes a whole
number, one or more. `[provider.local]` and `[provider.agent]` refuse the key, because
neither reports a count. `claude-cli` and `claude-p` are one provider with one ceiling,
set in either block.

When a call a daemon made brings the day's total to the ceiling or past it, the provider
is paused until the next 00:00 UTC. It is the pause a quota window or a signed-out CLI
causes ([When enrichment fails](#when-enrichment-fails)), so everything that honours or
shows that pause does so for this one:

- Enrichment, re-analysis, entity resolution, promotion and consolidation stop asking
  the provider and resume by themselves when the day turns. Notes wait in the queue;
  none is marked failed.
- The ingest daemon says so each time it would have enriched:
  `[ingestd] enrichment paused: anthropic until 2031-03-11 00:00+0000`.
- The process that crossed the ceiling logs one WARNING:
  `[kb] token budget: anthropic paused until 2031-03-11 00:00+0000: 2000310 of 2000000 tokens on 2031-03-10 UTC`.
- `kb-healthcheck` (the warning `provider_paused_anthropic`), `/api/ingest/status` and
  `kb usage` show the pause with its reason,
  `token budget: 2000310 of 2000000 tokens on 2031-03-10 UTC`.

Things to know:

- **The ceiling is checked after a call, not before.** The call that crosses it has been
  made, and calls already under way in other threads and processes finish. A day ends a
  little over its ceiling.
- **Unknown calls add nothing**, so a ceiling only ever sees the tokens a provider
  reports. For `openai-compatible`, look at `kb usage` once: where `unknown` equals
  `calls`, the endpoint sends no `usage` and the ceiling is never reached.
- **A call somebody is waiting for never writes the pause.** The dashboard's curation
  box, a consolidation preview and the embedding of a search query are counted like any
  other call; the next call a daemon makes is the one that pauses the provider.
- **The total is per database.** Every service that works on one database adds to one
  total, whichever process made the call.
- **A change to the routing file takes a restart**, a new ceiling included.
- **To lift a pause before the day turns**, raise or remove `daily_tokens`, restart the
  services, and delete the pause in the engine's schema:
  `DELETE FROM provider_pause WHERE provider = 'anthropic';`. With the ceiling left as it
  was, the next daemon call writes the pause again.
- **Counting never fails a call.** A record that cannot be written (the database busy or
  down) is dropped: the reply is used as it was, and the loss is logged at WARNING, the
  first time and then at most once an hour with the number lost, so `kb usage`
  undercounts and the log says so. A database with no `llm_usage` table gets one WARNING
  that names the migration, and that process records nothing for it until it is
  restarted.

## Adding your own sources

ego-OS ships the ingest **contract**, not a connector for every service. Three ways in,
from simplest:

1. **Write Markdown into the notes folder.** Any process that drops a note there is a
   source; the next scan picks it up. The recipes in
   [`docs/setup/recipes/`](setup/recipes/) give the layout (`email.md` covers mail).
2. **Push over the webhook.** POST signed records to the ingest receiver
   ([`setup/recipes/webhook.md`](setup/recipes/webhook.md)).
3. **Write a connector.** Implement the `Adapter` protocol defined in
   `kb_core.connectors` in a package of your own, never under `kb_core`: a `source` name
   plus `fetch()`, which yields a `NodeRecord` per item. A connector translates and never
   computes ids. The only two places it may use the `KnowledgeBase` are the optional
   `prepare(kb)` hook, which runs before a fetch, and an `Ingestor`, which overrides how
   its records are stored; nothing else in it touches the database. The connectors in `KB_Connectors/` are worked
   examples: a notes folder, pushed notes, and a git-backed identity strategy.

Per-source behaviour (enabled, `is_enrichable`, `period_seconds`) lives in
`KB_Core/sources.toml`. A sync that runs on a timer can join the supervised fleet: write
a small bash file that appends its name to `KB_EXTRA_SERVICES` and defines
`kb_svc_<name>`, then list it in `KB_SERVICE_EXTENSIONS` in `KB_Core/.env` (see the
"Service extensions" block in `KB_Core/scripts/kb-svc.sh`). `kb-run --only` and
`kb-dev.sh install` then treat it like a built-in service.

An install that uses a `kb.toml` (see [Configuration](#configuration-kbtoml)) declares
its sources there instead, one `[[source]]` table each, and needs no code change to add a
connector of its own:

```toml
[[source]]
name      = "tickets"                          # stored on every node the source produces
connector = "my_package.tickets:TicketAdapter" # "package.module:Class", importable wherever sources are built (see below)
every     = "5m"                               # a duration, or "tick" for every heartbeat
enrich    = true                               # false: never queued for LLM passes or embeddings
[source.options]
project = "support"
```

- **Pull or push follows from the class.** A class with `fetch()` is pulled on its
  schedule; one with `decode()` has pushed events drained through it.
- **Options.** A connector declares what it accepts as a Pydantic model named `Options`
  on the class, and `[source.options]` is validated against it. It is built with
  `Class.from_options(options)` when the class defines that, otherwise `Class(options)`.
  A class with no `Options` takes no arguments, and writing any option for it is an
  error. Type a credential as `kb_core.config.Secret`, so it is written as
  `{ env = "NAME" }` and a value typed into the file is refused. Validate in `Options`
  whatever the constructor would refuse, so `check` reports it: `check` constructs
  nothing, and a value only the constructor turns down passes it and then stops the
  daemon.
- **The configured name is the source's identity.** The engine sets the instance's
  `source` attribute from `name`, so one class can serve two sources. Renaming a source
  re-keys its nodes.
- **Reserved names.** A source may not be called `enrichment`, `promotion`, `agent`,
  `tree` or `entity`: the first two are scheduler jobs and the other three are sources
  the engine writes itself.

The built-in connectors for a notes folder and for pushed notes ship in a package of
their own, `ego-os-connectors` ([`KB_Connectors/`](../KB_Connectors/README.md)), which
the engine names by import path and never imports. In a checkout, `uv sync` in `KB_Core`
and in `KB_MCP` installs it. Without it, a source that needs it is refused with
`ego-os-connectors is not installed`, naming the source's `connector` setting. The plain
JSON push decoder, `kb_core.connectors:RecordDecoder`, is part of the engine and needs
no other package.

**Where a connector must be importable.** A source names its connector by import path,
so every environment that builds the sources has to be able to import the connector of
every enabled one. There are three such environments: the ingest daemon's, `kb-mcp`'s
(in a checkout the MCP server has a virtualenv of its own, `KB_MCP/.venv`), and the one
`kb serve` runs in. The sources are built together, so a source that cannot be built
stops `sync_source` and `kb-mcp-sync` for every source, not only for itself. In a
checkout, a connector of your own therefore has to be installed in `KB_Core`'s
environment and in `KB_MCP`'s. Under [`kb serve`](#kb-serve) every process is run by one
interpreter, so one install of the connector's package covers them all. A source with
`enabled = false` is never built, and its connector need not be installed.

## Per-install policy

The knobs that are really your preferences (which memories fade and how fast, whether a
quiet project's docs lose their boost, retrieval recency, the entity categories offered
to the extractor, the worked examples in the prompts) live in `KB_Core/policy.toml`
(gitignored; copy `KB_Core/policy.toml.example`) and `KB_Core/prompts.local/`. The
shipped defaults keep every such mechanism off or neutral. From `KB_Core/` (the tool
reads `./policy.toml`), validate with `uv run kb-policy check` and inspect with
`uv run kb-policy show`. Full
guide: [`KB_Core/docs/policy-setup.md`](../KB_Core/docs/policy-setup.md).

## Configuration (kb.toml)

One file can describe a whole install: the database, the sources, the ingest tick and
receiver, the local MCP listener, whether notes are embedded, and where the policy,
routing and enrichment files are. It is optional. An install without one keeps reading
`sources.toml` and the environment, and every value that worked before means what it
meant before. One thing differs, on an error path: the ingest daemon, the re-analysis
daemon, `kb-mcp` and `kb-mcp-sync` now resolve the whole config when they start, so each
is also stopped by a malformed input that only another of them used to read. A
`sources.toml` that does not parse stops `kb-mcp`, a bad `KB_TICK_SECONDS` stops the
re-analysis daemon, and an unknown `KB_MCP_TRANSPORT` stops the ingest daemon. And one
change off the error path: with no `kb.toml`, `sync_source` and `kb-mcp-sync` now honour
a `sources.toml` they can see, as the Sources bullet below says.

Copy [`KB_Core/kb.toml.example`](../KB_Core/kb.toml.example) to `KB_Core/kb.toml`
(gitignored) and name it with `KB_CONFIG`, for example
`KB_CONFIG=/Users/you/ego-OS/KB_Core/kb.toml`. A process reads the file only when
`KB_CONFIG` names it; a `kb.toml` in the working directory is never picked up by itself.
The one exception is the `kb` command of an installed package ([`kb serve`](#kb-serve)
and its other subcommands), which reads `kb.toml` in its working directory when no file
is named.
A tenant's process (`KB_TENANT=<slug>`) never reads it, even when `KB_CONFIG` is set: the
file describes the owner's install.

An install of the package can have the file written for it. `kb init`, run in the
directory the `kb` commands will run in, writes a `kb.toml` with the `[database]`,
`[embedding]` and `[enrichment]` tables, and with `--llm` or `--embed` also the
`inference.toml` that routes every task, beside it, with `[files] inference` naming it:

```bash
kb init                                   # no model: both switches off, no routing file
kb init --llm openai-compatible --embed openai-compatible \
  --url https://example.com/v1 --key-env KB_LLM_API_KEY \
  --llm-model example-chat --embed-model example-embed
kb init --embed ollama                    # search by meaning, from Ollama on this machine
```

It names the database URL and a key by the variable that holds each (`--database-url-env`,
`--key-env`) and never asks for, writes or prints one. It refuses to replace a file that
is there unless `--force` is given, validates both files before it puts either in place,
and connects to no database. `kb init --update` changes an install instead: only the keys
its options say, with the rest of the `kb.toml` kept as it was written; a new `--url` on
another server needs its `--key-env` said again. When it writes an embedding endpoint whose key variable is
set, it embeds one fixed text there to check that the model's vectors are 1024 wide, and
refuses when they are not; when it could not check, it says so, and `kb serve` checks at
start. With `--embed ollama` a model Ollama does not have is a note that gives the
`ollama pull` command, and the files are written; `kb serve` refuses to start until the
model is there. Sources and the `[mcp]` table are added by hand, except that `--notes PATH` adds
both for a folder of Markdown notes, which it never writes to (`--port N` moves the
listener from port 3000), and prints the `claude mcp add` command for the listener. The
options are listed under
"The `kb` command" in [`KB_SDK/README.md`](../KB_SDK/README.md).

- **Nine variables still override the file**, so each service can keep its own values
  while sharing one file: `KB_DATABASE_URL`, `KB_TICK_SECONDS`, `KB_INGEST_RECEIVER`,
  `KB_INGEST_HOST`, `KB_INGEST_PORT`, `KB_INGEST_SECRET`, `KB_MCP_TRANSPORT`,
  `KB_MCP_HOST` and `KB_MCP_PORT`.
- **Sources.** `[[source]]` entries replace `sources.toml` and the `KB_OBSIDIAN_*`
  variables: once the file declares a source, the ingest and re-analysis daemons ignore
  those and the process says so at start. See
  [Adding your own sources](#adding-your-own-sources) for the form.

  The MCP `sync_source` tool and `kb-mcp-sync --source NAME` run any pull source in the
  list. A push source or an unknown name is not configured. Without a `kb.toml` they
  read the same `sources.toml` and variables as the ingest daemon, which for `kb-mcp`
  means a `sources.toml` in its own working directory or the one `KB_SOURCES_CONFIG`
  names. The commands `kb-mcp-sync` and `kb sync` answer an unknown name with the
  enabled sources, for example
  `source not configured: 'ticket' (configured sources: tickets, orders)`.
- **Database.** `[database] schema` names the schema the engine keeps its tables in.
  `schema = "public"` is an install as it has always been: nothing about its connections,
  its migrations or its backups changes, and it is what an install with no `kb.toml`
  uses. Any other name (`kb` when the key is left out) puts every table in that schema, so
  the engine can share a database with another application without creating, reading or
  changing anything outside it. `[database] mode` says who installs what: `managed` lets
  the engine create a missing extension and its schema, and `integrated`, for a database
  someone else administers, creates only the schema and never an extension. A database
  the engine cannot start in (a missing extension it may not create, tables in `public`
  from an earlier install, a role that can reach another application's tables, a schema
  it may not create) is refused at start, before any migration runs, with a message that
  names the fix: the SQL to run or the setting to change. The role and schema to create,
  and what each refusal means, are in
  [`setup/recipes/shared-database.md`](setup/recipes/shared-database.md).
  `[database] migrate` says who applies the migrations: `auto`, the default, is every
  start, and `manual` is the operator, with `kb migrate`
  ([Migrations](#migrations)).

  The daemons connect with `[database] url`, and so do the one-shot commands
  (`kb-mcp-sync`, `kb-embed-backfill`, `kb-turns-rebuild`, `kb-prune-instances`,
  `kb-reset-entities`, `kb-denoise-instances`, `kb-consolidate`, `kb-entity-hygiene`):
  each takes the schema, the mode and the URL from the `kb.toml` that `KB_CONFIG` names.
  A `--database-url` flag, where a command has one, comes first; then `KB_DATABASE_URL`
  when it is set; then the variable `url` names. A command stops and names that variable
  when nothing gives it a URL. `kb-mcp` and the dashboard API follow the same order for
  the owner's database ([Migrations](#migrations), "Things to know").

  So an engine in a schema of its own needs `KB_CONFIG` in the environment of every
  process, a command run from a shell and `kb-mcp` launched by an MCP client included: one
  that has the URL and not `KB_CONFIG` runs as an install in `public`. Its first migrate
  then refuses to build a second set of tables beside the engine's and names the schema
  the engine lives in.
- **Secrets are always references.** The database URL and the receiver secret are written
  as `{ env = "KB_DATABASE_URL" }`: the name of a variable, never the value. A value
  written into the file is rejected, and no command prints one. A connector's own
  credential is an option its `Options` model types as `Secret`, written the same way;
  `check` rejects a value typed there, and `show` prints `<secret>` in its place. `show`
  echoes a source option only when the connector's `Options` model declares it and does
  not type it as a secret. The text of any other option is printed as `<hidden>`: every
  option of a connector that cannot be imported on this machine or declares no `Options`
  model, and any key the model does not declare. References, numbers and booleans are
  still shown there.
- **The HTTP API.** `[http] enabled = true` starts the read and search HTTP API as the
  `http` service of [`kb serve`](#kb-serve); `host` (default `127.0.0.1`), `port`
  (default 8050) and `secret` (a reference, as above) say where it listens and who may
  call it, and `pool_max` and `max_inflight` bound its connections and its requests in
  flight. It is `false` when a `kb.toml` leaves it out, no variable sets any of its
  keys, and a tenant's process never has it. Without a secret it starts only on a
  loopback name. `show` prints the `http.*` keys only once `enabled` is true. The routes,
  the two ways it authenticates and its limits are in
  [`setup/recipes/http-api.md`](setup/recipes/http-api.md).
- **Embedding.** `[embedding] enabled` takes the place of `KB_EMBED_ENABLED` when a
  `kb.toml` is named. If the variable is also set and disagrees, the file applies and the
  process says so at start. It is `false` when a `kb.toml` leaves it out: nothing is
  embedded until an embedder is configured, so write `enabled = true` once the inference
  routing names an embedder the install can reach (the local inference server as
  shipped, or an OpenAI-compatible endpoint: see the [embedder](#embedder) section).
  `false` means the install has no embedder at all: no vector for a note, an entity, a
  concept or a search query, no embedding provider asked anything, and search by words.
  An install with no `kb.toml` embeds unless `KB_EMBED_ENABLED` turns it off, as it
  always did.
- **LLM passes.** `[enrichment] llm_passes` is `false` when a `kb.toml` leaves it out:
  write `llm_passes = true` to run the passes, once the inference routing names what
  answers them (the `claude` command-line tool as shipped, the Anthropic API, or any
  OpenAI-compatible endpoint: see the [embedder](#embedder) section for the endpoint's
  block, which serves both). An install with no `kb.toml` has the passes on, as it always
  had. `[enrichment] llm_passes = false` keeps ingest, embedding and search and
  turns off every LLM pass. No enrichment file and no prompt is read; a `[files]
  enrichment` path is allowed and not read, and `check` says so in one line. The ingest
  daemon builds no completion client, the meaning judge included. The re-analysis,
  entity-resolution and consolidation daemons, which only make model calls, refuse to
  start in one line naming the setting, before anything is migrated, and
  [`kb serve`](#kb-serve) leaves them out. A set `[preferences]` value has nowhere to
  render, because no prompt is sent, and is refused at start like any preference with
  nowhere to render. `show` prints the key only when it is `false` (so a `kb.toml` that
  leaves it out shows `enrichment.llm_passes = false  [default]`), and no variable sets
  it: an install with no `kb.toml` always runs the passes.
  The switch is read by the services and `kb serve`; the checkout's one-shot
  `kb-consolidate` and `kb-denoise-instances` and the dashboard's curation box do not
  consult it. A checkout that starts its services with `kb-run` or `kb-dev` must leave
  the re-analysis, entity-resolution and consolidation services out itself while the
  switch is off: started there, each refuses and is started again.

Two commands read the config without opening a database connection. Run them from
`KB_Core/`:

```bash
uv run python -m kb_core.config check kb.toml   # validate; exit 1 on the first error
uv run python -m kb_core.config show kb.toml    # the resolved values and where each came from
```

`check` also imports each enabled source's connector and validates its options. `show`
imports the connector of each source that has options, to read which of them are
secrets, and is not stopped by one that fails to import. It prints one line per setting
with its origin (the file, a variable, or a default), for example:

```
source.obsidian.every = "tick"  [file:/Users/you/ego-OS/KB_Core/kb.toml]
```

Without a path, both commands describe what the current environment resolves to, which
is also how to see the config of an install that has no `kb.toml`. A process that reads
its config at start (the ingest daemon, the re-analysis daemon, `kb-mcp`) rejects a
malformed value there, naming the setting or the variable.

`inference.toml` and `enrichment.toml` are each looked up in this order: a path in
`[files]` (relative paths resolve beside `kb.toml`), the file's own variable
(`KB_INFERENCE_ROUTING`, `KB_ENRICHMENT_CONFIG`), the working directory, then the copy
shipped with the package. A process started outside `KB_Core/` therefore still finds the
shipped routing and passes. A file under `prompts/` or `schemas/` is read from beside the
`enrichment.toml` in use, and from the copy shipped with the package when it is not
there. So an install that supplies its own enrichment file may bring those two
directories whole, bring only the files it changes, or bring neither: the prompts the
engine reads from code (the meaning judge, the concept and area labellers) are found
either way.

Every model call in a process that reads a `kb.toml` is routed by the file
`[files] inference` names: the daemons, `kb-consolidate`, `kb-denoise-instances`,
`kb-embed-backfill` and the dashboard's curation box. Three readers that call no model do
not see `[files]` and still follow the variable or the working directory: the dashboard's
Claude credential banner and `kb-healthcheck` (both ask whether any task routes to
claude-cli), `kb-policy`, and the judges' shipped system prompts when a script reads one
without an engine. An install that relocates a file in `[files]` and wants those to agree
sets the file's variable to the same path.

## Migrations

The engine's tables are built and changed by migrations: SQL files shipped inside the
`ego-os-core` package (`kb_core/migrations/`), applied in name order, each recorded by
name in the engine's own `schema_migrations` table, in the schema the engine lives in.

**The policy.**

- **Forward only.** There are no down files and no command that undoes a migration.
  Rolling back to an earlier version means restoring a backup taken before the upgrade:
  `kb-backup run` writes one, `kb-backup restore` puts it back
  ([Health checks and backups](#health-checks-and-backups),
  [`ops/backup-restore.md`](ops/backup-restore.md)), and the engine that is started
  afterwards is the version that made the backup.
- **A version is the file's name without `.sql`** (`0001_init`), not its number. Two
  files may share a number, because both names are recorded. A file that has shipped is
  never renamed and never removed: every database that applied it has recorded that name.
- **A new migration takes the next free number.** It is applied once per database, in a
  transaction of its own together with the row that records it.
- **What an older engine does with a newer database.** This is what happens today, and no
  part of it is a compatibility promise. An engine that is older than the database it is
  pointed at does not know the newer versions in `schema_migrations`. It ignores them,
  finds nothing to apply and starts. Its queries may then fail against whatever a newer
  migration changed. `kb-backup restore` of a dump made by a newer engine fails its
  verification, which compares the newest recorded version with the newest one the code
  carries. Downgrade by restoring a backup, not by starting older code on a newer schema.

**`[database] migrate`: who applies them.** The key has two values.

- `migrate = "auto"`, the default and what an install with no `kb.toml` always does:
  every command in the first row of the table below applies whatever is pending as it
  starts, under a lock, so several starting at once apply each migration once. An upgrade
  needs no step of its own.
- `migrate = "manual"`: none of them applies anything. Each refuses to start on a schema
  that lacks a migration, with one line that names every missing version, and the
  operator applies them with `kb migrate`:

  ```text
  [ingestd] [database] migrate is "manual" and the engine's tables in schema "kb" lack 2 migrations: 0098_example_one, 0099_example_two; nothing was applied; run kb migrate
  ```

  A daemon prints the line under its own label and exits with status 1; `kb serve`
  prints it as `kb serve: ...`, exits 1 and starts no service; `kb sync` and the one-shot
  commands print it under their own name and exit 1; `kb-mcp` prints it on stderr only,
  never on the stream a client reads. A schema that is current starts as usual.

```bash
kb migrate --list     # the versions this database lacks, one per line, or "none pending"
kb migrate            # apply them; prints each version applied, or "nothing to apply"
```

`kb migrate` applies the pending migrations whatever the setting says, so under `auto`
it does what the next start would have done. `--list` applies nothing and exits 0
whether or not anything is pending. Exit status 1, with one `kb migrate: ...` line, is a
database that cannot be reached, one the engine must not install itself in, or a
migration that failed; 2 is a usage error (a config that cannot be read, a database URL
variable that is not set). No message shows the database URL. The command belongs to the
`ego-os` package ([`KB_SDK/`](../KB_SDK/README.md#the-kb-command)).

An upgrade under `manual` is therefore: stop the services, take a backup, install the new
version, `kb migrate --list`, `kb migrate`, start the services.

**What each command does under `migrate = "manual"`.**

| Under `manual` | Commands |
|---|---|
| Applies nothing, and refuses to start on a schema that lacks a migration. Under `auto` these are the commands that apply them. | `kb serve` and every service it starts; `kb sync` and `kb-mcp-sync`; `kb import`; `kb mcp` and `kb-mcp`; `kb-mcp-ingestd`, `kb-mcp-reanalyzed`, `kb-mcp-entity-resolved`, `kb-mcp-consolidated`; `kb-consolidate`, `kb-denoise-instances`, `kb-entity-hygiene`; `kb-dashboard-api`, for the owner's database |
| Refuses to run on a schema that lacks a migration. These never apply a migration under either setting, and under `auto` they run as they always did, with no check. | `kb-embed-backfill`, `kb-prune-instances`, `kb-reset-entities`, `kb-turns-rebuild`; `kb usage`, which only reads; `kb export`, which only reads, and which checks under `auto` too: it refuses there as well, since it reads every column the migrations made |
| Reports it: a problem that names the missing versions and `kb migrate`, beside whatever else it found. | `kb-healthcheck`; `kb doctor`, which only reads, and which reports it under `auto` too |
| Keeps working, so that a backup can be taken before the migrations are applied. | `kb migrate`, which applies them; `kb-backup run`; `kb-backup restore`, which applies the pending migrations to the database it restored, as part of the restore, whatever the setting; `kb-tenant` |
| Never opens the owner's database, so nothing changes. | `kb init`, `kb config`, `kb mcp --attach`, `kb-run` (the services it starts are in the first row), `kb-policy`, `kb-library`, `kb-agent`, `kb-agent-gateway` |

`kb-dashboard-api` makes the check once, as it starts: it does not start while the
owner's schema lacks a migration. `kb-agent-gateway` opens only tenants' databases.

**Things to know.**

- **A command knows the setting only when it reads the `kb.toml`.** The `kb` command
  reads `kb.toml` in its working directory; every other command reads the file only when
  `KB_CONFIG` names it ([Configuration](#configuration-kbtoml)). A daemon or a one-shot
  command started without `KB_CONFIG` is an install with no `kb.toml`, which is `auto`:
  it applies the pending migrations. No variable sets the key. So a team on `manual`
  sets `KB_CONFIG` for every process, which an engine in a schema of its own needs anyway.
- **With `KB_CONFIG` set, every command opens the database the file names.** `[database]
  url` names the variable that holds the URL: `KB_DATABASE_URL` unless the file says
  otherwise, and `KB_DATABASE_URL` is used whenever it is set. Every command in the table
  takes the URL from there, so the schema that is checked is the schema the services
  use, and a file written by `kb init --database-url-env ORCHARD_KB_DATABASE_URL` needs
  that one variable and nothing else. A command stops and names the variable when it is
  not set. `kb-mcp`, `kb-dashboard-api`, `kb-healthcheck` and `kb-backup` find the
  owner's database through the tenant registry, which follows the same rule; the
  registry builds an address on the local machine (`DB_HOST_PORT`, `KB_APP_USER`) only
  for an install with no `kb.toml`, or one whose `kb.toml` keeps the URL in
  `KB_DATABASE_URL`. `kb-dashboard-api` stops at start like the others, whatever
  `migrate` says, unless the registry has an enabled tenant: then it starts for the
  tenants and answers every owner request with the line that names the variable.
- **A missing extension is found by `kb migrate`, not by the refusal.** The check that
  refuses a stale schema creates nothing. With `mode = "managed"`, where the engine may
  create a missing extension, it is `kb migrate` that creates it, or says that it may not.
- **A new database is "stale" too.** Under `manual` the first start on an empty database
  is refused with every migration named; `kb migrate` builds the schema.
- **An application that opens the engine in Python decides for itself.** `Engine.open`
  never migrates under either setting, and `engine.migrate()` applies the pending
  migrations whenever the application calls it. The setting governs the commands above.
- **Tenant databases are not governed by it.** The owner's `kb.toml` describes the
  owner's install: a tenant's database is migrated when a service first opens it, and by
  `kb-tenant create`, whatever the setting says.

## Embedder

The `nodes.embedding` column is `vector(1024)`, the native width of
`qwen3-embedding:0.6b`, and every stored vector, index and query assumes it. A vector of
any other width is refused before it is stored.

`inference.toml` routes `[task.embed]` to `local` by default: the local server embeds,
and note text never leaves the machine for an embedding. It can instead route to
`openai-compatible`, a remote `/embeddings` endpoint, which sends every note's text,
every entity and concept description and every search query to that provider.

The same `[provider.openai-compatible]` block also serves completion tasks, through the
endpoint's `/chat/completions`: add `completion_model` and route the tasks there, and one
`url` and one key power the LLM passes and the embedder. A block that only completes
needs no `model` and no `dimensions`. The recipe has the whole file and what is sent:
[the same endpoint for the LLM passes](setup/recipes/remote-embedder.md#the-same-endpoint-for-the-llm-passes).

The embedder is chosen once per database. The database records the embedder that made
its vectors, and any other is refused: each process says so once, notes are still
ingested and enriched but get no vector, and search answers keyword-only. Changing the
embedder of a populated database is not supported: restore the previous setting or start
a new database. That covers another local model too (`OLLAMA_EMBED_MODEL`). A database
that was embedded before embedders were recorded is adopted by the local embedder on its
first embed after upgrading, and refuses a remote one.

With no flag or with `--enriched-only`, `kb-embed-backfill` only fills missing vectors and
never replaces one. After restoring a refused embedder, run
`kb-embed-backfill --enriched-only` once: it gives a vector to every note that finished
enrichment without one. That is the notes enriched while the embedder
was refused, and also every note enriched while the embedding switch was off
(`[embedding] enabled = false`, `KB_EMBED_ENABLED=0`): with the switch still off, the
whole enriched corpus, sent to the provider when the embedder is remote. With no flag the
command embeds every node that has no vector, which includes folders, entity nodes, the
notes of a source with `is_enrichable = false` and the memories an agent wrote through
`add_memory` that were stored before agent notes were queued and not edited since (one
written or edited now is embedded by the ingest daemon); those vectors change what search
compares a query with, and a remote embedder is sent their text. A note that already had a vector and was edited while the
embedder was refused keeps its previous vector until re-analysis next visits it: neither
form replaces it. `kb-embed-backfill --stale` is the recovery for that stale vector: it
walks every node that has a vector through the embedding enricher's own content-hash check,
embeds again only the ones made from older text (also those edited while the embedding
switch was off), and prints how many it checked and re-embedded. It uses the same embedder
and the same check against the embedder the database records as the other forms, replaces
no vector that is current, fills no missing one, and is refused together with
`--enriched-only`.

The provider block and its keys, what each refusal means, the `uncalibrated` confidence
level, outages and the MCP server's part are in
[`setup/recipes/remote-embedder.md`](setup/recipes/remote-embedder.md).

## Health checks and backups

- **`kb-healthcheck`** probes the database, the services and the enrichment queue,
  writes `healthcheck-status.json` and alerts on problems: a macOS notification, and,
  if you set `KB_PUSHOVER_TOKEN` and `KB_PUSHOVER_USER`, a Pushover message (the alert
  text goes to `api.pushover.net`). Run it on an interval (launchd does this after
  `kb-dev.sh install`; default every 15 minutes, `KB_HEALTHCHECK_INTERVAL`).
  To add your own checks, list Python files in `KB_HEALTHCHECK_EXTENSIONS`
  (colon-separated, absolute or relative to the checkout root), each defining
  `signals(problems, info)`; a problem it appends alerts like a built-in one.
  It looks for the engine's tables in the schema that the `kb.toml` named by `KB_CONFIG`
  gives (`public` when no file is named), and reports a database the engine would refuse
  to start in as a probe error. When that file says `[database] migrate = "manual"` and
  the schema lacks a migration, it reports a problem that names the missing versions and
  `kb migrate` ([Migrations](#migrations)); with no file named it looks for nothing of
  the kind.
  The local inference server is checked only when the routing sends a task to it. The
  shipped routing does (`embed` routes to `local`), so that install is checked as before.
  An install that routes every task elsewhere runs without the server, and the check
  reports it as `unused` instead of as down. A routing file that cannot be read leaves
  the server checked. When `embed` routes to a remote [embedder](#embedder), the check
  also asks that endpoint whether it answers: one `GET <url>/models` carrying the key,
  with no text in it. An endpoint that cannot be reached or that refuses the key (401 or
  403) is a problem; any other answer counts as reachable. For both, the routing file is
  the one the engine reads, so `[files] inference` in the `kb.toml` named by `KB_CONFIG`
  is honoured.
  [Bad replies from a model](#bad-replies-from-a-model) are reported in three tiers. The
  counts of the last 24 hours per call and route (`provider:model`) are information only
  (`bad_replies` in the status file). Two warnings notify once and stay while they are
  true: `bad_reply_notes`, the notes that ended enrichment with a pass that got no usable
  reply and has not run again since, and `bad_reply_subjects`, the names, pairs and
  entities of the per-tick calls that used up their tries and still wait for that call (an
  entity described by hand, a pair merged or blocked, a name blocked or promoted, or a
  subject that is gone, leaves the count), counted per call (never named).
  A route paused in the last hour for ten bad replies in a row is a problem that names the
  route, once however often it tripped. A tenant's counts are listed under its own entry
  in `tenants` and raise no warning or problem.
- **`/healthz`** on the dashboard API answers 200 when the database is reachable and the
  local inference server is healthy, and 503 otherwise. It applies the same rule: the
  local server is required only when the routing sends a task to it, and is reported as
  `"inference": "unused"` when none does. It never contacts a remote embedder. The route
  is unauthenticated, so anyone who can reach it could make the install spend a keyed
  request on the provider with every call; `kb-healthcheck` is the check that asks the
  endpoint.
- **`kb-backup run`** writes an `age`-encrypted `pg_dump` of each database. It needs
  `KB_BACKUP_AGE_RECIPIENT` (keep the private key off this machine) and keeps the
  newest 14 files in `KB_BACKUP_DIR`. Restore with
  `kb-backup restore <file> --into <app-role DSN> --identity <key file>`.
  `run` reads the schema from the same `kb.toml` and dumps an engine in a schema of its
  own as that schema alone, and `restore --schema <name>` refuses, before it writes
  anything, an archive that is not exactly that schema
  ([`ops/backup-restore.md`](ops/backup-restore.md)).
- **`kb export FILE`** is not a backup. It writes the memories, entities and links of one
  database in a portable file that `kb import` loads into an empty database, of this
  install or another, and it leaves out vectors, concepts, the owner's curation and the
  history of every pass. The file is in clear text, not encrypted. Use `kb-backup` to keep
  a copy you can restore as it was, and `kb export` to move the memories or to read them
  with another program
  ([`setup/recipes/portable-export.md`](setup/recipes/portable-export.md)).

Hosting other people on one machine (`kb-tenant`, `agent-gateway`, `KB_Agent`) exists in
the code but is not a supported, documented setup in this release.

## Tests and CI

`KB_Core` and `KB_MCP` share the test database `kb_mcp_test` (role `kb_test`), which
`db/init/02-roles.sh` creates the first time the Postgres volume initialises. The suites
`TRUNCATE` their tables, so never point `KB_TEST_DATABASE_URL` at a database you care
about. `KB_Retrieval` uses its own database, `kb_mcp_test_retrieval`, so concurrent
runs can't wipe each other's rows. Create it once, then install its extensions as the
bootstrap superuser (`vector` is not a trusted extension, so only a superuser can create
it; `ltree` and `pg_trgm` are trusted):

```bash
PGPASSWORD=kb_test createdb -h localhost -p 5433 -U kb_test kb_mcp_test_retrieval
(cd KB_Core && docker compose exec -T db psql -U kb -d kb_mcp_test_retrieval \
  -c "CREATE EXTENSION IF NOT EXISTS ltree; CREATE EXTENSION IF NOT EXISTS vector; CREATE EXTENSION IF NOT EXISTS pg_trgm;")
```

`.github/workflows/ci.yml` runs one `scripts/ci/<job>.sh` per job: `lint` (ruff),
`python` (the KB_Core, KB_Connectors, KB_Retrieval, KB_MCP, KB_Agent and KB_SDK suites
plus a structure-only check of the golden eval sets), `python-compat` (the same suites
in three passes: Python 3.11 with each package's dependencies at the lowest versions
their declared bounds resolve to, Python 3.12 at the locked versions, and Python 3.14 at
the newest versions the bounds allow), `typecheck` (mypy on the example host, the
guides' first example and the memory API's example in `KB_SDK/examples/typed_host`,
against the built wheels), `kb-inference`,
`evals-tests`, `frontend` and `gitleaks`. A commit is tested once: a push starts a run
on `main` only, and any other branch is tested by its pull request, so a branch with no
pull request has no result. Two jobs do not run on every update of a pull request, and
each shows as skipped where it did not run, which is not a pass. `python` waits until the
pull request is marked ready for review: open a pull request as a draft while it is still
changing, and mark it ready when the suites pass locally. `python-compat`, whose three
passes take most of an hour, runs for no pull request: it runs on every push to `main`
and when the workflow is started by hand, so run it locally, or start it with
`gh workflow run CI --ref <branch>`, before merging a change to dependencies, to the
Python range, or to code that only the oldest or newest versions exercise. Run a job locally the same
way, for example `KB_TEST_DATABASE_URL=<a disposable test DB> scripts/ci/python.sh`; it
creates that database and a second `_b` one for the tenant-isolation tests. Run by hand,
those tests skip themselves when `KB_TEST_DATABASE_URL_B` is unreachable, so a local pass
is not the full CI run.

The tests of an engine in a schema of its own, sharing a database with another
application (`KB_Core/tests/test_schema_*.py` and `test_shared_database*.py`), build their
own databases and roles on the test server and drop them afterwards. They need a test
role that may create roles and databases, a superuser where the engine itself has to
create `vector`, and `pg_dump` and `pg_restore` on the `PATH` (or in `KB_PG_BIN`). CI has
all of that. With a default local test role they skip, each with its reason, so here too
a local pass is not the full CI run.

The KB_SDK suite (the `kb` command) shares no database with the others. Each of its
tests that needs one creates a database of its own on the test server, named
`kb_sdk_test_*`, and drops it, so the role in `KB_TEST_DATABASE_URL` must be allowed to
create databases and the `vector` extension (CI's role is a superuser). With a role that
may not, those tests skip. Its tests marked `install` build a wheel of each package and
install them into new virtualenvs, install `ego-os` from a git URL and `uv add` it to a
project; they need `uv`, `git` and the package index or uv's cache, and install the
third-party versions `KB_SDK/uv.lock` names. The `python` job runs them.
Locally, leave them out with `(cd KB_SDK && uv run pytest -m "not install")`.
That command sets no `KB_TEST_DATABASE_URL`, and the suite does not refuse without it: it
uses the default address, the docker-compose test database on port 5433 as `kb_test`, and
creates and drops its `kb_sdk_test_*` databases on whatever server answers there,
whichever tests the run selects. With that role its database tests skip, because
`kb_test` may create a database but not `vector`. On any other server, or to run those
tests, set the variable to a role that may create both
([`KB_SDK/README.md`](../KB_SDK/README.md#tests)).

pytest reads only `KB_TEST_DATABASE_URL` (and `_B`); it ignores `KB_TEST_PASSWORD`. If you
changed the test password or the Postgres port, set the URL explicitly. `02-roles.sh` creates
`kb_mcp_test_b` only on a fresh volume; on an existing install create it once as the bootstrap
superuser:

```bash
(cd KB_Core && docker compose exec -T db psql -U kb -d postgres \
  -c "CREATE DATABASE kb_mcp_test_b OWNER kb_test;")
(cd KB_Core && docker compose exec -T db psql -U kb -d kb_mcp_test_b \
  -c "CREATE EXTENSION IF NOT EXISTS ltree; CREATE EXTENSION IF NOT EXISTS vector; CREATE EXTENSION IF NOT EXISTS pg_trgm;")
```
