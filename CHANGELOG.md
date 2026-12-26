# Changelog

**Versions.** ego-OS follows semantic versioning. While the version is 0.x, a release
that breaks compatibility or adds a feature raises the minor number (0.1.0 to 0.2.0), and
a release that only fixes raises the patch number (0.1.0 to 0.1.1). From 1.0 on the three
numbers have their usual meaning: major for a breaking change, minor for a feature, patch
for a fix.

**What a breaking change is.** Two kinds of change are breaking. The first is an
incompatible change to anything listed as public under "Public API and stability" in
[`KB_SDK/README.md`](KB_SDK/README.md#public-api-and-stability). The second is any change
that refuses an install that used to resolve: a higher Python floor, a dependency's lower
bound raised past a release that used to install, or a new or lower upper bound on a
dependency. What that section lists as not public can change in any release, and the
change still gets an entry here.

**One version for five wheels.** `ego-os`, `ego-os-core`, `ego-os-retrieval`, `ego-os-mcp`
and `ego-os-connectors` are built from one commit at one version. Each requires the
siblings it needs at exactly that version, an extra's requirements included, so they are
installed and upgraded as a set: four of them in an install of `ego-os` without extras,
all five with its `server` extra, which brings `ego-os-mcp`. An installer given wheels of
two versions refuses them.

**Python and dependency ranges.** The declared Python floor is the lowest version CI
runs, and the classifiers list every version CI runs. One CI pass installs each package,
on the lowest supported Python, with the dependencies that package names at the lowest
releases its declared bounds resolve to together. That is the lowest release a bound
admits, except where another requirement of the same install needs a newer one: then the
newer release is what runs, and the pass prints every version it installed. Each upper
bound excludes a major release that no pass has run. A lower bound is raised only when
that pass shows that the declared one fails. Widening a range after a green run is
not a breaking change. Raising a lower bound past a release that used to install, or
tightening an upper bound, is one, and it always gets an upgrade note.

**The changelog.** Every change a user can see is written under "Unreleased" in the
change that makes it, and a change to anything listed as public is named in the
"Public API and stability" subsection there. A release moves that text under a heading of
the form `## vX.Y.Z — YYYY-MM-DD`. A release that holds a breaking change carries a
subsection `### Upgrading from vA.B.C` that says what to do. The change that cuts a
release also replaces the baseline of the contract test, the literals `BASELINE_SURFACE`,
`BASELINE_COMMAND`, `BASELINE_MCP_TOOLS` and `BASELINE_LOG_VARIABLES` in
`KB_SDK/tests/test_public_surface.py`, with the surface it releases.

## Unreleased

### Upgrading from v0.1.0

This is every change found that can stop a v0.1.0 install from installing or starting, or
make it behave differently, each with what to do. It covers what an audit found, and no
more: the audit read the entries under "Other changes" below and compared the tree v0.1.0
was published from with this one, in the dependencies each package declares, the commands
the packages install, the modules that moved, the names of the MCP tools and the
migrations. "Other changes" stays the full record. v0.1.0 named no public API, so a
program that imports from `kb_core` anything this list does not mention should read that
record too. No command and no MCP tool was removed or renamed. Some commands now need an
extra to run, and the MCP server with its `kb-mcp` command comes with `ego-os` only when
`ego-os` is installed with the `server` extra: the first note below says which.

**Installing**

- **An install without extras is headless; the extras `graph` and `server` add the
  rest.** `ego-os-core` no longer requires igraph, leidenalg, FastAPI, Starlette or
  uvicorn, and `ego-os` no longer requires `ego-os-mcp` or the `mcp` library. Write the
  extras you need into the requirement you already install from, after the name in a git
  URL requirement or after the file name of the `ego-os` wheel, as `KB_SDK/README.md`
  shows under "Installing"; never ask a package index for one of these packages by name.
  Install `ego-os` as `ego-os[server]` for `kb serve` with its `mcp` service or the push
  receiver, `kb mcp`, `kb mcp --attach`, `kb-mcp`, the push receiver of `kb-mcp-ingestd`,
  `kb-dashboard-api` and `kb-agent-gateway`, and as `ego-os[graph]` for consolidation
  (`kb-consolidate`, `kb-mcp-consolidated` and the `consolidate` service of `kb serve`).
  `ego-os[graph,server]` holds what an install held before. Without its extra a command
  exits with status 1 and one line that names it; it never runs with the part left out.
  An install that is configured by the environment alone, with no `kb.toml`, has the
  push receiver on unless `KB_INGEST_RECEIVER=0`, as before. So `kb-mcp-ingestd` and the
  `ingest` service of `kb serve` need `server` there by default: install the extra, or
  set `KB_INGEST_RECEIVER=0` to run them without the receiver.
  A checkout needs nothing: `uv sync` installs both extras in each package's
  environment. igraph and leidenalg are GPL-licensed, so they are now installed only
  where `graph` is asked for; an install without extras holds no GPL-licensed package
  (the root README lists each extra's licenses under "License").
- **html2text is no longer installed.** `ego-os-core` required html2text
  (GPL-3.0-or-later) although nothing in the five packages imports it, so it is gone
  from every install. A program of yours that imports `html2text` and relied on the
  engine to bring it must now require it itself.
- **The built-in connectors moved to a distribution of their own.** Importing
  `kb_core.adapters.obsidian`, `kb_core.adapters.vault` or `kb_core.adapters.git` now
  raises `ImportError`. Import `kb_connectors.obsidian`, `kb_connectors.vault` and
  `kb_connectors.git`, from the new distribution `ego-os-connectors`. The modules
  `kb_core.adapters.base`, `kb_core.adapters.identity` and `kb_core.adapters.webhook`
  still import, with a `DeprecationWarning`, for one release: change those imports to
  `kb_core.connectors`.
- **`ego-os-mcp` and `ego-os-agent` require `ego-os-connectors`.** After updating a
  checkout, run `uv sync` in `KB_Core` and in `KB_MCP` and reinstall `kb-agent`. An
  environment that is not synced again refuses a source that needs the package with
  `ego-os-connectors is not installed`.
- **The packages require each other at exactly one version.** `ego-os-retrieval`,
  `ego-os-mcp`, `ego-os-connectors` and the new `ego-os` name each sibling they need as
  `<name>==<version>`. Upgrade them together, never one alone. A checkout, and an install
  with uv from a git URL, take the siblings from one commit as before and need nothing
  more. From wheels, build the five with one command and install the files of one build
  in one command, as `KB_SDK/README.md` shows under "From wheels".
- **pydantic 2.10.4 or newer is required** by `ego-os-core` and `ego-os-connectors`.
  v0.1.0 did not name pydantic. An environment that holds an older one, pydantic 1
  included, has to move to 2.10.4 or newer.
- **psycopg 3.2.1 or newer is required.** In `ego-os-core`, `psycopg[binary]>=3.1` became
  `psycopg[binary]>=3.2.1`: the consolidation and re-analysis daemons wait with a call
  that psycopg 3.2 added, and they fail on 3.1. Upgrade psycopg.
- **leidenalg 0.12 or newer is required** by the `graph` extra. In `ego-os-core`,
  `leidenalg>=0.10` became `leidenalg>=0.12`, the first release that reproduces the concept partitions the tests
  hold. leidenalg 0.12 requires igraph 1.0 or newer, so an environment held on igraph
  0.11 no longer resolves although `igraph>=0.11` itself is unchanged. Upgrade both.
- **The third-party dependencies have an upper bound.** In v0.1.0 only `mcp` had one.
  `ego-os-core` now limits anthropic and pydantic below 3, psycopg and psycopg-pool below
  4 and python-frontmatter below 2. Its `graph` extra limits igraph below 2 and leidenalg
  below 1, and its `server` extra limits FastAPI and uvicorn below 1 and names Starlette,
  which used to arrive with FastAPI, as `starlette>=0.36.3,<2`. `ego-os-connectors` limits
  python-frontmatter and pydantic the same way, `ego-os-mcp` limits anyio below 5, pyjwt
  and pydantic-settings below 3 and uvicorn below 1, and `ego-os` limits anyio below 5,
  httpx below 1 and psycopg below 4. Each cap is the first major release that no CI pass
  has run. Two dependencies stay open: `pyjwt` in `ego-os-core` on its own, and
  `cryptography` in `ego-os-mcp`, whose releases 50 and 51 both have a pass. The newest
  releases a pass ran on 2026-12-19, anthropic 2.23.0, FastAPI 0.168.3 and Starlette
  1.11.2 among them, are all inside the caps, so there is nothing to do unless an
  environment pins Starlette below 0.36.3 or already holds a newer major of one of these
  packages.

**Model calls an install did not make before**

- **A note an agent writes is enriched like any other note.** An install that ran without
  models through its sources' settings alone (`is_enrichable = false` or
  `enrich = false`) must add two settings before updating: `KB_ENRICHMENT_CONFIG` naming
  an enrichment file with no pass together with `KB_EMBED_ENABLED=0`, or in a `kb.toml`
  `[enrichment] llm_passes = false` with `[embedding] enabled = false`. Without them a
  note written through `add_memory`, `update_memory` or the dashboard is sent to the
  configured passes and embedder. See `docs/operations.md`, "Running without models".
- **A process started outside `KB_Core/` finds the shipped passes.** With no
  `enrichment.toml` or `inference.toml` in its working directory it now reads the shipped
  ones, where it used to run with no prompt and no pass. To keep such a process without
  LLM passes, name an enrichment file with no pass in `KB_ENRICHMENT_CONFIG`, or set
  `[enrichment] llm_passes = false` in a `kb.toml`.

**Settings and files that are now refused**

- **A malformed variable or `sources.toml` stops a process at start.** The ingest daemon,
  the re-analysis daemon, `kb-mcp` and `kb-mcp-sync` used to meet it at first use, and
  `kb-mcp` used to ignore a `sources.toml` it could see. A `sources.toml` that exists and
  cannot be read is reported as a config error that names the file. Run
  `python -m kb_core.config check` in each service's environment before restarting, and
  correct what it names; it also refuses a vault layer with no usable character.
- **Five source names belong to the engine**: `enrichment`, `promotion`, `agent`, `tree`
  and `entity`. A source with one of those names is refused. Give it another name.
- **`sync_source` and `kb-mcp-sync` follow a `sources.toml` they can see**, in the working
  directory or named by `KB_SOURCES_CONFIG`. `[obsidian] enabled = false` makes the source
  not configured, the file's `layer` and `stamp` beat the variables,
  `is_enrichable = false` leaves synced notes unqueued, and `kb-mcp-sync --vault` is
  refused when the config declares its own sources. One connector that cannot be imported
  stops a sync of every source. Check that the file these two read says what the ingest
  daemon's does.
- **`kb-mcp` reads `inference.toml` at start.** An invalid routing file stops it before it
  connects to the database, as it stops the daemons, and `kb-svc.sh` resolves a relative
  `KB_INFERENCE_ROUTING` against `KB_Core` for every service. Correct the file or the path
  before restarting.
- **A reply shape of your own is checked when the passes load.** An enrichment file whose
  `schema_file` uses a JSON Schema keyword the engine cannot check (such as `anyOf`,
  `oneOf`, `allOf`, `not`, `$ref` or `patternProperties`), a `type` that is not a JSON
  type, or a type that contradicts what the engine reads for the pass's target is refused
  with the pass, the file and the place named. Write the shape with `type`, `properties`,
  `items` and `required`. Replies are held to the shape too: a gate reply needs both
  `noise` and `stale` as true or false, and a pass with a shape and the `tags` target
  takes its tags from a JSON list only, so a prompt of your own has to ask for that.
- **A vector of the wrong width from the local inference server is refused** and the note
  is skipped, where each note used to be marked failed. This happens when
  `OLLAMA_EMBED_DIMENSIONS` is set to a width other than 1024. Correct the server, then
  run `kb-embed-backfill --enriched-only`.
- **`kb-embed-backfill` stops on a database whose migrations are behind.** Start a service
  first, then run it.
- **`kb-run` started outside a checkout exits with status 2** and names `kb serve`. Run it
  from the checkout, or run `kb serve` from an installed engine.

**The database**

- **The migrations after `0053` apply at the first start of a process that migrates.**
  One of them changes rows: `0064_revive_gated_agent_notes.sql` brings back the notes an
  agent wrote that the triage gate retired. If you retired agent notes yourself through
  the dashboard API, run the two queries in `docs/operations.md`, "Agent notes an earlier
  version retired", before updating. Once the services run on this version,
  `kb-embed-backfill --queue-agent-notes` queues the agent notes stored earlier so that
  they are embedded and analysed like new ones. That step is optional, and each note it
  queues costs the model calls of the configured passes.
- **Each database records the embedder that made its vectors.** An existing install
  prints one adoption line on its first embed and carries on with the local embedder. A
  remote embedder is refused on a database populated before this release: it is for a
  new database.
- **Every command pointed at a `kb.toml` opens the database that file names.** v0.1.0
  had no `kb.toml`, so this reaches an install only if it took one up from a commit after
  v0.1.0, set `KB_CONFIG`, and wrote `[database] url = { env = "..." }` with a variable
  other than `KB_DATABASE_URL`. There, with `KB_DATABASE_URL` not set, the one-shot
  commands used to stop for want of it, and `kb-mcp`, the dashboard API, `kb-healthcheck`
  and `kb-backup` used to look for the owner's database at `localhost` on `DB_HOST_PORT`.
  All of them now use the URL in the variable the file names, and stop naming that
  variable when it is not set. Nothing changes while `KB_DATABASE_URL` is set, which is
  still used first, or for an install with no `kb.toml`. If such an install relied on
  the address built from `DB_HOST_PORT` and `KB_APP_USER`, set the variable its
  `kb.toml` names, or remove `url` from the file.
- **Every model and embedding call is counted, with one more write.** Migration
  `0065_llm_usage` adds a table, `llm_usage`, and each reply a provider sends is counted
  in it with one upsert on the engine's own connection pool: calls and tokens per UTC
  day, provider, task and model. An install that sets nothing notices nothing else: no
  call is refused, delayed or paused, the `claude -p` command line is the one it was, and
  a count that cannot be written is logged and dropped, never an error of the call.
  `kb usage` prints the table, and `daily_tokens` in the routing file sets a ceiling;
  `docs/operations.md`, "LLM spend", has both.
- **When two pauses of one provider overlap, the reason shown is the one of the pause
  that ends later.** It used to be the one written last, so a sign-in outage of a few
  minutes recorded during a week's quota pause replaced the reason `kb-healthcheck` and
  `/api/ingest/status` show. How long a provider stays paused did not change. There is
  nothing to do.
- **No concept is stored under the name "unlabeled cluster" any more.** One that an
  earlier version stored is retired by the first consolidation pass that still cannot
  label it, and its notes stay in no concept until a pass can. There is nothing to do; a
  client that looked a concept up by that name finds none.

**A `kb.toml` and its LLM passes**

- **A `kb.toml` runs the LLM passes only when it says so.** `[enrichment] llm_passes` is
  `false` when a `kb.toml` leaves the key out; it was `true`. v0.1.0 had no `kb.toml`, so
  this reaches an install only if it took one up from a commit after v0.1.0. A `kb.toml`
  that left the key out and relied on the passes adds two lines to keep them:

  ```toml
  [enrichment]
  llm_passes = true
  ```

  Without them the notes are still ingested, embedded and searched, and no LLM pass runs:
  `kb serve` starts `ingest` and `mcp` only, the re-analysis, entity-resolution and
  consolidation daemons refuse to start and name the setting, and `kb config show` prints
  `enrichment.llm_passes = false  [default]`. A `kb.toml` that sets a `[preferences]`
  value needs the two lines too: a preference steers an LLM pass, so without them the
  file is refused at start, with `has nowhere to render: [enrichment] llm_passes = false
  sends no prompt`. A program that builds its `EngineConfig` in Python passes
  `enrichment=Enrichment(llm_passes=True)` for the same reason. An install with no
  `kb.toml` is unchanged: its passes run as before, and so do a tenant's.
- **`kb serve` warns when its `claude` command is not signed in.** v0.1.0 had no `kb
  serve`, so this reaches an install only if it took the command up from a commit after
  v0.1.0. A host whose `kb.toml` has the passes on and whose routing sends a completion
  task to `claude-cli`, as the shipped routing does, now gets one line on standard error
  at each start in two cases. While the command is missing, cannot be read or is signed
  out, the line is `kb serve: warning: the claude-cli inference provider is not ready
  (...)`. While the command is signed in and gives an end of its sign-in within seven
  days, the passes run and the line is `kb serve: warning: the claude-cli inference
  provider is signed in, with an end in sight (...)`. Nothing is refused and no exit
  status changed. A wrapper that treats any line on standard error as a failure has to
  allow both, or remove their cause: sign in with `claude auth login`, set
  `CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token`, or route the tasks to another
  provider.
- **The dashboard's sign-in banner and `kb-healthcheck` read `claude auth status`**, and
  no longer Claude Code's login file. The countdown needs a `claude` that reports
  `loginExpiresAt`; Claude Code's CLI reference dates the field to version 2.1.318. With
  an older `claude` the banner and the healthcheck still say when the command is signed
  out, and they say nothing before the sign-in ends: update Claude Code to keep the
  seven-day and two-day notices. The banner no longer shows the account's address. In
  the last day before the end the command gives, the banner is a warning and no longer
  critical, and `kb-healthcheck` notifies once where it notified on every run. An install
  that relies on those notices should check, once, that `claude auth status` prints a
  `loginExpiresAt` several weeks ahead on its machine. If the date it prints is always
  hours ahead, the seven-day and two-day notices do not fire on this version, and the
  warning stands for as long as the command is signed in: the banner stays up,
  `kb-healthcheck` keeps a `claude_auth_expiring` warning (its verdict stays `warnings`,
  and it notifies once), and `kb serve` prints its line about an end in sight at every
  start. Nothing fails in that state. Do not upgrade such a machine if it relies on the
  banner being absent while the sign-in is healthy.

**The embedding switch**

- **A `kb.toml` embeds only when it says so.** `[embedding] enabled` is `false` when a
  `kb.toml` leaves the key out; it was `true`. v0.1.0 had no `kb.toml`, so this reaches
  an install only if it took one up from a commit after v0.1.0. A `kb.toml`, or an
  `EngineConfig` built in Python, that leaves `[embedding]` out now embeds nothing: notes
  are ingested and found by words, and no vector is made. To keep embedding, add two
  lines (in Python, `embedding=Embedding(enabled=True)`):

  ```toml
  [embedding]
  enabled = true
  ```

  `kb config show` prints `embedding.enabled = false  [default]` for a file that leaves
  the key out. Notes that were stored while the switch was off get their vectors from
  `kb-embed-backfill --enriched-only` once it is on.
- **Embedding off now means no embedder at all.** `enabled = false` used to stop note
  vectors only: entities, concepts and search queries were still embedded. Now it stops
  those too: no vector is made for a note, an entity, a concept or a search query, no
  embedding provider is asked anything, and the key variable of a remote embedder is not
  asked for. An install that has the switch off and relied on entity or concept vectors,
  or on search by meaning over vectors it had filled another way, turns the switch on.
- **An install with no `kb.toml` is unchanged** unless it sets `KB_EMBED_ENABLED` off:
  it embeds as before, and so does a tenant's engine, which follows that variable. For
  one that does set `KB_EMBED_ENABLED=0`, the note above applies: off now also stops
  entity, concept and query vectors.

**A program that imports the engine**

- **The engine's lines are log records, and a program that only imports the engine no
  longer gets them on its stdout.** The engine used to print: status lines and some
  warnings on stdout, notices and refusals on stderr, in whatever process imported it.
  It now logs them, each under a logger named after its module, below the root `kb_core`.
  A program that configures no logging gets records at WARNING and above on stderr,
  through Python's last-resort handler, and no longer sees the notices at INFO (which
  policy file is in use, which preferences are set, an embedding identity recorded).
  Warnings that were printed on stdout arrive on stderr. To see everything again, give
  the root a handler:

  ```python
  import logging

  logging.getLogger("kb_core").addHandler(logging.StreamHandler())
  logging.getLogger("kb_core").setLevel(logging.INFO)
  ```

  A program that read the engine's lines from its own stdout reads log records instead.
  [`docs/setup/recipes/logging.md`](docs/setup/recipes/logging.md) has the rest.
- **The installed commands write what they wrote**, on the same stream and in the same
  order, when neither `KB_LOG_FORMAT` nor `KB_LOG_LEVEL` is set. One thing differs: each
  of these lines is flushed as it is written. A daemon whose stdout is a file used to
  hold some status lines of the ingest daemon in a buffer, and they now reach the file
  when they happen.
- **Five loggers have new names.** A logging configuration that names one of them (a
  level, a filter, a handler) names the new one: `kb-core.cf-access` is now
  `kb_core.cf_access`, `kb-ingest-receiver` is `kb_core.ingest.receiver`, `kb-gateway` is
  `kb_core.gateway.app`, `kb-dashboard` is `dashboard.api.app` and `kb-mcp.auth` is
  `kb_mcp.auth`. The lines `kb-agent-gateway` writes still say `kb-gateway`.

**A config written for this version, read by an older engine**

- **A `kb.toml` with an `[http]` table is refused by an engine that does not know the
  table**, by `kb config check` and by every process that reads the file: an unknown key
  is an error there, as it is here. So add the table only once every process that reads
  that `kb.toml` runs this version, and take it out before going back to an older one.
  A `kb.toml` without the table means what it meant, and with no `kb.toml` nothing
  changes: the HTTP API is off unless the file says `[http] enabled = true`.

### Release readiness

Wheels for pip and Poetry: one command builds a wheel of each of the five packages into a
directory outside the checkout, `uv run --project KB_SDK --locked python
KB_SDK/scripts/build_wheels.py --out-dir DIRECTORY`, run from the repository root. It
refuses a tree whose five versions or sibling pins disagree (`--check` does only that), an
output directory inside the repository and one that already holds a wheel, and it checks
the five wheels it made. The files install together with `uv pip install`,
`python -m pip install` or `poetry add`, each given the files by name (all five with the
extras written after the file name of `ego-os`, or the four of the headless engine); a
wheel of another version among them is refused. `KB_SDK/README.md`, "From wheels", has the commands and
says why the files are named and the packages are not. From a git URL pip still cannot
resolve the sibling packages; from the wheel files it can. The pins compare version
numbers only, and every commit since v0.1.0 still says 0.1.0, so two sets built from
different commits are not told apart until the version moves. Nothing is published to a
package index.

Type information: every package ships a `py.typed` marker, so a host's type checker reads
the engine's annotations from the installed wheels, where it used to treat every engine
value as `Any`. A checker now also rejects a name that `ego_os` does not export.
`KB_SDK/examples/typed_host/host.py` is a host written for `mypy --strict`, and a new CI
job (`scripts/ci/typecheck.sh`) builds the wheels, installs them into a new environment
and checks the host against that environment. The Python example that `KB_SDK/README.md`
and the quickstart show first is checked there too, as
`KB_SDK/examples/typed_host/first_sync.py`. Both guides now write it the way a checker
accepts, with `source=(...)` where they had `sources=[...]`, and it no longer prints a
field of the result of `engine.sync`, which is not public.

Tested ranges: a new CI job (`scripts/ci/python-compat.sh`) runs every package's suite in
three passes: Python 3.11 with each package's own dependencies at the lowest versions
their declared bounds resolve to, Python 3.12 at the locked versions, and Python 3.14 at
the newest versions the bounds allow. For three bounds the lowest version that resolves
is above the bound, because another requirement needs more: `igraph>=0.11` in
`ego-os-core` runs as igraph 1.0.0 (leidenalg 0.12 requires it), `uvicorn>=0.23` in
`ego-os-mcp` as uvicorn 0.31.1 and `httpx>=0.27` in `ego-os` as httpx 0.27.1. So no pass
runs igraph 0.11, uvicorn 0.23 to 0.31.0 or httpx 0.27.0, and those three bounds are left
as they were. The existing job keeps running Python 3.13 at the locked versions. Every
package names Python 3.11, 3.12, 3.13 and 3.14 in its classifiers, and the Python floor
stays 3.11 with no upper limit. Two lower bounds were raised in `ego-os-core`, and upper
bounds were added in `ego-os-core`, `ego-os-connectors`, `ego-os-mcp` and `ego-os`, each
listed under "Upgrading from v0.1.0" above.

Versioning: the top of this file now states the versioning policy, and this section
opens with the upgrade notes from v0.1.0. A test holds the headings of this file to the
form the policy gives: "Unreleased" first, then one dated heading per release, newest
first.

### Public API and stability

`KB_SDK/README.md` has a new section, "Public API and stability", that says what a host
can build on. Public: the 21 names `ego_os` exports and `ego_os.__version__`, with the
config models among them as the schema of `kb.toml`; of `ego_os.Engine`, opening one, the
methods `migrate`, `sync`, `push` and `close`, and use as a context manager; the
subcommands, options and exit statuses of the kb command; and the names of the 32 MCP
tools. Not public yet: `engine.kb` and `KnowledgeBase`, for which a facade for reading and
writing memories is planned; every other member of `ego_os.Engine`; everything in
`kb_core`, `kb_mcp`, `kb_retrieval` and `kb_connectors` that `ego_os` does not export; and
the parameters and result shapes of the MCP tools. Nothing in the code changed. From here
on, a change to anything that section lists as public is named in this subsection of the
changelog in the same change, and a test (`KB_SDK/tests/test_public_surface.py`) fails
when the code, the section or the changelog moves without the other two. The test covers
the exported names with their signatures and config fields, the members of `Engine`, the
subcommands, arguments and options of the kb command, and the names of the MCP tools: a
tool that is added, removed or renamed is named here like any other change. It does not
cover the exit statuses of the kb command. The tests of each command assert those, and a
change to one is written here by hand.

The extras of `ego-os` are public: `graph` and `server`, the names a host writes in its
requirement. `KB_SDK/README.md` lists them under "Public API and stability" and a test
holds that list equal to what the package declares. With them comes one change to the
exit statuses of the kb command, written here by hand as that section asks: `kb mcp`,
`kb mcp --attach` and `kb serve` exit with status 1 and one line on stderr when the
install lacks the extra they need. `kb mcp` and `kb mcp --attach` need `server`.
`kb serve` needs `server` for its `mcp` service and for `ingest` with the push receiver
enabled, and `graph` for `consolidate`, so plain `kb serve` needs both; this is the
first of its start-up checks, and it never starts with a service left out. No name, signature, option
or MCP tool name changed.

`Database` has a new field, `migrate`, which is the `kb.toml` key `[database] migrate`:
`"auto"` (the default) or `"manual"`. The default is what every install did before the
key existed, so no existing config or program changes its meaning. `kb migrate` is a new
subcommand: `kb migrate [--config PATH] [--list]`. Its exit statuses, written here by
hand: 0 when it applied the pending migrations or, with `--list`, listed them, whether or
not there were any; 1, with one `kb migrate: ...` line on stderr, for a database that
cannot be reached, one the engine must not install itself in, or a migration that failed;
2 for a usage error, which includes a config that cannot be read and a database URL
variable that is not set. Two existing exit statuses gain a cause, under `migrate =
"manual"` only: `kb serve` and `kb sync` exit with status 1 and one line on stderr when
the schema lacks a migration, and `kb mcp` likewise, with nothing on stdout. "Other
changes" has the entry.

`Enrichment` has a new default: its one field, `llm_passes`, which is the `kb.toml` key
`[enrichment] llm_passes`, is `False` where it was `True`. A config that does not mention
the key, in a file or built in Python, now runs no LLM pass, and one that sets a
`Preferences` value without it is refused when the engine opens. Write
`[enrichment] llm_passes = true`, or `Enrichment(llm_passes=True)`, to run the passes. A
config that writes the key either way means what it meant. No name, signature, option or
MCP tool name changed, and an install that has no `kb.toml` keeps its passes on: that
default is not a field of the model. "Upgrading from v0.1.0" says what to do, and "Other
changes" has the entry.

`Embedding` has a new default and a wider meaning. Its one field, `enabled`, which is the
`kb.toml` key `[embedding] enabled`, is `False` where it was `True`: a config that does
not mention the key, in a file or built in Python, now embeds nothing. And `False` now
means the install has no embedder at all, where it used to stop note vectors only: no
vector is made for a note, an entity, a concept or a search query, and no embedding
provider is asked anything. Write `[embedding] enabled = true`, or
`Embedding(enabled=True)`, to embed. A config that writes `true` means what it meant. No
name, signature, option or MCP tool name changed, and an install that has no `kb.toml`
keeps embedding on unless `KB_EMBED_ENABLED` turns it off: that default is not a field of
the model. "Upgrading from v0.1.0" says what to do, and "Other changes" has the entries.

`kb init` is a new subcommand: `kb init [--config PATH] [--force] [--database-url-env
NAME] [--llm {openai-compatible,anthropic,claude-code,none}] [--embed
{openai-compatible,none}] [--url URL] [--key-env NAME] [--llm-model MODEL] [--embed-model
MODEL] [--embed-dimensions N]`. `--llm` takes `openai-compatible`, `anthropic`,
`claude-code` or `none`, and `--embed` takes `openai-compatible` or `none`; each is
`none` when it is not given. Its
exit statuses, written here by hand: 0 when it wrote the files, which with `--llm
claude-code` includes the run that finds the `claude` command missing or signed out and
writes them with the LLM passes off; 1, with one `kb init:
...` line on stderr and nothing written, when it refuses (a `kb.toml` or an
`inference.toml` that already exists and no `--force`, an `--embed-dimensions` other than
1024, an embedding endpoint that rejects a one-text embed or answers with a vector of
another width, a rendered file that does not validate); 2 for a usage error, which
includes a value that is not the name of a variable given to `--database-url-env` or
`--key-env`, an option that belongs to a choice that was not made, and, without a
terminal, a missing answer the files need (`--url`, `--llm-model`, `--embed-model`). No
existing subcommand, option or exit status changed. "Other changes" has the entry.

`kb init` takes two more options: `kb init [--notes PATH] [--port N]`. `--notes` adds a
source over a folder of Markdown notes and an `[mcp]` table to the `kb.toml`, and
`--port`, 1 to 65535 and 3000 when it is not given, is that table's port. Their exit
statuses, written here by hand: 1, with one line and nothing written, for a `--notes`
that is not a directory or cannot be listed; 2 for `--port` without `--notes`, a `--port` out of range and an
empty `--notes`. Without `--notes` the command writes and prints what it did. "Other
changes" has the entry.

`kb init --embed` takes a third choice, `ollama`: the choices are now
`{openai-compatible,ollama,none}`, and `none` is still what an unanswered one means. Its
exit statuses, written here by hand: 0 also when Ollama does not answer or answers 404 for
the model, with one note on stderr; 1, with one line and nothing written, for any other
rejection, a vector that is not 1024 wide, and a `--url` other than Ollama's own address
together with `--llm openai-compatible` (but not one that moves an Ollama both already use);
2 for `--key-env` and for a `--url` that does not
end in `/v1`. No other choice, option or exit status changed. "Other changes" has the entry.

`kb init` takes one more option: `kb init [--force | --update]`. `--update` changes the
`kb.toml` and the `inference.toml` that are there instead of replacing them. Its exit
statuses, written here by hand: 0 when it wrote the files or found nothing to change; 1,
with one line and nothing written, when there is no `kb.toml`, when the file does not load
or is laid out in a way the command cannot edit, when the routing changes and the
`inference.toml` was edited by hand, when either file was changed by somebody else while the
command ran, and for the refusals of a first run; 2 when it is given
with `--force`, and for a value that is newly needed and that no option gives. Without the
option the command does what it did, but for the last line a signed-out `kb init --llm
claude-code` prints, which names `--update` where it named `--force`. "Other changes" has
the entry.

`JsonFormatter` is a new name `ego_os` exports: a `logging.Formatter`, called with no
argument, that writes a record as one JSON object on one line with the keys `time`,
`level`, `logger` and `message`, and `exc` for a record that carries an exception. A host
puts it on a handler of its own. Two environment variables are new, and every installed
command reads them: `KB_LOG_FORMAT`, which takes `text` (what an unset variable means) or
`json`, and `KB_LOG_LEVEL`, which takes `DEBUG`, `INFO`, `WARNING`, `ERROR` or
`CRITICAL`, or a comma-separated list of `logger=LEVEL` pairs, or both. A value neither
can read ends the command with exit status 1 and one line on stderr that names the
variable. The roots of the engine's loggers are public from here on: `kb_core`,
`kb_retrieval`, `kb_connectors`, `kb_mcp`, `ego_os` and `dashboard`. The names below
them, the level of a given line and the text of a message are not. No existing name,
signature, subcommand, option, exit status or MCP tool name changed. "Other changes" has
the entry, and "Upgrading from v0.1.0" the note for a program that imports the engine.

`kb usage` is a new subcommand: `kb usage [--config PATH] [--days N] [--json]`. It prints
the token counts the engine recorded for its model and embedding calls, each provider's
total for today against its daily ceiling, and the provider pauses in force. `--days` is
how many UTC days to print, 7 unless given, and `--json` prints one JSON object. Its exit
statuses, written here by hand: 0 when it printed; 1, with one `kb usage: ...` line on
stderr, for a database that cannot be reached, one the engine refuses, one that has no
`llm_usage` table yet, a schema that lacks a migration under `migrate = "manual"`, a
routing file that cannot be read, and `[telemetry] enabled = true` where the OpenTelemetry
API cannot be imported; 2 for a usage error, which includes a config that
cannot be read, a database URL variable that is not set and a `--days` that is not a
whole number of one or more. What the command prints is not public: its lines, the keys
of the JSON object and the table it reads may change in a 0.x release, and so may the two
routing keys `count_tokens` and `daily_tokens`. No existing subcommand, option or exit
status changed. "Other changes" has the entry.

`Telemetry` is a new exported name and a new config model: one field, `enabled`, which is
the `kb.toml` key `[telemetry] enabled`, `False` unless written. `EngineConfig` has a new
field, `telemetry`, holding it. `telemetry` is a new extra of `ego-os` (and of
`ego-os-core`): it brings `opentelemetry-api` and nothing else. A config that writes
`enabled = true` where the OpenTelemetry API cannot be imported is refused, as a config that names a
missing extra's part is: `kb config check` exits with status 1, and `kb sync`, `kb migrate`
and `kb usage` now exit with status 1 and one `kb <command>: ...` line on stderr for it,
written here by hand; every other refusal of a config by these commands keeps status 2.
The daemons (`kb-mcp-ingestd`, `kb-mcp-reanalyzed`, `kb-mcp-entity-resolved`,
`kb-mcp-consolidated`) end the same way, with `[<daemon>] config: ...` and status 1, for
any config no engine can be opened with, where they ended with a traceback, as do `kb-mcp`,
`kb-consolidate`, `kb-embed-backfill`, `kb-denoise-instances`, `kb-prune-instances`,
`kb-reset-entities`, `kb-turns-rebuild` and `kb-entity-hygiene` (`[<command>] config: ...`,
status 1). No existing name, field, default,
subcommand, option or MCP tool name changed, and a config that does not write the table
means what it meant. The names of the spans, metrics, units and attributes are listed in
`KB_SDK/README.md` under "Telemetry" and held to the code by a test, but they are not yet
public. "Other changes" has the entry.

The memory API is public: seventeen new names exported by `ego_os`, all additions. `Memories`
adds, gets, searches, lists, updates and deletes memories from Python, so a host no longer
reaches into `engine.kb`, which stays not public. Every member of the class is public:
`Memories.__init__` (over an engine the host opened), `Memories.open` (which takes what
`Engine.open` takes, except `policy`, and one keyword more, `embed_timeout`),
`Memories.close`, `Memories.__enter__` and `Memories.__exit__`, the property
`Memories.engine`, and the six verbs `Memories.add`, `Memories.get`, `Memories.search`,
`Memories.list`, `Memories.update` and `Memories.delete`, each with its parameter names,
their order, which are keyword only, their defaults and its return type. The types they
return are `Memory`, `Hit`, `SearchResults`, `Confidence` and `Page`, public with their
fields, the types of those fields and the values of `Memory.lifecycle`, `Memory.status`,
`Confidence.level` and `SearchResults.embedder`; `Memory`, `SearchResults` and `Page`
have `to_dict(*, frames=True)`, and `Memory` and `SearchResults` have `for_model()`.
`UntrustedText` is the type of the prose fields (a `NewType` over `str`),
`UNTRUSTED_NOTE` the sentence that tells a model what a frame is (a `str`; its text is not
public), `unframe` takes frames off text handed back, and `memory_id` gives the id a key
writes. The errors are `MemoriesError` (code `internal`), `StartupError` (`not_ready`),
`InvalidRequest` (`invalid_request`, also a `ValueError`), `TooLarge` (`too_large`, an
`InvalidRequest`), `NotFound` (`not_found`, also a `LookupError`), `Conflict` (`conflict`,
also a `ValueError`) and `Unavailable` (`unavailable`); the bases and the code of each
are public, the text of a message is not. Also public, as limits of `Memories`: `limit`
is 1 to 50 for a search and 1 to 100 for a listing, `content` and `summary` are at most
1 MiB of UTF-8 each on a write, a label of `under` is 1 to 255 characters and there are
at most 32 of them, and a key is 1 to 512 characters. `KB_SDK/README.md` lists all of it
under "Public API and stability" and describes it under "Reading and writing memories".
The contract test records the class member by member, as it does `Engine`, an error as
its bases and code, and a result type as its fields and renderings. No existing name,
member, field, default, subcommand, option or MCP tool name changed. "Other changes" has
the entry.

The memory API has an async form: `AsyncMemories`, one more name exported by `ego_os`, an
addition. Every member is public: `AsyncMemories.__init__` (over a `Memories` the host
built, with the keyword `workers`), `AsyncMemories.open` (a coroutine that takes what
`Memories.open` takes and `workers`), `AsyncMemories.aclose`, `AsyncMemories.__aenter__`
and `AsyncMemories.__aexit__`, the property `AsyncMemories.sync`, and the six verbs
`AsyncMemories.add`, `AsyncMemories.get`, `AsyncMemories.search`, `AsyncMemories.list`,
`AsyncMemories.update` and `AsyncMemories.delete`, coroutines with exactly the parameter
names, order, defaults and return types of the `Memories` verbs, raising the same
classes. The contract test records a coroutine's kind as `async method` or
`async classmethod`. `KB_SDK/README.md` lists the members under "Public API and
stability" and describes them under "From an asyncio host". No existing name, member,
field, default, subcommand, option or MCP tool name changed, and the signatures of
`Memories` are as they were. "Other changes" has the entry.

The HTTP read and search API is public, and so is the config that switches it on. `Http`
is a new exported name and a new config model, the `kb.toml` table `[http]`: `enabled`
(`False` unless written), `host` (`"127.0.0.1"`), `port` (`8050`), `secret` (a reference
to a variable, none unless written), `pool_max` (`8`) and `max_inflight` (`32`).
`EngineConfig` has a new field, `http`, holding it. Of those keys `enabled`, `host`,
`port` and `secret` are public with their defaults; `pool_max` and `max_inflight` are
settings that may still change. `http` is a new service name of `kb serve`, accepted by
`--only` and `--except`; it is selected only where the config enables it, so the default
selection of every existing install is the five services it was. Over HTTP, what is
public is the routes `POST /v1/search`, `GET /v1/memories/{id}`, `GET /v1/memories`,
`GET /v1/openapi.json` and `GET /healthz`, the fields of each request and response as
the served schema file gives them, the status and `code` of every error, and the
`Authorization: Bearer` header. A route, a response field and an error `code` under an
existing status can be added without a breaking change; a request field the API does not
know is refused. The contract is the recorded file `kb_core/httpapi/openapi_v1.json`,
which the listener serves byte for byte and the engine's tests hold the code to; the
contract test of `ego_os` records `Http` and the new field and nothing of the routes.
Not public: everything importable from `kb_core.httpapi`, the text of an error message,
the size limits of a body and of `query`, the response headers beyond `Retry-After` and
the log lines. The message `kb serve` gives for a service name it does not know, and for
a selection that leaves nothing, now lists six names where it listed five; the exit
status is 2 as before. No existing name, field, default, subcommand, option, exit status
or MCP tool name changed. "Other changes" has the entry.

The kb command has two new subcommands, `kb export` and `kb import`, each an addition.
`kb export FILE [--config PATH] [--force]` writes the database's memories, entities and
links to `FILE`; `--force` lets it replace a file that exists. `kb import FILE [--config
PATH]` loads such a file into a database that holds no memory yet. Both exit 0 when done,
1 for a refusal with one line on stderr, and 2 for a usage error, which includes `-` or a
directory for `FILE`. The file format is public too: `ego-os.portable` format version 1,
its record kinds, their fields, the types of those and which may be null, as the export
recipe (`docs/setup/recipes/portable-export.md`) gives them. This engine reads version 1
and refuses any other with one line; a change a reader of version 1 would misread will be
a new version. Not public: the text of a refusal, the order of the records beyond parents
and link ends first, the bound on the length of a line, and the header's `engine` and
`schema`. No existing name, field, default, subcommand, option, exit status or MCP tool
name changed. "Other changes" has the entry.

The kb command has a new subcommand, `kb doctor`, an addition. `kb doctor [--config PATH]`
checks an install and prints one line per check on stdout, which starts with one of the
three words `passed`, `failed` and `skipped`. Exit status 0 when no check failed, 1 when
one did, 2 for a usage error. Public: those words, that they start the line, and the exit
statuses. Not public: the names, number and order of the checks and the rest of each line.
No existing name, field, default, subcommand, option, exit status or MCP tool name
changed. "Other changes" has the entry.

### Other changes

`kb doctor` says which part of an install works and what to do about one that does not:
the config, the database, its extensions, its migrations, the notes folder of each enabled
Obsidian source, the embedder and the MCP listener. One fault is one `failed` line with
its fix; a check that needs a failed one, or that the config leaves off, is `skipped` with
the reason. It also reports an embedder that is not the one that made the database's
vectors, which until now was seen only when something embedded or searched. When nothing
listens and `kb serve` would refuse to start, it gives that reason. Every wait has a limit of
the command's own, for a database that goes quiet after the login too. It only reads:
it creates no schema, extension or table, applies no migration and starts nothing, so an
empty database is still empty afterwards.

`kb init --update` changes an install's config and keeps what a person wrote in it. It
edits the `kb.toml` key by key: only the keys the given options change are touched
(`[database] url`, `[embedding] enabled`, `[enrichment] llm_passes`, `[files] inference`,
the port of `[mcp]`, and the folder and `enrich` of the source named `notes`), and every
other byte stays, comments, order and line endings included. An option left out keeps the
value the files have, a switch set by hand too, and nothing is asked. One value is not kept:
the name of a key, when `--url` names another scheme, host or port. The new address is sent no
key until `--key-env` names one, and a line says so. Each edit is checked
by parsing the file before and after; a layout it cannot edit is refused with the line to
set by hand. `inference.toml` is written only when what it routes changes, and only over a
file `kb init` wrote. Both files are changed or neither is: when the second cannot be put in
place, the first is put back, for a first run and `--force` too. A changed embedder is written with a warning, because a database that
holds vectors of another embedder refuses it. When a model is switched on, one line names
the sources that have `enrich = false`. A signed-out `kb init --llm claude-code` now says
that `kb init --update --llm claude-code` turns the passes on once you are signed in;
before, it named `--force`, which dropped the tables you had added.

A new one-page guide, `docs/setup/personal-quickstart.md`, takes a person with a folder of
Markdown notes from installing the package to a question asked in Claude Code, with
`kb init --notes`, `kb serve` and `kb doctor`.

`kb init --embed ollama` sets up search by meaning from an Ollama on the same machine,
with no other option. It writes the OpenAI-compatible endpoint a developer could already
write by hand: `http://127.0.0.1:11434/v1`, the model `qwen3-embedding:0.6b`, 1024 wide,
with no key. `--url` and `--embed-model` replace the address and the model. For a model of
the `qwen3-embedding` family the `inference.toml` also holds the query instruction the
engine uses for that family, through a new `query_instruction` parameter of
`kb_core.inference_routing.render_routing`; for another model one line says that search
queries are embedded as typed. No confidence thresholds are written, so search reports its
confidence as `uncalibrated`. An Ollama that is not running, or that does not have the
model, does not stop the files being written: a note gives the command that fixes it. `kb
serve` is unchanged, and refuses to start while the model is missing.
`kb_core.inference_probe.EmbedProbe` has five new fields, for a caller that reports why no
vector came back: `target`, the address asked; `failure`, one line for every way of getting no
usable vector; `answered`, whether anything took the connection; `status`, the HTTP status of
any error answer, a rejection or not, else None; and `model`. `embed_probe` takes the `local`
provider too, and its time limit now holds for the whole request, not for each read: `kb
serve` no longer waits at start for an endpoint that sends its answer a byte at a time.

A database URL whose password holds a bare `@` or `/` is refused by `kb serve` and `kb
migrate` with a line that names the escapes (`%40`, `%2F`). The driver reads the rest of such
a password as part of the host or of the database name, so it could never connect, and its
error showed that part. A bare `@` in the database's own name cannot be told from one in a
password and is refused too, although such a URL used to connect: write it `%40`.

`kb init --notes PATH` sets up a folder of Markdown notes without an edit to a file. It
adds a source named `notes` to the `kb.toml`, read by the connector the plain install
holds, and an `[mcp]` table for a listener on `127.0.0.1`, on port 3000 or `--port N`, and
its output ends with the `claude mcp add` command that connects Claude Code to that
listener; the command is printed, never run. The folder is never written to: the source has
`stamp = false`, which is not the connector's own default. It is enriched when an embedder
or an LLM is chosen, and with an LLM one line says how many notes the folder holds and that
each can cost up to five completion calls, plus follow-on calls. The folder is never asked
for, and at a terminal neither is the name of the database variable, so the command and the
ones after it can be pasted together. The notes are counted by
`kb_connectors.obsidian.iter_markdown`, a new function that is the rule `ObsidianAdapter`
itself walks a folder by; what the connector reads is unchanged. With `--notes` or `--embed
ollama`, a `kb.toml` that already exists is refused with a line that names `--update` beside
`--force`.

CI runs once per commit: a push starts a run on `main` only, and any other branch is
tested by its pull request (before, a branch with an open pull request ran every job
twice). On a pull request the `python` job waits until the request is marked ready for
review, and the three passes of `python-compat` no longer run for pull requests: they run
on every push to `main` and when the workflow is started by hand
(`gh workflow run CI --ref <branch>`). A skipped job is not a pass: before merging a
change to dependencies or to the Python range, run `scripts/ci/python-compat.sh` locally
or start the workflow by hand. `docs/operations.md` says which job runs when.

The text of one `kb serve` usage error changed: an unknown service name is now answered
with `the services are ingest, reanalyze, resolve, consolidate, mcp, http` (six names, where
it listed five), and `--except http` is accepted while `[http]` is off (it then removes
nothing). The exit status is still 2. The HTTP listener reads the `Bearer` scheme name
without regard to case, as HTTP does (`authorization: bearer <secret>` is accepted); the
secret itself is still compared exactly. `kb export` without `--force` never replaces a
file that appears while it runs. `kb import` into a database that holds rows says
`already holds N nodes (memories, folders, entities)`, where it said `N memories`, and
the memory API's start-up error for a schema that is behind gives the count and the first
and last migration names, not every name.

The engine can carry its memories to another install in a file of its own format:
`kb export FILE` writes the notes, folders, entities, their mentions, class links and
edges, one JSON object per line, and `kb import FILE` loads them into an empty database,
whole or not at all. The import checks every line before it writes it, so a file from
anywhere can be given to it; a line it refuses is named by its number and nothing is
written. The file holds the notes in clear text and no secret, and is written owner-only
through a temporary file. Vectors, chunks and concepts are not carried and are rebuilt
with `kb-embed-backfill` and `kb-consolidate`; the analysis cursors are carried, so an
import starts no model call. The owner's curation (blocked entities and merges, concept
overrides and separations, the history of merges) is not carried and is lost. `kb export` only reads the database and refuses a
schema that lacks a migration under either `[database] migrate` setting; `kb import`
migrates first, as `kb sync` does. It is not a backup: `kb-backup` still makes the
encrypted copy of a whole database. The library is `kb_core.portable`; the recipe is
`docs/setup/recipes/portable-export.md`.

The MCP server's instructions now carry a search workflow: which tool to call first for each
kind of question, and when to stop. It is the `searching-the-kb` skill file in `ego-os-mcp`,
and `evals/mcp_surface/sessions/run.py` measures a change to it with real agent sessions.

The engine can report OpenTelemetry spans and metrics for a sync, an enrichment pass and
each note in it, a search, and an MCP tool call, with token and call counters for every
model and embedding reply. It is off unless a config says `[telemetry] enabled = true`,
which needs the new `telemetry` extra (`opentelemetry-api` only, Apache-2.0); off, the
engine imports no OpenTelemetry module and each unit of work costs one check (a provider
SDK may: `anthropic` 2.x requires the API and imports it, so an install can hold it
without the extra, and then a config that enables telemetry is accepted). The setting is
process-wide and stays on once an engine in the process has enabled it. On, the engine
reports to the tracer and meter providers the process set up and never sets a provider or
an exporter, and no shipped command configures export: a host sets that up in its own
process. Every name carries the `kb.` prefix, every attribute takes a closed set of values
(or a count, a tool's name or an exception's class name), and no attribute holds note
text, a query, a prompt, a reply, a secret, a database address or a path. The token
counters are fed by the same reports as the `llm_usage` table, so their numbers agree
(the metrics also count a client that has no database to record to). A failure inside
OpenTelemetry is logged once at WARNING and never changes the call it observes.
`KB_SDK/README.md` lists every span, metric, unit, attribute and value under "Telemetry".

The engine counts the tokens its model calls use, and can stop for the day at a ceiling.
A new table, `llm_usage` (migration `0065_llm_usage`, additive: one `CREATE TABLE`, nothing
existing is touched), holds one row per UTC day, provider, task and model: the calls, the
calls whose tokens are unknown, and the input, output, cache-read and cache-write tokens.
Every completion client and both embedding clients report each reply they receive, and
the row is written with one upsert on the engine's own pool. The counts are the
provider's: the `usage` of an Anthropic Messages response, the `usage` object of an
OpenAI-compatible response (`prompt_tokens` and `completion_tokens`; `prompt_tokens`
alone for an embedding), and the result object of `claude -p --output-format json`. A
reply that carries no usable count is a call with unknown tokens and adds none; nothing
is estimated. That is every call to the local inference server and every job a tenant's
agent answers, neither of which reports a count, and every `claude -p` call until the
routing file says `count_tokens = true` in `[provider.claude-cli]`: without that key the
command line is byte for byte what it was. A call that got no reply is not counted; a
reply that was cut off or rejected as malformed is.

`kb usage` prints the rows of the last `--days` days, each provider's total for today
against its ceiling and the pauses in force, as lines or, with `--json`, as one object.
It reads only and applies no migration.

`daily_tokens = N` in a `[provider.<name>]` block of the routing file is a ceiling on the
tokens that provider reports in one UTC calendar day, all four kinds added together, in
one database. Nothing is capped unless the key is set. When a call a daemon made brings
the day to the ceiling, the provider is paused until the next 00:00 UTC through the pause
the engine already had (`provider_pause`): the ingest daemon, re-analysis, entity
resolution, promotion and consolidation stop asking it and resume by themselves, and
`kb-healthcheck`, `/api/ingest/status` and `kb usage` show it with the reason
`token budget: <used> of <ceiling> tokens on <day> UTC`. The process that crossed it logs
one WARNING. The check comes after the call, so a day ends over its ceiling by the calls
under way. A call a person is waiting for (the dashboard's curation box, a consolidation
preview, the embedding of a search query) is counted and never writes the pause. A
ceiling for `claude-cli` turns its counting on; `[provider.local]` and `[provider.agent]`
refuse the key, because neither reports a count; `claude-cli` and `claude-p` share one
ceiling.

Counting adds no failure to a call. A record that cannot be written is dropped and said
in the log at WARNING, the first time and then at most once an hour with the number
lost; a database with no `llm_usage` table gets one WARNING that names the migration and
is left alone by that process from then on.

Two more things an existing install can notice. The refusal for an unknown key in a
`[provider.*]` block lists the keys the block takes, and that list now holds
`count_tokens` and `daily_tokens` (`daily_tokens` alone for
`[provider.openai-compatible]`). And when two pauses of one provider overlap, the stored
reason is the one of the pause that ends later, where it used to be the one written
last; `KnowledgeBase.pause_provider` and the ceiling write the pause with one statement.
`docs/operations.md` has a new section, "LLM spend", and `docs/llm-inference-map.md` says
where each client reports. Not counted: the one-text embed that proves a remote embedder
at start, and the clients the eval scripts build themselves.

Three smaller corrections to the same work. A routing file that names `claude-p` is held
by a daily token ceiling and by an outage pause as `claude-cli` is, because the two names
are one `provider_pause` row. A level on a package root in `KB_LOG_LEVEL`
(`kb_core=WARNING`) now reaches the engine's old status lines under it. In the ingest
daemon a source's errors and a failed retry sweep are WARNING records (same text, same
stream), and `kb-backup`'s per-database failures and `pg_restore`'s complaints are log
records under `kb_core.backup` on stderr. `kb usage --days` with a number larger than the
calendar holds reads every row.

The engine logs and no longer prints. Every module of `kb_core` that wrote a line with
`print` now makes a log record under a logger named after itself, so an application that
imports the engine can route, filter or silence what the engine says with a handler and
a level on the root `kb_core`; importing the engine installs no handler and sets no
level. Every installed command sets its logging up first thing, and with nothing set it
writes the same lines on the same streams in the same order as before, which a set of
recorded outputs now holds byte for byte for the daemons and the commands it covers (the
services, `kb-backup run`, `kb sync`, `kb migrate`, `kb config check` and the MCP server;
no recorded output exists for `kb serve`, `kb init`, `kb mcp` and `kb mcp --attach`, for
`kb usage` on a real run (only its `--help`), or for `kb-consolidate` on a real run; the
other commands are recorded only as their usage or a refusal). `KB_LOG_FORMAT=json` makes a
command write one JSON object per record on stderr and nothing the engine logs on
stdout. `KB_LOG_LEVEL` sets a level for everything, or for one logger, as in
`KB_LOG_LEVEL=kb_core.ingest.daemon=WARNING`; in text mode it also gives each package
root a plain handler on stderr, so the agent gateway's lines lose their time, name and
level while it is set. What a command answers the person who ran it (a listing, a
result, a usage or refusal line) is still printed. Status lines are logged at INFO, a
failure the process carried on from at WARNING, and the two refusals that latch (an
embedder of the wrong width, a database embedded by another embedder) at ERROR. A line
that came with a traceback is one record that carries the exception. Five loggers were
renamed after their modules. The example host gives `kb_core` a handler of its own, so
it shows the engine's lines as before. A test fails when library code writes to a stream
or when a command does not set its logging up. Recipe:
[`docs/setup/recipes/logging.md`](docs/setup/recipes/logging.md). "Upgrading from v0.1.0"
has the note.

A command started with `KB_CONFIG` opens the database the `kb.toml` names, whichever
variable holds the URL. `kb init --database-url-env NAME` writes `[database] url = { env =
"NAME" }`, and the `kb` command and the daemons read the URL from there. The engine's
other commands did not: `kb-mcp-sync`, `kb-consolidate`, `kb-denoise-instances`,
`kb-entity-hygiene`, `kb-embed-backfill`, `kb-prune-instances`, `kb-reset-entities` and
`kb-turns-rebuild` stopped unless `KB_DATABASE_URL` was set as well, and `kb-mcp`, the
dashboard API, `kb-healthcheck` and `kb-backup` looked for the owner's database at an
address built on the local machine. Under `[database] migrate = "manual"` that meant the
stale schema the file names was not the one checked, and the dashboard API started
without refusing it. Each of these now takes the URL as the engine does: a
`--database-url` option where the command has one, then `KB_DATABASE_URL` when it is set,
then the variable the file names. A command stops and names that variable when nothing
gives it a URL, and the owner's database is never looked for at a built address when the
file says where the URL is. The dashboard API stops at start, by the rule it follows for a
`kb.toml` that does not load: with an enabled tenant in the registry it starts for the
tenants and answers every owner request with a 503 that names the variable. An install
with no `kb.toml`, and one whose `kb.toml` keeps the URL in `KB_DATABASE_URL`, are
unchanged. `KB_Core/scripts/smoke_entity_embed.py` follows the same rule, and applies
migrations through the `[database] migrate` setting like the daemons where it applied
them whatever the setting said. "Upgrading from v0.1.0" has the note. No option, config
key or `ego_os` name changed.

A runnable example host was added.
[`KB_SDK/examples/orchard_desk`](KB_SDK/examples/orchard_desk/README.md) is a small
application that embeds the engine. Its `host.py` opens the engine on a `kb.toml` that
`kb init` wrote, applies the migrations, pulls a connector of its own (four invented
support tickets) and finds one of them by search, through the MCP tool `search_memories`
over stdio; no model takes part. It imports the standard library, public names of
`ego_os` and the `mcp` client library, so it needs the `server` extra; its connector
imports `Record` from `kb_core.connectors`, as the quickstart's does. The example is in
the repository and in no wheel. CI runs it against a fresh database: a test follows its
README step by step, with the commands lifted from the README, in the environment the
suite runs in (`KB_SDK/tests/test_example_host.py`) and in one built from the wheels
(`KB_SDK/tests/test_install.py`). The quickstart and the package README link it. No
command, option, config key or `ego_os` name changed.

The quickstart can be followed from an empty directory to a first search, with no
checkout of the engine. [The guide](docs/setup/sdk-quickstart.md) gained three things.
Step 1 has the commands that make a directory, an environment and the package the
connector goes in, and says once how that package is found (`PYTHONPATH`). Step 2 has one
`docker run` command for PostgreSQL 16 with the three extensions the engine needs
(`pgvector/pgvector:pg16`, published to `127.0.0.1` only) and the variable that names it;
with `mode = "managed"`, which `kb init` writes, the engine creates the extensions and
its schema in that empty database. And a new step 6,
[First search](docs/setup/sdk-quickstart.md#6-first-search), pulls the source once with
`kb sync tickets` and finds a ticket with a short MCP client: it starts `kb mcp` over
stdio, calls the tool `search_memories` and prints what it returns. That script needs the
`server` extra. The steps after it moved down by one: Serve is step 7, Push records
step 8, Attach an agent step 9. No command, option or config key changed.

The quickstart's last section, Three levels, says three more things. The third level
shows the `kb init` command for an OpenAI-compatible endpoint and for the Anthropic API,
beside the one for a Claude Code login, where it had the reader write a routing file
with a block for each of eleven tasks; the table names the three. The section says what
`kb serve` does with no `kb.toml` at all: it is configured by the environment, as an
install from before the file existed, so it starts all five services with the passes
and embedding on and warns about a `claude` command or an inference server that is not
there; `kb init` is what starts an install at the first level. And step 6 says what
`"embedder": "unavailable"` in the first search's output means on an install with
embedding off: the search matched by words, and nothing failed. The tool's result is
unchanged.

The links of the documentation are checked by a test. `KB_SDK/tests/test_doc_links.py`,
in the `ego-os` package's suite, reads every Markdown file the tree publishes and checks
each relative link: the file must be part of the tree, and a `#fragment` must be a
heading of that file or an explicit anchor. A URL with a scheme is skipped and never
fetched. Nine links that led nowhere in the SDK repository are fixed: the docs index no
longer links the dashboard's README and the publishing guide, which that repository does
not hold (the root README of the engine's repository links both), and the links from
`KB_MCP/README.md`, `docs/operations.md` and `docs/setup/README.md` to sections of the
root README now link the README and name the section in words.

The sign-in check of the dashboard and `kb-healthcheck` asks the `claude` command. The
banner (`GET /api/auth/claude`) and the healthcheck's `claude_auth` signal took the end
of the sign-in from Claude Code's private login file in the home directory of the user
that runs the service. They now take it from `claude auth status` (its `loginExpiresAt`),
run with the environment the provider's own calls get, and read no file of the CLI's. So
the check works for an install signed in with a token in `CLAUDE_CODE_OAUTH_TOKEN`, which
has no such file, and it asks the command `KB_CLAUDE_CLI_BIN` names. The levels, the
thresholds (seven days, two days), the keys of the response, the healthcheck's
`claude_auth_expiring` key and its wording are unchanged. Three things differ. `email` in
the response is always `null`: the account's address is no longer passed on. An install
signed in with a token reports no end date, so it is `ok` until the command says it is
signed out. And while the command says it is signed in, an end less than a day ahead, or
past, is `warn` and never `critical`, and `kb-healthcheck` reports it as a warning under
the `claude_auth_expiring` key, which notifies once, instead of a problem, which notifies
on every run. It has not yet been observed on a running install that `loginExpiresAt` is
the end of the login and not of the access token, which is always about six hours ahead,
and without that rule the second reading would show `critical` for ever. The level is
not `ok` for such a date, so a login in its last day is still announced; `kb serve` and
`kb init --llm claude-code` say it too, as the date the command gives. The dashboard's
banner words a date that has passed as one: "Claude auth is past the end date that claude
auth status gives", where a negative number of days used to read "expires in less than
an hour". "Upgrading from v0.1.0" has the note.

`kb serve` says at start when the `claude` command is not ready, and when its sign-in is
about to end. With `[enrichment] llm_passes = true` and a completion task routed to
`claude-cli`, as the routing shipped with the engine routes all ten, it asks the command
whether it is signed in (`claude auth status`, five seconds at most, and no text is sent
to a model). When the command is not found, is signed out or cannot be read, it prints
`kb serve: warning: the claude-cli inference provider is not ready (<why>); tasks that
need it: <names>; they fail until it is; sign in with claude auth login, or set
CLAUDE_CODE_OAUTH_TOKEN from claude setup-token`. When the command is signed in and gives
an end of its sign-in within seven days, the passes run, and the line says so: `kb serve:
warning: the claude-cli inference provider is signed in, with an end in sight (<which>);
tasks that run through it: <names>; they run until the sign-in ends; sign in again before
then with claude auth login, or set CLAUDE_CODE_OAUTH_TOKEN from claude setup-token`.
Either is a warning, like the one about a provider that does not answer: the start
carries on and no exit status changed. With the passes off, or with no task routed to
`claude-cli`, the command is not run. Neither line holds a credential or an account
address. "Upgrading from v0.1.0" has the note.

A credential the `claude` command repeats is not passed on. When a `claude -p` call
fails, the engine builds its error from what the command printed, and that text goes to
the failure rows of the ingest log and to the daemons' logs. The values of
`CLAUDE_CODE_OAUTH_TOKEN`, `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` in the engine's
environment are now replaced by `<secret>` in that text first, before it is cut to
length. A value shorter than eight characters is left alone. How a failure is read did
not change: one that names a usage limit or a sign-in that is gone still pauses the
provider, and any other still fails the note. The arguments of the call are unchanged,
and so is the way the command is found (`KB_CLAUDE_CLI_BIN`, else `claude` on the search
path). The engine still gives the command its own environment less `ANTHROPIC_API_KEY`
and `ANTHROPIC_AUTH_TOKEN`, and leaves `CLAUDE_CODE_OAUTH_TOKEN` in it, which is how a
machine with no browser is signed in.

`kb init` writes the config a new install starts from. Run in an empty directory it
writes a `kb.toml` that names the variable the database URL is read from, keeps the
engine in a schema of its own (`schema = "kb"`, `mode = "managed"`) and has both switches
off, so the install uses no model; `kb config check` and `kb serve` are the next
commands, and it prints them. `--llm` and `--embed` choose what runs the LLM passes and
what embeds, and then an `inference.toml` is written beside the config, by the engine's
own writer of that format, with `[files] inference` pointing at it: one
OpenAI-compatible endpoint for both (`--url`, `--key-env`, `--llm-model`,
`--embed-model`), the Anthropic API for the passes (its key is read from
`ANTHROPIC_API_KEY`), or either with the other off. `--llm claude-code` is a third way
to run the passes: your own Claude Code login, through the `claude` command-line tool on
the machine. The command asks `claude` whether it is signed in (`claude auth status`).
Signed in, by a login in the browser or by a token in `CLAUDE_CODE_OAUTH_TOKEN`, it
routes the ten completion tasks to `claude-cli`, turns the passes on and says which of
the two it found. Not found or signed out, it writes the same routing with the passes
off, so that nothing is switched on that would fail, prints the two ways to sign in
(`claude auth login`, or `claude setup-token` on a machine with a browser and then
`CLAUDE_CODE_OAUTH_TOKEN`), and exits 0. Its last two lines say how to turn the passes on
once signed in: set `llm_passes = true` under `[enrichment]` in the `kb.toml`, or run the
command again with `--force`, which writes both files anew, so the `[[source]]` and
`[mcp]` tables added since are lost with the old file. It never asks for a token. Wherever the choice is shown (the list of
choices, `kb init --help`, the output) it says whom it is for: "Your Claude Code login is
for your own KB (your data, on a machine or container you run, for your own agents); a
product or service that serves other people uses an API key (--llm anthropic or --llm
openai-compatible)." Claude has no embedding model, so the choice powers the passes and
not search by meaning. A key, a token and the database URL
are named by their variable and never asked for, written or printed; an option that takes
a name refuses anything else without repeating it. At a terminal the command asks for
what no option gave, and without one it asks nothing. Both files are rendered beside the
target, validated by the loaders the services use, and moved into place only then, so a
refusal leaves nothing behind; no database is connected to. For an embedding endpoint
whose key variable is set, one fixed text is embedded through the engine's client before
anything is kept: a rejection or a vector that is not 1024 wide refuses, an endpoint that
does not answer is a note, and whenever no vector came back the command says that the
width was not verified and that `kb serve` verifies it at start. That one request is the
only thing `kb init` itself sends anywhere, and it sends no note; with `--llm
claude-code` it also runs `claude auth status`, and what that command contacts is the
command's own affair. The quickstart's third step is now this command.

An install with embedding off has no embedder. With `[embedding] enabled = false`, or
`KB_EMBED_ENABLED=0` in an install with no `kb.toml`, the entity-resolution daemon builds
no embedder and leaves its re-embed step out (it still describes entities and judges
merge candidates, which it finds by name), consolidation builds none and stores its
concepts without a vector and without counting a failure, and the MCP server embeds no
search query, whatever `KB_INFERENCE_URL` says, so search is by words. Before, the switch
covered note vectors only, and an install that ran the LLM passes with it off and no
inference server lost every entity-resolution pass to the unreachable embedder. `kb
serve` follows: with embedding off it no longer refuses a start because the key variable
of a remote embedder is unset, and its warning about a provider that does not answer no
longer counts `embed`, so a host that never set up an embedder is told nothing about the
local inference server on `127.0.0.1:8001`. `kb-embed-backfill` is unchanged: it is the
operator's command and embeds what it is run for. `kb-healthcheck` and the dashboard's
`/healthz` are unchanged too and still ask the provider `embed` routes to. "Upgrading
from v0.1.0" has the note.

`[embedding] enabled` is `false` unless a `kb.toml` or a config built in Python says
`true`: an install that describes itself in a `kb.toml` embeds nothing until an embedder
is configured, as it makes no completion call until it has said what answers one. The
routing shipped with the engine sends `embed` to a local inference server that the
packages do not install, so the old default made every new host either run that server or
see a warning about it on every start. An install with no `kb.toml`, and a tenant's
engine, keep embedding on as before, unless `KB_EMBED_ENABLED` says otherwise. For a
`kb.toml` that leaves the key out, `kb config show` now prints
`embedding.enabled = false  [default]`. A routing file that `kb init` writes with
`--embed none` still has to name the `embed` task, and names `local`; its `[task.embed]`
block now carries a comment saying that this is the inference server the packages do
not install, that the route is unused while embedding is off, and that `kb init --embed
openai-compatible` writes the file with an endpoint instead. `KB_Core/kb.toml.example` writes `enabled = true`
as before, and `KB_Core/inference.toml` changed in a comment only. "Upgrading from
v0.1.0" has the note.

LLM enrichment from any OpenAI-compatible endpoint, with one key. The provider
`openai-compatible` in `inference.toml` now serves completion tasks as well as the
embedder: a task routed to it is one `POST <url>/chat/completions` that carries the model
and two messages (the system prompt with the reply shape appended, and the user prompt)
and nothing else, so any endpoint that speaks the protocol serves the LLM passes, with no
`claude` command-line tool and no local model. `[provider.openai-compatible]` is one block
for both kinds, with one `url` and one `api_key = { env = "NAME" }`. It takes a new key,
`completion_model`, the model of every completion task routed there; a task may name
another with its own `model`, and a completion task routed there with neither is refused
at start, by name. `model` and `dimensions`, the embedder's, are now required only when
`[task.embed]` routes to the provider, so a block that only completes is `url` and
`completion_model`; every block that loaded before loads to the same embedder. A
completion task on this provider takes no `effort` and no `timeout` (one call may take
`KB_INFERENCE_TIMEOUT`, 300 seconds when unset), and the provider takes no `concurrency`.
Failures are read as the embedder's are: an endpoint that cannot be reached or answers
429 or 503 pauses the provider for its `Retry-After`, a refused key (401, 403) pauses it
for fifteen minutes, and the pause holds both kinds; the key is never printed, and a
redirect is never followed. Prompt and note text are sent to the endpoint you name.
The routing shipped with the engine is unchanged and still sends every completion task to
the `claude` command-line tool; `KB_Core/inference.toml` carries a commented example of a
file that sends everything to one endpoint, and `docs/setup/recipes/remote-embedder.md`
has the same file with what it means.

`[enrichment] llm_passes` is `false` unless a `kb.toml` or a config built in Python says
`true`: an install that describes itself in a `kb.toml` makes no completion call until it
has said what answers one. An install with no `kb.toml`, and a tenant's engine, keep the
passes on as before. `kb config show` still prints the key only when it is `false`, so a
`kb.toml` that leaves it out now shows `enrichment.llm_passes = false  [default]`.
"Upgrading from v0.1.0" has the note.

`kb serve` checks and warns by what is in use. With the LLM passes on, it refuses to
start when a completion task routes to the OpenAI-compatible endpoint and the variable
its block names for the key is not set, in one line that names the variable and the
tasks; a daemon would otherwise stop at its first call. Its warning about a provider that
does not answer now covers that endpoint for completion tasks too, asked with one
`GET <url>/models` that carries the key and no text. With the passes off the completion
tasks are not in use: no key is asked for on their account, a provider that only they
route to is not contacted, and no warning names them.

Migrations run when the operator says so. A new `kb.toml` key, `[database] migrate`, is
`"auto"` or `"manual"`. `auto` is the default and is what every install did before: each
command that starts the engine applies the pending migrations as it starts. An install
that leaves the key out, or has no `kb.toml`, is unchanged, so this entry needs no
upgrade note; `kb config show` prints the key only when it is `manual`, and the
quickstart, the package README and the command's help now say which keys `show` leaves
out and that a file with no `database.migrate` line is on `auto`, where they said it
prints every resolved value. With `manual`
no command applies a migration except the new `kb migrate`, and each of them refuses to
start on a schema that lacks one, with one line that names every missing version and
changes nothing:
`[database] migrate is "manual" and the engine's tables in schema "kb" lack 2 migrations: 0098_example_one, 0099_example_two; nothing was applied; run kb migrate`.
That is `kb serve` (before it starts any service, exit 1), `kb sync` and `kb-mcp-sync`
(exit 1), `kb mcp` and `kb-mcp` (stderr only, exit 1), the four daemons
(`kb-mcp-ingestd`, `kb-mcp-reanalyzed`, `kb-mcp-entity-resolved`, `kb-mcp-consolidated`,
each under its own label, exit 1), `kb-consolidate`, `kb-denoise-instances`,
`kb-entity-hygiene`, and `kb-dashboard-api` for the owner's database, checked once as it
starts. The four data commands that never apply a migration (`kb-embed-backfill`,
`kb-prune-instances`, `kb-reset-entities`, `kb-turns-rebuild`) still never do, and under
`manual` they refuse to run on such a schema with the same line; under `auto` and with
no `kb.toml` they run exactly as before, with no check. `kb-healthcheck` reports the
missing versions as a problem when the `kb.toml` named by `KB_CONFIG` says `manual`.
`kb-backup` and `kb-tenant` are not governed by the setting, so a backup can be taken
before the migrations are applied, and a restore still brings the restored database up
to the code's version. A tenant's database is migrated as before. `kb migrate` applies
what is pending whatever the setting says and prints each version it applied, or
`nothing to apply`; `kb migrate --list` prints what the database lacks, or `none
pending`, and applies nothing. A program that opens the engine itself is not affected:
`Engine.open` never migrated, and `Engine.migrate` applies the pending migrations under
either setting. A command knows the setting only when it reads the `kb.toml`: the `kb`
command reads the one in its working directory, every other command only the one
`KB_CONFIG` names. Under `manual` a missing extension that the engine may create
(`mode = "managed"`) is found by `kb migrate`, not by the refusal, which creates nothing.
`docs/operations.md` has a new section, "Migrations", with the policy: migrations are
forward-only, a version is the file's name and a shipped file is never renamed or
removed, going back to an earlier version means restoring a backup taken before the
upgrade, and what an engine older than its database does today, which is not part of
the compatibility promise. Engine internals a host does not call but a reader of the
code will meet: `kb_core.db.pending_migrations` and `kb_core.db.MigrationsPending` (a
`SchemaRefusal`), and in `kb_core.engine` the functions `require_migrated`,
`migrate_at_start` and `start_schema`, which the entry points call in place of
`engine.migrate()`.

Slim install: the engine's heavy packages are optional. `ego-os-core` declares two
extras, `graph` (igraph, leidenalg) and `server` (FastAPI, Starlette, uvicorn), with the
bounds those packages had as requirements, and `ego-os` declares the same two, each
asking the engine for the extra of the same name at the same version; `server` of
`ego-os` also brings `ego-os-mcp` and the `mcp` library, which requires uvicorn and
Starlette itself. An install of `ego-os` without extras holds the engine, the search
strategies, the connectors and the `kb` command, and none of igraph, leidenalg, FastAPI,
Starlette, uvicorn, `mcp` or `ego-os-mcp`. Every module of it imports: a module that uses
an optional package binds a stand-in when the package is absent (the new
`kb_core.extras`), so its constants and its functions that need no extra keep working,
`signed_headers` for a pushed request among them. A feature whose extra is missing never
runs without it and never skips quietly. `kb-consolidate`, `kb-mcp-consolidated`,
`kb-dashboard-api`, `kb-agent-gateway`, and `kb-mcp-ingestd` with the receiver enabled
exit with status 1 and one line before they open a database; the consolidation daemon in
particular stops at start, where a missing package inside its loop would have failed
every pass while the daemon kept running. Building the receiver, the gateway or the
dashboard application from Python raises `kb_core.extras.MissingExtra`, an `ImportError`,
with the same line. The line names the requirement to install, such as `ego-os[graph]`,
and no install command, because none of the packages is on a package index. Where the
engine was installed without `ego-os`, the requirement it names is the engine's own,
`ego-os-core[graph]`. For the push receiver the line says what switched it on: the
`kb.toml` setting, or, where no `kb.toml` is used and the receiver is on by default, the
variable that switches it off (`KB_INGEST_RECEIVER=0`), which `kb serve` also gives as
the way to run without.
`kb-mcp-ingestd` with the receiver off, `kb-mcp-reanalyzed`, `kb-mcp-entity-resolved`,
`kb-mcp-sync`, `kb-consolidate --list` (which reads the stored concepts and runs no
pass), `kb config` and `kb sync` need no extra. The dashboard API, `kb-run`, the
tenant commands, the backup and the health check stay in `ego-os-core`. In a checkout
every package's dev group installs the extras, so `uv sync` gives the environment it
gave before, and `scripts/ci/python-compat.sh` names each package's extras on its
install line so the lowest pass still runs the declared lower bounds of FastAPI,
Starlette and leidenalg. `KB_SDK/scripts/build_wheels.py` accepts a sibling in an extra
only as `<name>[<extras>]==<version>`.

Licenses: `ego-os-core` no longer requires html2text (GPL-3.0-or-later), which nothing in
the five packages imports, so an install without extras holds no GPL-licensed package.
The license table in the root README says which install brings each copyleft package,
and what each extra adds. An install test reads the license every installed
distribution declares (its license expression, its license classifiers, or else its
license text) and fails when the install without extras holds one under the GPL or the
AGPL, or one that declares no license at all, and when the table leaves out a copyleft
package an install holds. NOTICE points at that section by its heading.

Push signing: what a sender and the push receiver share to sign a pushed request is
defined in the new module `kb_core.ingest.signing`, which imports only the standard
library: `sign`, `signed_headers`, the header names `HDR_TS` and `HDR_SIG`, the skew
window `MAX_SKEW_S`, and `ReplayCache` with `REPLAY_CACHE_MAX`. The old import paths
still work and give the same objects: `sign` and `signed_headers` from
`kb_core.ingest.receiver`, and `ReplayCache`, `REPLAY_CACHE_MAX`, `MAX_SKEW_S`, `HDR_TS`
and `HDR_SIG` from `kb_core.gateway.auth`. The signature itself did not change, and a
test now holds it to a known answer without needing openssl. Importing
`kb_core.ingest.receiver` no longer loads the tenant gateway (`kb_core.gateway`): the
receiver took those names from the gateway's module before, and the gateway now takes
them from the receiver's side. The gateway's own scheme, which also signs a nonce and
the query string, stays in `kb_core.gateway.auth`.

Boundary and headless tests: the install tests hold an install without extras to named
lists, each compared for equality with what the built wheels and that install contain, so
a list fails when it grows and when an entry goes stale. One names every module that
imports a package only an extra brings: each must import without the extra and bind the
stand-in of `kb_core.extras`, and every command that needs an extra must exit with status
1 and the one line. One names every import of an app-extension module (the dashboard API,
tenant hosting, the backup, the health check, the stack runner, the skill library, the
publishing tools) from the rest of the code. One names the commands and modules of those
parts that an install without extras still carries, `kb-dashboard-api`, `kb-run`,
`kb-tenant`, `kb-agent-gateway`, `kb-backup`, `kb-healthcheck`, `kb-library`,
`kb-publish`, `kb-check-publishable` and `kb-import-pr` among them; they are to leave the
headless install in a later release, and until then the lists may not grow. The same
tests check that no wheel holds a file of a user interface and that `kb` has no `up`
command. Nothing an install holds or a command does changed with these tests.

`KB_VENV` in `KB_Core/.env` makes `kb-svc.sh` run the Python services from an environment
that holds an installed engine (a release, or a pinned commit) instead of the checkout's
own `KB_Core/.venv` and `KB_MCP/.venv`. The script never installs into it, and a service
whose command it lacks refuses to start. Unset, nothing changes. See `docs/operations.md`,
"Running from an installed engine".

Typed config: an install can describe itself in one validated `kb.toml` (database,
sources, ingest tick and receiver, the local MCP listener, the embedding switch, and the
paths of the policy, routing and enrichment files), named with `KB_CONFIG`; template
`KB_Core/kb.toml.example`. `python -m kb_core.config check` validates it and
`python -m kb_core.config show` prints every resolved value with where it came from.
Secrets are written as references to a variable and are never printed. An install with no
`kb.toml` keeps reading `sources.toml` and the environment as before.
`EngineConfig.model_json_schema()` describes the file for a settings panel: a secret appears
as the `{ env = "NAME" }` reference a file holds, `every` and `tick` take a number of seconds
or a duration string, and `every` defaults to `"5m"`, a value the loader reads back.
`ego-os-core` and `ego-os-connectors` require pydantic 2.10.4 or newer, the first release
with the schema arguments the config models use; an older pydantic could not import them.
A refused source option says where its value was set: `(set by NAME)` for a variable, or
`(set in <file>)` for a `sources.toml`.
A `[files] policy` file that does not exist is reported against that key and the
`kb.toml`, not against `KB_POLICY_CONFIG`, by the engine, `kb serve` and `kb config`.

`Engine` (`kb_core.engine`) is the single entry point: every daemon, command and server,
the MCP server included, opens its database pool and builds its `KnowledgeBase` through
`Engine.open`, and a test enforces that nothing else constructs one.
`Engine.open(env=...)` reads the policy file and the prompt directory from the environment
it is given, where the process's own environment used to decide them.
The ingest daemon builds its sources before it migrates, so a source it cannot build is one
`[ingestd] config:` line and exit 1 with nothing migrated, and its line saying the push
receiver is off names the setting that turned it off.
The dashboard API checks a named `kb.toml` once at start and stops with one line on a file
that will not load or that names a schema no engine opens with, where every owner request
used to fail on it; a refused owner preference is found before any pool is opened.
The advice for a missing `ego-os-connectors` names the project to run `uv sync` in.

Sources are declared in config: a `[[source]]` entry names a connector by import path
with its schedule and options, each connector validates its own options, and the
built-in Obsidian, vault and webhook connectors declare theirs. A new connector needs no
change to the engine. The MCP `sync_source` tool and `kb-mcp-sync` run any configured
pull source through the engine; `kb-mcp-sync` takes `--source NAME` (default `obsidian`)
and answers a name that is not configured with the names that are.

The connector contract is `kb_core.connectors`: `Adapter`, `PushDecoder`, `Ingestor`,
`SyncResult`, the identity strategies, `Record`, and `RecordDecoder`, the built-in JSON
push decoder, which is usable under any source name. The Obsidian, vault and git-identity
connectors moved to a new package, `KB_Connectors/` (distribution `ego-os-connectors`,
import `kb_connectors`), which the engine names by import path and never imports.
`ego-os-mcp` and `ego-os-agent` depend on it, and a checkout's `uv sync` in `KB_Core`
installs it.

Default files ship in the wheel: `inference.toml`, `enrichment.toml`, `prompts/` and
`schemas/` are packaged with `ego-os-core` and found from any working directory. A
prompt or schema is looked for beside the enrichment file in use and then among the
shipped ones, so an install that names an enrichment file of its own may bring every
prompt, only the ones it changes, or none.
Only a file under `prompts/` or `schemas/` falls back to a shipped copy, in a checkout as
in a wheel: a pass that names any other file gets no engine file in its place.

A dedicated schema: `[database] schema` names the schema the engine keeps every table in
(`kb` when a `kb.toml` leaves the key out), so an engine can share a database with another
application and create, read, alter, dump and drop nothing outside its schema.
`schema = "public"`, and every install with no `kb.toml`, is untouched: the same
connections, the same migration statements, the same whole-database backup. `[database]
mode` says who installs what: `managed` may create a missing extension and its schema,
`integrated` creates only its schema and never an extension. An engine in a schema of its
own runs a start-up check that reads only the catalog and refuses, with the SQL to run or
the setting to change, a missing extension it may not create, an earlier install found in
`public` (existing databases are never moved), and a role that owns or was granted
anything on another application's tables; a schema it may not create is refused the same
way before the first migration. A process started without the `KB_CONFIG` that names
that schema runs as an install in `public`; its first migrate there refuses to build a
second engine beside the first, and a database that holds two is refused with both named.
A program that embeds the engine and hands it its own pool or connection gets the same
check: being on the engine's search path already is not enough, and any further schema it
left on that path must hold nothing of its own that the role can reach.
A role with no `USAGE` on a schema of its path, the engine's or the extensions', is refused
when the engine opens, with the `GRANT` an administrator runs, instead of failing on its
first table or vector.
A first migrate in a schema other than `public` refuses, creating nothing, when another
schema of the database already holds the engine, and names that schema.
A connection handed to the engine must hold no temporary table named like an engine table:
Postgres reads those first, and the start-up check does not look at them.
`kb-backup run` dumps such an engine as its schema alone. A `kb.toml` it cannot use fails
only the owner's dump (the tenants are dumped, retention runs, the run exits 1), and a run
of one tenant database does not read the file.
`kb-backup restore` restores a schema archive inside that schema without dropping it, and
`restore --schema NAME` refuses any other kind of archive before it writes anything.
`kb-healthcheck` reads the engine's tables in that schema, and the dashboard's table
browser shows only that schema. One engine per database is supported: notification
channels and advisory locks are database-wide.
The engine's path is a setting of each connection, so it connects directly or through a
pooler in session mode. Recipe: `docs/setup/recipes/shared-database.md`.

A swappable embedder: `[task.embed]` in `inference.toml` may route to a new provider,
`openai-compatible`, a remote `/embeddings` endpoint (the same provider also serves
completion tasks: the first entry of this section). For the embedder its block takes
`url`, `model` and `dimensions` (which must be 1024), and optionally `api_key` (written as
`{ env = "NAME" }`; the key is read from that variable and never printed),
`query_instruction`, `confidence_strong` with `confidence_weak`, and `send_dimensions`.
It is opt-in and sends note text, entity and concept descriptions and search queries to
that provider; the shipped routing still embeds with the local server. Each database now
records the embedder that made its vectors (provider, model, width and query
instruction), written by the first embed that stores a vector, and an embedder that is
not the recorded one is refused: the refusal is printed once per process, notes are still
ingested and enriched but get no vector, entity and concept work carries on, search
answers keyword-only, and nothing is marked failed. Changing the embedder of a populated
database is not supported. A process is no longer refused because another stored the
first vectors of the same remote embedder while it was checking. A note that already had
a vector and was edited while its embedder was refused keeps its previous vector until
re-analysis next visits it. A database populated before this release holds no record: the
local embedder adopts its vectors on the first embed, and a remote embedder is refused on
it, so a remote embedder is for a new database. Search confidence has a new level,
`uncalibrated`, for an embedder with no measured thresholds of its own: the best
similarity is reported and not judged, and the local model's thresholds are never applied
to another model. `Engine.embedder()` returns the install's embedder
(`Engine.embedder(writes=False)` for a search query or a preview, which is compared with
the database's record and never writes it), and every embedder
a shipped process uses is built by one factory (`kb_core.embedder.build_embedder`), which
also refuses a vector that is not 1024 values wide; a test enforces that nothing else
builds one. The embedding switch (`[embedding] enabled`, `KB_EMBED_ENABLED`) covers note
vectors only, as it always has: entity, concept and query text is embedded, and with a
remote embedder sent, whatever it says. On a host that serves tenants the owner's and the
tenants' routing files must name the same embedder. Recipe:
`docs/setup/recipes/remote-embedder.md`.

The engine as an installed package: a new package, `KB_SDK/` (distribution `ego-os`,
import `ego_os`), is the one thing a host application installs. It depends on
`ego-os-core`, `ego-os-retrieval`, `ego-os-mcp` and `ego-os-connectors`, re-exports
`Engine` and the config models, and adds the `kb` command:

- `kb serve` checks the config, migrates the database, then supervises the ingest,
  re-analysis, entity and concept daemons and a local MCP listener in the foreground. It
  refuses, before anything starts, whatever would leave a service restarting for ever (an
  invalid config or source, an unset database URL variable, a weak receiver key, a
  listener host other than `127.0.0.1`, `localhost` or `::1`, a port in use, an invalid
  routing file, a policy file, enrichment file or prompt that does not load), warns
  about an inference provider that does not answer, and does not restart a service that
  exits with status 0. `--only` and `--except` choose the services. It starts neither
  the dashboard API nor the local inference server. Each service is started with
  Python's `-P`, so it imports what the `kb` command itself can import and nothing from
  the working directory; a connector kept there goes on `PYTHONPATH`. The exit status is
  1, not 0, when no service is left running and one of them did not finish cleanly.
  `python -m ego_os` leaves the working directory off its import path too, so its checks
  no longer accept a connector the services cannot import.
  A routing, policy or enrichment file that does not load is refused in one line with
  exit status 1, never a traceback.
  With the re-analysis daemon selected, an enrichment file that has some but not all of
  the passes a re-crawl needs is refused, as the daemon itself would refuse it.
  A stop signal that arrives while `kb serve` is collecting its finished services no
  longer hangs it.
- `kb mcp` runs the stdio MCP server against the database the config names. Unlike
  `kb-mcp`, it requires the variable the config reads the database URL from and refuses
  to start without it: it never falls back to the local address `kb-mcp` builds from
  `DB_HOST_PORT` and `KB_APP_USER`, so it cannot serve a database other than the one
  `kb sync` filled. `kb-mcp` under its own name is unchanged.
- `kb mcp --attach` relays a stdio MCP client to the listener `kb serve` runs. It opens
  no database and loads no database driver, so any number of agents can share one server.
  No address it writes to stderr holds a credential typed into `--url`: every address is
  printed as scheme, host, port and path, in its own messages and in the libraries' logs.
  A password, query value or fragment of six characters or more is also removed wherever
  else it stands; a shorter one quoted by itself outside an address is left, so that a
  value such as `1` does not garble every message.
- `kb config check` and `kb config show` validate the config and print every resolved
  value; `kb sync SOURCE` runs one pull of a configured source.

The `kb` command reads `kb.toml` in its working directory when no file is named; every
older command still reads one only when `KB_CONFIG` or an argument names it. `ego-os`
installs with uv from a git URL (`ego-os @ git+<repository>#subdirectory=KB_SDK`), which
takes the four sibling packages from the same commit, or from five wheels built from a
checkout; neither needs a checkout to run. From the git URL pip cannot resolve the
sibling packages; it installs the five wheel files, as "Release readiness" above says.
Nothing is published to a package index. Quickstart: `docs/setup/sdk-quickstart.md`.

Changed behaviour: a process that resolves the config at start (the ingest daemon, the
re-analysis daemon, `kb-mcp`, `kb-mcp-sync`) now rejects a malformed variable or
`sources.toml` there instead of at first use. `kb-mcp` parses a `sources.toml` it can see, which it used to
ignore. A tenant whose policy file is unreadable fails before a pool is opened. With no
`enrichment.toml` or `inference.toml` in the working directory the shipped one is used,
so a process started outside `KB_Core/` now finds the shipped prompts and passes instead
of none. An enrichment file named with `KB_ENRICHMENT_CONFIG` that has no `prompts/` or
`schemas/` file beside it used to stop the ingest daemon at start (the meaning judge's
prompt was not found); the shipped file is now read instead, and a file that is beside
it still wins. `kb-run` reports a service it could not start at all (`cannot start
<name>: ...`) and tries again with its usual delay, where the service used to be dropped
without a line. A source may not be named `enrichment`, `promotion`, `agent`, `tree` or
`entity`. A `sources.toml` that exists and cannot be read is reported as a config error
naming the file, where it used to end in a bare `OSError`. Where `sync_source` and
`kb-mcp-sync` can see a `sources.toml` (the working directory, or `KB_SOURCES_CONFIG`)
they now honour it: `[obsidian] enabled = false` makes the source not configured, the
file's `layer` and `stamp` beat the variables, and `is_enrichable = false` leaves synced
notes unqueued. In a `kb.toml` boot they no longer read the `KB_OBSIDIAN_*` variables.
`kb-mcp-sync --vault` is refused when the config declares its own sources. `kb-mcp-sync`
rejects a malformed variable or `sources.toml` before it connects, and run from
`KB_Core/` it reads the `sources.toml` there. `kb-mcp` no longer stops at start on a
vault layer it cannot use; the `sync_source` call reports it. A process builds all its
enabled sources together, so one connector that cannot be imported stops `sync_source`
and `kb-mcp-sync` for every name, not only its own.
`kb_core.adapters.base`, `kb_core.adapters.identity` and `kb_core.adapters.webhook` are
deprecated re-exports of `kb_core.connectors` for one release. `kb_core.adapters.obsidian`,
`kb_core.adapters.vault` and `kb_core.adapters.git` raise `ImportError` naming
`kb_connectors.obsidian`, `kb_connectors.vault` and `kb_connectors.git`. After updating a
checkout run `uv sync` in `KB_Core` and `KB_MCP` and reinstall `kb-agent`: existing
environments are not re-synced by themselves, and a source that needs the package is
otherwise refused with `ego-os-connectors is not installed`. `check` now refuses a vault
layer with no usable character. An install in `public` now learns of a missing extension
before its first migration, with the statement to run, where it used to fail with a
database error part-way through the migration files; `pg_trgm` is created by the docker
init script (`KB_Core/db/init/`) and the CI preparation script
(`scripts/ci/prepare_test_dbs.py`) too, so no migration has to install an extension.
`kb-mcp` now reads `inference.toml` at start, so an invalid routing file, or a remote
embedder whose key variable is not set, stops it as it stops the daemons, before it
connects to the database. `kb-svc.sh` resolves a relative `KB_INFERENCE_ROUTING` from
`.env` against `KB_Core` for every service, so `kb-mcp`, which runs from `KB_MCP`, reads
the same file as the daemons. `kb-embed-backfill` on a database whose migrations are
behind stops and says so; start a service first. A vector of the
wrong width from the local server (`OLLAMA_EMBED_DIMENSIONS` set) is refused and skipped,
where each note used to be marked failed by the database; those notes need
`kb-embed-backfill --enriched-only` once the server is fixed. `--enriched-only` is new: it
embeds only the notes that finished enrichment without a vector, which is what a refused
embedder leaves behind, and also every note enriched while the embedding switch was off.
With no flag the command is unchanged and embeds every node that has no vector: folders,
entity nodes, the notes of a source with `is_enrichable = false` and the memories written
through `add_memory` too. `kb-embed-backfill` stops before it connects when a remote
embedder's key variable is not set. The routing error and the guides no longer say that
`kb-embed-backfill` re-embeds a database: it only fills missing vectors. An existing
install prints one adoption line on its first embed after updating.
`kb-healthcheck` and the dashboard API's `/healthz` now follow the inference routing: the
local inference server is required only when some task routes to `local`, and is reported
as `unused` when none does. `kb-healthcheck` also asks a routed remote embedder whether it
answers, with one `GET <url>/models` that carries the key and no text; `/healthz` never
contacts a remote embedder. An install with the shipped routing (`embed` routes to
`local`) sees no change in either. The local MCP listener now states its own `Host`
allowlist when it is bound to `127.0.0.1`, `localhost` or `::1`, instead of relying on the
MCP library's default; the values are the same, so its behaviour does not change.
`kb-run` started outside a checkout exits with status 2 and names `kb serve`, where it
used to restart a failing script for ever.

Prompt preferences: a typed `[preferences]` section in `kb.toml` (or
`EngineConfig(preferences=Preferences(...))`) steers the model's jobs for an install's
material within limits. A host can describe what the knowledge base holds, add up to 16
entity categories to the shipped eight, name kinds of thing to prioritize or to score low,
give its own example names for the confidence bands, shorten entity descriptions and
concept names, set how many sentences a concept description has and what it and an entity
description stress, and replace the example document kinds. The engine writes every
sentence: each value is rendered at a fixed `{{pref:NAME}}` line in a shipped system
prompt, and no setting takes prompt text, a file name or a position. Every value is
checked when the config is read, by `kb config check`, `kb serve` and `Engine.open`, with
the setting named; a preference that would be silently overruled (an overlay or a copied
prompt without its line, an enrichment file without the pass, a policy file with its own
`[taxonomy]`) is refused when the engine is built and by both commands. An install without
the section sends the prompts it sent before, byte for byte, and reads no extra file. A
tenant engine always gets the shipped prompts. `kb config show --prompts` prints the size
of every system prompt as sent and the overlay files in use, and
`kb config show --prompt NAME` prints the text in force. Recipe:
`docs/setup/recipes/preferences.md`.
An install's own example names replace the confidence examples only in the entity
extraction prompt's own text, and are refused at start where the extraction pass would
not render them (a system prompt of another name, or the examples reached through a
nested include). A pass whose `user_file` is a `*.system.md` prompt has its preference
lines refused instead of rendered into the user template.
`kb config check` and `kb config show --prompts` report an enrichment file of the wrong
shape, or a prompt that cannot be read, in one line instead of a traceback, and
`show --prompts` lists an overlay file whose name is no prompt's instead of refusing the
install.
Prioritize and deprioritize phrases are compared ignoring hyphens as well as case and
spacing, and an example name repeated within one confidence band is refused like one
repeated across bands.
`kb-mcp-sync` refuses a preference the engine would refuse in one line and exit 1, before
it opens the database, where it used to migrate first and stop with a traceback.

`[enrichment] llm_passes = false` in `kb.toml` (or
`EngineConfig(enrichment=Enrichment(llm_passes=False))`) embeds and searches with no LLM
pass and no enrichment file: no enrichment file or prompt is read, the ingest daemon makes
no completion call, `kb serve` starts `ingest` and `mcp` and
refuses `--only` naming `reanalyze`, `resolve` or `consolidate`, those three daemons refuse
to start, and a set `[preferences]` value is refused as having nowhere to render.
`kb config show` prints the key only when it is `false`. A `kb.toml` that leaves the key
out has it `false`, and an install with no `kb.toml` has the passes on, as before: the
entry on `[enrichment] llm_passes` near the top of this section.

`kb config check` names where a refused value was set when the `kb.toml` did not write it,
as the daemons do: `(set by NAME)` for a variable, `(set in <file>)` for a `sources.toml`.

`kb-tenant create` and `kb-tenant create-db` refuse in one line, before any statement, when
the owner's `kb.toml` sets `[database] mode = "integrated"`: they would revoke `CONNECT` on
the host application's database.

`kb-embed-backfill --stale` embeds again every vector made from older text, such as that of
a note edited while the embedder was refused, which kept its previous vector until
re-analysis visited it. It walks the nodes that have a vector through the embedding
enricher's own content-hash check, uses the same embedder and identity check as the other
forms, prints how many it checked and re-embedded, and is refused together with
`--enriched-only`.

A `kb.toml` that does not load no longer stops the dashboard API for the tenants: while
the registry has an enabled tenant the API starts, serves each tenant as before, and answers
every owner request with a 503 that gives the reason, without opening the owner's engine.
With no enabled tenant it stops at start as before.

`kb serve` proves a remote embedder before it starts anything: when `embed` routes to one
and embedding is on, it sends one real embed of one fixed text, and an endpoint that
rejects it (HTTP 400, 401, 403, 404) or answers with a vector of another width than 1024
refuses the start in one line naming the endpoint and the status. An endpoint that does not
answer is still only a warning. `kb-healthcheck` is unchanged.

An enrichment file whose reply shape (a pass's `schema_file`) uses a JSON Schema keyword
the engine cannot check is refused when the passes are loaded, with the pass, the schema
file, the place in the shape and the keyword named. The engine checks `type`,
`properties`, `items` (one shape for every item) and `required`. It accepts `enum`,
`const`, `minLength`, `maxLength`, `pattern`, `format`, `minItems`, `maxItems`,
`uniqueItems`, `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`,
`additionalProperties`, `minProperties`, `maxProperties`, `description`, `title`,
`default`, `examples`, `$schema`, `$id` and `$comment` without enforcing them. Any other
keyword, such as `anyOf`, `oneOf`, `allOf`, `not`, `$ref` or `patternProperties`, and a
`type` that is not a JSON type, is refused. A shape whose type contradicts what the engine
reads for the pass's target, such as class discovery items declared as text where the
engine reads objects with a `name`, is refused the same way, naming the pass, the file and
the place: no reply that names anything there could be used, so every note with
something to name would spend its tries on it. A shape that
adds keys, or says nothing about a key the engine reads, still loads. Every shipped shape
passes.

A new table, `llm_call_attempts` (migration `0063`, additive: one `CREATE TABLE`, nothing
else touched), holds one row per subject of a per-tick model call whose reply could not be
used: the call, the subject (a candidate's name, a pair of entity ids, an entity id), the
route (`provider:model`), the number of bad replies in a row, the last reason and when. A
usable reply deletes the row and `kb-reset-entities` empties the table. Each failure
written first deletes the rows 30 days past their last failure, which hold nothing any
more, so rows of subjects that are gone do not pile up. A new `ingest_log`
event, `reply_malformed`, is one bad reply: its `detail` holds the call, the route, the
subject and the reason (the place in the reply and what was expected there, never text
from the reply), plus `cut_off` for a reply cut at the token limit and `brake` for one
that ended ten bad replies in a row on its route. The row carries the note's identity when
the subject is a note, else the nil UUID and the source name `enrichment`. The stuck ingest
records banner and its Dismiss ignore these rows when they look for a record's latest
event.

A model reply that cannot be used fails its try, not the note: the note is still embedded,
and is retried under the same limit and waits as a timeout (three tries per version of the
note, 10 and 40 minutes apart, `KB_ENRICH_MAX_ATTEMPTS` and
`KB_ENRICH_RETRY_BACKOFF_MINUTES`), shared by every provider and model the passes use now;
a failure on a model no pass uses any more is not counted, so a changed model starts
again. The ingest daemon's retry sweep counts the same tries, so the second wait is 40
minutes and the re-queue is logged as the third attempt also when the two failures were on
two models. After the last try, or at once for a reply cut off at the token limit, the note is
done with the failed pass named on its `enrichment_done` row and recorded as attempted, so
it runs again when the note or its vocabulary changes. The passes after it, which never
ran, are left due for re-analysis (entity extraction, the document kind, the gate), also
for a note enriched before and then edited. Re-analysis records a
bad reply as a failed re-analysis in one line without a traceback, and `kb-healthcheck`
leaves bad replies out of its "provider may be down" alarm, counting them as
`enrichment_failed_bad_reply_last_1h`.

The five enrichment passes (the gate, class discovery, classification, entity extraction
and the document kind) check their reply before they write, and a reply that fails is
recorded as one `reply_malformed` row and changes nothing for that pass; what earlier
passes of the same run wrote stays. An extraction reply with no `entities` list (`{}`,
`"entities": null`, a list at the root), or with an entity that has no `name`, no longer
removes a note's entity candidates; an empty list still does. A discovery reply with a
class that has no `name` is refused the same way. A gate reply needs both `noise` and `stale`, as true or false: the
texts `"true"` and `"false"` and a reply with one flag are refused, where they used to
leave the note as it was. A value of the wrong JSON type that used to be skipped or
defaulted (a class name that is not text, a discovery item given as a bare name, `types`
that is not a list, a role or a date that is not text) now fails the reply under a shape
that declares the type, as every shipped shape does. Enums, lengths, counts and extra keys
are still not checked. A note's earlier class votes and class links are cleared beside the
first valid reply that replaces them instead of before the first entity pass, so a bad
reply leaves them in place; the class list each prompt sees is unchanged. The votes are
cleared together, so the votes a note's last extraction cast for the types it coined go
with a valid discovery reply even when that run's extraction then fails on every try (the
discovery pass's own votes are staged again at once). Those votes stay away, and do not
count toward their classes' recurrence, until extraction next gives a valid reply: when the
note changes, or when re-analysis asks extraction again after the class vocabulary moves.
Before the passes checked their replies these votes were deleted the same way, up front. A
reply that the
local inference server or the Anthropic API reports as cut off at the token limit is
refused when a shape was asked for. A pass with a shape and the `tags` target now takes
its tags only from a JSON list; the comma-separated reading is for a pass with no shape.

The three model calls that run on every tick no longer act on a reply they cannot use.
The meaning judge holds a name, neither promoting nor blocking it, on a bad reply or on any
error that is not a provider outage, where it used to promote it; the merge judge skips the
pair and goes on with the next one, where a bad reply used to end the pass, and prints once
per sweep how many pairs a call that failed another way (a timeout) skipped, with the error
types; an error while it reads the entities still ends the pass and holds no pair; the describer
leaves the entity blank, and a draft it cannot store (blank, or too long) counts as a bad
reply and as one of the entity's tries, though not toward the pause below, since the
provider answered as asked. Each name, pair or entity gets three tries with the enrichment lane's waits (10 and
40 minutes apart by default, `KB_ENRICH_MAX_ATTEMPTS` and
`KB_ENRICH_RETRY_BACKOFF_MINUTES`), counted in `llm_call_attempts`, and is then left alone
for 30 days or until its route changes (one whose tries all failed while the provider's
model was unknown waits the 30 days); a reply cut off at the token limit uses up all
three at once. The describer's selection leaves held entities out before its limit, so
they cannot crowd out the rest. `kb-denoise-instances` never demotes an instance on a bad
reply and records it. Ten bad replies in a row on one route, each within an hour of the
one before, pause its provider for an hour; the concept curation box and a consolidation
preview, which records nothing, neither count toward that pause nor clear the count. A
failure stamped with an unknown model (`local:?`, when the local server's model name could
not be read) counts as one on that provider's model for every count of tries and for that
pause. The three per-tick calls read their route only when there is a name, pair or blank
entity to consider, so a tick with none sends no request to the local server. The texts `"true"` and `"false"` are no longer read as a verdict by either judge; a
null `reason` is read as none, where it used to be stored as the text "None".

The concept labeller, the area labeller and the concept curation box read their reply
through the same check. The labellers fall back on a bad reply as on any failed call (the
previous or a placeholder name), count it per pass as before and keep no limit of tries;
an applied consolidation pass now records each bad reply as a `reply_malformed` row, and a
preview records nothing. A cluster that gets no usable label and has no entity to be
named after is no longer stored as a concept called "unlabeled cluster": the pass leaves
it out, its notes stay in no concept, the new `left_unlabeled` count says how many, and
the next pass asks again. The same holds for `kb-consolidate --no-label`. A concept an
earlier version stored under that name is retired by the first pass that still cannot
label it. A concept label needs `coherent` as true or false and, for a
coherent cluster, `name` as text: the texts `"true"` and `"false"` are no longer read as a
verdict, and an incoherent verdict with no name is still a verdict. A null
`description` from either labeller is read as none, where it used to be stored as the text
"None". The curation box needs `ops`, each with its `op`: a reply without `ops` used to
mean "no ops" and is now the same 503 as any other failure there, recorded as one row; an
op it does not know is still a 503, is not recorded, and its error no longer quotes the op
the model sent.

`kb-healthcheck` reports bad model replies: the counts of the last 24 hours per call and
route as information (`bad_replies`), the notes that ended with a failed pass and the
per-tick subjects at their limit that still wait for their call as the warnings
`bad_reply_notes` and `bad_reply_subjects`, and a route paused for ten bad replies in a row as a problem that
names it, while a tenant's counts are listed under its entry and raise nothing. The
dashboard API's `GET /api/ingest/status` carries the same summary under `bad_replies`.

A note of any source whose text changes while the enrichment lane is working on it is left
queued and processed again on its new text, and the run on the old text is recorded as
neither a completion nor a failure, so it is not one of the new text's tries.
`KnowledgeBase.mark_enriched` and `mark_enrichment_failed` take the content hash the run
claimed the note with (`claimed_hash`, which the lane passes) and return `True` when they
marked the note, and `False` when its hash had moved and they put it back as pending, or
when there is no such note.

The triage gate is never asked about a note an agent wrote (source `agent`, named once as
`kb_core.domain.AGENT_SOURCE`), in the enrichment lane, in re-analysis, in a manual re-crawl
or in the re-analysis backfill, and re-analysis never finds its 30-day clock due for one.
A noise mark an earlier gate left on such a note is cleared the next time it is analysed,
so its entity passes run again. A retired one stays retired until a person revives it.

A note an agent writes or edits (`add_memory`, `update_memory`, the dashboard's new note)
is queued for enrichment in the statement that stores it, when it is created or its title
or text changes, and the enrichment lane then embeds it and runs every pass but the gate,
with no command run. A move, a change of the summary, tags or link alone, and the same
text sent again queue nothing; a note the lane is working on stays with that run and is
queued again when it ends. Each new or changed agent note costs up to four completion
calls and one or two embed calls, the same again for each retry, plus the calls any
analysed note causes later. With a remote embedder, the text of every note an agent writes
or edits now reaches the provider without any command. Agent notes stored before this
version are left as they are until edited. The README's demo names an enrichment file with
no pass (`KB_ENRICHMENT_CONFIG` pointing at `examples/demo-enrichment.toml`) and sets
`KB_EMBED_ENABLED=0`, and the SDK quickstart's first-level `kb.toml` carries
`[enrichment] llm_passes = false` and `[embedding] enabled = false`, so both stay free of
model calls when an agent writes a note. An install that already ran without models
through its sources' settings alone (`is_enrichable = false` or `enrich = false`, as the
earlier demo and the "Running without models" section had it) must add, before updating,
the two settings that section of the operator guide now names: `KB_ENRICHMENT_CONFIG`
pointing at an enrichment file with no pass together with `KB_EMBED_ENABLED=0`, or in a
`kb.toml` `[enrichment] llm_passes = false` with `[embedding] enabled = false`. Without
them a note an agent writes is sent to the configured passes and embedder. The operator
guide, the `kb-embed-backfill` help and the remote-embedder recipe no longer say that
agent notes are never queued.

With `llm_passes = false`, an enrichment file with no pass, or no enricher, a note an
agent writes is embedded only, like every note. An agent note analysed earlier and edited
while no LLM pass runs keeps its earlier document kind and entity links, and its
extraction and document-kind cursors are cleared: when the lane completes an agent note
with no LLM pass and its text is not the one it was last completed on, `EnrichmentWorker`
asks `mark_enriched` for the new `reset_if_text_moved`, which clears those cursors, so
re-analysis runs those two passes once the passes are back. A note completed again on
unchanged text keeps its cursors, and a note of any other source settles as before.

Migration `0064_revive_gated_agent_notes.sql` changes rows, the only data change of this
release: once per database, each tenant's included, it clears `dead_at` and `dead_reason`
of the notes with source `agent` that the triage gate retired, recognised by the stamps of
the run that retired them (in the enrichment lane or in re-analysis), and writes nothing
else, so a revived note keeps its status and is not queued. A note retired by hand, a note
of any other source, and a gate-retired agent note whose enrichment run failed or was
deferred, whose re-analysis run was stopped by a provider outage, that was processed again
since, or that was retired before migration `0022_node_processing.sql` was applied are
left retired; one whose re-analysis run failed after the verdict is revived, since
re-analysis stamps a failed run as it stamps a finished one. Two cases the stamps cannot
show are revived: an agent note retired by hand through the dashboard API's retire route
(which no shipped client calls) between the moment its run's batch was claimed or selected
and the end of its own run, and a note the gate retired that a person then retired again
through that route, which keeps the gate's death time. The operator guide ("Agent notes an
earlier version retired") gives two queries to run before updating: what will be revived,
and which retired agent notes will be left; an operator who retired agent notes through
the API should run the first.

`kb-embed-backfill --queue-agent-notes`, off unless asked for, queues the stored notes
with source `agent` for the enrichment lane, so that the agent notes stored before this
version are embedded and analysed like new ones; it embeds nothing itself, builds no
router or embedder, prints how many it queued, and cannot be combined with `--stale` or
`--enriched-only`. Run it after the services have been restarted on this version: on a
database that has not applied `0064_revive_gated_agent_notes.sql` (read through the new
public `kb_core.db.applied_versions`, which returns the migration versions a database has
recorded) it refuses, queues nothing and exits non-zero, because a note the gate retired
in re-analysis that it queued first would stay retired when the migration ran, once. It
leaves a note already waiting, and one whose latest completion by the enrichment lane
records a model call for its current text without the triage gate, so a second run queues
nothing the first one had analysed. For that, `EnrichmentWorker` names the LLM passes that
ran under `passes` on the `enrichment_done` row of each agent note (a run that asked no
model, and a note of any other source, keeps the row's usual shape), and the flag reads
the row written with the note's latest settle, not the class and kind cursors, which
re-analysis stamps too. A note the lane last settled without asking any model (no passes),
including one analysed earlier and edited while no pass ran, and one analysed earlier and
completed again on the same text with no pass (queued without an edit, by a class block, a
class merge, an exclusion change or the flag itself, while the passes were off), is
therefore queued even after re-analysis has run its extraction and document kind, which is
how such notes get class discovery and classification once the passes are on, and costs no
call while they stay off. A note the lane completed before its row named the passes is
queued once. A failed manual re-crawl or re-analysis backfill of an agent note leaves its
gate clock alone, so it does not make an analysed note read as one the gate judged.

Test suites only: the recorded-output tests of the servers no longer pick a port in
advance. The harness used to bind port 0, close the socket and hand that port to the push
receiver, the agent gateway, the dashboard API and the MCP server over HTTP; another socket
could take it first, and the server then stopped at start with exit status 1 and none of
its lines, which is how the receiver's capture once failed on CI. Each server now binds
port 0 itself and the requests go to the port it bound, the inference address nothing
listens on is held for the whole capture, and a failed run is named by its exit status
first. No product code and no recorded output changed.

Engine internals, no behaviour change: the framing of untrusted text, the 1 MiB cap on a
note's body and summary, and the query-vector recipe moved from `kb_mcp.server` into a new
package, `kb_core.memories` (`framing` and `query`), so that the engine's own memory API can
share them with the MCP server. `kb_mcp.server` still has every name it had for them, as the
same objects, and its query embedder is still built by the engine's one factory for the
database it serves, so it is counted and traced as before. The package is not public. An
`ego-os-mcp` from this release needs the `ego-os-core` of the same release; install the five
wheels together, as always.

Engine internals, no behaviour change: `KnowledgeBase` (not public) gained `add_note`, the
write of a note a program keeps under a key (an agent note labelled from its id, filed
only under folders and never under `entities`, not moved away from nodes beneath it, and
stamped with the time of its first write), and three keywords whose defaults are what the
methods always did, down to the statements they send: `search(track_access=True)`,
`list(after=None)` (keyset paging in the order `list` returns) and
`delete(reconcile=True)`. Nothing calls them yet.

A Python API for memories: `from ego_os import Memories`. `Memories.open()` opens the
engine (the `kb.toml` that `KB_CONFIG` names, else the database `KB_DATABASE_URL` names)
and `Memories(engine)` runs over one the host opened; `add`, `get`, `search`, `list`,
`update` and `delete` are the engine's own write path and search, the ones the MCP tools
use, so a worker and an agent see the same memories. A keyed `add` is safe to repeat and
embeds nothing: the memory is found by its words at once, and by meaning after the ingest
service has embedded it. A search says how good its result is (`confidence`) and how it
ran (`embedder`: `ok`, `off` under `[embedding] enabled = false`, `unavailable`
otherwise), and with `track_access=False` it writes nothing to the memories. Results
hold stored text raw; `to_dict()` and `for_model()` render it inside
`<untrusted-ID>...</untrusted-ID>` frames whose ID no text of the rendering holds, and
`for_model()` is what the README hands a model. The API never migrates: on a schema that
is behind it stops at start with `StartupError`, which names the missing migrations and
`kb migrate`. Arguments are checked before the database is touched, and a verb raises
only `MemoriesError` and its six subclasses. It prints nothing and logs under `kb_core`.
There is no scope, tenant or namespace argument: `under` and a prefix in a key organise
memories and isolate nothing, and the README says so. The engine gained one read-only
helper for it, `kb_core.engine.pending_migration_names` (not public); `Engine` did not
change. `KB_SDK/examples/typed_host/memories_worker.py` is the README's example: the type
check reads it (`scripts/ci/typecheck.sh` names a third file) and the suite runs it.
Nothing an existing install runs changes: no daemon, command or MCP tool calls the new
code, and there is no migration.

The memory API for asyncio hosts: `from ego_os import AsyncMemories`. Awaited,
`AsyncMemories.open()` opens it as `Memories.open()` does, and `AsyncMemories(memories)`
wraps a `Memories` the host built; the six verbs are coroutines that run the `Memories`
verb in a thread pool of the object's own, sized to the database pool (`workers` when the
host shares that pool), so no database call or query embedding blocks the event loop and
the loop's default executor is left to the host. Opening and closing run in threads too,
the caller's context variables (a tracing span among them) reach each call, cancelling a
task drops a queued call but not a running one, and `aclose` waits for running calls
before it closes what `open` opened. Standard library only: no new dependency, and asyncio
is the one event loop supported. `KB_SDK/examples/typed_host/host.py` gains the README's
asyncio example, so the type check reads it. Its tests hold a verb open on an event the
test controls and count turns of the loop, so none depends on how fast the machine is.
Nothing an existing install runs changes.

An HTTP API for reading and searching memories, for a host that is not written in Python
or runs in another process. It is off unless a `kb.toml` says `[http] enabled = true`
(no variable switches it on), needs the `server` extra, and runs as the `http` service
of `kb serve` or directly as `python -m kb_core.httpapi`. `POST /v1/search` takes the
parameters of `Memories.search` as a JSON object and answers what that call returns;
`GET /v1/memories/{id}` and `GET /v1/memories` are `get` and `list`; `GET
/v1/openapi.json` serves the recorded OpenAPI 3.1 file; `GET /healthz` answers without a
credential or the database. There is no write route and no generated `/docs`. With no
`[http] secret` the listener starts only on `127.0.0.1`, `localhost` or `::1`, serves
any local process, and turns away a foreign `Host` (421) or `Origin` (403). With a
secret, every route but `/healthz` needs `Authorization: Bearer <secret>`, compared in
constant time, and a request without it gets one 401 body whatever the reason. A host off
loopback without a secret, a secret whose variable is unset or blank, and a short or
placeholder secret each refuse the start in one line, in `kb serve` and in the module
run directly. It is one shared secret with full read access: there are no per-client
keys and no way to limit a caller to part of the memories. Stored text is framed in
every response unless the request says `frames=false`. A body is at most 64 KiB, a query
4000 characters, a search 50 hits and a listing 100 items; an unknown field in a body or
a query string is refused with 422, and past `[http] max_inflight` requests in flight
(32) the answer is 429 with `Retry-After`. Every error has one shape,
`{"error": {"code": ..., "message": ...}}`, the framework's own 404 and 405 included. The
listener logs under `kb_core.httpapi`: a denied request at WARNING (method, route and
reason, never the credential) and one line per request at INFO (method, route template,
status, duration, kind of caller), which a default run does not print; no line holds a
query, a path, a query string or a memory's text, and uvicorn's access log is off. With
telemetry on, each request is a `kb.http.request` span with `kb.http.route` and
`kb.outcome`, and the search it runs is its child. `kb config show` prints the `http.*`
keys once `http.enabled` is true. The receiver's `require_secret` takes the name of the
variable to put in its message, which is how this listener's refusals name its own; the
receiver's messages are the lines they were. No new dependency and no migration.
`docs/setup/recipes/http-api.md` is the reference, and the quickstart, the operator
guide, `docs/exposure.md` and `SECURITY.md` each say what applies to them. Nothing an
existing install runs changes: with no `kb.toml`, or a `kb.toml` without the table,
`kb serve` starts the services it started and nothing listens on a new port.

## v0.1.0 — first public release

First public snapshot of ego-OS, developed in a private repository since June 2026
(1,280+ commits). This repository is a filtered mirror of that work: one `sync:`
commit per publish (see CONTRIBUTING.md).

Initial open-source cut of ego-OS: KB_Core engine (ingestion, enrichment,
entity/concept layers, dashboard API), KB_Retrieval, KB_MCP server, KB_Inference
(Ollama), KB_Frontend dashboard, host-native `kb-run` supervisor, synthetic eval
sets, cross-platform quickstart.

Skill and agent library: KB_MCP serves your own Claude Code skills and subagent
definitions (search, read, write, hash-bound review; only approved revisions are served),
the dashboard has a Skills | Agents page, and `kb-library sync` keeps each device's
`~/.claude/skills` and `~/.claude/agents` in step with the approved library.

Operations: `kb-backup` (`age`-encrypted `pg_dump`, with restore); `KB_Agent`, a
vault-pushing agent that runs enrichment jobs on its own machine's `claude -p` login.

Agent-driven setup: `docs/setup/README.md` walks an AI agent through standing
up the stack on a folder of Markdown notes (four user decisions, checked
phases); `/setup-kb` skill; recipes for repo-doc mirroring, email, webhook push.

Docs: an invented demo vault (`examples/demo-vault/`) with a no-model, isolated
"Try it in 5 minutes" path; READMEs for KB_Core and KB_MCP; operations and exposure
guides under `docs/`.

Python distributions are named `ego-os-core`, `ego-os-retrieval`, `ego-os-mcp` and
`ego-os-agent` (`kb-mcp` is taken on PyPI, so the `kb-*` names were dropped; nothing is
published to PyPI). Import packages (`kb_core`, `kb_retrieval`, `kb_mcp`, `kb_agent`) and commands
(`kb-run`, `kb-mcp`, `kb-agent`, …) keep their `kb` names. Install from source.
