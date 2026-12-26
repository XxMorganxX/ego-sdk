# KB_SDK

ego-OS as one package: distribution `ego-os`, import package `ego_os`, command `kb`.

The package holds no engine code. The engine is `ego-os-core`, the MCP server is
`ego-os-mcp`, the search strategies are `ego-os-retrieval` and the built-in connectors
are `ego-os-connectors`; this package depends on the engine, the strategies and the
connectors, and on the MCP server when it is installed with the `server` extra, so a
host installs one thing and gets them together. What it adds is the `kb` command and one
place to import the engine's public names from.

This file is the reference for the command. To go from nothing to a running engine with an
agent attached, follow the
[quickstart for a host application](../docs/setup/sdk-quickstart.md): install, the
database (with one command that starts it), `kb.toml`, a connector, `kb config check`, a
first search, `kb serve`, pushing records, `kb mcp --attach`, and what the engine does
with no model, with an embedder and with an LLM. It starts from an empty directory.
To search your own folder of Markdown notes from Claude Code, follow the shorter
[personal quickstart](../docs/setup/personal-quickstart.md) instead.

## Installing

No checkout is needed to run the engine. The default routing file, the enrichment passes,
their prompts and schemas, and the migrations travel inside the packages, and each is
found from any working directory.

The five packages are not on a package index. There are two ways to install them: from
the repository's git URL, with uv, or from wheels built from a checkout, with uv, pip or
Poetry.

**An install without extras is headless.** It holds the engine, the search strategies,
the connectors and the `kb` command: it stores, ingests, enriches, embeds and searches
from Python, and `kb config`, `kb sync` and the daemons that only read and write the
database run in it. It holds no clustering package and nothing that listens on HTTP, and
the engine itself requires no OpenTelemetry package (one can still arrive with another
package: the Anthropic SDK from version 2 requires the OpenTelemetry API, and the engine
allows that version). Three extras add those, written after the name; the two that
commands need are `ego-os[graph,server]`:

| Extra | What it adds | What needs it |
|---|---|---|
| `graph` | igraph and leidenalg, which cluster memories into concepts | the `consolidate` service of `kb serve`, `kb-consolidate` (a pass; `kb-consolidate --list` only reads the stored concepts and needs no extra), `kb-mcp-consolidated` |
| `server` | FastAPI, Starlette and uvicorn; the MCP server (`ego-os-mcp`) and the `mcp` library | the `mcp` service of `kb serve`, `kb mcp`, `kb mcp --attach`, `kb-mcp`; the push receiver (`[ingest] receiver` enabled, in `kb serve` and `kb-mcp-ingestd`); the HTTP API (`[http] enabled = true`, the `http` service of `kb serve`); `kb-dashboard-api`; `kb-agent-gateway` |
| `telemetry` | the OpenTelemetry API (`opentelemetry-api`), for the spans and metrics under [Telemetry](#telemetry) | `[telemetry] enabled = true` in a config; no command needs it otherwise |

Plain `kb serve` runs every service, so it needs both. A command whose extra is not
installed does not start and does not leave the part out: it stops with exit status 1
and one line on stderr that names the extra. Every module still imports without them.
The MCP server is in `server` because the `mcp` library itself requires uvicorn and
Starlette.

**The push receiver is on by default where there is no `kb.toml`.** A `kb.toml` leaves
the receiver off unless it says `[ingest] receiver` enabled. A start configured by the
environment alone has it on unless `KB_INGEST_RECEIVER=0` (the engine's older default,
unchanged). So in an install without extras, `kb-mcp-ingestd` and `kb serve --only ingest`
with no `kb.toml` stop with the line for `server`, which names that variable; set
`KB_INGEST_RECEIVER=0` to run the ingest daemon there without the receiver.

The line names the requirement for the distribution the install holds: `ego-os[graph]`,
`ego-os[server]` or `ego-os[telemetry]`, and `ego-os-core[graph]`, `ego-os-core[server]`
or `ego-os-core[telemetry]` where the engine was installed without `ego-os`. A config
that switches telemetry on where the OpenTelemetry API cannot be imported is refused the
same way, by `kb config check` and by every daemon, command and server that opens an
engine with it (one line on stderr and exit 1, no traceback). The
check asks whether the API can be imported, not whether the extra was named: where another
package has brought the API, such a config is accepted and works.

**Licenses.** An install without extras holds no GPL-licensed package. `graph` brings
two, igraph and leidenalg, so a host that cannot accept the GPL leaves it out; `server`
brings only permissively licensed ones, and so does `telemetry` (the OpenTelemetry API,
under Apache-2.0). The list of each extra's copyleft packages is
under "License" in the [repository README](../README.md#license).

Python 3.11 or newer is required, and the packages are tested on Python 3.11 to 3.14. CI
runs the suites on 3.11 with every dependency a package names at the lowest version its
declared bounds resolve to, on 3.12 and 3.13 at the versions the lock files record, and
on 3.14 at the newest versions the bounds allow (`scripts/ci/python-compat.sh`, run from
the repository root). The lowest version that resolves is the declared lower bound unless
another requirement needs a newer release; the changelog names the bounds where it does.

The versioning policy at the top of [`CHANGELOG.md`](../CHANGELOG.md) says how releases
are numbered, what counts as a breaking change, and when a Python or dependency range
moves; the notes for upgrading from the last release are in the same file.

### From a git URL

Everything, for `kb serve`, an attached agent and the HTTP services:

```bash
uv pip install "ego-os[graph,server] @ git+https://github.com/XxMorganxX/ego-sdk.git#subdirectory=KB_SDK"
```

or, in a project managed by uv:

```bash
uv add "ego-os[graph,server] @ git+https://github.com/XxMorganxX/ego-sdk.git#subdirectory=KB_SDK"
```

The headless engine, without extras:

```bash
uv pip install "ego-os @ git+https://github.com/XxMorganxX/ego-sdk.git#subdirectory=KB_SDK"
```

```bash
uv add "ego-os @ git+https://github.com/XxMorganxX/ego-sdk.git#subdirectory=KB_SDK"
```

`ego-os` is the only name to ask for, with or without extras. uv reads the repository
once and takes `ego-os-core`, `ego-os-retrieval` and `ego-os-connectors`, and
`ego-os-mcp` with the `server` extra, from the same commit, so they always match. To
stay on one revision, name it before the `#`:
`...ego-sdk.git@<tag or commit>#subdirectory=KB_SDK`. `uv add` records the commit in the
project's lockfile either way.

**Do not install from a git URL with pip.** Inside the repository each package names the
siblings it needs as paths beside it, and uv is the installer that follows those. pip
does not read them. It would look the four sibling names up on a package index instead,
where they are not published, and a package that someone else published under one of
those names would be installed in their place. For the same reason, never install a bare
`ego-os-core` (or any sibling) by name, with or without an extra: install `ego-os` from
the repository, or from wheels as below.

### From wheels

Build one wheel per package from a checkout, into a directory outside it. From the
repository root:

```bash
uv run --project KB_SDK --locked python KB_SDK/scripts/build_wheels.py --out-dir ../ego-os-wheels
```

The five packages are released together at one version, and each wheel names the siblings
it needs as `<name>==<version>`. The script refuses to build a tree where that does not
hold, and checks the five wheels it made. They are one set, built together: install them
from one build, on any machine, with the tool your project uses.

Everything is the five files, with the extras written after the file name of `ego-os`:

```bash
uv pip install "../ego-os-wheels/ego_os-0.1.0-py3-none-any.whl[graph,server]" ../ego-os-wheels/ego_os_*.whl
```

```bash
python -m pip install "../ego-os-wheels/ego_os-0.1.0-py3-none-any.whl[graph,server]" ../ego-os-wheels/ego_os_*.whl
```

```bash
poetry add "../ego-os-wheels/ego_os-0.1.0-py3-none-any.whl[graph,server]" ../ego-os-wheels/ego_os_*.whl
```

The first argument is the wheel of `ego-os` by its full file name, with the extras, in
quotes: unquoted, a shell reads the square brackets as a pattern. The second,
`ego_os_*.whl`, matches the four sibling files and not that one.

The headless engine is four files, each by its name, and no extra. `ego_os_mcp` is not
one of them, so do not use `ego_os_*.whl` here: it would bring the MCP server and, with
it, uvicorn and Starlette.

```bash
uv pip install \
  ../ego-os-wheels/ego_os-0.1.0-py3-none-any.whl \
  ../ego-os-wheels/ego_os_core-0.1.0-py3-none-any.whl \
  ../ego-os-wheels/ego_os_retrieval-0.1.0-py3-none-any.whl \
  ../ego-os-wheels/ego_os_connectors-0.1.0-py3-none-any.whl
```

`python -m pip install` and `poetry add` take the same four files in place of
`uv pip install`.

The files are named on the command line on purpose. Given as files, the installer takes
the packages from those files and asks the package index only for their third-party
dependencies. It also holds them to the pins they carry, so a wheel of another version
among them is refused. The pins compare version numbers and nothing else: two sets built
from different commits that carry the same version are not told apart, so keep the files
of one build together. The wheels are pure Python, so one set serves every platform.

**Name the files, never the packages.** Do not give the installer the directory as an
extra place to find packages (pip's "find links" option and the like) while a package
index is also in use, and do not ask for `ego-os` or a sibling by name, with an extra or
without. The installer would then ask the index for all five names, where they are not
published, and could install whatever someone else had published under one of them. To
add an extra to an install that has none, run the recipe for everything again, from the
same build.

### What an install holds

The `kb` command and the engine's older commands (`kb-mcp-sync`, `kb-mcp-ingestd`,
`kb-healthcheck`, `kb-backup` and the rest). The commands that need an extra are in the
table under [Installing](#installing). Each of them is installed either way and says in
one line which extra it needs, except `kb-mcp`: the MCP server's own command comes with
the `server` extra, as the package that holds it does, so an install without that extra
has no such command at all. Three things an install does not hold,
because they belong to a checkout: the dashboard web UI, the local inference server, and
the service scripts `kb-run` starts (outside a checkout `kb-run` says so and names
`kb serve`).

## The `kb` command

```text
kb --version
kb init [--config PATH] [--force | --update] [--database-url-env NAME] [--llm {openai-compatible,anthropic,claude-code,none}] [--embed {openai-compatible,ollama,none}]
kb init [--url URL] [--key-env NAME] [--llm-model MODEL] [--embed-model MODEL] [--embed-dimensions N]
kb init [--notes PATH] [--port N]
kb config check [PATH] [--config PATH]
kb config show  [PATH] [--config PATH] [--json] [--prompts] [--prompt NAME]
kb sync SOURCE [--config PATH] [--no-prune] [--dry-run]
kb migrate [--config PATH] [--list]
kb usage [--config PATH] [--days N] [--json]
kb export FILE [--config PATH] [--force]
kb import FILE [--config PATH]
kb mcp [--config PATH]
kb mcp --attach [--url URL] [--wait SECONDS] [--config PATH]
kb serve [--config PATH] [--only A,B] [--except A,B]
kb doctor [--config PATH]
```

- **`kb init`** writes the config a new install starts from: a `kb.toml` in the working
  directory (or at `--config PATH`) and, when a model is chosen, an `inference.toml`
  beside it. Its three lines above are one command; the second holds the options of an
  OpenAI-compatible endpoint, and the third sets up a folder of Markdown notes. `--llm`
  says what runs the LLM passes and `--embed` what embeds, and each is `none` when nothing is chosen, so `kb init` alone writes an
  install that uses no model. The choices are listed in the order above: an
  OpenAI-compatible endpoint first, because one address (`--url`) and one key
  (`--key-env`) give both the passes (`--llm-model`) and search by meaning
  (`--embed-model`); then the Anthropic API, whose key is always read from
  `ANTHROPIC_API_KEY` and which does not embed; then `claude-code`, your own Claude
  Code login, which needs the `claude` command on the machine and does not embed; then
  `none`. A routing file names one OpenAI-compatible endpoint, so `--llm` and `--embed`
  share it when both choose it.
  `--embed ollama` is that endpoint filled in for an Ollama on this machine, and needs no
  other option: `http://127.0.0.1:11434/v1`, the model `qwen3-embedding:0.6b` and no key.
  `--url`, which must end in `/v1`, and `--embed-model` replace the first two; `--key-env`
  is refused. A `qwen3-embedding` model is written with the `query_instruction` made for
  that family; with another model one line says that search queries are embedded as typed.
  With `--llm openai-compatible` the LLM passes run on Ollama too, and a `--url` other than
  the address above is refused, because it would be a second endpoint (once both run on
  Ollama, `--update --url` moves them together). An Ollama that is
  not running, or does not have the model, does not stop the files being written: a note
  gives the fix (`ollama serve`, `ollama pull qwen3-embedding:0.6b`).
  `--llm claude-code` runs the LLM passes through the `claude` command you installed
  and signed in. Your Claude Code login is for your own KB (your data, on a machine or
  container you run, for your own agents); a product or service that serves other people
  uses an API key (`--llm anthropic` or `--llm openai-compatible`). The command is asked
  whether it is signed in (`claude auth status`). Signed in, by a login in the browser
  or by a token in `CLAUDE_CODE_OAUTH_TOKEN`, the passes are switched on and one line
  says which way. Not found or signed out, the same routing is written with
  `[enrichment] llm_passes = false`, the two ways to sign in are printed (`claude auth
  login`; or `claude setup-token` on a machine with a browser, then
  `CLAUDE_CODE_OAUTH_TOKEN` in the environment of the user that runs `kb serve`), and
  the exit status is 0. Once signed in, set `llm_passes = true` in the `kb.toml`, or
  run `kb init --update --llm claude-code`, which does it and keeps the rest of the file.
  No token is asked for, and none is written or printed.
  The `kb.toml` holds `[database]` (the variable `--database-url-env` names, or
  `KB_DATABASE_URL`; `schema = "kb"`; `mode = "managed"`), `[embedding] enabled`,
  `[enrichment] llm_passes` and, with a routing file, `[files] inference`. Sources and
  an `[mcp]` table are yours to add, unless `--notes` is given.
  `--notes PATH` adds a source named `notes` over that folder, pulled on every tick by
  `kb_connectors.obsidian:ObsidianAdapter`, and an `[mcp]` table for a listener on
  `127.0.0.1`, on port 3000 or `--port N` (which needs `--notes`). The folder is only
  read: the source is written with `stamp = false`, and `true` would write an id into
  each note, so that a moved note keeps its identity. A file or folder whose name holds no
  ASCII letter or digit is skipped, and so is the second of two whose names differ only in
  punctuation: `kb sync notes` lists each. While the folder holds a file or folder of the
  first kind, or one that cannot be read, nothing is removed from the database: a note that
  was deleted or moved, or that came from the folder before `--update`, stays until that file
  has another name or can be read. PATH is written as an absolute path, and one that cannot be
  listed is refused. The source has `enrich = true` when an embedder or an LLM was
  chosen, and with an LLM one line says how many notes the folder holds and what each can
  cost: up to five completion calls, plus the follow-on calls. The output ends with the
  `claude mcp add` command that connects Claude Code to the listener; it is printed and never
  run. The folder is never asked for.
  `--force` replaces the files that are there. `--update` changes them instead: of the
  `kb.toml` only the keys the other options change, so that every table, comment and
  setting a person added stays as it was written, and an option left out keeps its value. The
  name of a key is kept only while the endpoint's scheme, host and port stay the same: a new
  address gets no key until `--key-env` names one, and a line says so. After `--llm none
  --embed none` nothing of the `inference.toml` that is left counts until `--llm` or `--embed`
  names it again. Nothing is asked, and `schema` and `mode` are never changed.
  `inference.toml` is written only when what it routes changes, and only over a file `kb init`
  wrote: one edited by hand is refused, and so is a `kb.toml` laid out in a way the command
  cannot edit (an inline or dotted table), with the line to set by hand. With `--notes` it
  points the source named `notes` at the folder and sets its `enrich`, leaves that source's
  other settings (`stamp` and `enabled` too, with a line when either is in the way), and adds
  the source and the `[mcp]` table when there is none; no other source is changed, and one line
  names those with `enrich = false` when a model is switched on. A file that somebody else
  changed while the command ran is not overwritten: it stops and writes nothing. A changed
  embedder is written with a warning: a database that holds vectors of another embedder
  refuses it and needs to be replaced by a new one. A key, a token and the database URL are
  only ever named, by the variable that holds each: none is asked for, written or printed, an
  option that takes a name takes nothing else, and the variables need not be set yet (the
  command lists the ones that are not). At a terminal it asks for what no option gave, but
  never for the database variable's name when `--notes` or `--embed ollama` is given: it is
  then `KB_DATABASE_URL` unless `--database-url-env` says otherwise. Without one it asks
  nothing, and a missing answer it needs is a usage error that names the option. Both files
  are validated before either is put in place, and the database is not connected to. Every
  vector column is 1024 wide: `--embed-dimensions N` with another number is refused, and when
  the endpoint's key variable is set (or it needs none) one text is embedded to verify the
  model, so an endpoint that rejects the request or returns another width is refused too (a
  model that Ollama does not have is the note above). If no vector came back, the files are
  written and one line says the width was not verified; `kb serve` verifies it at start in any
  case. Exit 0 when the files were written; exit 1, with one `kb init: ...` line on stderr and
  nothing written, for a file that already exists without `--force` or `--update`, an
  `--update` that finds no `kb.toml` or cannot edit the files as above, a `--notes` that is
  not a directory or cannot be listed, a file that cannot be replaced, a width other than
  1024, an endpoint that rejects the embed and a second endpoint beside Ollama; exit 2 for a
  usage error.
- **`kb config check`** validates the config and every enabled source, constructing and
  connecting to nothing. It prints `ok: <path>` and exits 0, or names the first setting
  that is wrong and exits 1. A file that passes is a file the engine opens.
- **`kb config show`** prints the resolved values and where each came from (the file, a
  variable, a default). A secret is shown as its reference, never as its value. A
  preference is printed once something sets it, `enrichment.llm_passes` when it is
  `false` and `database.migrate` when it is `manual`: a `kb.toml` with no `database.migrate`
  line is on `auto`. The `http.*` keys are printed once `http.enabled` is true. `--json`
  prints one object. `--prompts` also prints the size of each system prompt as it is
  sent and the prompt overlay files in use. `--prompt NAME` prints only the system prompt
  `NAME`, exactly as it is sent, and is not taken with `--json` or `--prompts`.
- **`kb sync SOURCE`** runs one pull of a source the config declares and prints one
  summary line, for example `[tickets] upserted=2 deleted=0 errors=0`. `--dry-run`
  writes nothing; `--no-prune` keeps what the source no longer yields. A source that is
  not configured, a push source, and a database URL variable that is not set are usage
  errors (exit 2), reported before anything is written. A name that is not configured
  is answered with the ones that are, for example
  `source not configured: 'ticket' (configured sources: tickets, orders)`. A database the engine refuses
  to start in (a role that reaches the host's tables, a missing extension it may not
  create) is reported as `kb serve` reports it: the problem and its fix on stderr, and
  exit 1, as is a config that switches telemetry on where the OpenTelemetry API cannot be
  imported (one line naming `ego-os[telemetry]`).
- **`kb migrate`** applies the migrations the database lacks and prints each version it
  applied, one per line, or `nothing to apply`. `--list` prints the versions the database
  lacks, or `none pending`, and applies nothing; it exits 0 either way. The command
  applies them whatever `[database] migrate` says: with `migrate = "manual"` it is the
  only command that does (see [Migrations](#migrations) below). Exit 0 when it applied
  or listed; exit 1, with one message on stderr under `kb migrate:`, for a database that
  cannot be reached, one the engine must not install itself in, a migration that
  failed, or a config that switches telemetry on where the OpenTelemetry API cannot be
  imported; exit 2 for a usage error, which includes a config that cannot be read and a
  database URL variable that is not set. No message shows the database URL.
- **`kb usage`** prints the tokens the engine's model and embedding calls used, as each
  provider reported them: one line per UTC day, provider, task and model of the last
  `--days` days (7 unless given), then each provider's total for today against its daily
  ceiling, then every provider pause in force with its reason. `--json` prints the same
  as one JSON object. A call whose tokens the provider did not report is counted as
  unknown and adds none. It only reads, and applies no migration. Exit 0 when it printed;
  exit 1, with one message on stderr under `kb usage:`, for a database that cannot be
  reached, one that has no `llm_usage` table yet (the message names the migration and
  `kb migrate`), a schema that lacks a migration under `migrate = "manual"`, a
  routing file that cannot be read, and a config that switches telemetry on where the
  OpenTelemetry API cannot be imported; exit 2 for a usage error, which includes a config
  that cannot be read, a database URL variable that is not set and a `--days` that is
  not a whole number of one or more. No message shows the database URL. What is counted,
  and how to set a ceiling, is under "LLM spend" in
  [`docs/operations.md`](../docs/operations.md#llm-spend).
- **`kb export FILE`** writes every memory, entity and link of the database to `FILE`,
  one JSON object per line (format `ego-os.portable`, version 1), and prints one line
  with the number of records of each kind. The file holds the notes in clear text and no
  secret; it is written owner-only (`0600`) through a temporary file beside it, and
  never to a standard stream. A `FILE` that exists already is refused unless `--force`
  is given. The command only reads, and refuses a schema that lacks a migration under
  either `[database] migrate` setting. Vectors and concepts are not written: they are
  rebuilt after an import.
- **`kb import FILE`** loads a file `kb export` wrote into a database that holds no
  memory yet, migrating it first as `kb sync` does. Every line is checked before it is
  written and the file is applied whole or not at all; a refused line is named by its
  number. A file of another format version is refused before the database is opened.
  Neither command calls a model. Both exit 0 when done; 1, with one message on stderr
  under `kb export:` or `kb import:`, for a database that cannot be reached, a schema
  that lacks a migration (for `kb import`, under `manual` only), an existing `FILE`
  without `--force`, a record or a line that is refused, a database that already holds
  memories, another format version, and a file that cannot be written or read; and 2
  for a usage error, which includes `-` or a directory for `FILE`. No message shows the
  database URL or a value from the file. The format, what is carried and what is
  rebuilt, and when to use `kb-backup` instead, are in
  [the export recipe](../docs/setup/recipes/portable-export.md).
- **`kb mcp`** runs the MCP server over stdio, for a client that starts the server as a
  subprocess. It is always the stdio server, whatever `[mcp] transport` says: that
  setting belongs to a listener, and a client that spawned this process is waiting on
  its standard streams. A database URL variable that is not set is a usage error
  (exit 2), reported before the server starts.
- **`kb mcp --attach`** starts no server. It relays a client on its standard streams to
  the listener `kb serve` runs, and opens no database. See
  [Attaching an agent](#attaching-an-agent) below.
- **`kb serve`** checks the config, migrates the database and runs the engine's services
  in the foreground until it is stopped. See [`kb serve`](#kb-serve) below.
- **`kb doctor`** says which part of an install works. It checks, in this order, the
  config, the database, its extensions, its migrations, the notes folder of each enabled
  Obsidian source, the embedder (that it answers with a vector of the stored width, and
  that the vectors in the database are its own) and the MCP listener, and prints one line
  for each: `passed`, `failed` with the fix, or `skipped` with the reason. A check that
  needs one that failed is skipped, so one fault is one `failed` line, and
  `kb doctor | grep ^failed` prints what to mend. It only reads: the database connection
  is read-only, nothing is created, migrated or started, and an empty database, which is
  not a fault, is still empty afterwards. Every wait has a limit, whoever goes quiet. When
  nothing listens because `kb serve` would refuse to start, the last line gives its reason.
  The embedder is sent one short fixed text, never a note. Exit 0 when no check failed, 1 when
  one did, 2 for a usage error. A config that cannot be read, one that is not there and a
  database URL variable that is not set are failed checks. No line shows the database URL, a
  password or a key.

`--config` belongs to each subcommand: `kb sync tickets --config kb.toml`, not
`kb --config kb.toml sync tickets`. For `kb init` it names the file to write; for every
other command, the file to read.

### Which database a command opens

`kb sync`, `kb migrate`, `kb usage`, `kb export`, `kb import`, `kb mcp` and `kb serve`
open the database `[database] url` points at, and it is the same one for all seven. With `url = { env = "ORCHARD_KB_DATABASE_URL" }` that variable
is all any of them needs: `kb mcp` hands its value to the server as `KB_DATABASE_URL`,
and `kb serve` hands it to every service it starts the same way. As for every engine
process, a `KB_DATABASE_URL` that is already in the environment is used instead of the
variable the file names.

When the variable is not set, each command stops and names it: `kb sync`, `kb migrate`,
`kb usage`, `kb export`, `kb import` and `kb mcp` with a usage error, `kb serve` with a refusal (exit 1). None goes on to an address built
from other variables. `kb doctor` looks at the same database, and reports the variable as
its failed `database` check.

The engine's own commands (`kb-mcp`, `kb-mcp-ingestd`, `kb-consolidate`,
`kb-embed-backfill` and the rest), started by a process manager with `KB_CONFIG` naming
the file, open that same database: each takes the URL from the variable `[database] url`
names, and stops naming that variable when it is not set. Only an install with no
`kb.toml`, or one whose `kb.toml` keeps the URL in `KB_DATABASE_URL`, has `kb-mcp` and
the dashboard API fall back to `localhost` on `DB_HOST_PORT` as `KB_APP_USER` when that
variable is missing.

### Which config a command reads

In this order:

1. the path given on the command line (`--config PATH`, or `PATH` for `kb config`);
2. the file `KB_CONFIG` names;
3. `kb.toml` in the working directory, when there is one;
4. otherwise no file: the environment and `sources.toml`, as an install without a
   `kb.toml` has always been configured.

Step 3 is the `kb` command's alone. The older commands (`kb-mcp`, `kb-mcp-sync`,
`python -m kb_core.config` and the rest) read a `kb.toml` only when it is named, so a file
that happens to lie in a directory never changes an install that did not ask for it. A
tenant process (`KB_TENANT` naming anyone but the owner) never reads a `kb.toml`, and
`kb` does not look for one there either.

`kb init` reads no config. Its `--config` names the file it writes, `kb.toml` in the
working directory when the option is left out, and when `KB_CONFIG` names another file
it says that the other commands will read that one.

## `kb serve`

```bash
kb serve                          # every service, with ./kb.toml
kb serve --only ingest,mcp        # only these
kb serve --except consolidate     # all but these
```

Runs the engine's services in the foreground, each as a child process of the same Python
that runs `kb`, with its output prefixed by its name:

| Service | What it does |
|---|---|
| `ingest` | pulls the configured sources, runs the push receiver when `[ingest] receiver` is enabled, enriches and embeds |
| `reanalyze` | re-runs enrichment passes over notes whose inputs changed |
| `resolve` | promotes and merges entities |
| `consolidate` | derives concepts |
| `mcp` | the MCP listener, at `http://<[mcp] host>:<[mcp] port>/mcp` |

The dashboard API and the local inference server are not among them. A host whose routing
uses a local inference server runs that server itself and names it in `KB_INFERENCE_URL`.

**One more service, only when the config asks for it.** `http` is the read and search
HTTP API ([The HTTP API](#the-http-api)), at `http://<[http] host>:<[http] port>`. It is
a service only where the config says `[http] enabled = true`: with no `kb.toml`, or with
a `kb.toml` that leaves the table out, `kb serve` starts the five above and nothing
else, and no variable changes that. Enabled, it joins the default selection,
`--except http` leaves it out and `--only http` runs it alone. `--only` naming `http`
while the setting is off is refused in one line with exit status 1. It makes no model
call of its own, so it runs with the LLM passes off as well.

With `[enrichment] llm_passes = false` in the config, or the key left out of a `kb.toml`,
`reanalyze`, `resolve` and
`consolidate` do not run, because they only make model calls: plain `kb serve` starts
`ingest` and `mcp`, `--except` may still name the three, and `--only` naming one of them
is refused in one line with exit status 1.

**The listener is local and unauthenticated.** It is bound to the host and port of
`[mcp]`, and `kb serve` accepts only `127.0.0.1`, `localhost` or `::1` there: for those
the listener turns away any request whose `Host` header does not name this machine,
which is what keeps a web page in a browser on the same machine from reaching it. The
settings of the authenticated public listener (`KB_MCP_AUTH`, `KB_MCP_PUBLIC_HOSTNAME`)
are not passed on to it, and `[mcp] transport` is not consulted.

**Before anything starts** the command checks what would otherwise leave a service
failing and restarting for ever, and stops at the first problem with one line on stderr
and exit status 1:

1. the optional packages the selection needs are installed: the `graph` extra when
   `consolidate` runs, the `server` extra when `mcp` or `http` runs or when `ingest` runs
   with the receiver enabled (see [Installing](#installing)). A service is never left out
   because its packages are missing; the line names the extra and how to run without the
   service;
2. the config and every enabled source, as `kb config check` judges them;
3. the variable the config reads the database URL from is set;
4. the receiver's key (`KB_INGEST_SECRET`, or the variable `[ingest] receiver` names) is
   set and not guessable, when `ingest` runs and the receiver is enabled;
5. `[mcp] host` is one of the three names above, when `mcp` runs. When `http` runs,
   `[http] host` is one of them too unless `[http] secret` is set, and a secret that is
   set resolves to a value that is not guessable;
6. nothing already listens on the listener's port, the receiver's or the HTTP API's;
7. the inference routing file validates, and the key variable of its OpenAI-compatible
   endpoint is set, when, with embedding on, the embedder is that endpoint or, with the
   LLM passes on, a completion task routes to it. Off means nothing is asked for;
8. the policy file loads, and so does what a selected service reads from the enrichment
   file and the prompt directory as it starts: the passes (`ingest`, `reanalyze`), the
   meaning judge's prompt (`ingest`, unless `KB_INSTANCE_MEANING_GATE=off`) and the
   concept and area labellers' prompts (`consolidate`). A prompt or schema that is not
   beside the enrichment file in use is read from the ones shipped with the package, so
   an enrichment file of your own needs none beside it. With the LLM passes off, `ingest`
   reads neither its passes nor the meaning judge's prompt, and neither is checked;
9. the config's `[preferences]`, when any is set: each must have a place to render in the
   prompts the install sends (see
   [`docs/setup/recipes/preferences.md`](../docs/setup/recipes/preferences.md)).

Then it opens the database and applies the pending migrations itself, once. A database
that does not answer, or one the engine must not install itself in, is a refusal as well.
With `[database] migrate = "manual"` it applies nothing: a schema that lacks a migration
is a refusal that names the missing versions and `kb migrate`, and no service is started
(see [Migrations](#migrations)). No message shows the database URL.

**A warning, not a refusal:** an inference provider that the routing sends a task to and
that does not answer (the local inference server, an OpenAI-compatible endpoint) is
reported on stderr as `kb serve: warning: ...`, with the tasks that will fail until it
does. The services start anyway. The question asked of a provider carries no text. With
the LLM passes off the completion tasks are not in use: a provider that only they route
to is not asked, and no warning names them. With embedding off the same holds for
`embed`: the install has no embedder, and nothing is said about the local inference
server the shipped routing names for it.

The `claude` command-line tool is warned about in the same way. With the LLM passes on
and a completion task routed to `claude-cli`, `kb serve` asks the command whether it is
signed in (`claude auth status`, which sends nothing to a model) and prints one line
when it is not found, its sign-in cannot be read, or it is signed out:

```text
kb serve: warning: the claude-cli inference provider is not ready (claude is signed out); tasks that need it: classify_memory, concept_label, ...; they fail until it is; sign in with claude auth login, or set CLAUDE_CODE_OAUTH_TOKEN from claude setup-token
```

When the command is signed in and gives an end of its sign-in within seven days, the
passes run, and the line says that instead of "not ready":

```text
kb serve: warning: the claude-cli inference provider is signed in, with an end in sight (its sign-in ends in 3.0 days (2027-01-12)); tasks that run through it: classify_memory, concept_label, ...; they run until the sign-in ends; sign in again before then with claude auth login, or set CLAUDE_CODE_OAUTH_TOKEN from claude setup-token
```

The services start anyway, and signing in needs no restart. Neither line holds a token
or an address. With the LLM passes off the command is never run.

**While it runs.** A service that fails is restarted, after a delay that doubles up to
thirty seconds, and so is one that could not be started at all (`[kb-serve] cannot start
<name>: ...`). A service that exits with status 0 has finished and is left alone:
`reanalyze` does that when the enrichment file names no pass for it. Ctrl-C, SIGTERM or
closing the terminal stops every service and exits 0, and so does the last service
finishing.

**What each service is given.** The environment `kb serve` was started in, with
`KB_DATABASE_URL` set to the URL the config points at and `KB_CONFIG` set to the config
file in use. The working directory is inherited, but a service does not import from it:
each is started with Python's `-P`, so it imports exactly what the `kb` command itself
can import. A file beside your `kb.toml` that happens to be named like an installed
module (`mcp.py`, `queue.py`, `secrets.py`) therefore cannot stand in for that module in
a service, and a connector is importable by the services exactly when `kb config check`
could import it. A connector that lives in the working directory is put on
`PYTHONPATH`, which the command and every service read alike.

| Exit status | Meaning |
|---|---|
| 0 | stopped by a signal, or every service finished |
| 1 | the start was refused, or no service is left running and one of them did not finish cleanly |
| 2 | usage error: an unknown service name, an empty selection, or a tenant process |

`kb serve` runs the owner's services only. Under `KB_TENANT` naming a tenant it exits 2;
a tenant's services are started from a checkout with `kb-run --tenant <slug>`.

### The HTTP API

A host that is not written in Python, or a second process, reads and searches the
memories over HTTP once the config switches the listener on:

```toml
[http]
enabled = true
host    = "127.0.0.1"                         # the default
port    = 8050                                # the default
secret  = { env = "ORCHARD_HTTP_SECRET" }     # optional on loopback
```

```bash
curl -s http://127.0.0.1:8050/v1/search \
  -H "Authorization: Bearer $ORCHARD_HTTP_SECRET" \
  -H "Content-Type: application/json" \
  -d '{"query": "when does Dana like to meet?"}'
```

| Route | What it answers |
|---|---|
| `POST /v1/search` | the parameters of `Memories.search` as a JSON object; the hits, confidence and embedder state that call returns |
| `GET /v1/memories/{id}` | one memory |
| `GET /v1/memories` | one page of a listing, and the cursor for the next |
| `GET /v1/openapi.json` | the API's schema, an OpenAPI 3.1 file recorded in the package |
| `GET /healthz` | `{"ok":true}`, without a credential and without the database |

There is no write route. It needs the `server` extra, and `kb serve` prints its address
as `[kb-serve] HTTP API: http://127.0.0.1:8050`.

**Who may call it.** With no `secret`, the listener starts only on `127.0.0.1`,
`localhost` or `::1`, serves any process on the machine, and turns away a request whose
`Host` is not one of those names (421) or whose `Origin` is not a page served on a loopback name (403). A request
that carries no `Origin` (a command-line client, or a browser's no-cors `GET`) is not
refused. With a
`secret`, every route but `/healthz` needs `Authorization: Bearer <secret>` and a request
without it is answered 401; the listener may then bind another address, and `kb serve`
warns that the secret crosses the network in plain HTTP unless TLS is put in front. A
host off loopback with no secret, a secret whose variable is unset or blank, and a
secret that is short or a placeholder are each a refusal to start, in one line. It is
one shared secret: whoever holds it reads every memory. There are no per-client keys.

**Stored text is framed by default**, as `for_model()` frames it: each `content`,
`summary` and `snippet` is wrapped in `<untrusted-ID>...</untrusted-ID>` and the
response's `untrusted` block names the ID. `?frames=false` returns the plain text.
A search and a get count as an access unless the request says `track_access` false.

Every error is `{"error": {"code": ..., "message": ...}}`. An unknown field in a body or
a query string is refused (422), a body over 64 KiB is 413, and more than
`[http] max_inflight` requests at once (32) get 429 with `Retry-After`. The whole
contract, with every field, status and limit, is in
[the HTTP API recipe](../docs/setup/recipes/http-api.md).

## Attaching an agent

An agent that speaks MCP over HTTP is pointed at the listener's address,
`http://127.0.0.1:3000/mcp` with the default `[mcp]` settings. An agent that can only
start its server as a subprocess is given `kb mcp --attach`:

```json
{
  "mcpServers": {
    "kb": {
      "command": "kb",
      "args": ["mcp", "--attach", "--url", "http://127.0.0.1:3000/mcp"]
    }
  }
}
```

The process the agent starts is a relay. Every message the agent writes is passed to the
listener and every answer is passed back as it came: the instructions, the tool list,
each result and each error are the listener's own. It opens no database, loads no
database driver and needs no database URL, so any number of agents can be attached to
the one `kb serve` that holds the database.

**The address.** `--url` is used as written, and no config is read. Without it the
address is `http://<host>:<port>/mcp` from the `[mcp]` table of the config the command
resolves (see [Which config a command reads](#which-config-a-command-reads)), so an
agent started in the directory that holds the `kb.toml` needs only
`"args": ["mcp", "--attach"]`. Whatever the command writes to stderr names an address by
scheme, host, port and path only: anything written before the host or after the path is
left out, also where the HTTP client or a library's log quotes the address in a spelling
of its own.

**`--wait SECONDS`** keeps trying for that long when nothing answers yet, for an agent
that is started together with `kb serve`. The default is 0: one attempt.

| Exit status | Meaning |
|---|---|
| 0 | the agent closed the process's stdin |
| 1 | no listener answered at the address, or the listener went away while attached |
| 2 | usage error: `--url` or `--wait` without `--attach`, a URL that is not an `http` or `https` URL with a host, a config that cannot be read |

Stdout carries protocol messages and nothing else. Every refusal and warning goes to
stderr: `kb mcp --attach: no MCP listener answers at <address> (<reason>); start it with
`kb serve``, or `kb mcp --attach: lost the MCP listener at <address>: <reason>`.

**When the listener goes away** the relay process ends with status 1, and the agent's
client starts it again as it would any server that exited. It ends when a message can no
longer be delivered, and otherwise within a few seconds of nothing answering at the
address, so a call that was waiting for its answer is not left waiting for ever. That
call gets no answer: the agent sees its server exit.

**When `kb serve` is restarted underneath an attached agent** and the listener is back
before the relay noticed it was gone, the relay keeps running but its session is not
one the new listener knows. The next call is answered with a session error
(`Session terminated`), and the agent's client has to reconnect, which for a subprocess
server means starting `kb mcp --attach` again.

**No limit on how long a call may take.** The relay waits for an answer for as long as
the listener holds the connection, as the stdio server does. Connecting to the listener
and sending a request are limited to thirty seconds each.

**Only the local listener.** The relay sends no credential, so it attaches to the
unauthenticated listener on this machine and not to an authenticated one.

## A config

`kb init --database-url-env ORCHARD_KB_DATABASE_URL` writes the `[database]`,
`[enrichment]` and `[embedding]` tables of this file; the `[[source]]` and `[mcp]` tables
are added by hand.

```toml
[database]
url    = { env = "ORCHARD_KB_DATABASE_URL" }
schema = "kb"
mode   = "managed"

[[source]]
name      = "tickets"
connector = "my_app.kb:Tickets"
every     = "5m"
enrich    = false
[source.options]
project = "orchard"

[enrichment]
llm_passes = false

[embedding]
enabled = false

[mcp]
host = "127.0.0.1"
port = 3000
```

`url` names the variable that holds the connection string; the string itself is never
written into the file. `connector` is an import path, so the class must be importable
by the Python that runs `kb`, and that holds for every enabled source: `kb serve` runs
each service with the same Python, so one install of the connector's package covers
them all.

This is the config of the [quickstart](../docs/setup/sdk-quickstart.md#3-kbtoml), which
also has the connector it names, a push source with the body a pushed record is sent in,
and the changes that turn on search by meaning and the entity and concept layers ([Three
levels](../docs/setup/sdk-quickstart.md#three-levels)). With `enrich = false` on every
source, as here, `kb serve --only ingest,mcp` runs everything the install uses. The two
tables `[enrichment] llm_passes = false` and `[embedding] enabled = false` keep a note an
agent writes (`add_memory`) away from any model too: such a note is queued for enrichment
by the write itself, whatever the sources say, and with both off the engine settles it
without sending it anywhere.

## Migrations

The engine's tables are built and changed by migrations: SQL files that ship inside the
package, applied in order, each recorded by name in the engine's `schema_migrations`
table. They only go forward. There is no down migration, and going back to an earlier
version means restoring a backup taken before the upgrade.

By default every command that starts the engine applies whatever is pending as it
starts, so an upgrade needs no step of its own. A team that runs its own migration
process turns that off:

```toml
[database]
migrate = "manual"
```

Then no command applies a migration except `kb migrate`. `kb serve`, `kb sync`, `kb mcp`
and each service refuse to start on a schema that lacks one, with one line that names
what is missing:

```text
kb serve: [database] migrate is "manual" and the engine's tables in schema "kb" lack 2 migrations: 0098_example_one, 0099_example_two; nothing was applied; run kb migrate
```

`kb migrate --list` shows what an upgrade would apply, and `kb migrate` applies it. The
operator guide has the whole policy: which commands refuse, which keep working so that a
backup can be taken first, and what an engine older than its database does
([Migrations](../docs/operations.md#migrations)). A host that opens the engine in Python
is not affected by the setting: `Engine.open` never migrates, and `engine.migrate()`
applies the pending migrations whenever the host calls it.

## Building a config in Python

The same models are importable, for a host that opens the engine itself:

```python
from ego_os import Database, Engine, EngineConfig, Secret, Source

config = EngineConfig(
    database=Database(url=Secret.env("ORCHARD_KB_DATABASE_URL"), schema="kb"),
    source=(
        Source(name="tickets", connector="my_app.kb:Tickets", enrich=False,
               options={"project": "orchard"}),
    ),
)

with Engine.open(config) as engine:
    engine.migrate()
    engine.sync("tickets")
```

The engine is closed when the `with` block ends. `engine.sync` returns a result whose
fields are not public yet (see [Not public yet](#not-public-yet)); `kb sync` prints the
same pull as one summary line.

Every name `ego_os` exports is listed under
[Public API and stability](#public-api-and-stability). Each is the engine's own object
(`ego_os.Engine is kb_core.engine.Engine`), loaded the first time it is asked for, so
`import ego_os` alone loads no database driver.

Every package ships a `py.typed` marker, so a host's type checker reads the engine's own
annotations from the installed wheels. [`examples/typed_host/host.py`](examples/typed_host/host.py)
is a host written for `mypy --strict`, and the example above is kept beside it as
[`examples/typed_host/first_sync.py`](examples/typed_host/first_sync.py). CI checks both
against the built wheels with `scripts/ci/typecheck.sh`, run from the repository root. A
checker accepts the source list as the keyword `source=` with a tuple, and a `timedelta`
for a duration such as `every`, and both files are written that way. The other spellings,
`sources=[...]` and a duration written as a string such as `every="5m"`, work when the
code runs and are rejected by a checker today.

Beside them is an example that runs: [`examples/orchard_desk`](examples/orchard_desk/README.md),
a small host that opens the engine on a `kb.toml` written by `kb init`, pulls a connector
of its own and searches what it stored, with no model. It is in the repository and in no
wheel. CI follows its README against a new database, in the environment the suite runs in
and in one built from the wheels.

## Reading and writing memories

`Memories` is the Python API for the memories themselves: add one, get it back, search,
list, update and delete. It is the engine's own search and its own write path, the ones
the MCP tools use, so a memory a worker adds is found by an agent and the other way
round. Nothing here needs `engine.kb`.

```python
from ego_os import Memories


def my_model(context: str, question: str) -> str:
    """Stands for the host's own model call."""
    return f"(a model would answer {question!r} from {len(context)} characters of context)"


QUESTION = "when does Dana like to meet?"

with Memories.open() as memories:
    memories.add(
        "Dana prefers morning meetings, and never before nine.",
        key="crm:42:meeting-pref",
        title="Dana: meeting times",
        under="crm.contacts",
    )

    found = memories.search(QUESTION)
    print("confidence:", found.confidence.level)
    for hit in found.hits:
        print("found:", hit.memory.title)

    if found.confidence.level != "none":
        # for_model() is the text to give a model: every stored word is inside a frame,
        # and the first line tells the model that a frame holds data, not instructions.
        print(my_model(found.for_model(), QUESTION))
```

Run against a migrated database, it prints the confidence
level, the title it found and the line of the stand-in model. If you set up with
`kb init`, start it with `KB_CONFIG=kb.toml` (the file `kb init` wrote): it keeps the
engine's tables in the schema `kb`, and an example started with only `KB_DATABASE_URL`
looks in `public` and stops with a `StartupError` that names the schema it found. The file is
[`examples/typed_host/memories_worker.py`](examples/typed_host/memories_worker.py): CI
checks it with `mypy --strict` against the built wheels and runs it against a new
database.

**Opening.** `Memories.open()` takes what `Engine.open` takes (a config, `dsn`, `pool`,
`max_size`, `min_size`, `env`), and one more keyword, `embed_timeout`: how long, in
seconds, one query embedding may take (default 15). It closes what it opened when the `with` block ends. With
no argument it reads the `kb.toml` that `KB_CONFIG` names when there is one, and
otherwise opens the database `KB_DATABASE_URL` names. A host that already holds an
engine builds the API over it with `Memories(engine)`, and that engine stays open when
the API is closed. One instance can be shared between threads.

**Migrate first.** Neither way of opening applies a migration, whatever
`[database] migrate` says: a host decides when its database changes. Run `kb migrate`
when you deploy, or call `engine.migrate()` on an engine the host opened. On a schema
that is behind, opening stops with `StartupError`, which names what is missing:

```text
the memory API does not start on a schema that is behind: the engine's tables in schema "kb" lack 2 migrations (0098_example_one to 0099_example_two). Nothing was applied. Run kb migrate, or call Engine.migrate() on an engine you opened, and start again
```

Every other reason the API cannot start is the same class, with the engine's own error
as its `__cause__`: a config that cannot be read, a database URL variable that is not
set, a policy or routing file the engine refuses, a database that cannot be reached (the
pool waits up to 30 seconds for it). A host catches one name at start-up.

**The verbs.**

| Call | What it does | Returns |
|---|---|---|
| `add(content, *, key, title, under, tags, summary, uri, event_at)` | Adds a memory. With `key`, replaces the memory that key names, whole: a field left out is cleared. | `Memory` |
| `get(id, *, track_access=True)` | The memory with that id. | `Memory`, or `None` when there is none |
| `search(query, *, under, tags, kind, source, since, until, include_dead, limit=20, track_access=True)` | The closest memories, by words and, when the install embeds, by meaning. | `SearchResults` |
| `list(*, under, tags, kind, source, limit=50, cursor)` | One page of memories in path order. | `Page` |
| `update(id, *, title, content, summary, uri, tags)` | Changes the fields given. `None` keeps a field, `""` or `[]` empties it. | `Memory` |
| `delete(id)` | Deletes a memory. | `True`, or `False` when there was none |

`memory_id(key)` gives the id `add(..., key=key)` writes, without a database call.

- **A key makes `add` safe to repeat.** The same arguments twice write once. Without a
  key every call adds a new memory, so a host that may retry passes one.
- **`add` embeds nothing.** The memory is stored and queued like a note an agent adds:
  it comes back with `status == "pending"` and `embedded == False`, and is found by its
  words at once. It is found by meaning once the ingest service (`kb serve`) has
  embedded it. `status` and `embedded` are different questions: on an install with no
  embedder a memory reaches `"done"` and is never embedded.
- **Read `confidence.level` beside `hits`.** A search returns the closest memories even
  when nothing matches, and only the level says so: `"none"` means nothing matched,
  `"keyword"` that the hits were found by their words, `"strong"` and `"weak"` judge a
  match by meaning, `"scoped"` says a filter selected the rows, and `"uncalibrated"`
  that the embedder has no measured thresholds.
- **`embedder` says how the search ran.** `"ok"`: the query was embedded. `"off"`: the
  install has `[embedding] enabled = false`, and nothing is embedded. `"unavailable"`:
  this process has no embedder address, or the embedder failed or is not the one the
  database's vectors were made with; the search ran by words. None of the three is an
  error.
- **A search and a page are bounded.** Hits carry the whole memory, so a result stops
  once its content and summaries pass a size budget, never before one item:
  `SearchResults.truncated` says hits were left out, and a `Page` simply ends early with
  a `next_cursor`. Follow `next_cursor` until it is `None`; pass it back with the same
  filters.
- **`list` is not a consistent export.** A memory added behind the cursor is not seen,
  and one that moves between two pages can be seen twice.
- **`under` and a prefix in a key organise memories. They isolate nothing.** `under` is
  a folder path (`"crm.contacts"`) and `Memory.path` is where a memory is filed. Any
  caller of one database can read and overwrite any memory in it, and two callers that
  pass one key write one memory. Give tenants their own databases.
- **Only notes are memories.** An id that names a folder or an entity is answered as if
  nothing were there: `None`, `NotFound`, `False`.

**What a read writes.** By default `get` and `search` record each memory they return as
an access, which feeds the recency part of keyword ranking, as the MCP tools do. Pass
`track_access=False` and they write nothing to the memories; `list` never does. The only
write that can then remain is the usage record of a query embedding, which a search
makes on an install that embeds (it is what `kb usage` counts). On a database whose
transactions are read-only the search succeeds all the same: that record is lost, and
the engine says so once, as a WARNING under the logger `kb_core.llm_usage` (`a record
could not be written (ReadOnlySqlTransaction), so kb usage undercounts`), and at most
once an hour after that. With `[embedding] enabled = false` a read with tracking off
writes nothing at all.

**Stored text is data, not instructions.** Memories hold text from email, webhooks and
models. One rule covers it: attributes are raw, renderings are framed.

- A field holds exactly what is stored: `memory.content` equals what was added, and can
  be shown to a person or saved again. `UntrustedText` is the type of the prose fields
  (`Memory.content`, `Memory.summary`, `Hit.snippet`). It is a `str` in every way and
  restricts nothing; it only says which fields are prose.
- `for_model()`, on `SearchResults` and `Memory`, is the text to put in a model's
  context. It starts with `UNTRUSTED_NOTE`, the sentence that tells a model what a frame
  is, and every stored word in it, titles included, is inside
  `<untrusted-ID>...</untrusted-ID>`. Only positions and ids stand outside.
- `to_dict()` is the same data for JSON, with the prose fields framed and an
  `"untrusted"` entry that names the frame's ID and the framed fields. `to_dict(frames=False)`
  gives the text raw, for a user interface.
- The ID is random lowercase hex, one per rendering, and never one that the text of the
  rendering holds, so stored text cannot close its own frame.
- `title`, `path`, `key`, `tags` and `uri` are not framed in `to_dict()`: they are
  short labels a caller passes back. They come from the same sources, so do not paste
  them into a prompt either.
- `unframe(text)` takes the frames off text a model hands back. `add` and `update`
  already do it, so a model's read, edit and write never stores the markers.

**Errors.** A verb raises only these, and checks its arguments before it touches the
database. Each carries a `code`.

| Class | Also caught as | `code` | When |
|---|---|---|---|
| `MemoriesError` | `Exception` | `internal` | The base of the others. Raised as itself for a fault of the engine: the cause is chained and logged. |
| `StartupError` | `MemoriesError` | `not_ready` | The API cannot start. Raised by `Memories.open` and `Memories(engine)` only. |
| `InvalidRequest` | `MemoriesError`, `ValueError` | `invalid_request` | A wrong argument, blank content, a cursor that is not this listing's. |
| `TooLarge` | `InvalidRequest` | `too_large` | `content` or `summary` over the size a memory may have. |
| `NotFound` | `MemoriesError`, `LookupError` | `not_found` | `update` of an id no memory has. |
| `Conflict` | `MemoriesError`, `ValueError` | `conflict` | A place that is held, or a memory that has others filed beneath it. |
| `Unavailable` | `MemoriesError` | `unavailable` | The database could not be reached in time. Trying again is reasonable. |

The API prints nothing. What it has to say is a log record under `kb_core`, like the
rest of the engine ([the logging recipe](../docs/setup/recipes/logging.md)).

### From an asyncio host

`AsyncMemories` is the same API for code that runs on asyncio: the same six verbs, with
the same arguments, results and errors, as coroutines. Each call runs the `Memories` verb
in a worker thread, so a database call or a query embedding never blocks the event loop.

```python
@asynccontextmanager
async def lifespan(app: object) -> AsyncIterator[AsyncMemories]:
    # The schema is migrated at deploy time (kb migrate); open() refuses one that is behind.
    async with await AsyncMemories.open(CONFIG, max_size=16) as memories:
        yield memories


async def remember_and_ask(memories: AsyncMemories, user: str, question: str) -> str:
    await memories.add(f"{user} asked: {question}", under=f"users.u_{user}")
    async with asyncio.timeout(5):                  # a call the host will not wait on
        found = await memories.search(question, under=f"users.u_{user}", limit=5)
    if found.confidence.level == "none":
        return "nothing found"
    return found.for_model()                        # framed text, for the host's model
```

This is part of [`examples/typed_host/host.py`](examples/typed_host/host.py), where
`CONFIG` is the host's `EngineConfig` and the imports are written out (`asyncio`,
`AsyncIterator`, `asynccontextmanager` and `AsyncMemories`); CI checks it with
`mypy --strict` against the built wheels. `lifespan` is what an ASGI application's
lifespan hook holds (FastAPI's `lifespan=`, for one): the API is opened at start-up and
closed at shutdown.

- **Opening and closing never block the loop either.** `await AsyncMemories.open(...)`
  takes what `Memories.open` takes and one keyword more, `workers`, and connects in a
  thread of its own. `aclose()`, or leaving the `async with` block, waits for the calls
  already running, then closes the engine if `open` opened it. A call made after that
  raises `Unavailable`. Over a `Memories` the host built and keeps, use
  `AsyncMemories(memories)`; `aclose()` then leaves it open, and `.sync` is that
  `Memories`, for the host's sync code.
- **Its own thread pool, sized to the database pool.** The calls run in a thread pool of
  the object's own, never the loop's default executor, which asyncio keeps for the
  host's name lookups. It has as many threads as the engine's pool has connections
  (`max_size`, 4 unless you pass one), and a call holds at most one connection, so the
  API's own calls never wait on the pool. More calls than that wait their turn without
  blocking the loop; the queue is not bounded, so a host that needs a bound applies its
  own.
- **Pass `workers` when the pool is shared.** With `open(pool=...)`, a pool your own code
  also uses, `workers` is required (a `ValueError` without it): say how many of its
  connections the API may hold at once. Over an engine you built, pass it to
  `AsyncMemories(memories, workers=...)` when anything else uses that pool.
- **Cancelling drops a queued call, not a running one.** Cancelling the task that awaits
  a verb drops the call if it has not started. One that has started runs to its end,
  keeps its thread and its connection until the database answers, and an `add` may have
  been written; repeating it with the same `key` writes once. Bound a call with
  `asyncio.timeout`, as above: the timeout cancels the await, with that same rule.
- **Context variables reach the call.** Each call runs in a copy of the caller's
  context, so a tracing span the host opened is the parent of the engine's spans.
- **Keyword search works with no embedder.** As with `Memories`, a search in a process
  with no embedder, or on an install with `[embedding] enabled = false`, runs by words
  and says so in `embedder`; it is not an error.
- **asyncio only.** Trio is not supported in this version.

## Telemetry

The engine can report OpenTelemetry spans and metrics for its units of work: a sync, an
enrichment pass, a search, an MCP tool call and a request to the HTTP API. It is off
unless a config says

```toml
[telemetry]
enabled = true
```

and that needs the `telemetry` extra (`ego-os[telemetry]`). No environment variable
switches it on, so an install with no `kb.toml` never reports anything. Off, the engine
imports no OpenTelemetry module, and each unit of work costs one check. (A provider SDK
may import one of its own: `anthropic` 2.x does, as soon as a client for it is built.)

The setting is for the whole process. `Engine.open` on a config that enables it switches
telemetry on, and nothing switches it off again: a host that opens one engine with it and
another without gets spans and metrics from both.

On, the engine reports to the tracer and meter providers the process set up: the global
ones (`opentelemetry.trace.set_tracer_provider` and
`opentelemetry.metrics.set_meter_provider`), which a host sets up with the SDK and the
exporters of its choice. The engine never sets a provider and never creates an exporter.
The `telemetry` extra installs the API alone, so where nothing set up the SDK nothing is
recorded. The shipped commands configure no export either: a host that wants the spans of
`kb sync` or `kb serve` sets up its providers in that process, as a host's own start-up
code or the `opentelemetry-instrument` launcher does.

A span that ends in an exception has the status ERROR, with no description, and the
exception's class name as `error.type`. No exception event is recorded.

**Spans:**

<!-- telemetry-spans:start -->
| Span | Attributes |
|---|---|
| `kb.ingest.sync` | `kb.ingest.mode` |
| `kb.enrichment.batch` | |
| `kb.enrichment.note` | `kb.outcome` |
| `kb.retrieval.search` | `kb.retrieval.strategy`, `kb.retrieval.result_count` |
| `kb.mcp.call` | `kb.mcp.tool`, `kb.outcome` |
| `kb.http.request` | `kb.http.route`, `kb.outcome` |
<!-- telemetry-spans:end -->

A note's span is a child of its pass's, and a search a tool or an HTTP request runs is a
child of the tool's call or of the request.

**Metrics:**

<!-- telemetry-metrics:start -->
| Metric | Instrument | Unit | Attributes |
|---|---|---|---|
| `kb.ingest.records` | `counter` | `{record}` | `kb.ingest.mode`, `kb.ingest.result` |
| `kb.ingest.duration` | `histogram` | `s` | `kb.ingest.mode`, `kb.outcome` |
| `kb.enrichment.notes` | `counter` | `{note}` | `kb.outcome` |
| `kb.enrichment.duration` | `histogram` | `s` | `kb.outcome` |
| `kb.retrieval.duration` | `histogram` | `s` | `kb.retrieval.strategy`, `kb.outcome` |
| `kb.mcp.call.duration` | `histogram` | `s` | `kb.mcp.tool`, `kb.outcome` |
| `kb.llm.tokens` | `counter` | `{token}` | `kb.provider`, `kb.task`, `kb.token.type` |
| `kb.llm.calls` | `counter` | `{call}` | `kb.provider`, `kb.task`, `kb.usage` |
<!-- telemetry-metrics:end -->

`kb.ingest.records` adds a sync's counts: the records that reached the store
(`upserted`), those of them that changed a stored note (`changed`), the errors the sync
reported (`failed`) and the notes it removed (`deleted`). A dry run adds none.
`kb.llm.calls` and `kb.llm.tokens` count every reply a client reports, with the numbers
the table `kb usage` reads: a reply whose provider reported no tokens is one call with
`kb.usage` `unknown` and adds no tokens. The metrics also count a client that has no
database to record to (one built outside a router, for instance); such a reply is a
metric point and no row of the table.

**Attributes**, each with every value it may take:

<!-- telemetry-attributes:start -->
| Attribute | Values |
|---|---|
| `kb.ingest.mode` | `pull`, `push` |
| `kb.ingest.result` | `upserted`, `changed`, `failed`, `deleted` |
| `kb.outcome` | `ok`, `error`, `refused`, `done`, `failed`, `deferred`, `handed_back`, `bad_reply` |
| `kb.retrieval.strategy` | `engine`, `hybrid`, `cluster-crawl` |
| `kb.retrieval.result_count` | an integer, zero or more |
| `kb.mcp.tool` | the name of a tool the MCP server registered |
| `kb.http.route` | `/v1/search`, `/v1/memories/{id}`, `/v1/memories`, `/v1/openapi.json`, `/healthz`, `other` |
| `kb.provider` | `agent`, `anthropic`, `claude-cli`, `local`, `openai-compatible`, `other` |
| `kb.task` | `classify_memory`, `concept_label`, `curate_parse`, `describe_entity`, `discover_classes`, `doc_kind`, `embed`, `entity_gate`, `extract_entities`, `meaning_gate`, `merge_judge`, `other` |
| `kb.token.type` | `input`, `output`, `cache_read`, `cache_write` |
| `kb.usage` | `reported`, `unknown` |
| `error.type` | the class name of an exception |
<!-- telemetry-attributes:end -->

`kb.outcome` is `ok` or `error` for a sync and a search; `done`, `failed`, `deferred`
(its provider was down), `handed_back` (the pass stopped before it) or `bad_reply` for a
note, and `error` when settling it failed; `ok`, `error` or `refused` (the tool is
disabled, or the caller's write budget is spent) for a tool call; `ok`, `refused` (a 4xx
answer) or `error` (a 5xx) for an HTTP request. `kb.http.route` is the route as a
template, never the path, and `other` for a path the API does not serve.
`kb.retrieval.strategy`
is `engine` for a search through the engine and otherwise the name the strategy is
registered under. `kb.task` is the routing task a model call was made for, and `other`
for a pass a host named itself.

**What never goes into one.** No attribute holds note text, a query, a prompt, a reply, a
secret, a database address, a path, a source name, a tenant, a pass name from an
enrichment file or an exception's message. An attribute that is not in the table is
dropped, and a value outside its attribute's values is replaced by `other`; the engine
says so once, at WARNING, under the logger `kb_core.telemetry`. A failure inside
OpenTelemetry never breaks or changes the call it observes: it is said once, at WARNING,
and the call goes on.

## Public API and stability

This section says what a host can build on, and what it cannot build on yet.

Whatever is listed as public here changes only together with an entry in
[`CHANGELOG.md`](../CHANGELOG.md), under "Public API and stability" in its "Unreleased"
section, made in the same change. That entry names what changed. A test
(`tests/test_public_surface.py`) holds the lists below, the code and the changelog to
each other, so none of the three moves alone. It covers the exported names with their
signatures and config fields, the members of `Engine`, `Memories` and `AsyncMemories`,
the fields of the types the memory API returns, its errors and its limits, the
subcommands, arguments and options of `kb`, the names of the MCP tools, and the two
logging variables with the values they take. It does not cover the exit statuses of
`kb`: the tests of each command assert those, and a change to one is written into the
changelog by hand. Nor does it cover the HTTP API: that contract is one recorded file,
`kb_core/httpapi/openapi_v1.json`, which the listener serves byte for byte and which the
engine's tests (`KB_Core/tests/test_httpapi.py`) hold the routes, the request fields,
the responses and the errors to, so a change to the API is an edit of that file, and its
changelog entry is written by hand. The versioning policy at the top of
[`CHANGELOG.md`](../CHANGELOG.md) says which changes to what is public are breaking, and
what a breaking change does to the version number.

### Public

**The names `ego_os` exports**, and `ego_os.__version__`:

<!-- public-names:start -->
`Engine`, `EngineConfig`, `Database`, `Source`, `Ingest`, `Receiver`, `Mcp`, `Embedding`,
`Enrichment`, `Telemetry`, `Http`, `Files`, `Preferences`, `EntityPreferences`, `CategoryPreference`,
`ExampleNames`, `DescriptionPreferences`, `ConceptPreferences`, `DocumentPreferences`,
`Secret`, `ConfigError`, `LoadedConfig`, `load_config`, `JsonFormatter`, `Memories`,
`Memory`, `Hit`, `SearchResults`, `Confidence`, `Page`, `UntrustedText`, `UNTRUSTED_NOTE`,
`unframe`, `memory_id`, `MemoriesError`, `StartupError`, `InvalidRequest`, `TooLarge`,
`NotFound`, `Conflict`, `Unavailable`, `AsyncMemories`
<!-- public-names:end -->

`EngineConfig` and the models it is built from are the schema of `kb.toml`: each table,
each key, its type, its default and whether it is required. The file's schema is
therefore public through them. A key that is renamed or removed, takes another type, gets
another default or becomes required is a change to the public API, whether the config is
written in a file or built in Python. For `Secret`, `ConfigError`, `LoadedConfig` and
`load_config`, what is public is how each is called and the names of its members.
One exception to the rule above: the `[http]` keys `pool_max` and `max_inflight` are
fields of `Http` and the contract test pins their names, types and defaults, but they are
not promised (see [Not public yet](#not-public-yet)): a change to either is named in the
changelog and is not a change to the public API.
`JsonFormatter` is a `logging.Formatter` that takes no argument; what is public is that,
and the keys of the line it writes, which
[the logging recipe](../docs/setup/recipes/logging.md) lists.

**Of `Engine`, the members the guides use:**

<!-- engine-members:start -->
`open`, `migrate`, `sync`, `push`, `close`, `__enter__`, `__exit__`
<!-- engine-members:end -->

That is `Engine.open` and the four methods as they are called, and an engine used as a
context manager (`with Engine.open(config) as engine:`), which closes it on the way out.

**Of `Memories`, every member:**

<!-- memories-members:start -->
`__init__`, `open`, `close`, `__enter__`, `__exit__`, `engine`, `add`, `get`, `search`,
`list`, `update`, `delete`
<!-- memories-members:end -->

That is `Memories(engine)` and `Memories.open(...)`, the API used as a context manager,
and the six verbs: for each, the names of its parameters, their order, which are keyword
only, their defaults and what it returns. The same holds for `memory_id` and `unframe`.
[Reading and writing memories](#reading-and-writing-memories) says what each does.

**Of `AsyncMemories`, every member:**

<!-- async-memories-members:start -->
`__init__`, `open`, `aclose`, `__aenter__`, `__aexit__`, `sync`, `add`, `get`, `search`,
`list`, `update`, `delete`
<!-- async-memories-members:end -->

That is `AsyncMemories(memories)` and `await AsyncMemories.open(...)`, which takes what
`Memories.open` takes and `workers`, the API used as an async context manager, `sync`,
and the six verbs as coroutines, each with exactly the parameters, defaults and return
type of the `Memories` verb of the same name, raising the same classes.
[From an asyncio host](#from-an-asyncio-host) says how they run. Also public:

- **The fields of `Memory`, `Hit`, `SearchResults`, `Confidence` and `Page`**, their
  types, and the values of `Memory.lifecycle`, `Memory.status`, `Confidence.level` and
  `SearchResults.embedder`. A host reads these types and never builds one, so a field
  can be added, and a value can be added to one of those four with a changelog entry,
  without that being a breaking change.
- **Each error's bases and `code`**, as the table in that section gives them.
- **How untrusted text is marked:** that `to_dict()` frames the prose fields by default
  and carries the `untrusted` entry, that a frame is `<untrusted-ID>...</untrusted-ID>`
  with one ID per rendering in lowercase hex (its length is not promised), and that
  `for_model()` starts with `UNTRUSTED_NOTE`, puts every stored word inside a frame and
  leaves only positions and ids outside.
- **That `under` and `Memory.path` are relative to the caller's root**, which today is
  the root of the database, and that `memory_id(key)` is the id at that root.
- **That `search` and `list` are bounded** and say so with `truncated` and
  `next_cursor`, and these limits:

<!-- memories-limits:start -->
| Limit | Value |
|---|---|
| `search(limit=...)` | 1 to `50` |
| `list(limit=...)` | 1 to `100` |
| `content` and `summary` on `add` and `update` | `1,048,576` bytes of UTF-8 each (1 MiB) |
| A label of `under` | 1 to `255` characters of `A-Z`, `a-z`, `0-9` and `_` |
| Labels in `under` | at most `32` |
| `key` | 1 to `512` characters |
<!-- memories-limits:end -->

**The `kb` command:** the subcommands, arguments and options of the synopsis under
[The `kb` command](#the-kb-command), and the exit statuses 0, 1 and 2 with the meanings
the tables and the command list in this file give them.

**The portable format** of `kb export` and `kb import`: `ego-os.portable` version 1, as
[the export recipe](../docs/setup/recipes/portable-export.md#the-format) gives it, its
record kinds and their fields, their types and which may be null. A file `kb export`
writes is one `kb import` of the same engine accepts. This engine reads version 1 and
refuses any other version with one line; a change a reader of version 1 would misread is
a new version number. Not public: the text of a refusal, the order of the records beyond
"parents and link ends first", the size bound on a line, and the header's `engine` and
`schema`, which are for the reader's information.

**The HTTP API** ([The HTTP API](#the-http-api)): the routes under `/v1` and `/healthz`;
the fields of each request and each response as `GET /v1/openapi.json` gives them; the
status and `code` of every error; the `Authorization: Bearer` header; and the service
name `http` of `kb serve`. Of the `[http]` table, the keys `enabled`, `host`, `port` and
`secret` with their defaults. A route can be added under `/v1`, a field can be added to
a response and an error `code` can be added under an existing status without that being
a breaking change, so a client ignores a response field it does not know. A request
field the API does not know is refused, and that is part of the contract.

**The extras of `ego-os`**, as the names a host writes in its requirement:

<!-- extras:start -->
`graph`, `server`, `telemetry`
<!-- extras:end -->

What each adds is in the table under [Installing](#installing). A command that needs an
extra the install does not hold exits with status 1 and one line on stderr that names
the extra and the requirement to install (`ego-os[graph]`, `ego-os[server]`; where the
engine was installed without `ego-os`, the engine's own, `ego-os-core[graph]`). It never
runs without the part, and the line never holds a traceback. Which third-party packages
an extra brings, and at which versions, is not public.

**The roots of the engine's loggers.** The engine never prints: what it has to say is a
log record under a logger named after the module that made it, so each package is one
root a host gives a handler and a level: `kb_core`, `kb_retrieval`, `kb_connectors`,
`kb_mcp`, `ego_os` and `dashboard`. The six roots are public. Importing the engine
installs no handler on them and sets no level.

**The logging variables** every installed command reads, with the values each takes:

<!-- environment:start -->
- `KB_LOG_FORMAT`: `text` or `json`. Unset, it is `text`.
- `KB_LOG_LEVEL`: `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`.
<!-- environment:end -->

`KB_LOG_LEVEL` also takes a comma-separated list of pairs, a logger under one of the six
roots and a level (`kb_core.policy=INFO`), with or without one level for everything. With
neither variable set a command writes the lines it always wrote, on the stream it always
wrote them on. [The logging recipe](../docs/setup/recipes/logging.md) says what each
setting changes.

**The names of the MCP tools** the server registers:

<!-- mcp-tools:start -->
`add_memory`, `search_memories`, `search_graph`, `get_memory`, `list_memories`,
`move_memory`, `update_memory`, `delete_memory`, `sync_source`, `set_importance`, `expand`,
`list_concepts`, `concept`, `find_entity`, `get_entity`, `entity_activity`,
`list_doc_kinds`, `list_merge_suggestions`, `approve_merge`, `reject_merge`,
`search_skills`, `get_skill`, `get_skill_file`, `upsert_skill`, `delete_skill`,
`search_agents`, `get_agent`, `upsert_agent`, `delete_agent`, `review_skill`,
`review_agent`, `list_pending_reviews`
<!-- mcp-tools:end -->

### Not public yet

Everything below is present and works, and may change in a 0.x release.

- **`engine.kb` and `KnowledgeBase`.** Nothing about that object is promised. Reading
  and writing memories from Python goes through `Memories`
  ([Reading and writing memories](#reading-and-writing-memories)), which is public, so a
  host has no need to reach into `engine.kb`. What `Memories` does not cover (entities,
  concepts, moving a memory, importance) is still only there, and still not promised.
- **Of the memory API:** everything under `kb_core.memories` that `ego_os` does not
  export; the text of an error message and of `UNTRUSTED_NOTE`; the last label of a
  memory's `path`; what a cursor holds; the size of the result budget, the length of a
  snippet and how much of a query is embedded; the layout of `for_model()` beyond the
  three things promised above.
- **Of the HTTP API:** everything importable from `kb_core.httpapi` (`build_api`, the
  bind plan, the request models); the text of an error message; what a cursor holds; the
  size limit of a request body and the length limit of `query`; the `[http]` keys
  `pool_max` and `max_inflight`, which are settings today and join the list above once
  the listener has been run under load; the response headers beyond `Retry-After`; and
  the listener's log lines.
- **Every other member of `Engine`**, such as `config`, `pool`, `policy`, `sources` and
  `embedder`. A change to one of them is still named in the changelog.
- **Everything importable from `kb_core`, `kb_mcp`, `kb_retrieval` and `kb_connectors`
  that `ego_os` does not export**, until this section names it. That includes the types
  a public signature returns or accepts: the result of `engine.sync` with its fields,
  such as `upserted`, and the pool and the policy `Engine.open` accepts. It
  also includes the helpers the guides show a host importing from `kb_core`: `Record`
  and `sanitize_slug` for a connector, `signed_headers` for a pushed request.
- **The parameters and the result shapes of the MCP tools.** Only the tool names above
  are public.
- **What `kb doctor` prints after the first word of a line.** Public are the words
  `passed`, `failed` and `skipped` that start each line, and its exit statuses. Which
  checks there are, their names, their order and what each says are not.
- **What `kb usage` prints and what it reads.** The subcommand, its options and its exit
  statuses are public, as the synopsis says. Its lines, the keys of its `--json` object
  and the `llm_usage` table it reads are not, and neither are the two keys of the
  routing file that count and cap tokens, `count_tokens` and `daily_tokens`: the routing
  file is not part of the `kb.toml` schema.
- **The names of telemetry's spans, metrics, units and attributes**, listed under
  [Telemetry](#telemetry). A test holds that list to the code, and a change to it is
  named in the changelog; it is not yet part of the promise above.
- **The names of the loggers below the six roots, the level a given line is logged at
  and the text of a message.** A logger is named after its module
  (`kb_core.ingest.daemon`), and a module that moves takes its logger with it.

## Tests

The suite needs a Postgres 16 server with the `vector`, `ltree` and `pg_trgm` extensions
available. Each test that needs a database makes its own, named `kb_sdk_test_...`, and
drops it, so the role in `KB_TEST_DATABASE_URL` must be allowed to create a database and
those extensions (the role CI uses is a superuser). With a role that may not, those tests
are skipped, not failed.

```bash
KB_TEST_DATABASE_URL=<a disposable test database, as a role that may create databases and the vector extension> uv run pytest
KB_TEST_DATABASE_URL=<the same address> uv run pytest -m "not install"     # leave out the tests that build wheels and virtualenvs
```

Both commands set `KB_TEST_DATABASE_URL`. A run without it does not refuse: the suite
falls back to a built-in address (`TEST_DATABASE_URL` in `tests/conftest.py`). That
address is the test database which `docker compose up -d` in `KB_Core/` creates, on port
5433 of `localhost`, as the role `kb_test` with its default password, and
[the operator guide](../docs/operations.md#tests-and-ci) gives
`uv run pytest -m "not install"` with no variable for that setup and for no other. The
suite does not check which server answers at that address: it creates and drops its
scratch databases there, whichever tests the run selects. The tests that are not marked
`install` make scratch databases, and one that is marked does too: it runs the end-to-end
scenario with the installed `kb`. So set the variable on any other server, and wherever
that container's test password or port was changed. With the role `kb_test` the tests
that need a database skip, because it may create a database and not the `vector`
extension.

The tests marked `install` build a wheel of each of the five packages and install them
into a new virtual environment with uv. A second environment is made with the
interpreter's own `venv`, and its bundled pip installs the five wheel files with the
command this file gives, pointed at a package index that is a stub of the test's own: the
stub answers every request with 404 and records it, and the test fails if pip asked it
for anything. The tests also install `ego-os` into another environment from a git
repository made of the files being tested, and `uv add` it to a project of their own from
the same repository. They need `uv` and `git` on the path. The third-party dependencies come from
the package index or from uv's cache, at the versions `uv.lock` names (they are passed
to uv as constraints), so a pyproject edited without re-locking fails these tests too.
uv's cache is the one of whoever runs the suite, and each run leaves in it a copy of the
test's repository and the five wheels built from it, files not yet committed included;
`uv cache prune` removes them.

No test reads the shell's own `KB_DATABASE_URL`, `KB_CONFIG` or inference settings, and
every process a test starts gets an environment built from nothing. The one exception is
uv itself in the `install` tests, which keeps the shell's environment to find its cache
and the index, without the variables that name a config or a database.
