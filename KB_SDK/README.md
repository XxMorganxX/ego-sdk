# KB_SDK

ego-OS as one package: distribution `ego-os`, import package `ego_os`, command `kb`.

The package holds no engine code. The engine is `ego-os-core`, the MCP server is
`ego-os-mcp`, the search strategies are `ego-os-retrieval` and the built-in connectors
are `ego-os-connectors`; this package depends on all four, so a host installs one thing
and gets them together. What it adds is the `kb` command and one place to import the
engine's public names from.

This file is the reference for the command. To go from nothing to a running engine with an
agent attached, follow the
[quickstart for a host application](../docs/setup/sdk-quickstart.md): install, the
database, `kb.toml`, a connector, `kb config check`, `kb serve`, pushing records,
`kb mcp --attach`, and what the engine does with no model, with an embedder and with an
LLM.

## Installing

No checkout is needed to run the engine. The default routing file, the enrichment passes,
their prompts and schemas, and the migrations travel inside the packages, and each is
found from any working directory.

Install with uv. The four sibling packages are not on a package index: each package
names the siblings it needs as paths beside it in the same repository, and uv is the
installer that follows those.

### From a git URL

```bash
uv pip install "ego-os @ git+https://github.com/XxMorganxX/ego-sdk.git#subdirectory=KB_SDK"
```

or, in a project managed by uv:

```bash
uv add "ego-os @ git+https://github.com/XxMorganxX/ego-sdk.git#subdirectory=KB_SDK"
```

`ego-os` is the only name to ask for. uv reads the repository once and takes
`ego-os-core`, `ego-os-retrieval`, `ego-os-mcp` and `ego-os-connectors` from the same
commit, so the five always match. To stay on one revision, name it before the `#`:
`...ego-sdk.git@<tag or commit>#subdirectory=KB_SDK`. `uv add` records the commit in the
project's lockfile either way.

**Do not install from a git URL with pip.** pip does not read the paths that tie the
packages together. It would look the four sibling names up on a package index instead,
where they are not published, and a package that someone else published under one of
those names would be installed in their place. For the same reason, never install a bare
`ego-os-core` (or any sibling) by name: install `ego-os` from the repository, or from
wheels as below.

### From wheels

Build one wheel per package from a checkout, into one directory:

```bash
for package in KB_Core KB_Connectors KB_Retrieval KB_MCP KB_SDK; do
    uv build --wheel --out-dir wheels "$package"
done
```

and install the five files together, on any machine:

```bash
uv pip install wheels/*.whl
```

Given as files, the five satisfy each other, and only their third-party dependencies
are fetched from the index. The wheels are pure Python, so one set serves every platform.

### What an install holds

The `kb` command, `kb-mcp`, and the engine's older commands (`kb-mcp-sync`,
`kb-mcp-ingestd`, `kb-healthcheck`, `kb-backup` and the rest). Three things an install
does not hold, because they belong to a checkout: the dashboard web UI, the local
inference server, and the service scripts `kb-run` starts (outside a checkout `kb-run`
says so and names `kb serve`).

## The `kb` command

```text
kb --version
kb config check [PATH] [--config PATH]
kb config show  [PATH] [--config PATH] [--json] [--prompts] [--prompt NAME]
kb sync SOURCE [--config PATH] [--no-prune] [--dry-run]
kb mcp [--config PATH]
kb mcp --attach [--url URL] [--wait SECONDS] [--config PATH]
kb serve [--config PATH] [--only A,B] [--except A,B]
```

- **`kb config check`** validates the config and every enabled source, constructing and
  connecting to nothing. It prints `ok: <path>` and exits 0, or names the first setting
  that is wrong and exits 1. A file that passes is a file the engine opens.
- **`kb config show`** prints every resolved value and where it came from (the file, a
  variable, a default). A secret is shown as its reference, never as its value. `--json`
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
  exit 1.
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

`--config` belongs to each subcommand: `kb sync tickets --config kb.toml`, not
`kb --config kb.toml sync tickets`.

### Which database a command opens

`kb sync`, `kb mcp` and `kb serve` open the database `[database] url` points at, and it
is the same one for all three. With `url = { env = "ORCHARD_KB_DATABASE_URL" }` that variable
is all any of them needs: `kb mcp` hands its value to the server as `KB_DATABASE_URL`,
the only place the server looks, and `kb serve` hands it to every service it starts the
same way. As for every engine process, a `KB_DATABASE_URL` that is already in the
environment is used instead of the variable the file names.

When the variable is not set, each command stops and names it: `kb sync` and `kb mcp`
with a usage error, `kb serve` with a refusal (exit 1). None goes on to an address built
from other variables. `kb-mcp`, run under its own name, still does: with no
`KB_DATABASE_URL` it connects to `localhost` on `DB_HOST_PORT` as `KB_APP_USER`, and
never reads `[database] url`.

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

With `[enrichment] llm_passes = false` in the config, `reanalyze`, `resolve` and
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

1. the config and every enabled source, as `kb config check` judges them;
2. the variable the config reads the database URL from is set;
3. the receiver's key (`KB_INGEST_SECRET`, or the variable `[ingest] receiver` names) is
   set and not guessable, when `ingest` runs and the receiver is enabled;
4. `[mcp] host` is one of the three names above, when `mcp` runs;
5. nothing already listens on the listener's port or the receiver's;
6. the inference routing file validates, and the key variable of a remote embedder is
   set;
7. the policy file loads, and so does what a selected service reads from the enrichment
   file and the prompt directory as it starts: the passes (`ingest`, `reanalyze`), the
   meaning judge's prompt (`ingest`, unless `KB_INSTANCE_MEANING_GATE=off`) and the
   concept and area labellers' prompts (`consolidate`). A prompt or schema that is not
   beside the enrichment file in use is read from the ones shipped with the package, so
   an enrichment file of your own needs none beside it. With the LLM passes off, `ingest`
   reads neither its passes nor the meaning judge's prompt, and neither is checked;
8. the config's `[preferences]`, when any is set: each must have a place to render in the
   prompts the install sends (see
   [`docs/setup/recipes/preferences.md`](../docs/setup/recipes/preferences.md)).

Then it opens the database and applies the pending migrations itself, once. A database
that does not answer, or one the engine must not install itself in, is a refusal as well.
No message shows the database URL.

**A warning, not a refusal:** an inference provider that the routing sends a task to and
that does not answer (the local inference server, a remote embedder) is reported on
stderr as `kb serve: warning: ...`, with the tasks that will fail until it does. The
services start anyway. The question asked of a provider carries no text.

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
source, as here, `kb serve --only ingest,mcp` runs everything the install uses, and the
warning that the local inference provider does not answer for `embed` is expected. The two
tables `[enrichment] llm_passes = false` and `[embedding] enabled = false` keep a note an
agent writes (`add_memory`) away from any model too: such a note is queued for enrichment
by the write itself, whatever the sources say, and with both off the engine settles it
without sending it anywhere.

## Building a config in Python

The same models are importable, for a host that opens the engine itself:

```python
from ego_os import Database, Engine, EngineConfig, Secret, Source

config = EngineConfig(
    database=Database(url=Secret.env("ORCHARD_KB_DATABASE_URL"), schema="kb"),
    sources=[
        Source(name="tickets", connector="my_app.kb:Tickets", enrich=False,
               options={"project": "orchard"}),
    ],
)

engine = Engine.open(config)
try:
    engine.migrate()
    result = engine.sync("tickets")
    print(result.upserted)
finally:
    engine.close()
```

The names `ego_os` exports are `Engine`, `EngineConfig`, `Database`, `Source`, `Ingest`,
`Receiver`, `Mcp`, `Embedding`, `Files`, `Secret`, `ConfigError`, `LoadedConfig` and
`load_config`. Each is the engine's own object (`ego_os.Engine is kb_core.engine.Engine`),
loaded the first time it is asked for, so `import ego_os` alone loads no database driver.

## Tests

The suite needs a Postgres 16 server with the `vector`, `ltree` and `pg_trgm` extensions
available. Each test that needs a database makes its own, named `kb_sdk_test_...`, and
drops it, so the role in `KB_TEST_DATABASE_URL` must be allowed to create a database and
those extensions (the role CI uses is a superuser). With a role that may not, those tests
are skipped, not failed.

```bash
KB_TEST_DATABASE_URL=<a disposable test database, as a role that may create databases and the vector extension> uv run pytest
uv run pytest -m "not install"     # leave out the tests that build wheels and virtualenvs
```

The tests marked `install` build a wheel of each of the five packages, install them into
a new virtual environment, install `ego-os` into a second one from a git repository made
of the files being tested, and `uv add` it to a project of their own from the same
repository. They need `uv` and `git` on the path. The third-party dependencies come from
the package index or from uv's cache, at the versions `uv.lock` names (they are passed
to uv as constraints), so a pyproject edited without re-locking fails these tests too.
uv's cache is the one of whoever runs the suite, and each run leaves in it a copy of the
test's repository and the five wheels built from it, files not yet committed included;
`uv cache prune` removes them.

No test reads the shell's own `KB_DATABASE_URL`, `KB_CONFIG` or inference settings, and
every process a test starts gets an environment built from nothing. The one exception is
uv itself in the `install` tests, which keeps the shell's environment to find its cache
and the index, without the variables that name a config or a database.
