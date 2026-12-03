# Quickstart: the engine inside your own application

For a developer who wants ego-OS as a component of another application, not as a
checkout with a dashboard. The example host is "Orchard Desk", an invented support tool
for a payments product: it has tickets it wants its agent to search, and orders that
arrive one at a time.

**What you get.** One installed package and one command. A single long-running process
keeps the engine's tables current in a schema of its own in your database: it pulls your
sources on a schedule, accepts records you push, embeds them when you give it an
embedder, and answers an agent over MCP on this machine only. No repository checkout is
involved at any point, and the first run of this guide uses no model at all.

The steps, in the order you take them:

1. [Install](#1-install)
2. [The database](#2-the-database)
3. [`kb.toml`](#3-kbtoml)
4. [A connector](#4-a-connector)
5. [Check the config](#5-check-the-config)
6. [Serve](#6-serve)
7. [Push records](#7-push-records)
8. [Attach an agent](#8-attach-an-agent)
9. [Three levels](#three-levels): what the engine does with no model, with an embedder,
   and with an LLM

## 1. Install

Install with [uv](https://docs.astral.sh/uv/), into the environment your application
runs in, from the repository's URL:

```bash
uv add "ego-os @ git+https://github.com/XxMorganxX/ego-sdk.git#subdirectory=KB_SDK"
```

or, into an environment uv does not manage as a project:

```bash
uv pip install "ego-os @ git+https://github.com/XxMorganxX/ego-sdk.git#subdirectory=KB_SDK"
```

`ego-os` is the only name to ask for. It depends on four sibling packages
(`ego-os-core`, `ego-os-retrieval`, `ego-os-mcp`, `ego-os-connectors`), and uv takes all
four from the same repository at the same commit. To stay on one revision, name a tag or
a commit before the `#`: `...ego-sdk.git@<tag or commit>#subdirectory=KB_SDK`.

**Do not use pip for this.** pip does not follow the paths that tie the five packages
together. It would look the four sibling names up on a package index, where this project
does not publish them, and would install whatever someone else had published under one
of those names. For the same reason, never install a sibling by its bare name.

The install gives you the `kb` command (`kb --version` prints `ego-os` and its version)
and the import package `ego_os`. Python 3.11 or newer is required.

## 2. The database

The engine needs PostgreSQL (16 is the version it is tested on) with three extensions
available: `vector` (pgvector), `ltree` and `pg_trgm`. With `schema = "kb"` it keeps
every table of its own in that schema. The schema can be in a database the engine has to
itself, or in the database your application already uses, and there the engine creates,
reads and changes none of your tables.

**In your application's database the engine connects as a role of its own.** That role
owns the schema `kb` and holds nothing on your tables: it owns none of them and was
granted nothing on them, directly or through a grant to `PUBLIC`. The engine checks this
every time it starts, before it creates anything, in the schema the extensions are
installed in (`public`, as a rule): a role that owns a table or a view there, or was
granted anything on one, is refused, and the message names what it found. With your
tables in that schema a superuser is refused, because a superuser owns everything. So is
the role your application connects as, because it owns your tables.

An administrator creates the role, the schema and the three extensions once, with the
six statements of [the shared-database recipe](recipes/shared-database.md). The recipe
also says what each start-up refusal means, and what to do when your application's
grants reach every role.

What the engine itself may create is the `mode` setting:

- `integrated`: its schema, if that is missing and its role is allowed to, and never an
  extension. A missing extension stops it with the SQL to run. This is the setting for a
  database someone else administers, your application's above all.
- `managed`: its schema and any missing extension, if its role is allowed to; for
  `vector` that means a superuser. The extension is created in `public`, or beside the
  installed ones when those share another schema, and never in the engine's schema.
  With a superuser this is for a database the engine has to itself, an empty development
  database above all. Once the recipe's statements have been run nothing is missing, so
  the dedicated role starts in either mode.

One engine per database: two engines in one database are not supported, even in two
schemas.

Put the connection URL in a variable of your own. In your application's database it is
the dedicated role's URL, as here. The config names the variable and never holds the
URL:

```bash
export ORCHARD_KB_DATABASE_URL="postgresql://kb_engine:<password>@db.example.com:5432/orchard"
```

## 3. `kb.toml`

One file describes the install. Put it in the directory you start the engine from:

```toml
# kb.toml
[database]
url    = { env = "ORCHARD_KB_DATABASE_URL" }   # the name of a variable, never the URL
schema = "kb"                                  # every engine table lives in this schema
mode   = "managed"                             # or "integrated", see the database step

[[source]]
name      = "tickets"              # stored on every record this source produces
connector = "my_app.kb:Tickets"    # "package.module:Class"
every     = "5m"                   # how often it is pulled; "tick" means every heartbeat
enrich    = false                  # store and search by words; send nothing to a model
[source.options]
project = "orchard"

[enrichment]
llm_passes = false                 # no enrichment pass: no model is asked to complete text

[embedding]
enabled = false                    # no embedder: nothing is sent to be embedded

[mcp]
host = "127.0.0.1"                 # the listener an agent connects to, on this machine
port = 3000
```

- **Secrets are references.** `url` is written as `{ env = "NAME" }`. A URL typed into
  the file is refused, and no command prints one.
- **A source's name is its identity.** It is stored on every record the source produces.
  Renaming a source re-keys its records.
- **`enrich = false`** on the sources, with **`llm_passes = false`** and
  **`[embedding] enabled = false`**, keeps this first run free of any model: records are
  stored and found by their words. The two tables matter even though no source enriches:
  a note an agent writes through the listener (`add_memory`) is queued for enrichment by
  the write itself, whatever the sources say, and with both off the engine settles it at
  once without sending it anywhere. [Three levels](#three-levels) says what to change for
  search by meaning and for entities and concepts.
- **`[mcp] host`** must be `127.0.0.1`, `localhost` or `::1`. The listener has no
  authentication, and for those three names it turns away any request whose `Host`
  header does not name this machine.

The other tables a `kb.toml` may hold are described under
[Configuration](../operations.md#configuration-kbtoml) in the operator guide.

## 4. A connector

A connector is a class that turns one of your application's stores into records. This
one is pulled: the engine calls `fetch()` on the source's schedule, and `fetch()` yields
a record for everything the source holds right now.

```python
# my_app/kb.py
"""Orchard Desk's support tickets, as a source the engine pulls."""
from collections.abc import Iterator

from pydantic import BaseModel, ConfigDict

from kb_core.connectors import Record
from kb_core.paths import sanitize_slug

# Stands in for the application's own store. A real connector reads its database or
# its API here.
_TICKETS = (
    ("refund-window", "Refund window",
     "Orchard Pay refunds are accepted for thirty days after a sale."),
    ("card-reader", "Card reader",
     "The card reader pairs with the till over the counter network."),
)


class Tickets:
    """The tickets of one project."""

    class Options(BaseModel):
        """What `[source.options]` may hold. A key that is not declared here is refused."""

        model_config = ConfigDict(frozen=True, extra="forbid")
        project: str

    # Only the default: the engine sets `source` on the instance from the name the
    # source is configured under, so a record is built with `self.source`.
    source = "tickets"

    def __init__(self, options: "Tickets.Options") -> None:
        self.options = options

    def fetch(self) -> Iterator[Record]:
        for key, title, content in _TICKETS:
            external_id = f"{self.options.project}-{key}"
            yield Record(
                source=self.source,
                external_id=external_id,       # stable: the same id updates the same record
                type="note",
                parent_path="",                # a dotted folder path; "" is the source's root
                slug=sanitize_slug(external_id),
                title=title,
                content=content,
            )
```

Three rules of the contract:

- **`external_id` is the record's identity.** Yield the same id again and the record is
  updated; stop yielding it and, for a pulled source, it is removed.
- **A connector translates and nothing else.** `fetch()` opens no engine connection and
  computes no ids.
- **Options are validated before anything starts.** `[source.options]` is checked
  against the class's `Options` model. Type a credential there as
  `kb_core.config.Secret`, so it is written as `{ env = "NAME" }` in the file.

**The class must be importable by the Python that runs `kb`.** The config names it by
import path, so `my_app` has to be installed in the same environment as `ego-os` (what a
uv project with a build backend does for its own package), or its directory has to be on
`PYTHONPATH`. This applies to every enabled source: one connector that cannot be
imported stops the whole install from starting.

A source that receives records instead of fetching them needs no class of yours; see
[Push records](#7-push-records). The full contract, with its optional hooks, is the
docstring of `kb_core.connectors`, and
[`KB_Connectors/`](../../KB_Connectors/README.md) holds worked examples.

## 5. Check the config

```bash
kb config check
```

prints `ok: <path>` and exits 0, or names the first setting that is wrong and exits 1.
It validates the file, imports each enabled source's connector and validates its
options. It constructs nothing and connects to nothing, so it runs before the database
exists and without any variable set. An answer of
`source.tickets.connector: cannot import my_app.kb: No module named 'my_app'` means the
package is not importable in this environment (see the previous step).

```bash
kb config show
```

prints every resolved value and where it came from: the file, a variable or a default.
A secret is shown as its reference, never as its value.

Both read `kb.toml` in the working directory. Name another file with `--config PATH`,
or with the `KB_CONFIG` variable.

## 6. Serve

```bash
kb serve --only ingest,mcp
```

runs the engine in the foreground until you stop it: `ingest`, which pulls your sources
and stores what they yield, and `mcp`, the listener an agent connects to. With
`enrich = false` on every source, the LLM passes off and embedding off, that is the whole
engine, and no model takes part, a note the attached agent writes included.

**First it checks** everything that would otherwise leave a service failing and
restarting for ever, and stops at the first problem with one line and exit status 1:
the config and its sources (the check of the previous step), that the database URL's
variable is set, the receiver's key when the receiver is on, the listener's host, that
nothing already listens on the listener's port or the receiver's, the inference routing
file, and the policy, passes and prompts a service loads as it starts. Then it opens the
database and applies the pending migrations, once. A database the engine must not
install itself in (see [The database](#2-the-database)) is refused here too, with what
to change.

**Then it starts** the services, each a child process with its output prefixed by its
name. There are five:

| Service | What it does |
|---|---|
| `ingest` | pulls your sources, runs the push receiver, enriches and embeds |
| `reanalyze` | re-runs enrichment passes over records whose inputs changed |
| `resolve` | promotes and merges entities |
| `consolidate` | derives concepts |
| `mcp` | the MCP listener, at `http://127.0.0.1:3000/mcp` with the config above |

`kb serve` with no option starts all five, or `ingest` and `mcp` when the config switches
the LLM passes off ([Three levels](#three-levels)), as the config of this guide does: for
it, plain `kb serve` starts the same two as the command above. The five are what it
starts from the third level on. `--only` and `--except` choose among them:

```bash
kb serve --only ingest,mcp        # only these
kb serve --except consolidate     # all but these
```

`reanalyze`, `resolve` and `consolidate` work on what enrichment produces. The config of
this guide enriches nothing, so the command above leaves them out;
[Three levels](#three-levels) says when to run them.

- **A provider that does not answer is a warning, not a refusal.** If the inference
  routing sends a task to a provider that is not reachable (the local inference server,
  a remote embedder), the command says so on stderr, names the tasks that will fail
  until it answers, and starts anyway. The question it asks a provider carries no text.
  With the config of this guide the warning names `embed` on every start;
  [Three levels](#three-levels) says why.
- **A service that fails is restarted,** after a delay that doubles up to thirty
  seconds. **A service that finishes by itself is not:** one that exits with status 0
  has no work to do and is left alone.
- **Stop it** with Ctrl-C or SIGTERM. Every service is stopped and the command exits 0.
- **The dashboard API and the local inference server are not started.** Both belong to
  a checkout. If your routing uses a local inference server, run it yourself and name
  it in `KB_INFERENCE_URL`.

To pull one source once, without waiting for its schedule, run `kb sync tickets`. It
prints one line, for example `[tickets] upserted=2 deleted=0 errors=0`. A name the
config does not declare is refused with the names it does.

The operator guide has the reference: [`kb serve`](../operations.md#kb-serve).

## 7. Push records

A source can also be pushed to. Declare it with the engine's own record decoder, and
switch the receiver on:

```toml
[[source]]
name      = "orders"
connector = "kb_core.connectors:RecordDecoder"
every     = "1m"                   # how often pushed records are drained into the store
enrich    = false

[ingest]
receiver = { enabled = true, host = "127.0.0.1", port = 8030 }
```

The receiver's key is read from `KB_INGEST_SECRET` (generate one with
`openssl rand -hex 32`); `kb serve` refuses to start the receiver with a key that is
missing, short or a placeholder.

**Over HTTP.** `POST /ingest/<source>` on the receiver, signed with that key. The body
is an envelope: the record's own fields go under `"payload"`.

```json
{
  "external_id": "order-1001",
  "payload": {
    "external_id": "order-1001",
    "title": "Order 1001",
    "content": "Orchard Pay order for one card reader, to be collected in the shop."
  }
}
```

The decoder is handed `payload` and nothing else. A body with the record's fields at the
top level is still answered `202`, and then nothing is stored, because its payload is
empty. Inside `payload`, only `external_id` is required; `title`, `content`,
`parent_path`, `slug`, `tags` and `uri` are optional.

A Python sender signs the exact bytes it posts:

```python
import json
import os
import urllib.request

from kb_core.ingest.receiver import signed_headers

path = "/ingest/orders"
body = json.dumps({"external_id": "order-1001", "payload": {
    "external_id": "order-1001", "title": "Order 1001",
    "content": "Orchard Pay order for one card reader, to be collected in the shop.",
}}).encode()
request = urllib.request.Request(
    "http://127.0.0.1:8030" + path, data=body, method="POST",
    headers=signed_headers(os.environ["KB_INGEST_SECRET"], path, body))
print(urllib.request.urlopen(request).read().decode())     # {"queued": <n>}
```

The signature, for a sender in another language, is described in
[the webhook recipe](recipes/webhook.md#endpoint). Keep the receiver on loopback: the
shared key is its only protection.

**In process.** An application that already runs Python can stage the same record
without HTTP and without the key:

```python
from ego_os import Engine, load_config

with Engine.open(load_config("kb.toml")) as engine:
    engine.push("orders", external_id="order-1001", payload={
        "external_id": "order-1001", "title": "Order 1001",
        "content": "Orchard Pay order for one card reader, to be collected in the shop.",
    })
```

Either way the record is staged durably and stored when the `ingest` service next
drains the source, so the server of the previous step has to be running for it to
appear.

## 8. Attach an agent

An agent that speaks MCP over HTTP is pointed at the listener's address,
`http://127.0.0.1:3000/mcp`. An agent that can only start its server as a subprocess is
given `kb mcp --attach`:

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

The process the agent starts is a relay to the listener that is already running. The
instructions, the tool list, every result and every error are the listener's own, passed
through unchanged. It opens no database connection and needs no database URL, so any
number of agents can be attached to the one server that holds the database.

- **`--url`** is the listener's address, used as written; no config is read. Without it
  the address comes from the `[mcp]` table of the config the command finds, so an agent
  started in the directory that holds `kb.toml` needs only `["mcp", "--attach"]`.
- **`--wait SECONDS`** keeps trying for that long when nothing answers yet, for an agent
  that is started together with the server. The default is to try once.
- **Nothing but protocol is written to stdout.** Refusals go to stderr.

| Exit status | Meaning |
|---|---|
| 0 | the agent closed the process's stdin |
| 1 | no listener answered at the address, or the listener went away while attached |
| 2 | usage error, or a config that cannot be read when no `--url` is given |

When the listener goes away the relay exits with status 1, and the agent's client starts
it again as it would any server that exited.

**A client that should boot its own server** is given `kb mcp` instead, with no
`--attach`: the MCP server over stdio, opening the database itself. It needs the
database URL's variable in the client's environment, and it is for a setup with no
long-running server, since nothing ingests while only it is running.

## Three levels

The engine does more as you give it more. Each level adds one requirement to the one
before.

| Level | Needs | Config | Gives |
|---|---|---|---|
| Memories and keyword search | Postgres | sources with `enrich = false`, `[enrichment] llm_passes = false`, `[embedding] enabled = false`; `kb serve --only ingest,mcp` | ingest, MCP search by words and path |
| Semantic search | plus an embedder: the local inference server (`KB_INFERENCE_URL`) or a remote endpoint ([recipe](recipes/remote-embedder.md)) | sources with `enrich = true`, `[enrichment] llm_passes = false`, `kb serve` | search by meaning |
| Entities and concepts | plus an LLM provider chosen in `inference.toml` (the shipped routing uses the `claude` CLI) | sources with `enrich = true`, the shipped enrichment file, `kb serve` | the derived layers |

**Memories and keyword search** is the config of this guide: `enrich = false` on the
sources, and the two lines `[enrichment] llm_passes = false` and
`[embedding] enabled = false`. The sources' setting keeps their records away from any
model; the two lines do the same for a note an agent writes with `add_memory`, which is
queued by the write itself and is then settled with nothing sent anywhere. At this level
`kb serve` prints, on every start, its warning that the local inference provider is
unreachable for `embed`. That is expected: the shipped routing sends `embed` to a local
server this level does not run, the check asks every provider the routing names whether
embedding is on or not, and search uses words only. The warning goes away at the next
level, once that server answers.

**Semantic search** embeds every record and runs no LLM pass. Two changes:

1. `enrich = true` on the sources to embed.
2. `[embedding] enabled = false` taken out, so the embedder runs. The LLM passes stay
   off:

   ```toml
   [enrichment]
   llm_passes = false
   ```

A note an agent writes is then embedded as well, by the ingest daemon at its next poll,
with no command run.

With the switch off no enrichment file and no prompt is read, and no model is asked to
complete text. `kb serve` then starts `ingest` and `mcp` only: `reanalyze`, `resolve`
and `consolidate` only make model calls, and `--only` naming one of them is refused. A
`[preferences]` value has nowhere to render, because no prompt is sent, so a config that
sets one is refused at start, as any preference with nowhere to render is.

Then run `kb serve` with an embedder reachable: the local inference server at
`KB_INFERENCE_URL`, or a remote OpenAI-compatible endpoint. A remote embedder is sent
the text of every record and every search query, and the choice is made once per
database; read [the remote-embedder recipe](recipes/remote-embedder.md) before choosing
one.

**Entities and concepts** runs the shipped enrichment passes and all five services. Take
`llm_passes = false` out again, so the passes shipped with the package apply, and run
plain `kb serve`. A note an agent writes is then analysed like any other note: it gets its
entities and its document kind, and the triage gate, which may mark an ingested note as
noise, is never asked about it. Every pass is a model call routed by `inference.toml`; the
shipped file sends them to the `claude` command-line tool, which must be installed and
signed in for the user that runs `kb serve`. To route them elsewhere, write an
`inference.toml` of your own, starting from the one in the repository's `KB_Core/`
directory, and name it under `[files] inference`.

## Good to know

- **One interpreter runs everything.** `kb serve` starts each service with the Python
  that runs `kb`, and with the import path `kb` itself has, so one install of your
  connector's package covers them all. The directory you start it in is not on that
  path: a connector that lives there needs the directory on `PYTHONPATH`, and a file of
  yours there that shares its name with an installed module does not get in a service's
  way. A command run from another environment (a second virtualenv, an agent that boots
  `kb mcp` with its own Python) must be able to import every enabled connector too.
- **One engine per database.** Any number of processes of the same install may share
  it; a second install needs a database of its own.
- **Which config a command reads:** `--config PATH`, else the file `KB_CONFIG` names,
  else `kb.toml` in the working directory. `--config` belongs to each subcommand:
  `kb serve --config kb.toml`.
- **The config in Python.** The same models are importable, for an application that
  opens the engine itself:

  ```python
  from ego_os import Database, Engine, EngineConfig, Secret, Source

  config = EngineConfig(
      database=Database(url=Secret.env("ORCHARD_KB_DATABASE_URL"), schema="kb"),
      sources=[Source(name="tickets", connector="my_app.kb:Tickets", enrich=False,
                      options={"project": "orchard"})],
  )

  with Engine.open(config) as engine:
      engine.migrate()
      print(engine.sync("tickets").upserted)
  ```

- **Steering the prompts.** A `[preferences]` section in `kb.toml` adds entity
  categories, emphasis and example names, sets description and concept lengths and the
  example document kinds, within limits the engine checks when it reads the file. They
  steer the LLM passes, so a config with `llm_passes = false` cannot set them. The
  settings, what each one reaches and when a change applies:
  [the preferences recipe](recipes/preferences.md).
- **Reference.** Every command, option and exit status:
  [`KB_SDK/README.md`](../../KB_SDK/README.md). Running the engine day to day, health
  checks and backups: [the operator guide](../operations.md).
