# Quickstart: the engine inside your own application

For a developer who wants ego-OS as a component of another application, not as a
checkout with a dashboard. The example host is "Orchard Desk", an invented support tool
for a payments product: it has tickets it wants its agent to search, and orders that
arrive one at a time.

**What you get.** One installed package and one command. A single long-running process
keeps the engine's tables current in a schema of its own in your database: it pulls your
sources on a schedule, accepts records you push, embeds them when you give it an
embedder, and answers an agent over MCP on this machine only. No repository checkout is
involved at any point, and the first run of this guide uses no model at all. The guide
can be followed from an empty directory, and its sixth step is a first search.

The steps, in the order you take them:

1. [Install](#1-install)
2. [The database](#2-the-database)
3. [`kb.toml`](#3-kbtoml)
4. [A connector](#4-a-connector)
5. [Check the config](#5-check-the-config)
6. [First search](#6-first-search)
7. [Serve](#7-serve)
8. [Push records](#8-push-records)
9. [Attach an agent](#9-attach-an-agent)
10. [Three levels](#three-levels): what the engine does with no model, with an embedder,
    and with an LLM

## 1. Install

Install with [uv](https://docs.astral.sh/uv/), into the environment your application
runs in, from the repository's URL:

```bash
uv add "ego-os[graph,server] @ git+https://github.com/XxMorganxX/ego-sdk.git#subdirectory=KB_SDK"
```

or, into an environment uv does not manage as a project:

```bash
uv pip install "ego-os[graph,server] @ git+https://github.com/XxMorganxX/ego-sdk.git#subdirectory=KB_SDK"
```

`ego-os` is the only name to ask for. It depends on four sibling packages
(`ego-os-core`, `ego-os-retrieval`, `ego-os-mcp`, `ego-os-connectors`), and uv takes all
four from the same repository at the same commit. To stay on one revision, name a tag or
a commit before the `#`: `...ego-sdk.git@<tag or commit>#subdirectory=KB_SDK`.

The two extras in the brackets are what this guide uses beyond the engine itself.
`server` adds the MCP server and everything that listens on HTTP: the first search
(step 6), the listener an agent connects to (step 7), the push receiver (step 8) and the
relay an agent starts (step 9) need it. `graph` adds the packages that cluster memories
into concepts, which the last of the [three levels](#three-levels) needs. Without the
brackets the install is the headless engine: it syncs, stores, enriches and searches from
Python, and a command that needs an extra stops with one line that names it. The
[reference](../../KB_SDK/README.md#installing) has the table.

**Licenses.** `graph` brings two GPL-licensed packages, igraph and leidenalg. `server`
brings only permissively licensed ones, and the install without extras holds no
GPL-licensed package. A host that cannot accept the GPL leaves `graph` out of the
brackets and goes without concept clustering; the list of each extra's licenses is under
[License](../../README.md#license) in the repository README.

**Do not use pip with the git URL.** pip does not follow the paths that tie the five
packages together in the repository. It would look the four sibling names up on a package
index, where this project does not publish them, and would install whatever someone else
had published under one of those names. For the same reason, never install a sibling by
its bare name, with an extra or without. To install with pip or Poetry, build the five
wheels and install the files:
see ["From wheels"](../../KB_SDK/README.md#from-wheels) in the reference for the `kb`
command.

The install gives you the `kb` command (`kb --version` prints `ego-os` and its version)
and the import package `ego_os`. Python 3.11 or newer is required; the packages are
tested on Python 3.11 to 3.14.

### Starting from an empty directory

To follow this guide before there is an application to put the engine in, make a
directory with an environment of its own and an empty package, `my_app`, for the
connector of step 4:

```bash
mkdir orchard-desk && cd orchard-desk
uv venv --python 3.13
source .venv/bin/activate
uv pip install "ego-os[graph,server] @ git+https://github.com/XxMorganxX/ego-sdk.git#subdirectory=KB_SDK"
mkdir my_app && touch my_app/__init__.py
export PYTHONPATH="$PWD"
```

Every command of the steps below is run in this directory, in a shell where the
environment is active, so that `kb` and `python` are the environment's own, and where
`PYTHONPATH` names the directory, so that `my_app` can be imported although it is
installed nowhere (step 4 says what imports it). A new shell needs the `source` and
`export` lines again. Any Python from 3.11 to 3.14 does in place of 3.13.

## 2. The database

The engine needs PostgreSQL (16 is the version it is tested on) with three extensions
available: `vector` (pgvector), `ltree` and `pg_trgm`. With `schema = "kb"` it keeps
every table of its own in that schema. The schema can be in a database the engine has to
itself, or in the database your application already uses, and there the engine creates,
reads and changes none of your tables.

### A database the engine has to itself

This is the short way to a first run, and the usual one in development. With Docker,
one command starts the server and one line names the database:

```bash
docker run -d --name orchard-kb-db -e POSTGRES_PASSWORD='<password>' -e POSTGRES_DB=orchard -p 127.0.0.1:5432:5432 pgvector/pgvector:pg16
export ORCHARD_KB_DATABASE_URL='postgresql://postgres:<password>@127.0.0.1:5432/orchard'
```

Put a password of your own in place of `<password>`, the same one in both lines. Letters
and digits need no escaping inside a URL. The variable is one of your own: the config
names it and never holds the URL.

- **The image** is PostgreSQL 16 with `vector` built for it; `ltree` and `pg_trgm` come
  with PostgreSQL itself. So all three extensions are available, and none is installed
  yet: the database `orchard` starts empty.
- **The engine installs itself.** `postgres` is the server's superuser, and
  `mode = "managed"`, which the next step writes, lets the engine create what is
  missing. The first command that opens the database (step 6) creates the three
  extensions and the schema `kb` in it and applies the migrations.
- **`127.0.0.1:` before the port** publishes the server to this machine only. Without
  it Docker publishes the port on every network interface, and that one password is all
  that stands between the network and the database.
- **If port 5432 is taken** by a PostgreSQL that already runs on this machine, change
  the first `5432` of `-p 127.0.0.1:5432:5432`, and the port in the URL, to a free one
  such as 5440. The second `5432` is the port inside the container and stays.
- **The data is in the container.** `docker stop orchard-kb-db` and
  `docker start orchard-kb-db` keep it; `docker rm -f orchard-kb-db` deletes it.

A PostgreSQL 16 server you already run does as well: create an empty database on it, and
name it in the variable with a role that may create the three extensions there, or have
an administrator create them first.

A database that also holds your application's tables is not set up this way. It follows
the rest of this step and [the shared-database recipe](recipes/shared-database.md)
instead.

### The database your application already uses

If you ran the command above, go on to [step 3](#3-kbtoml).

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

Put the connection URL in a variable of your own, which the config names; it never
holds the URL. Here it is the dedicated role's URL:

```bash
export ORCHARD_KB_DATABASE_URL="postgresql://kb_engine:<password>@db.example.com:5432/orchard"
```

### What the engine may create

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

## 3. `kb.toml`

One file describes the install. `kb init` writes it. Run it in the directory you start
the engine from:

```bash
kb init --database-url-env ORCHARD_KB_DATABASE_URL --llm none --embed none
```

With these options it asks nothing. It connects to nothing and needs no variable set: it
writes `kb.toml`, says which of the variables the file names are not set yet, and prints
the commands of steps 5 and 7. `--llm none` and `--embed none` are also what it takes
when the two options are left out; they are written here because they are this guide's
first level, an install that uses no model. [Three levels](#three-levels) has the
options that turn one on. A `kb.toml` that is already there is never replaced unless you
add `--force`; `--update` changes it instead, key by key, and keeps everything you added.

The `[database]`, `[embedding]` and `[enrichment]` tables below are what `kb init` wrote;
the `[[source]]` and `[mcp]` tables you add by hand, so that the file reads:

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
  stored and found by their words. The two switches are off in any `kb.toml` that leaves
  them out; `kb init` writes them so that the file says what it does. They matter even
  though no source enriches: a note an agent writes through the listener (`add_memory`)
  is queued for enrichment by the write itself, whatever the sources say, and with both
  off the engine settles it at once without sending it anywhere.
  [Three levels](#three-levels) says what to change for search by meaning and for
  entities and concepts.
- **`[mcp] host`** must be `127.0.0.1`, `localhost` or `::1`. The listener has no
  authentication, and for those three names it turns away any request whose `Host`
  header does not name this machine.

The other tables a `kb.toml` may hold are described under
[Configuration](../operations.md#configuration-kbtoml) in the operator guide.

## 4. A connector

A connector is a class that turns one of your application's stores into records. This
one is pulled: the engine calls `fetch()` on the source's schedule, and `fetch()` yields
a record for everything the source holds right now. Save it as `my_app/kb.py`, the
module the `[[source]]` table of the previous step names:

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
`PYTHONPATH` (what the `export PYTHONPATH="$PWD"` of
[step 1](#starting-from-an-empty-directory) does). This applies to every enabled source:
one connector that cannot be imported stops the whole install from starting.

A source that receives records instead of fetching them needs no class of yours; see
[Push records](#8-push-records). The full contract, with its optional hooks, is the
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

prints the resolved values and where each came from: the file, a variable or a default.
A secret is shown as its reference, never as its value. Three kinds of key are printed
only once they differ from what an install had before they existed: a preference that
something set, `enrichment.llm_passes` when it is `false`, and `database.migrate` when
it is `manual`. So the file `kb init` wrote shows `enrichment.llm_passes = false` and no
`database.migrate` line, which means `auto`.

Both read `kb.toml` in the working directory. Name another file with `--config PATH`,
or with the `KB_CONFIG` variable.

## 6. First search

Pull the source once, by its name:

```bash
kb sync tickets
```

It answers `[tickets] upserted=2 deleted=0 errors=0`, after a line that says which
policy file is in use (`policy: shipped defaults (no policy.toml)`: none of yours). It
is the first command that opens the database, so before it pulls anything it installs
the engine there: in the database of [step 2](#a-database-the-engine-has-to-itself),
the three extensions, the schema `kb` and every migration. A name the config does not
declare is refused with the names it does.

The two tickets are now stored, and can be found by their words. An application
searches the engine the way an agent does, by calling the tool `search_memories` over
MCP, so the first search is a short MCP client. Save it beside `kb.toml`:

```python
# search.py
"""Search the engine for the refund ticket, the way an agent does: over MCP."""
import asyncio
import os
import sys

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


async def main() -> None:
    # `python -m ego_os` is the `kb` command, so this starts `kb mcp`: the MCP server on
    # the pipes of a subprocess. It listens on no port and stops when the block ends.
    # `env` hands it this shell's variables, the database URL's among them; left out,
    # the client library passes on only a handful.
    server = StdioServerParameters(command=sys.executable, args=["-m", "ego_os", "mcp"],
                                   env=dict(os.environ))
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as client:
            await client.initialize()
            found = await client.call_tool("search_memories", {"query": "refund window"})
    for part in found.content:
        if part.type == "text":
            print(part.text)


asyncio.run(main())
```

```bash
python search.py
```

prints what the tool returned, as text: a JSON document that holds the ticket titled
`Refund window`, with the sentence of its content that matched. No model took part: the
record was stored and found by its words.

Two fields at the top of the document say so: `"confidence"` has `"level": "keyword"`,
and `"embedder"` is `"unavailable"`. Nothing failed. This install has no embedder,
because the config says `[embedding] enabled = false`, so the query was matched by its
words and not by its meaning. The field reads `"ok"` once an embedder is configured
([Three levels](#three-levels)) and has embedded the query; on such an install
`"unavailable"` means the embedder did not answer.

The lines before the document are the log of the server the script started, written to
stderr: the policy line again, and one line for each request it served. A command
writes these lines for you. In an application that imports the engine they are log
records under the logger `kb_core`, and nothing shows them until the application gives
that logger a handler ([the logging recipe](recipes/logging.md)). On macOS the
client library may add one of its own as it stops that server, `Process group
termination failed for PID ...`; nothing went wrong.

- **It needs the `server` extra**, which brings the MCP server and the `mcp` client
  library the script imports. An install without it stops at the import.
- **Nothing has to be running.** The script starts its own server, which opens the
  database itself, so it works before the next step and beside a running `kb serve`
  alike.
- **An agent does the same** with the server of the next step, to which it is attached
  in [step 9](#9-attach-an-agent). The tools it finds there are the ones this script
  could call.

## 7. Serve

```bash
kb serve --only ingest,mcp
```

runs the engine in the foreground until you stop it: `ingest`, which pulls your sources
and stores what they yield, and `mcp`, the listener an agent connects to. With
`enrich = false` on every source, the LLM passes off and embedding off, that is the whole
engine, and no model takes part, a note the attached agent writes included.

**First it checks** everything that would otherwise leave a service failing and
restarting for ever, and stops at the first problem with one line and exit status 1:
the config and its sources (the check of step 5), that the database URL's
variable is set, the receiver's key when the receiver is on, the listener's host, that
nothing already listens on the listener's port or the receiver's, the inference routing
file, and the policy, passes and prompts a service loads as it starts. Then it opens the
database and applies the pending migrations, once. A database the engine must not
install itself in (see [The database](#2-the-database)) is refused here too, with what
to change. A team that applies schema changes itself sets `[database] migrate =
"manual"` and runs `kb migrate`:
[Migrations](../operations.md#migrations) in the operator guide.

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
  The config of this guide sends nothing to a model, so no provider is asked and no
  such warning is printed.
- **A service that fails is restarted,** after a delay that doubles up to thirty
  seconds. **A service that finishes by itself is not:** one that exits with status 0
  has no work to do and is left alone.
- **Stop it** with Ctrl-C or SIGTERM. Every service is stopped and the command exits 0.
- **The dashboard API and the local inference server are not started.** Both belong to
  a checkout. If your routing uses a local inference server, run it yourself and name
  it in `KB_INFERENCE_URL`.

To pull one source at once, without waiting for its schedule, run `kb sync tickets`,
the command of [step 6](#6-first-search), in another shell. It works beside the running
server.

The operator guide has the reference: [`kb serve`](../operations.md#kb-serve).

## 8. Push records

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
missing, short or a placeholder. The config and the key are read when `kb serve` starts:
stop it, set the variable in its shell, and start it again. A sender needs the same
value in its own shell.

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

## 9. Attach an agent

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
| Memories and keyword search | Postgres | `kb init --llm none --embed none`, sources with `enrich = false`; `kb serve --only ingest,mcp` | ingest, MCP search by words and path |
| Semantic search | plus an embedder: an OpenAI-compatible endpoint whose model returns vectors 1024 wide ([recipe](recipes/remote-embedder.md)), or the local inference server (`KB_INFERENCE_URL`) | `kb init --embed openai-compatible ...`, sources with `enrich = true`, `kb serve` | search by meaning |
| Entities and concepts | plus an LLM provider chosen in `inference.toml`: any OpenAI-compatible endpoint with one key, the Anthropic API, or your own Claude Code login through the `claude` CLI (the shipped routing) | `kb init --llm openai-compatible ...`, `--llm anthropic` or `--llm claude-code`, which writes `[enrichment] llm_passes = true` and the `inference.toml`; sources with `enrich = true`, the shipped enrichment file, `kb serve` | the derived layers |

The table is about an install that has a `kb.toml`. **`kb serve` with no `kb.toml`** (none
in the working directory, no `--config`, no `KB_CONFIG`) does not start at the first
level: it takes its settings from the environment, as an install from before `kb.toml`
existed does, and that is the third level with embedding on. It starts all five
services, routes the ten completion tasks to the `claude` command-line tool by the
routing shipped with the package, and embeds at the local inference server
(`KB_INFERENCE_URL`). On a machine that has neither it starts all the same, with a
warning that names what is missing, and each pass and each embed then fails when it is
tried. Its first line says which it is: `[kb-serve] config: the environment (no
kb.toml)`. To start from the first level, run `kb init` first.

**Memories and keyword search** is the config of this guide, as `kb init` wrote it:
`[enrichment] llm_passes = false` and `[embedding] enabled = false`, with
`enrich = false` on the sources. The sources' setting keeps their records away from any
model; the two switches do the same for a note an agent writes with `add_memory`, which
is queued by the write itself and is then settled with nothing sent anywhere. With
embedding off the install has no embedder at all: no vector is made for a record, an
entity, a concept or a search query, no embedding provider is asked anything, `kb serve`
has nothing to say about an inference server, and search uses words only.

**Semantic search** embeds every record and runs no LLM pass. It needs an embedder, and
any endpoint that speaks the OpenAI protocol (`/embeddings`) can be one. `kb init` writes
the config for it:

```bash
kb init --database-url-env ORCHARD_KB_DATABASE_URL --embed openai-compatible \
  --url https://example.com/v1 --key-env ORCHARD_EMBED_KEY --embed-model example-embed
```

Run it in place of the command of step 3. In a directory that already holds this guide's
`kb.toml`, add `--update`: the command then changes only the keys that differ and keeps your
`[[source]]` and `[mcp]` tables. What it writes:

1. `[embedding] enabled = true` in `kb.toml`, so the install has an embedder. The LLM
   passes stay off:

   ```toml
   [enrichment]
   llm_passes = false
   ```

2. An `inference.toml` beside `kb.toml`, which sends `embed` to the endpoint, and
   `[files] inference = "inference.toml"` in `kb.toml` to name it. The key is read from
   the variable `--key-env` names when a service starts, and is written nowhere. Leave
   `--key-env` out for an endpoint that needs no key.

Then set `enrich = true` on the sources, so that their records are embedded: `--update`
names the ones that say `false` and does not change them.

**Every vector column is 1024 wide**, so the model must return vectors of 1024 values;
many models take a `dimensions` setting, and the engine sends 1024 in it. The width is
verified by `kb init` when the key variable is set, with one fixed text embedded at the
endpoint, and by `kb serve` at start in any case: each refuses a model that answers with
another width, and `kb init` then writes nothing. If you know the model's width, say it
with `--embed-dimensions`; any number but 1024 is refused before anything is asked.

A remote embedder is sent the text of every record and every search query, and the
choice is made once per database; read
[the remote-embedder recipe](recipes/remote-embedder.md) before choosing one. The other
embedder is the local inference server of the engine's repository, a separate program
that this package does not install: for it, write `[embedding] enabled = true` yourself,
leave `[files] inference` out, and point `KB_INFERENCE_URL` at the server.

A note an agent writes is then embedded as well, by the ingest daemon at its next poll,
with no command run.

With the LLM passes off no enrichment file and no prompt is read, and no model is asked
to complete text. `kb serve` then starts `ingest` and `mcp` only: `reanalyze`, `resolve`
and `consolidate` only make model calls, and `--only` naming one of them is refused. A
`[preferences]` value has nowhere to render, because no prompt is sent, so a config that
sets one is refused at start, as any preference with nowhere to render is.

**Entities and concepts** runs the shipped enrichment passes and all five services. Turn
the passes on, and run plain `kb serve`:

```toml
[enrichment]
llm_passes = true
```

Left out, the switch is off: a `kb.toml` runs no LLM pass until it says so, because each
pass is a model call and the config has to name what answers it. With the passes on, a
note an agent writes is analysed like any other note: it gets its entities and its
document kind, and the triage gate, which may mark an ingested note as noise, is never
asked about it.

Every pass is routed by `inference.toml`, the file `[files] inference` names. There are
three ways to power the passes, and `kb init` writes the config for each: the switch
above, the routing file with a `[task.<name>]` block for every task, and `[files]
inference` to name it. Run the command in place of the one of step 3; in a directory
that already holds this guide's `kb.toml`, add `--update`, which keeps your `[[source]]`
and `[mcp]` tables.

- **One endpoint and one key.** Any endpoint that speaks the OpenAI protocol
  (`/chat/completions`, and `/embeddings` if it is to embed as well) serves every pass
  from one block:

  ```bash
  kb init --database-url-env ORCHARD_KB_DATABASE_URL --llm openai-compatible \
    --url https://example.com/v1 --key-env KB_LLM_API_KEY --llm-model example-chat
  ```

  Add `--embed openai-compatible --embed-model example-embed` for the same endpoint to
  embed as well, with the same key. The block the command writes into `inference.toml`,
  which is also what a file written by hand needs:

  ```toml
  # inference.toml
  [provider.openai-compatible]
  url              = "https://example.com/v1"
  api_key          = { env = "KB_LLM_API_KEY" }
  completion_model = "example-chat"
  ```

  and in `kb.toml`:

  ```toml
  [files]
  inference = "inference.toml"
  ```

  The routing file also has a `[task.<name>]` block for every task, each with
  `provider = "openai-compatible"`, and `[task.embed]` with the provider that embeds.
  The key is read from the variable the block names, and is written nowhere.
  [The remote-embedder recipe](recipes/remote-embedder.md#the-same-endpoint-for-the-llm-passes)
  has the whole file, with the embedder on the same endpoint and the same key, and says
  what is sent: prompt and note text go to the endpoint you name.
- **The Anthropic API.**

  ```bash
  kb init --database-url-env ORCHARD_KB_DATABASE_URL --llm anthropic
  ```

  routes the tasks to `provider = "anthropic"`, each with the model the shipped routing
  gives it; set `ANTHROPIC_API_KEY` where the services run. A routing on the `anthropic`
  provider runs every pass at the provider's default effort; the shipped routing, on the
  `claude` command-line tool, runs entity extraction at a higher one, so the two do not
  extract identically.
- **Your Claude Code login.** `kb init --llm claude-code` sends every pass to the
  `claude` command-line tool you installed and signed in, on your own subscription, and
  writes the routing file for you. Your Claude Code login is for your own KB (your data,
  on a machine or container you run, for your own agents); a product or service that
  serves other people uses an API key (`--llm anthropic` or `--llm openai-compatible`).
  [Your Claude Code login](#your-claude-code-login), below, has the command, what it
  checks, and the recipe for a server or a container. With no `[files] inference` at
  all, the routing shipped with the package applies, and it sends every pass to `claude`
  as well.

To change one task's provider or model, start from an `inference.toml` that `kb init`
wrote: it lists every task, each in a `[task.<name>]` table of its own with the provider
and the model it runs on.

### Your Claude Code login

Run this where `kb serve` will run, as the user that will run it:

```bash
kb init --database-url-env ORCHARD_KB_DATABASE_URL --llm claude-code --embed none
```

If the `kb.toml` of step 3 is already there, add `--update`, which keeps your
`[[source]]` and `[mcp]` tables. The command asks the `claude` command-line tool
whether it is signed in (`claude auth status`) and writes two files either way:

- **Signed in.** `inference.toml` routes the ten completion tasks to `claude-cli`, with
  the model the engine's own routing names for each, and `kb.toml` says `[enrichment]
  llm_passes = true`. One line says how `claude` is signed in: with your Claude Code
  login, or with a token from the environment.
- **Not found, or signed out.** The same routing is written with `llm_passes = false`,
  so nothing is switched on that would fail, and the two ways to sign in are printed:
  `claude auth login`, or the token recipe below. The exit status is still 0. Sign in,
  then set `llm_passes = true` under `[enrichment]` in `kb.toml`, or run `kb init
  --update --llm claude-code`, which asks `claude` again, sets that key and changes
  nothing else.

`kb init` never asks for a token, and nothing it writes or prints holds one.

Claude has no embedding model, so this powers the LLM passes and not search by meaning:
you get entities and concepts, with search by words. To have both, give the same command
the embedder options of the level above (`--embed openai-compatible --url ... --key-env
... --embed-model ...`).

**Whom it is for.** Your Claude Code login is for your own KB (your data, on a machine
or container you run, for your own agents); a product or service that serves other
people uses an API key (`--llm anthropic` or `--llm openai-compatible`). The engine
reaches your login only by running the unmodified `claude` command you installed: it
never collects, stores or passes on a Claude credential. One thing this guide cannot
settle: a knowledge base enriches in the background and makes many `claude -p` calls,
and whether a background service is ordinary use of Claude Code is Anthropic's to say.
Read Anthropic's terms for Claude Code before you depend on it, and use an API key when
in doubt.

**On a server or in a container**, where no browser can open:

1. Install the `claude` command-line tool for the user that runs `kb serve`.
2. On a machine with a browser, run `claude setup-token`. It signs you in and prints a
   long-lived token; it needs a paid Claude plan.
3. Set `CLAUDE_CODE_OAUTH_TOKEN` to that token in the environment of the service: a
   secret of the container, or an environment file only that user can read. Never put
   it in `kb.toml`, `inference.toml` or a command line.
4. Leave `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` out of that environment. Either
   one outranks the token for the `claude` command. The engine removes both from the
   environment it gives `claude` anyway, so a key your application needs for something
   else does not get in the way.
5. Run `kb init --llm claude-code` there, with the token set, or copy the two files it
   wrote on another machine: neither holds the token.

The engine never runs `claude` with `--bare`, which is the one mode that does not read
the token.

`kb serve` checks at start. When a task is routed to `claude-cli` and the command is
missing or signed out, it prints one
`kb serve: warning: the claude-cli inference provider is not ready (...)` line that names
the tasks, and starts the services anyway. When the command is signed in and its sign-in
ends within seven days, the passes run and the line reads
`kb serve: warning: the claude-cli inference provider is signed in, with an end in sight (...)`.
No output of `kb init` or `kb serve`, and no error a failed pass leaves behind, holds
the token: where the `claude` command itself repeats it, it is replaced with `<secret>`.

## The HTTP API

Orchard Desk's web backend is not written in Python, so it cannot import `Memories`.
It reads and searches over HTTP instead. The listener is off until the config says
otherwise; add a table to `kb.toml`:

```toml
[http]
enabled = true
secret  = { env = "ORCHARD_HTTP_SECRET" }
```

and give the variable a value before starting the engine
(`export ORCHARD_HTTP_SECRET="$(openssl rand -hex 32)"`). `kb serve` now starts one more
service, `http`, and prints where it listens:

```text
[kb-serve] HTTP API: http://127.0.0.1:8050
```

```bash
curl -s http://127.0.0.1:8050/v1/search \
  -H "Authorization: Bearer $ORCHARD_HTTP_SECRET" \
  -H "Content-Type: application/json" \
  -d '{"query": "refund", "limit": 5}'
```

answers the hits as JSON: each with the whole memory, a snippet, and a `confidence` for
the result set. `GET /v1/memories/{id}` reads one memory, `GET /v1/memories?under=...`
lists a subtree page by page, and `GET /healthz` says the process is up. There is no
route that writes.

Three things to know before a service depends on it:

- **Stored text arrives in a frame.** Every `content`, `summary` and `snippet` is wrapped
  in `<untrusted-ID>...</untrusted-ID>`, because it is text someone else wrote and a
  model must read it as data. Pass it to a model as it is; add `?frames=false` when the
  text is for a person.
- **The secret is one key to everything.** Whoever holds it reads every memory; there
  are no per-client keys. Without a `secret` the listener serves only this machine, and
  it refuses to start on any other address. It speaks plain HTTP, so anything beyond
  loopback goes behind TLS.
- **A search counts as an access** unless the body says `"track_access": false`, which a
  service that polls should send.

It needs the `server` extra, as the MCP listener does. Every field, status and limit is
in [the HTTP API recipe](recipes/http-api.md).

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
      source=(
          Source(name="tickets", connector="my_app.kb:Tickets", enrich=False,
                 options={"project": "orchard"}),
      ),
  )

  with Engine.open(config) as engine:
      engine.migrate()
      engine.sync("tickets")
  ```

  The source list is written as the keyword `source=` with a tuple because that is the
  spelling a type checker accepts; `sources=[...]` works when the code runs and a
  checker rejects it. The packages ship their type information, and this example is
  type-checked in CI against the built wheels. What a host can build on is listed under
  ["Public API and stability"](../../KB_SDK/README.md#public-api-and-stability) in the
  reference.

- **An example you can run.** The repository holds a small application that goes from
  a `kb.toml` written by `kb init` to a first search in one script. It opens the engine
  in its own process, applies the migrations, pulls a connector of its own and finds a
  ticket through `search_memories`, with no model. It is in the repository and in no
  wheel, so it needs a checkout; its
  [README](../../KB_SDK/examples/orchard_desk/README.md) has the steps.

- **Steering the prompts.** A `[preferences]` section in `kb.toml` adds entity
  categories, emphasis and example names, sets description and concept lengths and the
  example document kinds, within limits the engine checks when it reads the file. They
  steer the LLM passes, so a config with `llm_passes = false` cannot set them. The
  settings, what each one reaches and when a change applies:
  [the preferences recipe](recipes/preferences.md).
- **Reference.** Every command, option and exit status:
  [`KB_SDK/README.md`](../../KB_SDK/README.md). Running the engine day to day, health
  checks and backups: [the operator guide](../operations.md).
