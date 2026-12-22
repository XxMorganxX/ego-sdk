# Orchard Desk: an example host you can run

A small application that embeds the engine: it opens it, pulls a source of its own and
searches what it stored. It is part of this repository and of no wheel, so installing
`ego-os` does not install it: you get it with a checkout of the repository. Everything in
it is invented: Orchard Desk, a support tool for a payments product, its four tickets,
and the variable that holds its database URL.

| File | What it is |
|---|---|
| [`host.py`](host.py) | The application. It opens the engine on `kb.toml`, applies the migrations, pulls the source `tickets`, then searches for "refund window" and prints what it found. |
| [`orchard_desk/tickets.py`](orchard_desk/tickets.py) | Its connector: the class the engine calls to read the desk's tickets. |

No `kb.toml` is kept here. `kb init` writes it, in step 3 below.

The run uses no model. The config of step 3 switches the LLM passes and embedding off,
so the tickets are stored and found by their words.

## Run it

1. **Install `ego-os` with the `server` extra** into an environment, by one of the
   recipes under [Installing](../../README.md#installing) in the reference. `host.py`
   searches over MCP, and the `server` extra brings the MCP server and the `mcp` client
   library it imports. Run every command below in a shell where that environment is
   active, so that `kb` and `python` are the environment's own.

2. **Start a database.** The engine needs PostgreSQL 16 with three extensions.
   [A database the engine has to itself](../../../docs/setup/sdk-quickstart.md#a-database-the-engine-has-to-itself)
   in the quickstart has one `docker run` command for it, and the line that puts its URL
   in the variable `ORCHARD_KB_DATABASE_URL`. This example reads the same variable.

3. **Copy the example out of the checkout and write its config.** From the root of the
   checkout:

   ```bash
   cp -R KB_SDK/examples/orchard_desk ../orchard-desk-example
   cd ../orchard-desk-example
   kb init --database-url-env ORCHARD_KB_DATABASE_URL --llm none --embed none
   ```

   The copy keeps the file `kb init` writes out of the repository. The command asks
   nothing and connects to nothing: it writes a `kb.toml` that names the variable, keeps
   the engine's tables in a schema of their own, `kb`, and has the LLM passes and
   embedding off.

4. **Name the source.** Add this table at the end of `kb.toml`:

   ```toml
   [[source]]
   name      = "tickets"                        # stored on every record the source produces
   connector = "orchard_desk.tickets:Tickets"   # "package.module:Class"
   every     = "5m"                             # how often `kb serve` would pull it
   enrich    = false                            # store and search by words; send nothing to a model
   [source.options]
   project = "orchard"
   ```

5. **Check the config and run the host.**

   ```bash
   export PYTHONPATH="$PWD"
   kb config check
   python host.py
   ```

   `PYTHONPATH` names this directory so that the engine can import `orchard_desk`, which
   is installed nowhere. `kb config check` answers `ok:` and the path of the file.

## What it prints

On stdout, the first time:

```text
synced tickets: SyncResult(source='tickets', upserted=4, changed=4, deleted=0, errors=[], prune_skipped=None)
```

and then the text the tool `search_memories` returned: a JSON document that holds the
ticket titled `Refund window`, with the sentence of its content that matched. The other
three tickets share no word with the query and are not in it. The exit status is 0.

- **The first line is the result of the sync, printed whole.** The fields of that result
  are not public yet, so the host reads none of them, and the line may read differently
  in a later 0.x release. Run again, it says `changed=0`: the four tickets are sent to
  the store again and nothing is rewritten.
- **The first run installs the engine in the database.** `engine.migrate()` creates the
  three extensions and the schema `kb` in the empty database of step 2 and applies every
  migration, so that run takes a few seconds longer.
- **The lines on stderr are logs.** `policy: shipped defaults (no policy.toml)` appears
  twice, once for the host's own engine and once for the MCP server it starts, followed
  by one line for each request that server served. The first is a log record of the
  engine, which prints nothing by itself: `host.py` gives the logger `kb_core` a handler
  that writes to stderr, and an application with logging of its own routes these
  records there instead
  ([the logging recipe](../../../docs/setup/recipes/logging.md)).
  [First search](../../../docs/setup/sdk-quickstart.md#6-first-search) in the quickstart
  explains them, and the search itself.
- **The document says `"embedder": "unavailable"`.** That is the search saying it matched
  by words: embedding is off in this config, and nothing failed. The quickstart's step
  says when the field reads otherwise.
- **A step that fails is one line on stderr and exit status 1.** With the variable not
  set, for example:
  `host.py: the variable ORCHARD_KB_DATABASE_URL is not set; it holds the database URL`.

## What it shows, and what it leaves out

`host.py` imports the standard library, the public names of `ego_os` and the `mcp` client
library. Two things in the example are not on the public list yet, and both follow the
quickstart:

- **The connector imports `Record` from `kb_core.connectors`**, as the connector of
  [step 4](../../../docs/setup/sdk-quickstart.md#4-a-connector) does. `ego_os` exports
  no name for it yet.
- **The search goes through the MCP tool.** There is no search to call from Python yet,
  so the host starts the MCP server on the pipes of a subprocess and calls
  `search_memories`, as an agent would. The tool's name is public; the shape of what it
  returns is not, which is why the host prints the text and reads nothing out of it.

[Public API and stability](../../README.md#public-api-and-stability) in the reference
lists what a host can build on.

The example runs once and stops. An application that keeps the engine current runs
`kb serve` beside it, or calls `engine.sync` on a schedule of its own; the
[quickstart](../../../docs/setup/sdk-quickstart.md) goes on from here to serving,
pushed records and attaching an agent.
