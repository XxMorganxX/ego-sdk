# Recipe: a remote embedder (optional)

By default the engine embeds with the local model server (`KB_Inference`, over Ollama).
Note text then never leaves the machine for an embedding, and an install that keeps that
default does not need this recipe: nothing about it changes.

The engine can instead embed with a remote endpoint that speaks the OpenAI embeddings
protocol (`POST <url>/embeddings`). This recipe sets that up, and says what the choice
means before you make it, because it is made once per database.

## What a remote embedder means

A remote embedder sends text to the provider you name. Everything the engine embeds goes
there:

- every note: its title with its summary or its text, and a long note's text again in
  chunks;
- every entity: its name, aliases, description, the titles and snippets of the notes that
  mention it and, for a class, the names of its members;
- every concept: its name and description;
- every search query an agent runs through the MCP server.

That includes every note an agent writes or edits (`add_memory`, `update_memory`, the
dashboard's new note): such a note is queued by the write itself and embedded by the
ingest daemon at the lane's next poll, so its text goes to the provider without any
command being run.

Each text is clipped to 6000 characters before it is sent, the same clip the local server
applies. The request carries the model's name and the texts and, when you configured one,
the key. It goes to the address in `url` and nowhere else: a redirect to another address
is not followed.

This is separate from where the enrichment tasks go. An install can keep every enrichment
task where it is and embed remotely, or the other way round. The same endpoint can also
serve the enrichment tasks, from the same block and with the same key:
[The same endpoint for the LLM passes](#the-same-endpoint-for-the-llm-passes).

The embedding switch (`[embedding] enabled = false` in `kb.toml`, `KB_EMBED_ENABLED=0`)
turns the embedder off altogether: with it off the install has no embedder, nothing in
the list above is embedded, no text is sent to the endpoint to be embedded, and no
process asks for its key. The one exception is `kb-embed-backfill`, which is run to embed
and does so whatever the switch says: see [After a refusal](#after-a-refusal) for what
each form of it sends.

## 1. Configure it

**With the `kb` command.** A new install of the package has all of this section written
for it:

```bash
kb init --embed openai-compatible --url https://example.com/v1 \
  --key-env KB_EMBED_API_KEY --embed-model example-embed
```

That writes a `kb.toml` with `[embedding] enabled = true` and `[files] inference =
"inference.toml"`, and beside it an `inference.toml` that holds the provider block below
and routes `embed` to it. The key is named, never asked for: `--key-env` takes the name
of the variable, and the command says when that variable is not set yet. When it is set
(or the endpoint needs no key and `--key-env` is left out), `kb init` embeds one fixed
text at the endpoint before it writes anything, and writes nothing if the endpoint
rejects the request or the vector is not 1024 values wide. When it could not ask, it
says that the width was not verified; `kb serve` verifies it at start in any case
([A reply of the wrong width](#a-reply-of-the-wrong-width)). Add
`--llm openai-compatible --llm-model example-chat` to send the LLM passes to the same
endpoint with the same key. The rest of this section is what those files hold, for an
install that writes them by hand.

**By hand.** In an install that has a `kb.toml`, embedding has to be switched on there,
because a `kb.toml` that leaves it out has no embedder, whatever the routing says:

```toml
[embedding]
enabled = true
```

An install with no `kb.toml` embeds unless `KB_EMBED_ENABLED` turns it off.

In the `inference.toml` the install uses (`KB_Core/inference.toml` unless `[files]
inference` or `KB_INFERENCE_ROUTING` names another), change the existing `[task.embed]`
block and add the provider block:

```toml
[task.embed]
provider = "openai-compatible"

[provider.openai-compatible]
url        = "https://example.com/v1"
model      = "example-embed"
api_key    = { env = "KB_EMBED_API_KEY" }
dimensions = 1024
```

The file already holds one `[task.embed]` block; edit that one, a second is a TOML error.
`[task.embed]` takes no `model` of its own with this provider: the model is named once,
in the provider block.

| Key | Default | Rule |
|---|---|---|
| `url` | required | The base address. The engine posts to `<url>/embeddings`. It must be an `http` or `https` address with a host, and takes no user name, password, query or fragment. |
| `model` | required | The embedding model's name, sent in every embedding request and recorded as the embedder of the database. |
| `dimensions` | required | Must be `1024`, the width of every vector column. A model that cannot return 1024 values cannot be used. |
| `completion_model` | none | The model of the completion tasks routed to this provider. Not used by the embedder: see [The same endpoint for the LLM passes](#the-same-endpoint-for-the-llm-passes). |
| `api_key` | none | `{ env = "NAME" }`: the name of the environment variable that holds the key. Leave the line out for an endpoint that needs no key. |
| `query_instruction` | `""` | A string that holds `{q}` where the query goes, wrapped around each search query before it is embedded (write a literal brace doubled). Empty, the bare query is embedded. Notes, entities and concepts are always embedded as they are. It is part of what the database records, so decide it before the first note is embedded. |
| `confidence_strong`, `confidence_weak` | unset | This model's own thresholds for search confidence, set together or not at all: numbers above 0 and at most 1, the weak one not above the strong one. Unset, search reports its confidence as `uncalibrated` (see [Uncalibrated confidence](#uncalibrated-confidence)). |
| `send_dimensions` | `true` | Whether each request carries `"dimensions": 1024`. Some models return 1024 values only when asked; some endpoints reject the field. Set `false` for those: the reply must still be 1024 values wide. |

Any other key is refused at start as an unknown key, `timeout` and `concurrency` included.
Three things are fixed for an embedding request: it may take 60 seconds, carries at most
32 texts, and each text is clipped to 6000 characters.

## 2. Give every process the key

The key is read from the environment and is never written in `inference.toml`: a key typed
there as the value of `api_key` is refused at start, without being echoed. Put it where
every engine process finds it, `KB_Core/.env` for the services `kb-run` starts:

```
KB_EMBED_API_KEY=<the key your provider gave you>
```

Every process that embeds needs it: the daemons, `kb-embed-backfill` and `kb-consolidate`
run from a shell, and `kb-mcp` wherever it is launched, including the launch entry of an
MCP client that starts it with an environment block of its own. A process that embeds
and is started without the variable stops at start and names it.

The key is never printed: not by `python -m kb_core.config show`, not in an error (the
endpoint's reply is quoted with the key replaced by `<secret>`), and not in a log.

## 3. Start it

Restart the services: the routing file is read once, at start. On a new database the
first note that is embedded records the embedder, and the process that recorded it says
so on its error stream:

```
[kb] embedding: recorded this database's embedder as openai-compatible:example-embed (1024 dimensions)
```

## The same endpoint for the LLM passes

The block is not for the embedder alone. An endpoint that also answers
`POST <url>/chat/completions` can serve the enrichment tasks from the same block: one
`url` and one key for everything the engine asks of a model. Add `completion_model` to
the block and route the tasks to the provider. A complete routing file that sends
everything to one endpoint:

```toml
[provider.openai-compatible]
url              = "https://example.com/v1"
api_key          = { env = "KB_LLM_API_KEY" }
completion_model = "example-chat"
model            = "example-embed"
dimensions       = 1024

[task.embed]
provider = "openai-compatible"

[task.entity_gate]
provider = "openai-compatible"
[task.discover_classes]
provider = "openai-compatible"
[task.classify_memory]
provider = "openai-compatible"
[task.extract_entities]
provider = "openai-compatible"
[task.doc_kind]
provider = "openai-compatible"
[task.describe_entity]
provider = "openai-compatible"
[task.merge_judge]
provider = "openai-compatible"
[task.meaning_gate]
provider = "openai-compatible"
[task.concept_label]
provider = "openai-compatible"
[task.curate_parse]
provider = "openai-compatible"
```

- **What is sent.** Each completion is one `POST <url>/chat/completions` that carries the
  model's name and two messages: the pass's system prompt, with the shape of the reply it
  must give appended, and the user prompt, which holds note text. Nothing else is asked
  of the endpoint, so any server that speaks the protocol will do. Note text leaves the
  machine for every pass routed there, as it does for the embedder.
- **The model.** `completion_model` serves every completion task routed to the provider.
  A task may name another with a `model` line of its own; a completion task routed there
  with neither is refused at start, by name. `[task.embed]` still takes no `model`: the
  embedding model is the block's.
- **Either kind alone.** With `[task.embed]` left on `local`, the block needs only `url`
  and `completion_model` (and `api_key`, if the endpoint wants one); `model` and
  `dimensions` are required only when `[task.embed]` routes to the provider.
- **Limits.** A completion task routed there takes no `effort` and no `timeout`. One call
  may take as long as `KB_INFERENCE_TIMEOUT` says, 300 seconds when it is unset. The
  provider takes no `concurrency`: the engine does not cap its calls, and an endpoint
  that answers 429 pauses the provider, as below.
- **The key.** One `api_key` line serves both kinds, under whatever variable name you
  give it; every process in step 2 needs that variable. A process started without it
  stops, naming the variable, when it first needs the endpoint for a completion task;
  with the passes on, `kb serve` refuses to start for it.
- **The switch.** The LLM passes run only when they are on: in a `kb.toml`,
  `[enrichment] llm_passes = true`. With the passes off, the completion routes are read
  (a routing file names every task) and never used: nothing is sent, and no key is asked
  for on their account.

`KB_Core/inference.toml` carries the same file as a commented example.

## Chosen once per database

Vectors from two models cannot be compared, so the database records the embedder that
made its vectors: the provider, the model, the width and the query instruction. Every
embed after that, by any process, is checked against the record, and an embedder that is
not the recorded one is refused. A refusal reads:

```
[kb] embedding: this database's vectors were made by openai-compatible:example-embed (1024 dimensions) and the configured embedder is openai-compatible:other-embed (1024 dimensions). Changing the embedder of a populated database is not supported: restore the previous setting or start a new database.
```

**Changing the embedder of a populated database is not supported: restore the previous setting or start a new database.**

A refused embedder costs the vectors and nothing else. Each process prints the refusal
once and carries on:

| What | While the embedder is refused |
|---|---|
| Ingest | Unchanged: notes are stored and the tree is kept up to date. |
| Enrichment | The LLM passes run. A note finishes enrichment without a vector and is never marked failed. |
| Entities | Descriptions, the merge scan and the merge judge run. Entities that are waiting for a new vector keep waiting. |
| Concepts | A consolidation run commits its concepts. A concept keeps the vector it had; a new one has none until a later run. |
| Search | Keyword-only (`"confidence": {"level": "keyword"}`): no query is compared with vectors from another model. |
| `kb-embed-backfill` | Stops with the refusal as its error. |

When the refusal can be known before a request is made, no text is sent. That is always so
for a remote embedder, which is identified by its configuration.

`kb-embed-backfill` is not a way to move a database to another model:
it only fills missing vectors, and `--stale` replaces only a vector made from older text,
with the embedder the database already records. No command re-embeds a database.

Run with no flag, `kb-embed-backfill` embeds every node that has no vector. That is more
than notes waiting for one: folders, entity nodes, the notes of a source with
`is_enrichable = false`, and the memories an agent wrote through the MCP server
(`add_memory`, source `agent`) that were stored before agent notes were queued and not
edited since, have no vector by design, and the daemons never give them one. Embedding
them changes what search compares a query with, and with a remote embedder it sends their
text to the provider. `kb-embed-backfill --queue-agent-notes` embeds nothing itself: it
queues the stored agent notes that are not already waiting and whose latest completion
records no model call for their current text, for the ingest daemon, which then embeds
each one (and analyses it, under the install's own settings), so with a remote embedder
their text goes to the provider too. A note whose vector is already current for its text
is not sent again. `--enriched-only` takes only the notes that finished enrichment without
a vector, and it is the form to run after a refusal.

## After a refusal

1. Restore the previous setting in `inference.toml`: the `[task.embed]` provider, and for
   a remote embedder its `model` and `query_instruction`, as they were when the database
   was first embedded. The refusal names the embedder the database records.
2. Restart the services.
3. Run `kb-embed-backfill --enriched-only` once, from `KB_Core/`, with `KB_DATABASE_URL`
   set (and `KB_CONFIG`, for an install that has a `kb.toml`):

   ```bash
   uv run kb-embed-backfill --enriched-only
   ```

   Notes that arrived while the embedder was refused finished enrichment without a
   vector, and this command is what fills them. With `--enriched-only` it embeds every
   note that finished enrichment without a vector, and that includes every note enriched
   while the embedding switch was off (`[embedding] enabled = false`,
   `KB_EMBED_ENABLED=0`): on an install that has the switch off, that is the whole
   enriched corpus, sent to the provider when the embedder is remote. Leave the flag in:
   without it the command also embeds every folder, every entity node, every note of a
   source that is never enriched and every memory an agent wrote through `add_memory`
   before agent notes were queued and that has not been edited since (see above). Entities and concepts need no command: the entity daemon and the next
   consolidation run fill theirs.

   A note that already had a vector and was edited while the embedder was refused keeps
   its previous vector until re-analysis next visits it: `--enriched-only` fills missing
   vectors only, so it does not replace that one.
4. To put those vectors right without waiting for re-analysis, run
   `kb-embed-backfill --stale` once, after step 3 (the two flags cannot be combined). It
   checks every node that has a vector with the embedding enricher's own content-hash
   check and embeds again only the ones made from older text, and prints how many it
   checked and re-embedded. Their new text is sent to the provider when the embedder is
   remote.

## An install from before embedders were recorded

A database that held vectors before embedders were recorded has no record yet. Until then
only the local model could embed, so those vectors are the local model's.

- **It keeps the local embedder: nothing to do.** The first embed after upgrading adopts
  the stored vectors as the local model's and says so once:

  ```
  [kb] embedding: this database already held vectors and no embedder record; adopted them as local:qwen3-embedding:0.6b (1024 dimensions)
  ```

- **An existing install cannot switch.** A remote embedder is refused on such a database
  exactly as on one that records another embedder, before any text is sent, and nothing is
  recorded. A remote embedder is for a new database.

## Uncalibrated confidence

`search_memories` and `search_graph` return a `confidence` block, and its `strong`, `weak`
and `none` levels come from two similarity thresholds that were measured for the local
model. Another model scores similarity on its own scale, so those numbers are never
applied to it. A remote embedder without thresholds of its own answers:

```json
"confidence": {"level": "uncalibrated", "best_similarity": 0.61, "n": 8}
```

For an agent that means: the rows are ranked as usual and the best similarity is reported,
but nothing has judged it. Read the rows; do not treat the level as a match or as a miss.
The tool descriptions tell agents the same.

Once you have measured where your model's scores separate a real match from an unrelated
one, set both keys in `[provider.openai-compatible]` and restart:

```toml
confidence_strong = 0.62
confidence_weak   = 0.48
```

The numbers above only show the form. The thresholds are not part of what the database
records, so setting or changing them is not a change of embedder.

Three other thresholds are cut on similarity scores and are tuned for the local model:
`KB_CONSOLIDATE_MIN_SIM` (the similarity under which two notes are not linked when
concepts are clustered), `KB_ENTITY_MERGE_DISTANCE` (how far apart two entities may be
and still be proposed as the same) and the floor under which an entity's description does
not count as a match when an entity is looked up. They are not adjusted for a remote
model; the two variables can be set by hand.

## When the provider is down

An endpoint that cannot be reached, or that answers 503 or 429, pauses the provider for
the time its `Retry-After` states (one minute when it states none, fifteen at most). A
rejected key (401 or 403) pauses it for fifteen minutes: it is an outage of the provider,
not a failure of each note. The pause is the provider's, so when the endpoint also serves
completion tasks it holds both kinds, whichever call met the failure. While the pause
lasts:

- notes are still ingested, and wait for enrichment; nothing is marked failed;
- an LLM pass routed to the endpoint waits the same way;
- entity vectors and concept vectors wait for the next pass;
- a search whose query cannot be embedded answers keyword-only.

Work resumes on its own when the pause ends. After fixing a rejected key, restart the
services so that they read the new one.

## Health checks

The health signals follow the routing. The local inference server is checked only when
some task still routes to it, so an install that embeds remotely and routes every
enrichment task away from `local` is not reported as down for a server it does not run.
`kb-healthcheck` also asks the remote endpoint whether it answers, with one
`GET <url>/models` that carries the key and no text: an endpoint that cannot be reached
or that refuses the key (401 or 403) is reported as a problem, and any other answer
counts as reachable. It reads the key from its own environment, as the processes in step
2 do; run without the variable, its request carries no key, and an endpoint that requires
one refuses it. The dashboard's `/healthz` never contacts the remote endpoint: that route
is unauthenticated, and each call to it would spend a keyed request on the provider.
`kb-healthcheck` asks for the embedder's sake: an endpoint that only serves completion
tasks is not asked by it. `kb serve` asks at start whichever kind routes there, with the
same request, and prints a warning when the endpoint does not answer or refuses the key;
with the LLM passes off it asks only for the embedder.

## A reply of the wrong width

A reply whose vectors are not 1024 values wide is refused before anything is stored. The
process prints it once and then stops asking that embedder:

```
[kb] embedding: the embedder openai-compatible:example-embed returned a vector of 1536 values, and every vector column is 1024 wide, so nothing was stored. Route `embed` to a model that returns 1024 values (`send_dimensions` asks the endpoint for that width).
```

It is handled like a refused embedder: notes finish enrichment without a vector and
nothing is marked failed. Fix the endpoint or the model (a model that returns 1024 values;
`send_dimensions = true` if it must be asked for that width), restart the services, then
run `kb-embed-backfill --enriched-only` once, as in [After a refusal](#after-a-refusal).

The same guard covers the local server: a local model made to answer with another width
(`OLLAMA_EMBED_DIMENSIONS` set on the inference server) is refused the same way.

## An endpoint that rejects the `dimensions` field

Some OpenAI-compatible servers answer an error for a request that carries `"dimensions"`.
Set `send_dimensions = false` in the provider block. `dimensions = 1024` stays: it is the
width that is stored, and a reply of another width is still refused.

## An endpoint that rejects every request

A wrong `url` (most often a base address without its `/v1`), a model name the endpoint
does not know, or the rejected `dimensions` field above makes the endpoint answer every
request with an error such as 400 or 404. That is not treated as an outage and nothing is
paused. The embedding step is the last step of enrichment, so each note runs its LLM
passes first and is then marked failed, with the endpoint's status and reply as the cause;
a failed note is tried again, three times in all by default, and its passes run again each
time.

So check the endpoint before a corpus is enriched through it. One request shows whether
the address, the model and the width are right (leave `"dimensions"` out for an endpoint
that rejects it):

```bash
curl -s https://example.com/v1/embeddings \
  -H "Authorization: Bearer $KB_EMBED_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "example-embed", "input": ["a first note"], "dimensions": 1024}'
```

The reply should hold one `embedding` of 1024 numbers. If notes have already failed this
way, fix the provider block, restart the services, and re-queue them from the dashboard's
**Ingestion** page (see [When enrichment fails](../../operations.md#when-enrichment-fails)).

## The MCP server

`kb-mcp` embeds each search query with the same embedder, and only ever compares it with
the database's record: a search never writes that record.

- `KB_EMBED_TIMEOUT` (seconds, default `15`) is how long one query embedding may take
  before the search falls back to keyword-only. It replaces the 60-second limit for
  `kb-mcp` alone.
- `kb-mcp` reads the routing file at start, as the daemons do. It stops on an invalid
  file, and on a provider block whose key variable is not set. With the embedding switch
  off it builds no embedder, embeds no query and does not ask for the key.
- With a remote embedder `kb-mcp` needs no `KB_INFERENCE_URL`: the address is the `url`
  in the routing file.

### On a host that serves tenants

A host with tenants (see [tenant onboarding](../../ops/tenant-onboarding.md)) has two
routing files, and they must name the same embedder:

- each tenant's daemons embed with the route in `KB_Core/inference.tenant.toml`, which is
  `local` as shipped, so a tenant database records the local embedder;
- `kb-mcp` is one process for every tenant, and embeds every tenant's search queries with
  the one embedder of the owner's routing file.

If the owner's file routes `embed` to a remote provider while the tenants' file stays
local, the owner's embedder is refused for every tenant database: each tenant's
`search_memories`, `search_graph` and `find_entity` answer keyword-only, with one refusal
line per database on the server's error stream. One case sends text before that: a tenant
database that holds no vectors and no record yet has nothing to refuse the embedder with,
so that tenant's search queries go to the owner's provider until the tenant's first note
is embedded.

Either keep the owner on the local embedder on a host that serves tenants, or, for tenant
databases that are new, give `inference.tenant.toml` the same `[task.embed]` route and the
same `[provider.openai-compatible]` block as the owner's file. Every tenant daemon then
needs the key too, and sends that tenant's text to the provider.
