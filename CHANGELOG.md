# Changelog

## Unreleased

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
`openai-compatible`, a remote `/embeddings` endpoint for `embed` only. Its block takes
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
checkout; neither needs a checkout to run. pip cannot resolve the sibling packages, and
nothing is published to a package index. Quickstart: `docs/setup/sdk-quickstart.md`.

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
to start, and a set `[preferences]` value is refused as having nowhere to render. The key
defaults to `true`, `kb config show` prints it only when it is `false`, and an install that
does not set it behaves as before.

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
