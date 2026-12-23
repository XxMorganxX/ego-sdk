# Recipe: exporting and importing memories

`kb export` writes every memory, entity and link of an install to one file, in a plain,
documented format. `kb import` loads such a file into a new, empty install. Use them to
move an install's memories to another machine or to a later version of the engine, or to
read them with tools of your own.

The examples use an invented host, "Orchard Desk", and invented notes.

## kb-backup or kb export

The two do different jobs.

- **`kb-backup`** is for disaster recovery. It writes an encrypted `pg_dump` of the
  whole database, every table and tenant included, and `kb-backup restore` puts the same
  database back for the same engine. Use it on a schedule
  ([`ops/backup-restore.md`](../../ops/backup-restore.md)).
- **`kb export`** is for moving or reading memories. It writes the memories, entities and
  links of the one database the config names, in clear text, in a format that does not
  depend on the Postgres version or on the engine's tables. It is not a backup: it leaves
  out what is rebuilt after an import and some curation that is not (see
  [What is not carried](#what-is-not-carried)), and it does not export tenants.

## Exporting

```bash
kb export orchard-memories.jsonl --config kb.toml
```

```text
exported node=412 entity=37 entity_link=95 class_link=41 edge=12 to orchard-memories.jsonl
```

- **The file holds your notes in clear text.** Every title, text, summary and tag is in
  it as stored. Keep it where you keep the database, and delete it when it has done its
  job.
- **It is written only where you name it,** never to standard output (`-` is refused),
  and **readable by its owner only** (mode `0600`, whatever the umask). It is written to
  a temporary file in the same directory and renamed onto the name you gave once it is
  complete, so a failed export leaves no partial file.
- **A file that exists already is refused** (exit 1) and left as it was, even
  if it appears while the export runs. `--force` replaces it.
- **It holds no secret:** no database address, no key, no config. Nothing the command
  logs holds the file's content, its path or the database address, at any log level.
- It reads in one snapshot, so a sync that runs meanwhile is either wholly in the file or
  not in it. It writes nothing to the database and applies no migration: a database that
  lacks one is refused (exit 1), under `[database] migrate = "auto"` as under `"manual"`.
  Run `kb migrate` first.
- A record the format cannot hold is refused by its id (exit 1), and nothing is written:
  a line longer than 64 MiB, or a value the format has no type for.

## Importing

```bash
kb init --config kb.toml             # a new install, pointed at a new database
kb import orchard-memories.jsonl --config kb.toml
```

```text
imported node=412 entity=37 entity_link=95 class_link=41 edge=12 from orchard-memories.jsonl
```

- **Only into an empty database.** The database the config names must hold no node (no memory, folder or entity).
  One that does is refused, with the number it holds, and nothing is written:
  `kb import: the database already holds 3 nodes (memories, folders, entities); import only into an empty migrated database`.
- **Migrated first.** `kb import` applies the pending migrations as `kb sync` does; under
  `[database] migrate = "manual"` a schema that lacks one is refused with the line every
  command gives.
- **A long lock.** For the whole file the import holds a lock on `nodes` that lets
  readers in and keeps every other writer out (`SHARE ROW EXCLUSIVE`), so run it before
  the services that write start, not beside them.
- **Whole or nothing.** The file is applied in one transaction. A line that is refused
  rolls everything back, and the one-line refusal names the line by its number (exit 1).
- **The file is untrusted input.** Every line is checked against the format before it is
  written: its size, that it is one JSON object, its record kind, every field's presence
  and type, that no text holds U+0000, the path's labels, and that a parent or a link's
  ends come earlier in the file. A value from the file is never put into SQL, only
  passed as a parameter, and no refusal repeats a value from it. A line longer than
  64 MiB is refused without being read whole.
- **A file of another format version is refused** before the database is opened:
  `kb import: orchard-memories.jsonl is format version 2; this engine reads version 1`.
  This engine reads version 1 only.

## After an import

The import writes the rows the file holds and nothing more. It calls no model.

- **Vectors are rebuilt, not carried.** Run `kb-embed-backfill` once: it embeds every
  note and entity that has no vector (entities are marked for it). Until then search is
  by words only.
- **Concepts are rebuilt, not carried.** Run `kb-consolidate` (it needs the `graph`
  extra), or let the `consolidate` service of `kb serve` do it.
- **Analysis is not repeated.** The analysis cursors (`analyzed_class_hash`,
  `analyzed_kind_hash`, the `attempted_*` hashes, `last_gate_analyzed_at` and the rest)
  are carried as they were, never stamped anew. The entity classes and document kinds
  they are compared with are read from the imported rows themselves, so right after an
  import nothing is due that was not due on the source. Once the new install's
  vocabulary moves (a class is activated, a document kind is added) the notes it
  concerns are due for re-analysis, as they would have been on the source; so is a note
  whose `last_gate_analyzed_at` is older than the gate interval.
- **Enrichment is not queued.** A note that was enriched (`done`) stays `done`. A note in
  any other state (waiting, being enriched, failed) is imported as `none` and is not
  queued by the import. The next sync of an enrichable source queues it, as it queues
  every note of that source whose text has not been enriched.
- **A later sync can delete imported notes.** A source that is synced with pruning on
  removes the notes it no longer yields. Sync a source on the new install only where its
  files are present, or with `--no-prune`.
- **The activity log is empty for imported notes.** `ingest_log` is not carried, so the
  dashboard's activity views show nothing for them until they change.
- The database's own triggers run for every imported row, as for any insert: a done note
  gets its `done` row in `node_processing`, and a change notification is sent per row.

## What is not carried

Columns of the five carried tables that the file leaves out:

| Table | Column | Why, and how it comes back |
|---|---|---|
| `nodes` | `content_tsv` | generated by the database from the title and the text |
| `nodes` | `embedding` | a vector; rebuilt by kb-embed-backfill |
| `nodes` | `embedded_hash` | says which text the vector was made from; rebuilt with it by kb-embed-backfill |
| `entities` | `embedding` | a vector; rebuilt by kb-embed-backfill |
| `entities` | `embed_text_hash` | says which text the vector was made from; rebuilt with it by kb-embed-backfill |
| `entities` | `embed_dirty` | left at its default, true, so every entity's vector is made again |

Tables the file leaves out. The owner's curation (the entities and merges blocked by
hand, the concept constraints, separations and member overrides) **is not carried and is
lost**: a blocked entity or a refused merge can come back when notes are analysed again.

| Table | Why, and how it comes back |
|---|---|
| `age_decay_state` | a setting of the install; the target keeps its own |
| `agent_state` | the state of the running install, not of the memories |
| `concept_constraints` | the owner's curation; not carried, and lost |
| `concept_lobe_members` | derived from the graph; rebuilt by kb-consolidate |
| `concept_lobes` | derived from the graph; rebuilt by kb-consolidate |
| `concept_member_overrides` | the owner's curation; not carried, and lost |
| `concept_members` | derived from the graph; rebuilt by kb-consolidate |
| `concept_partition` | derived from the graph; rebuilt by kb-consolidate |
| `concept_run_requests` | derived from the graph; rebuilt by kb-consolidate |
| `concept_runs` | derived from the graph; rebuilt by kb-consolidate |
| `concept_separations` | the owner's curation; not carried, and lost |
| `concepts` | derived from the graph; rebuilt by kb-consolidate |
| `embedding_identity` | which embedder made the vectors; recorded again by kb-embed-backfill |
| `entity_candidates` | votes the analysis passes staged; staged again when a note is analysed |
| `entity_instance_blocks` | the owner's curation; not carried, and lost |
| `entity_merge_blocks` | the owner's curation; not carried, and lost |
| `entity_merge_candidates` | merge suggestions; suggested again by entity resolution |
| `entity_merges` | the history of past merges; not carried, and lost |
| `ingest_inbox` | the state of the running install, not of the memories |
| `ingest_log` | the activity log; it holds nothing for an imported note |
| `llm_call_attempts` | the state of the running install, not of the memories |
| `llm_jobs` | the state of the running install, not of the memories |
| `llm_usage` | the tokens the source's model calls used; the target counts its own |
| `mcp_tool_state` | the state of the running install, not of the memories |
| `mcp_trace` | a trace of past searches and tool calls |
| `node_chunks` | the vectors of a note's chunks; rebuilt by kb-embed-backfill |
| `node_processing` | the work queue's state; a database trigger writes a done row for each note imported as done |
| `provider_pause` | the state of the running install, not of the memories |
| `retrieval_judgment` | a trace of past searches and tool calls |
| `schema_migrations` | the target's own; kb import migrates it first |
| `skill_revision_files` | the skill and agent library, which has its own export |
| `skill_revisions` | the skill and agent library, which has its own export |
| `skills` | the skill and agent library, which has its own export |
| `sync_state` | a source's sync cursor; the next sync starts afresh |
| `turn_judgment` | a trace of past searches and tool calls |

## The format

This section is the contract of format `ego-os.portable`, version 1. The engine's tests
hold these tables to the code.

**Lines.** The file is UTF-8 text. Each line is one JSON object and ends with `\n`; no
line is longer than 64 MiB without its newline. JSON is strict: no `NaN` or `Infinity`,
and no key twice in one object. Every object has the key `record`, which says what the
line is. The first line is the header, the last line is the end record, and every line
between them is one record: all `node` records first, each after the node its
`parent_id` names, then `entity`, `entity_link`, `class_link` and `edge` records, each
after the nodes it names. A record holds `record` and exactly the fields of its table
below, every one of them, and nothing else; a field that may be null is written as
`null`, never left out.

**Identity.** Records carry ids and paths as they are stored. An id is the same on both
installs. Nothing in the format requires an id to be the one its `source` and
`external_id` derive, a path to be its parent's path and its slug, or a `content_hash` to
match the text: some of the engine's writers change one without the other, and the file
carries what the database holds.

**A later version.** A change that a reader of version 1 would misread (a new field, a
field that goes, another meaning) is a new version number. Scopes, when they come, will
be a field of version 2. This engine reads version 1 and refuses any other with one line
that names the version.

### Types

| Type | In JSON |
|---|---|
| `uuid` | a string, the id in its canonical lower-case form |
| `text` | a string without U+0000 |
| `ltree` | a string of labels joined by `.`; a label is 1 to 1000 letters, digits, `_` or `-` |
| `text[]` | an array of strings without U+0000 |
| `timestamptz` | a string, ISO 8601 with its offset from UTC |
| `real` | a finite JSON number |
| `integer` | a JSON integer from -2147483648 to 2147483647 |
| `boolean` | `true` or `false` |
| `jsonb` | any JSON value without U+0000 |
| `status` | `done` or `none` |

The export writes every time in UTC (`+00:00`) with microseconds.

### The header

`"record": "header"`, then:

| Field | Type | May be null |
|---|---|---|
| `format` | `text` | no |
| `version` | `integer` | no |
| `exported_at` | `timestamptz` | no |
| `engine` | `text` | no |
| `schema` | `text` | no |

`format` is `ego-os.portable` and `version` is `1`. `engine` is the version of
`ego-os-core` that wrote the file and `schema` the newest migration it ships; both are
for the reader's information, and the import does not compare them.

### `node`

A row of `nodes`: every memory, folder, entity and entity class.

| Field | Type | May be null |
|---|---|---|
| `id` | `uuid` | no |
| `source` | `text` | no |
| `external_id` | `text` | no |
| `type` | `text` | no |
| `parent_id` | `uuid` | yes |
| `slug` | `text` | no |
| `path` | `ltree` | no |
| `title` | `text` | yes |
| `content` | `text` | no |
| `summary` | `text` | yes |
| `uri` | `text` | yes |
| `tags` | `text[]` | no |
| `source_created_at` | `timestamptz` | yes |
| `source_updated_at` | `timestamptz` | yes |
| `event_at` | `timestamptz` | yes |
| `ingested_at` | `timestamptz` | no |
| `updated_at` | `timestamptz` | no |
| `content_hash` | `text` | no |
| `doc_kind` | `text` | yes |
| `importance` | `real` | no |
| `importance_modifiers` | `jsonb` | no |
| `access_count` | `integer` | no |
| `last_accessed_at` | `timestamptz` | yes |
| `dead_at` | `timestamptz` | yes |
| `dead_reason` | `text` | yes |
| `analysis_excluded` | `boolean` | no |
| `analysis_excluded_at` | `timestamptz` | yes |
| `entity_eligible` | `boolean` | no |
| `entity_skip_reason` | `text` | yes |
| `enrichment_status` | `status` | no |
| `enriched_at` | `timestamptz` | yes |
| `enriched_hash` | `text` | yes |
| `last_analyzed_at` | `timestamptz` | yes |
| `analyzed_class_hash` | `text` | yes |
| `analyzed_kind_hash` | `text` | yes |
| `attempted_class_hash` | `text` | yes |
| `attempted_kind_hash` | `text` | yes |
| `last_gate_analyzed_at` | `timestamptz` | yes |
| `recrawl_cursor_adoption_pending` | `boolean` | no |

`enrichment_status` is `done` for a note that was enriched and `none` for every other:
the export writes a note waiting for enrichment, in the middle of it or failed as `none`,
so the install it is imported into does not queue it.

### `entity`

A row of `entities`: the entity side of a node written earlier.

| Field | Type | May be null |
|---|---|---|
| `node_id` | `uuid` | no |
| `entity_type` | `text` | no |
| `canonical_name` | `text` | no |
| `aliases` | `text[]` | no |
| `description` | `text` | yes |
| `status` | `text` | no |
| `description_locked` | `boolean` | no |
| `pinned` | `boolean` | no |
| `kind` | `text` | yes |
| `occurred_at` | `timestamptz` | yes |

### `entity_link`

A row of `entity_links`: a memory linked to an entity.

| Field | Type | May be null |
|---|---|---|
| `memory_id` | `uuid` | no |
| `entity_id` | `uuid` | no |
| `link_type` | `text` | no |
| `weight` | `real` | yes |
| `role` | `text` | yes |
| `created_at` | `timestamptz` | no |
| `updated_at` | `timestamptz` | no |

### `class_link`

A row of `entity_class_links`: an entity linked to its class.

| Field | Type | May be null |
|---|---|---|
| `instance_id` | `uuid` | no |
| `class_id` | `uuid` | no |
| `weight` | `real` | yes |
| `origin` | `text` | no |
| `created_at` | `timestamptz` | no |
| `updated_at` | `timestamptz` | no |

### `edge`

A row of `edges`: a typed link from one node to another.

| Field | Type | May be null |
|---|---|---|
| `source_id` | `uuid` | no |
| `target_id` | `uuid` | no |
| `relation_type` | `text` | no |
| `weight` | `real` | yes |
| `created_at` | `timestamptz` | no |
| `updated_at` | `timestamptz` | no |

### The end record

`"record": "end"`, then `counts`: an object with one key per record kind (`node`,
`entity`, `entity_link`, `class_link`, `edge`) and the number of records of that kind
in the file. A file whose counts do not match its records was cut short or put together
from two, and is refused.

An example, shortened to its first and last lines:

```text
{"record":"header","format":"ego-os.portable","version":1,"exported_at":"2031-03-10T12:00:00.000000+00:00","engine":"0.1.0","schema":"0065_llm_usage"}
{"record":"node","id":"5b0a2c6e-0d1f-5c4a-9a52-3f2b8f0e6a10","source":"tree","external_id":"orchard","type":"folder","parent_id":null,"slug":"orchard","path":"orchard", ...}
{"record":"end","counts":{"node":412,"entity":37,"entity_link":95,"class_link":41,"edge":12}}
```

## Exit statuses

| Status | `kb export` | `kb import` |
|---|---|---|
| 0 | the file was written | the file was imported |
| 1 | a database that cannot be reached or lacks a migration; a file that exists already, without `--force`; a record that cannot be written; a file that cannot be written | a database that cannot be reached or holds memories already, or lacks a migration under `manual`; a file of another format version or version 1 with a line that is refused; a file that cannot be read |
| 2 | a usage error: `-` or a directory for the file, a config that cannot be read, a database URL variable that is not set | the same |

Each refusal is one line on stderr under the command's name. None holds a value from the
file or the database URL.
