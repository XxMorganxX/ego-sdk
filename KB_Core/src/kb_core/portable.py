"""A portable copy of an install's memories, entities and links: `kb export` and
`kb import`.

**The format** is `ego-os.portable`, version 1: UTF-8 text, one JSON object per line,
each line ended by `\\n`. The first line is the header, the last the end record, and
between them one record per row of five tables, in this order:

- `node`: a row of `nodes` (every memory, folder, entity and class is one), parents
  before their children;
- `entity`: a row of `entities`, the entity side of a node written earlier;
- `entity_link`: a row of `entity_links`, a memory linked to an entity;
- `class_link`: a row of `entity_class_links`, an instance linked to its class;
- `edge`: a row of `edges`, a typed link between two nodes.

Each record holds `record` (its kind) and exactly the fields of its column table below (`NODE`,
`ENTITY`, `ENTITY_LINK`, `CLASS_LINK`, `EDGE`), no more and no fewer. The end record
holds the number of records of each kind, so a file that was cut short, or two files
run together, is refused. `docs/setup/recipes/portable-export.md` is the contract, and
a test holds its tables to the ones here.

What is not carried is `NOT_CARRIED`, each with how it comes back: the vectors and
everything else derived from the text is rebuilt after an import, not copied.

**One validator.** `Checker` is the only place a record's shape is decided, and both
sides run it: the export on every record before it writes it, the import on every line
it reads. So a file the export wrote is one the import accepts. It checks only what the
engine guarantees of every row it stores: the field set and each field's type, no
U+0000 in any text (Postgres text cannot hold one), ltree labels, unique ids and paths,
and that a parent or a link's endpoint was written earlier in the file. It does not
check that `content_hash` matches the text (some writers update the text and leave the
hash), that `id` is the one `source` and `external_id` derive, or that `path` is the
parent's path and the slug: no check proves every writer keeps those, and the values
are carried as they are stored.

**The export** reads in one REPEATABLE READ, READ ONLY transaction and writes the file
through a temporary file in the target's directory, created owner-only (0600) and
renamed onto the target once it is complete and synced. The file is the owner's notes
in clear text. Nothing here logs its content, its path or the database address: the log
lines hold counts.

**The import** treats the file as untrusted. It reads one bounded line at a time
(`MAX_LINE_BYTES`), parses it strictly, validates it, and inserts it with fixed SQL
whose only inputs are parameters. It runs in one transaction on an empty database:
everything is applied or nothing is. It calls no model and no `KnowledgeBase` method.

Standard library, psycopg and `kb_core.db` only, so a bare install imports it.
"""
from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

import psycopg
from psycopg.types.json import Jsonb

logger = logging.getLogger(__name__)

FORMAT = "ego-os.portable"
VERSION = 1

# The longest line either side handles, in bytes of UTF-8 without its newline. The export
# refuses a record whose line is longer, naming it; the import refuses such a line without
# reading it whole.
MAX_LINE_BYTES = 64 * 1024 * 1024

# The longest ltree label Postgres accepts, in characters.
_LABEL_MAX = 1000

# ---- the column tables -------------------------------------------------------------------
#
# One per record kind: (field, type, may be null), in the order a record holds them. The
# field is the column's name. The types are those of `TYPES`.

TYPES: dict[str, str] = {
    "uuid": "a string, the id in its canonical lower-case form",
    "text": "a string without U+0000",
    "ltree": "a string of labels joined by `.`; a label is 1 to 1000 letters, digits, `_` "
             "or `-`",
    "text[]": "an array of strings without U+0000",
    "timestamptz": "a string, ISO 8601 with its offset from UTC",
    "real": "a finite JSON number",
    "integer": "a JSON integer from -2147483648 to 2147483647",
    "boolean": "`true` or `false`",
    "jsonb": "any JSON value without U+0000",
    "status": "`done` or `none`",
}

Column = tuple[str, str, bool]

NODE: tuple[Column, ...] = (
    ("id", "uuid", False),
    ("source", "text", False),
    ("external_id", "text", False),
    ("type", "text", False),
    ("parent_id", "uuid", True),
    ("slug", "text", False),
    ("path", "ltree", False),
    ("title", "text", True),
    ("content", "text", False),
    ("summary", "text", True),
    ("uri", "text", True),
    ("tags", "text[]", False),
    ("source_created_at", "timestamptz", True),
    ("source_updated_at", "timestamptz", True),
    ("event_at", "timestamptz", True),
    ("ingested_at", "timestamptz", False),
    ("updated_at", "timestamptz", False),
    ("content_hash", "text", False),
    ("doc_kind", "text", True),
    ("importance", "real", False),
    ("importance_modifiers", "jsonb", False),
    ("access_count", "integer", False),
    ("last_accessed_at", "timestamptz", True),
    ("dead_at", "timestamptz", True),
    ("dead_reason", "text", True),
    ("analysis_excluded", "boolean", False),
    ("analysis_excluded_at", "timestamptz", True),
    ("entity_eligible", "boolean", False),
    ("entity_skip_reason", "text", True),
    ("enrichment_status", "status", False),
    # The analysis cursors: carried as they were, so a note analysed under the same
    # vocabulary is not due again on the install it was imported into.
    ("enriched_at", "timestamptz", True),
    ("enriched_hash", "text", True),
    ("last_analyzed_at", "timestamptz", True),
    ("analyzed_class_hash", "text", True),
    ("analyzed_kind_hash", "text", True),
    ("attempted_class_hash", "text", True),
    ("attempted_kind_hash", "text", True),
    ("last_gate_analyzed_at", "timestamptz", True),
    ("recrawl_cursor_adoption_pending", "boolean", False),
)

ENTITY: tuple[Column, ...] = (
    ("node_id", "uuid", False),
    ("entity_type", "text", False),
    ("canonical_name", "text", False),
    ("aliases", "text[]", False),
    ("description", "text", True),
    ("status", "text", False),
    ("description_locked", "boolean", False),
    ("pinned", "boolean", False),
    ("kind", "text", True),
    ("occurred_at", "timestamptz", True),
)

ENTITY_LINK: tuple[Column, ...] = (
    ("memory_id", "uuid", False),
    ("entity_id", "uuid", False),
    ("link_type", "text", False),
    ("weight", "real", True),
    ("role", "text", True),
    ("created_at", "timestamptz", False),
    ("updated_at", "timestamptz", False),
)

CLASS_LINK: tuple[Column, ...] = (
    ("instance_id", "uuid", False),
    ("class_id", "uuid", False),
    ("weight", "real", True),
    ("origin", "text", False),
    ("created_at", "timestamptz", False),
    ("updated_at", "timestamptz", False),
)

EDGE: tuple[Column, ...] = (
    ("source_id", "uuid", False),
    ("target_id", "uuid", False),
    ("relation_type", "text", False),
    ("weight", "real", True),
    ("created_at", "timestamptz", False),
    ("updated_at", "timestamptz", False),
)

# Record kind -> (table, column table), in the order the kinds are written.
KINDS: dict[str, tuple[str, tuple[Column, ...]]] = {
    "node": ("nodes", NODE),
    "entity": ("entities", ENTITY),
    "entity_link": ("entity_links", ENTITY_LINK),
    "class_link": ("entity_class_links", CLASS_LINK),
    "edge": ("edges", EDGE),
}

# The fields of the header, in order, and their types.
HEADER: tuple[Column, ...] = (
    ("format", "text", False),
    ("version", "integer", False),
    ("exported_at", "timestamptz", False),
    ("engine", "text", False),
    ("schema", "text", False),
)

# Every column of the five tables that is not in the file, and why. A test holds this
# and the column tables to the database: a new column fails it until it is put in one.
NOT_CARRIED: dict[tuple[str, str], str] = {
    ("nodes", "content_tsv"): "generated by the database from the title and the text",
    ("nodes", "embedding"): "a vector; rebuilt by kb-embed-backfill",
    ("nodes", "embedded_hash"): "says which text the vector was made from; rebuilt with "
                                "it by kb-embed-backfill",
    ("entities", "embedding"): "a vector; rebuilt by kb-embed-backfill",
    ("entities", "embed_text_hash"): "says which text the vector was made from; rebuilt "
                                     "with it by kb-embed-backfill",
    ("entities", "embed_dirty"): "left at its default, true, so every entity's vector is "
                                 "made again",
}

_CONCEPTS = "derived from the graph; rebuilt by kb-consolidate"
_CURATION = "the owner's curation; not carried, and lost"
_OPERATIONAL = "the state of the running install, not of the memories"
_TRACE = "a trace of past searches and tool calls"
_SKILLS = "the skill and agent library, which has its own export"

# Every other table of the engine, and why it is not in the file. A test holds this and
# `KINDS` to the tables a migrated database has: a new table fails it until it is put in
# one.
NOT_CARRIED_TABLES: dict[str, str] = {
    "age_decay_state": "a setting of the install; the target keeps its own",
    "agent_state": _OPERATIONAL,
    "concept_constraints": _CURATION,
    "concept_lobe_members": _CONCEPTS,
    "concept_lobes": _CONCEPTS,
    "concept_member_overrides": _CURATION,
    "concept_members": _CONCEPTS,
    "concept_partition": _CONCEPTS,
    "concept_run_requests": _CONCEPTS,
    "concept_runs": _CONCEPTS,
    "concept_separations": _CURATION,
    "concepts": _CONCEPTS,
    "embedding_identity": "which embedder made the vectors; recorded again by "
                          "kb-embed-backfill",
    "entity_candidates": "votes the analysis passes staged; staged again when a note is "
                         "analysed",
    "entity_instance_blocks": _CURATION,
    "entity_merge_blocks": _CURATION,
    "entity_merge_candidates": "merge suggestions; suggested again by entity resolution",
    "entity_merges": "the history of past merges; not carried, and lost",
    "ingest_inbox": _OPERATIONAL,
    "ingest_log": "the activity log; it holds nothing for an imported note",
    "llm_call_attempts": _OPERATIONAL,
    "llm_jobs": _OPERATIONAL,
    "llm_usage": "the tokens the source's model calls used; the target counts its own",
    "mcp_tool_state": _OPERATIONAL,
    "mcp_trace": _TRACE,
    "node_chunks": "the vectors of a note's chunks; rebuilt by kb-embed-backfill",
    "node_processing": "the work queue's state; a database trigger writes a done row for "
                       "each note imported as done",
    "provider_pause": _OPERATIONAL,
    "retrieval_judgment": _TRACE,
    "schema_migrations": "the target's own; kb import migrates it first",
    "skill_revision_files": _SKILLS,
    "skill_revisions": _SKILLS,
    "skills": _SKILLS,
    "sync_state": "a source's sync cursor; the next sync starts afresh",
    "turn_judgment": _TRACE,
}

# ---- errors ------------------------------------------------------------------------------


class PortableError(Exception):
    """A file or a record that cannot be exported or imported. The message names where:
    a line, a record kind and a field on import, the record's id on export; it never holds
    a value read from a note or from the file."""

    def __init__(self, reason: str, *, line: int | None = None, kind: str | None = None,
                 field: str | None = None, record: str | None = None) -> None:
        self.reason, self.line, self.kind, self.field, self.record = (
            reason, line, kind, field, record)
        where = []
        if line is not None:
            where.append(f"line {line}")
        if kind is not None:
            where.append(f"{kind} {record}" if record is not None else kind)
        elif record is not None:
            where.append(record)
        if field is not None:
            where.append(f"field {field}")
        super().__init__(f"{', '.join(where)}: {reason}" if where else reason)


class VersionRefused(PortableError):
    """A file of another version of the format. `version` is the one it says."""

    def __init__(self, version: int) -> None:
        self.version = version
        super().__init__(f"format version {version}; this engine reads version {VERSION}",
                         line=1, kind="header", field="version")


class NotEmpty(PortableError):
    """An import into a database that already holds nodes. `count` is how many."""

    def __init__(self, count: int) -> None:
        self.count = count
        super().__init__(f"the database already holds {count} nodes (memories, folders, "
                         "entities); import only into an empty migrated database")


class TargetExists(PortableError):
    """An export onto a file that is already there, without `force`."""

    def __init__(self) -> None:
        super().__init__("the file already exists; give --force to replace it")


# ---- the validator -----------------------------------------------------------------------

# The key that says what a line is. Not `kind`: that is a column of `entities`.
RECORD = "record"
_HEADER_KIND = "header"
_END_KIND = "end"


def _shown(key: object) -> str:
    """A key read from the file, as a message may name it: a short lower-case name, or
    nothing that came from the file."""
    if isinstance(key, str) and 0 < len(key) <= 64 and all(
            ch.islower() or ch.isdigit() or ch == "_" for ch in key) and key.isascii():
        return key
    return "(a key that is not a field name)"


def _no_nul(value: str) -> bool:
    return "\x00" not in value


def _json_clean(value: object) -> bool:
    """Whether a JSON value holds no U+0000 in any string, key or value."""
    if isinstance(value, str):
        return _no_nul(value)
    if isinstance(value, list):
        return all(_json_clean(item) for item in value)
    if isinstance(value, dict):
        return all(_no_nul(key) and _json_clean(item) for key, item in value.items())
    return value is None or isinstance(value, (bool, int, float))


def _label_ok(label: str) -> bool:
    return 0 < len(label) <= _LABEL_MAX and all(
        ch.isalnum() or ch in "_-" for ch in label)


def _typed(kind_of: str, value: object) -> tuple[bool, Any]:
    """Whether `value`, as read from JSON, is a value of the type `kind_of`, and the
    value to bind for the database when it is."""
    if kind_of == "uuid":
        if not isinstance(value, str) or len(value) != 36:
            return False, None
        try:
            parsed = uuid.UUID(value)
        except ValueError:
            return False, None
        return str(parsed) == value, parsed
    if kind_of == "text":
        return isinstance(value, str) and _no_nul(value), value
    if kind_of == "status":
        return value in ("done", "none"), value
    if kind_of == "ltree":
        return (isinstance(value, str) and value != ""
                and all(_label_ok(label) for label in value.split("."))), value
    if kind_of == "text[]":
        return (isinstance(value, list)
                and all(isinstance(item, str) and _no_nul(item) for item in value)), value
    if kind_of == "timestamptz":
        if not isinstance(value, str):
            return False, None
        try:
            parsed_at = datetime.fromisoformat(value)
        except ValueError:
            return False, None
        return parsed_at.tzinfo is not None, parsed_at
    if kind_of == "real":
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value)), value
    if kind_of == "integer":
        return (isinstance(value, int) and not isinstance(value, bool)
                and -2**31 <= value < 2**31), value
    if kind_of == "boolean":
        return isinstance(value, bool), value
    if kind_of == "jsonb":
        return _json_clean(value), Jsonb(value)
    raise AssertionError(kind_of)


def _fields(record: Mapping[str, object], columns: tuple[Column, ...], *, line: int | None,
            kind: str, record_id: str | None) -> dict[str, Any]:
    """The record's fields checked against `columns`: the values to bind, by column."""
    def refuse(reason: str, name: str | None) -> PortableError:
        return PortableError(reason, line=line, kind=kind, field=name, record=record_id)

    names = [name for name, _type, _null in columns]
    unknown = [key for key in record if key != RECORD and key not in names]
    if unknown:
        raise refuse("is not a field of this record kind", _shown(unknown[0]))
    params: dict[str, Any] = {}
    for name, kind_of, nullable in columns:
        if name not in record:
            raise refuse("is missing", name)
        value = record[name]
        if value is None:
            if not nullable:
                raise refuse("may not be null", name)
            params[name] = None
            continue
        ok, bound = _typed(kind_of, value)
        if not ok:
            raise refuse(f"is not {TYPES[kind_of]}", name)
        params[name] = bound
    return params


@dataclass
class Checker:
    """The one validator of the format, run by the export on every record it writes and
    by the import on every line it reads. It remembers what it has seen, so a parent and
    a link's endpoints must come earlier in the file, and an id or a path only once."""

    counts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(KINDS, 0))
    _ids: set[uuid.UUID] = field(default_factory=set)
    _paths: set[str] = field(default_factory=set)
    _keys: dict[str, set[tuple[object, ...]]] = field(
        default_factory=lambda: {kind: set() for kind in KINDS if kind != "node"})
    _header: bool = False
    _ended: bool = False

    def header(self, record: object, *, line: int = 1) -> None:
        """Check the first line. A file of another format is refused, and one of another
        version is `VersionRefused`, before any other field is looked at."""
        if line != 1 or self._header:
            raise PortableError("the header is the first line only", line=line)
        if not isinstance(record, dict) or record.get(RECORD) != _HEADER_KIND:
            raise PortableError(f"is not a header; the file is not an {FORMAT} file",
                                line=line)
        if record.get("format") != FORMAT:
            raise PortableError(f"the file is not an {FORMAT} file", line=line,
                                kind=_HEADER_KIND, field="format")
        version = record.get("version")
        if not isinstance(version, int) or isinstance(version, bool):
            raise PortableError("is not an integer", line=line, kind=_HEADER_KIND,
                                field="version")
        if version != VERSION:
            raise VersionRefused(version)
        _fields(record, HEADER, line=line, kind=_HEADER_KIND, record_id=None)
        self._header = True

    def record(self, record: object, *, line: int | None,
               record_id: str | None = None) -> tuple[str, dict[str, Any]]:
        """Check one record and return its kind and the values to bind, by column."""
        if not self._header or self._ended:
            raise PortableError("a record outside the header and the end record", line=line,
                                record=record_id)
        if not isinstance(record, dict):
            raise PortableError("is not a JSON object", line=line, record=record_id)
        kind = record.get(RECORD)
        if kind == _HEADER_KIND:
            raise PortableError("the header is the first line only", line=line)
        if not isinstance(kind, str) or kind not in KINDS:
            raise PortableError("is not a record of a known kind", line=line,
                                record=record_id)
        params = _fields(record, KINDS[kind][1], line=line, kind=kind, record_id=record_id)

        def refuse(reason: str, name: str) -> PortableError:
            return PortableError(reason, line=line, kind=kind, field=name, record=record_id)

        def seen(name: str) -> None:
            if params[name] not in self._ids:
                raise refuse("names a node no earlier line holds", name)

        if kind == "node":
            if params["id"] in self._ids:
                raise refuse("is the id of an earlier node", "id")
            if params["path"] in self._paths:
                raise refuse("is the path of an earlier node", "path")
            if params["parent_id"] is not None:
                seen("parent_id")
            self._ids.add(params["id"])
            self._paths.add(params["path"])
        else:
            names = [name for name, kind_of, _null in KINDS[kind][1] if kind_of == "uuid"]
            for name in names:
                seen(name)
            key = tuple(params[name] for name in _KEYS[kind])
            if key in self._keys[kind]:
                raise refuse("repeats the key of an earlier record", _KEYS[kind][-1])
            self._keys[kind].add(key)
        self.counts[kind] += 1
        return kind, params

    def end(self, record: object, *, line: int | None) -> None:
        """Check the end record against what was seen."""
        if not self._header or self._ended:
            raise PortableError("an end record outside the file's body", line=line)
        if not isinstance(record, dict) or record.get(RECORD) != _END_KIND:
            raise PortableError("is not the end record", line=line)
        unknown = [key for key in record if key not in (RECORD, "counts")]
        if unknown:
            raise PortableError("is not a field of the end record", line=line,
                                kind=_END_KIND, field=_shown(unknown[0]))
        counts = record.get("counts")
        if not isinstance(counts, dict) or set(counts) != set(KINDS) or not all(
                isinstance(n, int) and not isinstance(n, bool) for n in counts.values()):
            raise PortableError("is not one count per record kind", line=line,
                                kind=_END_KIND, field="counts")
        for kind in KINDS:
            if counts[kind] != self.counts[kind]:
                raise PortableError(f"says {counts[kind]} {kind} records where the file "
                                    f"holds {self.counts[kind]}; it may be cut short",
                                    line=line, kind=_END_KIND, field="counts")
        self._ended = True

    def finished(self, *, line: int) -> None:
        """Check that the file ended with its end record."""
        if not self._header:
            raise PortableError(f"the file is empty; it is not an {FORMAT} file", line=line)
        if not self._ended:
            raise PortableError("the file ends without its end record; it may be cut short",
                                line=line)


# The columns that make a link's key, as the table's primary key: two records with the
# same key are one row.
_KEYS: dict[str, tuple[str, ...]] = {
    "entity": ("node_id",),
    "entity_link": ("memory_id", "entity_id", "link_type"),
    "class_link": ("instance_id", "class_id"),
    "edge": ("source_id", "target_id", "relation_type"),
}

# ---- SQL, all of it fixed ----------------------------------------------------------------
#
# Every statement below is built here, once, from the column tables: nothing read from a
# file or a row is ever put into SQL text. A record's values reach the database only as
# parameters.


def _select_list(columns: tuple[Column, ...], table: str) -> str:
    return ", ".join(f"{table}.{name}::text AS {name}" if kind_of == "ltree"
                     else f"{table}.{name}" for name, kind_of, _null in columns)


def _insert(table: str, columns: tuple[Column, ...]) -> str:
    names = ", ".join(name for name, _type, _null in columns)
    values = ", ".join(f"%({name})s::ltree" if kind_of == "ltree" else f"%({name})s"
                       for name, kind_of, _null in columns)
    return f"INSERT INTO {table} ({names}) VALUES ({values})"


def _statements(kinds: Mapping[str, tuple[str, tuple[Column, ...]]]
                ) -> tuple[dict[str, str], dict[str, str]]:
    """The SELECT that reads each record kind and the INSERT that writes it, from the
    column tables. Called once, below.

    Nodes are read parent first: by depth in the tree `parent_id` makes, then by path.
    The depth is walked through `parent_id` and not read off `path`, because nothing
    guarantees a path is its parent's path and one more label."""
    select, insert = {}, {}
    for kind, (table, columns) in kinds.items():
        insert[kind] = _insert(table, columns)
        if kind == "node":
            select[kind] = (
                "WITH RECURSIVE tree (id, depth) AS ("
                " SELECT id, 0 FROM nodes WHERE parent_id IS NULL"
                " UNION ALL SELECT n.id, t.depth + 1 FROM nodes n"
                " JOIN tree t ON n.parent_id = t.id)"
                f" SELECT {_select_list(columns, table)} FROM nodes"
                " JOIN tree ON tree.id = nodes.id"
                " ORDER BY tree.depth, nodes.path::text, nodes.id")
        else:
            select[kind] = (f"SELECT {_select_list(columns, table)} FROM {table} AS {table}"
                            f" ORDER BY {', '.join(_KEYS[kind])}")
    return select, insert


_SELECT, _INSERT = _statements(KINDS)
_COUNT_NODES = "SELECT count(*) AS n FROM nodes"
_SNAPSHOT = "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"
_LOCK_NODES = "LOCK TABLE nodes IN SHARE ROW EXCLUSIVE MODE"

# ---- export ------------------------------------------------------------------------------


def _engine_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("ego-os-core")
    except PackageNotFoundError:
        return "unknown"


def newest_migration() -> str:
    """The newest migration this engine ships, the header's `schema`."""
    from kb_core.db import MIGRATIONS_DIR

    return max(path.stem for path in MIGRATIONS_DIR.glob("*.sql"))


def _json_value(kind_of: str, value: Any) -> Any:
    """A value read from the database, as the file holds it."""
    if value is None:
        return None
    if kind_of == "status":
        # A note in the middle of enrichment, waiting or failed is not queued on the
        # install it is imported into: it is written as never enriched.
        return "done" if value == "done" else "none"
    if kind_of == "uuid":
        return str(value)
    if kind_of == "timestamptz":
        return value.astimezone(timezone.utc).isoformat()
    if kind_of == "real":
        return float(value)
    if kind_of == "text[]":
        return list(value)
    return value


def _encode(record: Mapping[str, object]) -> bytes:
    return json.dumps(record, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _record_id(kind: str, record: Mapping[str, object]) -> str:
    """How an export refusal names a record: its id, or its key's first id."""
    return str(record["id"] if kind == "node" else record[_KEYS[kind][0]])


def _rows(pool: Any) -> Iterator[tuple[str, dict[str, Any]]]:
    """Every row of the five tables as a record, in the file's order, read in one
    snapshot. A node no walk from a root reaches (a loop of `parent_id`) is refused."""
    with pool.connection() as conn, conn.transaction():
        conn.execute(_SNAPSHOT)
        total = conn.execute(_COUNT_NODES).fetchone()["n"]
        for kind, (_table, columns) in KINDS.items():
            written = 0
            with conn.cursor(name=f"kb_portable_{kind}") as cursor:
                cursor.itersize = 500
                cursor.execute(_SELECT[kind])
                for row in cursor:
                    written += 1
                    yield kind, {RECORD: kind, **{name: _json_value(kind_of, row[name])
                                                  for name, kind_of, _null in columns}}
            if kind == "node" and written != total:
                raise PortableError(f"{total - written} nodes are not reached from a root "
                                    "through parent_id; nothing was written")


def export_to(pool: Any, path: str | os.PathLike[str], *, force: bool = False) -> dict[str, int]:
    """Write every memory, entity and link the engine's pool reaches to `path`, in the
    portable format, and return the number of records of each kind.

    `pool` is `engine.pool`, on a schema that lacks no migration (the caller checks). The
    file is written through a temporary file in the same directory, created 0600 and
    renamed onto `path` once it is complete and synced; a failure leaves no partial file.
    An existing `path` is `TargetExists` unless `force`. A record the validator refuses,
    or whose line would be longer than `MAX_LINE_BYTES`, is `PortableError` naming it,
    and nothing is written."""
    target = Path(path)
    if not force and os.path.lexists(target):
        raise TargetExists()
    checker = Checker()
    header = {RECORD: _HEADER_KIND, "format": FORMAT, "version": VERSION,
              "exported_at": datetime.now(timezone.utc).isoformat(),
              "engine": _engine_version(), "schema": newest_migration()}
    checker.header(json.loads(_encode(header)))

    directory = target.parent
    temporary = directory / f".{target.name}.{uuid.uuid4().hex}.partial"
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.fchmod(descriptor, 0o600)        # whatever the umask took away or left
        with os.fdopen(descriptor, "wb") as out:
            out.write(_encode(header) + b"\n")
            with contextlib.closing(_rows(pool)) as rows:
                for kind, record in rows:
                    record_id = _record_id(kind, record)
                    # The values as JSON holds them, checked as the import checks a line.
                    checker.record(record, line=None, record_id=record_id)
                    line = _encode(record)
                    if len(line) > MAX_LINE_BYTES:
                        raise PortableError(
                            f"its line is longer than {MAX_LINE_BYTES} bytes", kind=kind,
                            record=record_id)
                    out.write(line + b"\n")
            end = {RECORD: _END_KIND, "counts": dict(checker.counts)}
            checker.end(json.loads(_encode(end)), line=None)
            out.write(_encode(end) + b"\n")
            out.flush()
            os.fsync(out.fileno())
        _place(temporary, target, force)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    _sync_directory(directory)
    logger.info("exported %s", ", ".join(f"{n} {kind}" for kind, n in checker.counts.items()))
    return dict(checker.counts)


def _place(temporary: Path, target: Path, force: bool) -> None:
    """Put the finished file at `target`. With `force` it replaces what is there. Without,
    it never does, even for a file that appeared since the first check: a hard link fails
    when the name is taken, where a rename would overwrite it."""
    if force:
        os.replace(temporary, target)
        return
    try:
        os.link(temporary, target)
    except FileExistsError:
        raise TargetExists() from None
    except OSError:
        # A directory that cannot hold hard links: the earlier check is all there is.
        if os.path.lexists(target):
            raise TargetExists() from None
        os.replace(temporary, target)
        return
    os.unlink(temporary)


def _sync_directory(directory: Path) -> None:
    """Make the rename durable where the platform allows a directory to be synced."""
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


# ---- import ------------------------------------------------------------------------------


def _open(path: str | os.PathLike[str]) -> IO[bytes]:
    """The file, opened for reading bytes. A seam: a test wraps what it returns."""
    return open(path, "rb")


def _no_constant(name: str) -> object:
    raise ValueError(name)


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    found: dict[str, object] = {}
    for key, value in pairs:
        if key in found:
            raise ValueError("duplicate key")
        found[key] = value
    return found


def _lines(handle: IO[bytes]) -> Iterator[tuple[int, object]]:
    """Each line of the file, parsed, with its number. A line is read with a bound, so
    one that is too long is refused without being held whole. Strict JSON: no NaN or
    Infinity, no key twice in one object, and nothing but an object on a line."""
    number = 0
    while True:
        raw = handle.readline(MAX_LINE_BYTES + 1)
        if not raw:
            return
        number += 1
        if not raw.endswith(b"\n"):
            if len(raw) > MAX_LINE_BYTES:
                raise PortableError(f"is longer than {MAX_LINE_BYTES} bytes", line=number)
            raise PortableError("does not end with a newline; the file may be cut short",
                                line=number)
        try:
            text = raw[:-1].decode("utf-8")
        except UnicodeDecodeError:
            raise PortableError("is not UTF-8", line=number) from None
        try:
            value = json.loads(text, parse_constant=_no_constant,
                               object_pairs_hook=_unique_keys)
        except (ValueError, RecursionError):
            raise PortableError("is not one JSON object", line=number) from None
        if not isinstance(value, dict):
            raise PortableError("is not one JSON object", line=number)
        yield number, value


def read_header(path: str | os.PathLike[str]) -> None:
    """Check the file's first line, and nothing else: `VersionRefused` for a file of
    another version, `PortableError` for one that is not of this format. Lets a command
    refuse such a file before it opens a database."""
    with _open(path) as handle:
        for number, value in _lines(handle):
            Checker().header(value, line=number)
            return
    raise PortableError(f"the file is empty; it is not an {FORMAT} file", line=1)


def import_from(pool: Any, path: str | os.PathLike[str]) -> dict[str, int]:
    """Insert every record of the file at `path` into the empty database the pool is
    on, in one transaction, and return the number of records of each kind.

    `pool` is `engine.pool`, on a migrated schema. The table `nodes` is locked against
    writers first and must be empty (`NotEmpty`, nothing written). Every line is
    validated before it is inserted; a line that is refused, by the validator or by the
    database, rolls everything back and is `PortableError` naming the line. No model is
    called and no vector is made: the import writes the rows the file holds and nothing
    else, and the database's own triggers do what they do on any insert."""
    checker = Checker()
    last = 0
    with _open(path) as handle, pool.connection() as conn, conn.transaction():
        conn.execute(_LOCK_NODES)
        held = conn.execute(_COUNT_NODES).fetchone()["n"]
        if held:
            raise NotEmpty(held)
        for number, value in _lines(handle):
            last = number
            if number == 1:
                checker.header(value, line=number)
                continue
            if value.get(RECORD) == _END_KIND:
                checker.end(value, line=number)
                continue
            kind, params = checker.record(value, line=number)
            try:
                conn.execute(_INSERT[kind], params)
            except psycopg.Error as exc:
                raise PortableError(
                    f"the database refused the record ({type(exc).__name__})",
                    line=number, kind=kind) from None
        checker.finished(line=last + 1)
    logger.info("imported %s", ", ".join(f"{n} {kind}" for kind, n in checker.counts.items()))
    return dict(checker.counts)
