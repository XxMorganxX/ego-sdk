"""`kb_core.portable`: the portable export and import of memories, entities and links.

What is held here, at the level of the library (the `kb export` and `kb import` commands,
and a round trip through every writer of the engine, are `KB_SDK/tests/
test_portable_roundtrip.py`):

- the column tables against the database, column by column and table by table, so a
  migration that adds a column or a table fails here until somebody says whether the file
  carries it; and against the recipe, which is the format's contract;
- that no statement is built from a value: every one is a module constant;
- the file: owner-only whatever the umask, never over an existing file without `force`,
  nothing partial left behind, a record too long or a value the format cannot hold
  refused by its id, and nothing of a note in a log record;
- the import of an untrusted file: each way a file can be wrong is one refusal that names
  the line, and nothing is written; text that looks like SQL is stored as text; a refusal
  on the last line, or by the database, rolls everything back; a database that already
  holds memories is refused and left as it was;
- an engine in a schema of its own exports to an install in `public` and back.

Every note, name and address here is invented.
"""
from __future__ import annotations

import ast
import io
import json
import os
import re
import uuid
from pathlib import Path

import psycopg
import pytest

from kb_core import portable
from kb_core.domain import NodeRecord

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "KB_Core" / "src" / "kb_core" / "portable.py"
RECIPE = ROOT / "docs" / "setup" / "recipes" / "portable-export.md"

# The database's name for each type of the format.
_UDT = {"uuid": "uuid", "text": "text", "ltree": "ltree", "text[]": "_text",
        "timestamptz": "timestamptz", "real": "float4", "integer": "int4",
        "boolean": "bool", "jsonb": "jsonb", "status": "text"}


def _columns(pool, table: str) -> dict[str, tuple[str, bool]]:
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT column_name, udt_name, is_nullable FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = %s", (table,)).fetchall()
    return {r["column_name"]: (r["udt_name"], r["is_nullable"] == "YES") for r in rows}


def _count(pool, table: str = "nodes") -> int:
    with pool.connection() as conn:
        return conn.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"]


def _empty(pool) -> None:
    with pool.connection() as conn:
        conn.execute("TRUNCATE nodes CASCADE")


# ---- a valid file, written by hand ---------------------------------------------------------

_AT = "2031-03-10T12:00:00+00:00"
FOLDER, NOTE, OTHER, PERSON, ADA = (str(uuid.uuid5(uuid.NAMESPACE_URL, f"https://example.com/{n}"))
                                    for n in ("folder", "note", "other", "person", "ada"))


def _node(node_id: str, path: str, parent: str | None, **over) -> dict:
    record = {"record": "node", "id": node_id, "source": "tree", "external_id": path,
              "type": "folder", "parent_id": parent, "slug": path.rsplit(".", 1)[-1],
              "path": path, "title": None, "content": path.rsplit(".", 1)[-1],
              "summary": None, "uri": None, "tags": [], "source_created_at": None,
              "source_updated_at": None, "event_at": None, "ingested_at": _AT,
              "updated_at": _AT, "content_hash": "0" * 64, "doc_kind": None,
              "importance": 1.0, "importance_modifiers": {}, "access_count": 0,
              "last_accessed_at": None, "dead_at": None, "dead_reason": None,
              "analysis_excluded": False, "analysis_excluded_at": None,
              "entity_eligible": True, "entity_skip_reason": None,
              "enrichment_status": "none", "enriched_at": None, "enriched_hash": None,
              "last_analyzed_at": None, "analyzed_class_hash": None,
              "analyzed_kind_hash": None, "attempted_class_hash": None,
              "attempted_kind_hash": None, "last_gate_analyzed_at": None,
              "recrawl_cursor_adoption_pending": False}
    record.update(over)
    return record


def _records() -> list[dict]:
    """A whole file: a folder, two notes in it, a class and an entity with its row, a
    mention, a class link and an edge."""
    body = [
        _node(FOLDER, "orchard", None),
        _node(NOTE, "orchard.pruning", FOLDER, source="orchard", external_id="pruning.md",
              type="note", title="Pruning", content="Prune the apple trees in late winter.",
              tags=["trees"], event_at=_AT),
        _node(OTHER, "orchard.harvest", FOLDER, source="orchard", external_id="harvest.md",
              type="note", content="Harvest in October."),
        _node(PERSON, "person", None, source="entity", external_id="class:person",
              type="entity"),
        _node(ADA, "person.Ada_Example", PERSON, source="entity",
              external_id="instance:ada example", type="entity", content="Ada Example"),
        {"record": "entity", "node_id": PERSON, "entity_type": "class",
         "canonical_name": "person", "aliases": [], "description": None,
         "status": "active", "description_locked": False, "pinned": False, "kind": None,
         "occurred_at": None},
        {"record": "entity", "node_id": ADA, "entity_type": "instance",
         "canonical_name": "Ada Example", "aliases": ["Ada"], "description": None,
         "status": "active", "description_locked": False, "pinned": False,
         "kind": "person", "occurred_at": None},
        {"record": "entity_link", "memory_id": NOTE, "entity_id": ADA,
         "link_type": "mentions", "weight": 0.5, "role": "owner", "created_at": _AT,
         "updated_at": _AT},
        {"record": "class_link", "instance_id": ADA, "class_id": PERSON, "weight": None,
         "origin": "human", "created_at": _AT, "updated_at": _AT},
        {"record": "edge", "source_id": NOTE, "target_id": OTHER,
         "relation_type": "relates_to", "weight": 0.25, "created_at": _AT,
         "updated_at": _AT},
    ]
    counts = dict.fromkeys(portable.KINDS, 0)
    for record in body:
        counts[record["record"]] += 1
    header = {"record": "header", "format": portable.FORMAT, "version": portable.VERSION,
              "exported_at": _AT, "engine": "0.0.0", "schema": "0001_init"}
    return [header, *body, {"record": "end", "counts": counts}]


def _write(path: Path, records) -> Path:
    path.write_bytes(b"".join(
        (r if isinstance(r, bytes) else json.dumps(r).encode()) + b"\n" for r in records))
    return path


# ---- the tables, the database and the recipe ----------------------------------------------

def test_the_format_is_version_one_of_ego_os_portable():
    assert (portable.FORMAT, portable.VERSION) == ("ego-os.portable", 1)
    assert portable.MAX_LINE_BYTES == 64 * 1024 * 1024
    assert list(portable.KINDS) == ["node", "entity", "entity_link", "class_link", "edge"]
    # The discriminator is not a column of any table: `kind` is one of `entities`.
    for _table, columns in portable.KINDS.values():
        assert portable.RECORD not in [name for name, _t, _n in columns]


def test_every_column_of_the_five_tables_is_carried_or_said_not_to_be(pool):
    """A column a migration adds fails here until it is put in a column table, with the
    type and nullability the database gives it, or in `NOT_CARRIED` with a reason."""
    for table, carried in portable.KINDS.values():
        found = _columns(pool, table)
        names = [name for name, _t, _n in carried]
        assert len(names) == len(set(names)), table
        left_out = {column for (t, column) in portable.NOT_CARRIED if t == table}
        assert not set(names) & left_out, table
        assert set(found) == set(names) | left_out, (
            table, sorted(set(found) - set(names) - left_out),
            sorted((set(names) | left_out) - set(found)))
        for name, type_, nullable in carried:
            assert found[name] == (_UDT[type_], nullable), (table, name, found[name])
    for reason in portable.NOT_CARRIED.values():
        assert reason


def test_every_table_of_the_engine_is_carried_or_said_not_to_be(pool):
    with pool.connection() as conn:
        tables = {r["tablename"] for r in conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()")}
    carried = {table for table, _columns in portable.KINDS.values()}
    assert not carried & set(portable.NOT_CARRIED_TABLES)
    assert tables == carried | set(portable.NOT_CARRIED_TABLES), (
        sorted(tables - carried - set(portable.NOT_CARRIED_TABLES)),
        sorted(carried | set(portable.NOT_CARRIED_TABLES) - tables))


def _table_after(text: str, heading: str) -> list[list[str]]:
    """The rows of the first Markdown table after `heading`, as lists of cells with their
    backticks taken off, without the header row and the rule."""
    tail = text.split(f"\n{heading}\n", 1)[1]
    rows, started = [], False
    for line in tail.splitlines():
        if line.startswith("|"):
            started = True
            rows.append([cell.strip().strip("`") for cell in line.strip("|").split("|")])
        elif started:
            break
    return rows[2:]


def test_the_recipe_tables_are_the_code_s():
    """The recipe is the contract: its tables of fields, types, columns and tables left
    out are the code's, row for row and in order."""
    text = RECIPE.read_text(encoding="utf-8")
    nulls = {"yes": True, "no": False}
    assert [(f, t, nulls[n]) for f, t, n in _table_after(text, "### The header")] == list(
        portable.HEADER)
    for kind, (_table, columns) in portable.KINDS.items():
        rows = _table_after(text, f"### `{kind}`")
        assert [(f, t, nulls[n]) for f, t, n in rows] == list(columns), kind
    assert [(n, m.replace("`", "")) for n, m in _table_after(text, "### Types")] == [
        (name, re.sub(r"`", "", meaning)) for name, meaning in portable.TYPES.items()]
    assert {(t, c): why for t, c, why in _table_after(text, "## What is not carried")} \
        == portable.NOT_CARRIED
    tables_part = text.split("\n## What is not carried\n", 1)[1].split("Tables the file", 1)[1]
    rows = []
    started = False
    for line in tables_part.splitlines():
        if line.startswith("| `"):
            started = True
            rows.append([c.strip().strip("`") for c in line.strip("|").split("|")])
        elif started and not line.startswith("|"):
            break
    assert {t: why for t, why in rows} == portable.NOT_CARRIED_TABLES


def test_the_recipe_says_what_the_file_is_and_what_an_import_does():
    text = " ".join(RECIPE.read_text(encoding="utf-8").split())
    for needed in ("in clear text", "`0600`", "whatever the umask", "never to standard output",
                   "It holds no secret", "Nothing the command logs holds the file's content",
                   "Only into an empty database", "Whole or nothing", "untrusted input",
                   "kb-embed-backfill", "kb-consolidate", "is not carried and is lost",
                   "carried as they were, never stamped anew", "`--no-prune`",
                   "`ingest_log` is not carried", "kb-backup", "not a backup",
                   "does not export tenants", "this engine reads version 1",
                   "Scopes, when they come, will be a field of version 2"):
        assert needed in text, needed


# ---- no statement is built from a value ----------------------------------------------------

_STATEMENTS = {"_SELECT", "_INSERT", "_COUNT_NODES", "_SNAPSHOT", "_LOCK_NODES"}


def test_no_statement_is_built_from_a_value():
    """Every statement the module sends is a module constant, chosen by a record kind the
    validator accepted: an `execute` takes a name of `_STATEMENTS`, or one of them indexed,
    and nothing else. The constants are built once, at import, from the column tables, and
    the two builders are called nowhere but there. So no value of a file or of a row is
    ever part of SQL text: it can only be a parameter."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    sent = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in ("execute", "executemany", "copy", "copy_from"):
            statement = node.args[0]
            name = statement.value if isinstance(statement, ast.Subscript) else statement
            assert isinstance(name, ast.Name) and name.id in _STATEMENTS, ast.unparse(node)
            sent.append(name.id)
    assert set(sent) == _STATEMENTS
    module_level = set()
    for statement in tree.body:
        targets = (statement.targets if isinstance(statement, ast.Assign)
                   else [statement.target] if isinstance(statement, ast.AnnAssign) else [])
        for target in targets:
            names = target.elts if isinstance(target, ast.Tuple) else [target]
            module_level |= {name.id for name in names if isinstance(name, ast.Name)}
    assert _STATEMENTS <= module_level
    for function in ast.walk(tree):
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            calls = {n.func.id for n in ast.walk(function)
                     if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
            builders = {"_insert", "_select_list"} if function.name != "_statements" else set()
            assert not calls & (builders | {"_statements"}), function.name
            assigned = {t.id for n in ast.walk(function) if isinstance(n, ast.Assign)
                        for t in n.targets if isinstance(t, ast.Name)}
            assert not assigned & _STATEMENTS, function.name
            assert not any(isinstance(n, ast.Global) for n in ast.walk(function)), function.name
    assert "psycopg.sql" not in SOURCE.read_text() and "sql.SQL" not in SOURCE.read_text()


# ---- export ----------------------------------------------------------------------------------

def _seed(kb) -> dict:
    """An invented install: notes in folders, an entity with a class and a description
    its own writer gave it, a mention and an edge."""
    pruning = kb.upsert(NodeRecord(
        source="orchard", external_id="notes/pruning.md", type="note", slug="pruning",
        parent_path="orchard.notes", title="Pruning",
        content="Prune the apple trees in late winter. MARKER-7f3a " + "Cut back. " * 200,
        tags=["trees"]))
    harvest = kb.upsert(NodeRecord(
        source="orchard", external_id="notes/harvest.md", type="note", slug="harvest",
        parent_path="orchard.notes", content="Harvest in October."))
    ada = kb.upsert_entity("Ada Example", categories=["person"], aliases=["Ada"])
    kb.set_entity_description(ada.node.id, "A grower who keeps the orchard notes.")
    kb.link_entity(pruning.id, ada.node.id, "mentions", weight=0.8, role="owner")
    kb.link(pruning.id, harvest.id, "relates_to", weight=0.5)
    return {"pruning": pruning.id, "harvest": harvest.id, "ada": ada.node.id}


def _snapshot(pool) -> dict:
    """Every carried column of every carried table, in key order."""
    out = {}
    with pool.connection() as conn:
        for kind, (table, columns) in portable.KINDS.items():
            names = ", ".join(f"{n}::text AS {n}" if t == "ltree" else n
                              for n, t, _null in columns)
            keys = ", ".join(portable._KEYS.get(kind, ("id",)))
            out[table] = conn.execute(f"SELECT {names} FROM {table} ORDER BY {keys}").fetchall()
    return out


def test_a_round_trip_through_one_database_keeps_every_row(kb, pool, tmp_path):
    """Export, empty the database, import: every carried column of every row is back, the
    entity whose description its writer changed still holds the hash it held, and the
    vectors are gone, to be made again."""
    ids = _seed(kb)
    before = _snapshot(pool)
    with pool.connection() as conn:
        ada = conn.execute("SELECT title, content, content_hash FROM nodes WHERE id = %s",
                           (ids["ada"],)).fetchone()
    from kb_core.identity import content_hash
    assert ada["content_hash"] != content_hash(ada["title"], ada["content"])

    path = tmp_path / "orchard.jsonl"
    counts = portable.export_to(pool, path)
    assert counts == {kind: len(before[table]) for kind, (table, _c) in portable.KINDS.items()}
    assert all(counts.values())
    _empty(pool)
    assert portable.import_from(pool, path) == counts
    assert _snapshot(pool) == before
    assert _count(pool, "node_chunks") == 0
    with pool.connection() as conn:
        assert conn.execute("SELECT count(*) AS n FROM nodes WHERE embedding IS NOT NULL"
                            ).fetchone()["n"] == 0
        assert conn.execute("SELECT bool_and(embed_dirty) AS all FROM entities"
                            ).fetchone()["all"] is True


def test_the_file_is_owner_only_whatever_the_umask(kb, pool, tmp_path):
    _seed(kb)
    path = tmp_path / "orchard.jsonl"
    previous = os.umask(0)
    try:
        portable.export_to(pool, path)
    finally:
        os.umask(previous)
    assert path.stat().st_mode & 0o777 == 0o600
    assert sorted(p.name for p in tmp_path.iterdir()) == ["orchard.jsonl"]


def test_an_existing_file_is_refused_unless_forced(kb, pool, tmp_path):
    _seed(kb)
    path = tmp_path / "orchard.jsonl"
    path.write_bytes(b"what was here before\n")
    path.chmod(0o644)
    with pytest.raises(portable.TargetExists):
        portable.export_to(pool, path)
    assert path.read_bytes() == b"what was here before\n"
    portable.export_to(pool, path, force=True)
    assert path.read_bytes().startswith(b'{"record":"header"')
    assert path.stat().st_mode & 0o777 == 0o600
    assert sorted(p.name for p in tmp_path.iterdir()) == ["orchard.jsonl"]


def test_a_file_that_appears_after_the_check_is_not_overwritten(kb, pool, tmp_path,
                                                                 monkeypatch):
    _seed(kb)
    path = tmp_path / "orchard.jsonl"
    real = portable.os.path.lexists

    def appears_late(candidate):
        found = real(candidate)
        if Path(candidate) == path and not found:
            path.write_bytes(b"made in between\n")     # after the check, before the rename
        return found

    monkeypatch.setattr(portable.os.path, "lexists", appears_late)
    with pytest.raises(portable.TargetExists):
        portable.export_to(pool, path)
    assert path.read_bytes() == b"made in between\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["orchard.jsonl"]


def test_a_record_too_long_is_refused_by_its_id_and_nothing_is_written(kb, pool, tmp_path,
                                                                        monkeypatch):
    ids = _seed(kb)
    with pool.connection() as conn:
        longest = conn.execute(
            "SELECT id, length(content) AS n FROM nodes ORDER BY length(content) DESC, id "
            "LIMIT 1").fetchone()
    assert longest["id"] == ids["pruning"]
    monkeypatch.setattr(portable, "MAX_LINE_BYTES", 2000)
    path = tmp_path / "orchard.jsonl"
    with pytest.raises(portable.PortableError) as refused:
        portable.export_to(pool, path)
    assert str(refused.value) == (f"node {ids['pruning']}: its line is longer than 2000 "
                                  "bytes")
    assert list(tmp_path.iterdir()) == []


def test_a_row_the_format_cannot_hold_is_refused_by_the_export(kb, pool, tmp_path):
    """The export runs the import's validator on every record: a weight that is not a
    finite number, which JSON cannot hold, is refused by the edge's id, and no file is
    left."""
    ids = _seed(kb)
    with pool.connection() as conn:
        conn.execute("UPDATE edges SET weight = 'NaN'::real")
    with pytest.raises(portable.PortableError) as refused:
        portable.export_to(pool, tmp_path / "orchard.jsonl")
    assert str(refused.value).startswith(f"edge {ids['pruning']}, field weight: ")
    assert list(tmp_path.iterdir()) == []


def test_a_loop_of_parent_ids_is_refused(kb, pool, tmp_path):
    """A node no walk from a root reaches would be written before its parent, or not at
    all: refused, with the number of them."""
    ids = _seed(kb)
    with pool.connection() as conn:
        conn.execute("UPDATE nodes SET parent_id = %s WHERE id = %s",
                     (ids["harvest"], ids["pruning"]))
        conn.execute("UPDATE nodes SET parent_id = %s WHERE id = %s",
                     (ids["pruning"], ids["harvest"]))
    with pytest.raises(portable.PortableError, match="^2 nodes are not reached from a root"):
        portable.export_to(pool, tmp_path / "orchard.jsonl")
    assert list(tmp_path.iterdir()) == []


def test_neither_side_logs_a_note_or_a_path(kb, pool, tmp_path, never_logged):
    """At DEBUG, every record either side logs holds counts: no text of a note, no file
    name, no database address. Nothing is printed."""
    _seed(kb)
    path = tmp_path / "orchard-secret-name.jsonl"
    portable.export_to(pool, path)
    _empty(pool)
    portable.import_from(pool, path)
    records = never_logged("MARKER-7f3a", "orchard-secret-name", str(tmp_path),
                           "127.0.0.1", "kb_mcp_test")
    assert [r.getMessage().split()[0] for r in records if r.name == "kb_core.portable"] \
        == ["exported", "imported"]


# ---- import: an untrusted file ---------------------------------------------------------------

def _set(index: int, **fields):
    def change(records):
        records[index] = {**records[index], **fields}
        return records
    return change


def _drop_key(index: int, key: str):
    def change(records):
        records[index] = {k: v for k, v in records[index].items() if k != key}
        return records
    return change


def _raw(index: int, raw: bytes):
    def change(records):
        records[index] = raw
        return records
    return change


_LAST = 12      # the end record's line, and index 11 of `_records()`
_BAD = {
    "wrong format": (_set(0, format="example.other"), 1,
                     "line 1, header, field format: the file is not an ego-os.portable file"),
    "no header": (lambda r: r[1:], 1,
                  "line 1: is not a header; the file is not an ego-os.portable file"),
    "header with an unknown key": (_set(0, scope="team"), 1,
                                   "line 1, header, field scope: is not a field of this "
                                   "record kind"),
    "no end record": (lambda r: r[:-1], _LAST,
                      "line 12: the file ends without its end record; it may be cut short"),
    "counts that do not match": (lambda r: r[:6] + r[7:], 11,
                                 "line 11, end, field counts: says 2 entity records where "
                                 "the file holds 1; it may be cut short"),
    "a line after the end": (lambda r: r + [r[2]], 13,
                             "line 13: a record outside the header and the end record"),
    "invalid JSON": (_raw(2, b'{"record": "node", '), 3, "line 3: is not one JSON object"),
    "not an object": (_raw(2, b"[1, 2]"), 3, "line 3: is not one JSON object"),
    "NaN": (_raw(2, json.dumps(_records()[2]).replace('"importance": 1.0',
                                                      '"importance": NaN').encode()), 3,
            "line 3: is not one JSON object"),
    "a key twice": (_raw(2, json.dumps(_records()[2]).replace(
        '"record": "node"', '"record": "node", "record": "node"').encode()), 3,
        "line 3: is not one JSON object"),
    "not UTF-8": (_raw(2, b'{"record": "node", "title": "\xff"}'), 3, "line 3: is not UTF-8"),
    "an unknown kind": (_set(2, record="memory"), 3, "line 3: is not a record of a known kind"),
    "an unknown key": (_set(2, owner="someone"), 3,
                       "line 3, node, field owner: is not a field of this record kind"),
    "an odd unknown key": (_set(2, **{"Owner\x1b[31m": 1}), 3,
                           "line 3, node, field (a key that is not a field name): is not a "
                           "field of this record kind"),
    "a missing key": (_drop_key(2, "content"), 3, "line 3, node, field content: is missing"),
    "a null where none may be": (_set(2, content=None), 3,
                                 "line 3, node, field content: may not be null"),
    "a wrong type": (_set(2, access_count="3"), 3,
                     "line 3, node, field access_count: is not a JSON integer"),
    "a boolean for a number": (_set(2, importance=True), 3,
                               "line 3, node, field importance: is not a finite JSON number"),
    "a time without its offset": (_set(2, ingested_at="2031-03-10T12:00:00"), 3,
                                  "line 3, node, field ingested_at: is not a string, ISO "
                                  "8601"),
    "an id not in canonical form": (_set(2, id=NOTE.upper()), 3,
                                    "line 3, node, field id: is not a string, the id"),
    "U+0000 in text": (_set(2, content="Prune\x00"), 3,
                       "line 3, node, field content: is not a string without U+0000"),
    "U+0000 in a tag": (_set(2, tags=["a\x00"]), 3,
                        "line 3, node, field tags: is not an array of strings"),
    "U+0000 in JSON": (_set(2, importance_modifiers={"manual\x00": 1}), 3,
                       "line 3, node, field importance_modifiers: is not any JSON value"),
    "a bad ltree label": (_set(2, path="orchard.late winter"), 3,
                          "line 3, node, field path: is not a string of labels"),
    "an empty ltree label": (_set(2, path="orchard..pruning"), 3,
                             "line 3, node, field path: is not a string of labels"),
    "a status the format has not": (_set(2, enrichment_status="pending"), 3,
                                    "line 3, node, field enrichment_status: is not `done` "
                                    "or `none`"),
    "a parent not seen": (_set(1, parent_id=OTHER), 2,
                          "line 2, node, field parent_id: names a node no earlier line holds"),
    "an id twice": (_set(3, id=NOTE), 4, "line 4, node, field id: is the id of an earlier node"),
    "a path twice": (_set(3, path="orchard.pruning"), 4,
                     "line 4, node, field path: is the path of an earlier node"),
    "a link to an unseen node": (_set(10, target_id=str(uuid.uuid4())), 11,
                                 "line 11, edge, field target_id: names a node no earlier "
                                 "line holds"),
    "a link twice": (lambda r: r[:11] + [r[10]] + [_with_counts(r[11], edge=2)], 12,
                     "line 12, edge, field relation_type: repeats the key of an earlier "
                     "record"),
    "a header twice": (lambda r: r[:2] + [r[0]] + r[2:], 3,
                       "line 3: the header is the first line only"),
}


def _with_counts(end: dict, **counts) -> dict:
    return {**end, "counts": {**end["counts"], **counts}}


@pytest.mark.parametrize("case", sorted(_BAD))
def test_a_bad_file_is_refused_in_one_line_and_writes_nothing(case, kb, pool, tmp_path):
    change, line, says = _BAD[case]
    path = _write(tmp_path / "orchard.jsonl", change(_records()))
    with pytest.raises(portable.PortableError) as refused:
        portable.import_from(pool, path)
    assert refused.value.line == line
    assert str(refused.value).startswith(says), str(refused.value)
    assert "\n" not in str(refused.value)
    assert _count(pool) == 0


def test_the_hand_written_file_is_one_the_import_accepts(kb, pool, tmp_path):
    """The cases above each change one thing of a file that imports."""
    path = _write(tmp_path / "orchard.jsonl", _records())
    assert portable.import_from(pool, path) == {"node": 5, "entity": 2, "entity_link": 1,
                                                "class_link": 1, "edge": 1}


def test_another_version_is_refused_before_anything_else(kb, pool, tmp_path):
    """Version 2 may have other fields, so it is refused on its version alone, with the
    version named; so is a file whose first line says nothing else of the format."""
    records = _records()
    records[0] = {**records[0], "version": 2, "scope": "team"}
    path = _write(tmp_path / "orchard.jsonl", records)
    for read in (lambda: portable.read_header(path), lambda: portable.import_from(pool, path)):
        with pytest.raises(portable.VersionRefused) as refused:
            read()
        assert refused.value.version == 2
        assert str(refused.value) == ("line 1, header, field version: format version 2; "
                                      "this engine reads version 1")
    assert _count(pool) == 0


def test_a_line_without_its_newline_is_refused(kb, pool, tmp_path):
    path = _write(tmp_path / "orchard.jsonl", _records())
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(portable.PortableError, match="^line 12: does not end with a newline"):
        portable.import_from(pool, path)
    assert _count(pool) == 0


class _Reads(io.BufferedReader):
    """A file that remembers the longest line any one read returned."""
    longest = 0

    def readline(self, size=-1):
        line = super().readline(size)
        _Reads.longest = max(_Reads.longest, len(line))
        return line


def test_a_line_too_long_is_refused_without_being_read_whole(kb, pool, tmp_path, monkeypatch):
    monkeypatch.setattr(portable, "MAX_LINE_BYTES", 4096)
    monkeypatch.setattr(portable, "_open", lambda path: _Reads(io.FileIO(path, "rb")))
    _Reads.longest = 0
    records = _records()
    records[2] = {**records[2], "content": "x" * 1_000_000}
    path = _write(tmp_path / "orchard.jsonl", records)
    with pytest.raises(portable.PortableError) as refused:
        portable.import_from(pool, path)
    assert str(refused.value) == "line 3: is longer than 4096 bytes"
    assert _Reads.longest == 4097
    assert _count(pool) == 0


def test_text_that_looks_like_sql_is_stored_as_text(kb, pool, tmp_path):
    """Values reach the database as parameters only: SQL, placeholders and quotes in every
    text field are stored as written, and every table is still there."""
    hostile = ["'); DROP TABLE nodes; --", "%(id)s", "$1", "\\x00", "' OR 1=1 --",
               '"; DELETE FROM entities; --']
    records = _records()
    text_fields = [name for name, type_, _null in portable.NODE
                   if type_ == "text" and name not in ("slug",)]
    for number, name in enumerate(text_fields):
        records[2][name] = hostile[number % len(hostile)] + f" {name}"
    records[2]["tags"] = hostile
    records[2]["importance_modifiers"] = {h: 1 for h in hostile}
    path = _write(tmp_path / "orchard.jsonl", records)
    portable.import_from(pool, path)
    with pool.connection() as conn:
        row = conn.execute("SELECT * FROM nodes WHERE id = %s", (NOTE,)).fetchone()
    for number, name in enumerate(text_fields):
        assert row[name] == hostile[number % len(hostile)] + f" {name}", name
    assert row["tags"] == hostile and row["importance_modifiers"] == {h: 1 for h in hostile}
    assert _count(pool) == 5 and _count(pool, "entities") == 2


def test_a_refusal_on_the_last_line_rolls_everything_back(kb, pool, tmp_path):
    records = _records()
    records[-1] = _with_counts(records[-1], edge=7)
    path = _write(tmp_path / "orchard.jsonl", records)
    with pytest.raises(portable.PortableError, match="^line 12, end, field counts: "):
        portable.import_from(pool, path)
    for table in ("nodes", "entities", "entity_links", "entity_class_links", "edges",
                  "node_processing"):
        assert _count(pool, table) == 0, table


def test_a_refusal_by_the_database_names_the_line_and_rolls_back(kb, pool, tmp_path):
    """A value the format allows and a constraint of the database does not (an entity
    status the table's check refuses) is refused with the line and the error's class,
    never the database's message, which would quote the value."""
    records = _records()
    records[7] = {**records[7], "status": "secret-status-value"}
    path = _write(tmp_path / "orchard.jsonl", records)
    with pytest.raises(portable.PortableError) as refused:
        portable.import_from(pool, path)
    assert str(refused.value) == ("line 8, entity: the database refused the record "
                                  "(CheckViolation)")
    assert _count(pool) == 0


def test_a_database_that_holds_memories_is_refused_and_left_as_it_was(kb, pool, tmp_path):
    _seed(kb)
    before = _snapshot(pool)
    path = _write(tmp_path / "orchard.jsonl", _records())
    with pytest.raises(portable.NotEmpty) as refused:
        portable.import_from(pool, path)
    held = sum(len(rows) for table, rows in before.items() if table == "nodes")
    assert refused.value.count == held
    assert str(refused.value) == (f"the database already holds {held} nodes (memories, "
                                  "folders, entities); import only into an empty migrated database")
    assert _snapshot(pool) == before


# ---- an engine in a schema of its own --------------------------------------------------------

def test_a_schema_install_exports_to_public_and_back(kb, pool, schema_db, tmp_path):
    """The pool of an engine in schema `kb` reads that schema's tables, and an import
    through it writes them: a file goes from `public` to the schema install and back,
    the same rows each way."""
    _seed(kb)
    before = _snapshot(pool)
    _empty(schema_db.pool)
    out = tmp_path / "from-public.jsonl"
    portable.export_to(pool, out)
    portable.import_from(schema_db.pool, out)
    assert _snapshot(schema_db.pool) == before
    _empty(pool)
    back = tmp_path / "from-schema.jsonl"
    portable.export_to(schema_db.pool, back)
    portable.import_from(pool, back)
    assert _snapshot(pool) == before
    _empty(schema_db.pool)
    with psycopg.connect(schema_db.url) as conn:
        # The schema install's tables were the ones written, not `public`'s.
        assert conn.execute("SELECT to_regclass('public.nodes')").fetchone()[0] is None
