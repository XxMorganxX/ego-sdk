"""`kb export` and `kb import`: a round trip through every writer of the engine.

The source database is filled through every writer that touches `nodes`: `upsert` (and
the folders it makes), `update`, `upsert_entity`, `set_entity_description` (which leaves
the node's `content_hash` behind its text), `add_instance_class` (a class link a person
made), `upsert_entity_class`, `set_class_pinned`, `reidentify`, `move` of a folder (so a
folder's path is no longer its `external_id`), `mark_dead`, `set_importance`,
`set_analysis_excluded`, `set_entity_eligible`, `link_entity`, `link`, `record_access`,
`mark_enriched` and `mark_analyzed`. The fields of an entity that only the dashboard's
own statements write (`kind`, `occurred_at`, `description_locked`, `pinned` of an
instance), the weight of a class link (written by promotion from votes) and the
cursor-adoption flag only a migration sets are written with SQL.

Then `kb export` writes the file and `kb import` loads it into a new database, and every
carried column of the five tables is compared, row by row and field by field. Two
mutations show the comparison would see a field go missing: a file whose records lack a
field is refused, naming the line and the field, and an export whose column table leaves
a field out makes the round trip differ.

Also here: what an import leaves to be rebuilt and what it does not start (no vector, no
concept, no enrichment, no re-analysis, no model call, unless the vocabulary moves), the
file's mode and safety, the refusals of both commands, and `[database] migrate`.

Every note, name and address is invented.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from ego_os.cli import main
from kb_core import portable
from kb_core.db import migrate_pool, open_pool
from kb_core.domain import NodePatch, NodeRecord
from kb_core.identity import content_hash, node_id
from kb_core.knowledge_base import KnowledgeBase
from kb_core.registry import default_registry
from tests.conftest import scratch_database
from tests.hosts import every_version, migrate_as_an_older_engine, write_config

CONTENT_MARKER = "orchard-content-marker-41c9"
SOURCES = ["orchard", "agent", "tree", "entity"]


def _at(day: int) -> datetime:
    return datetime(2030, 1, day, 8, 30, tzinfo=timezone.utc)


def _folder(pool, path: str):
    with pool.connection() as conn:
        return conn.execute("SELECT id FROM nodes WHERE path = %s::ltree",
                            (path,)).fetchone()["id"]


def seed_every_writer(pool) -> dict:
    """Fill an empty migrated database through every writer that touches `nodes`, and
    return the ids a test names."""
    kb = KnowledgeBase(pool, default_registry())
    pruning = kb.upsert(NodeRecord(
        source="orchard", external_id="notes/pruning.md", type="note", slug="pruning",
        parent_path="orchard.notes.winter", title="Pruning",
        content=f"Prune the apple trees in late winter. {CONTENT_MARKER}",
        summary="When to prune.", uri="https://example.com/orchard/pruning",
        tags=["trees", "winter"], source_created_at=_at(1), source_updated_at=_at(2),
        event_at=_at(3)))
    harvest = kb.upsert(NodeRecord(
        source="orchard", external_id="notes/harvest.md", type="note", slug="harvest",
        parent_path="orchard.notes", title="Harvest", content="Harvest the pears in October."))
    cider = kb.upsert(NodeRecord(
        source="orchard", external_id="notes/cider.md", type="note", slug="cider",
        parent_path="orchard.notes", content="An old cider recipe."))
    ideas = kb.upsert(NodeRecord(
        source="orchard", external_id="drafts/ideas.md", type="note", slug="ideas",
        parent_path="orchard.drafts", content="Loose ideas for the spring."))
    reminder = kb.upsert(NodeRecord(       # an agent's note, waiting for enrichment
        source="agent", external_id="reminder-1", type="note", slug="reminder",
        parent_path="orchard.inbox", content="Order new grafting tape."))
    kb.update(harvest.id, NodePatch(doc_kind="journal"))
    kb.update(pruning.id, NodePatch(doc_kind="howto"))

    kb.move(_folder(pool, "orchard.notes.winter"), "orchard.archive")
    kb.reidentify([(cider.id, "notes/cider-recipe.md")])
    cider_id = node_id("orchard", "notes/cider-recipe.md")
    kb.mark_dead(cider_id, reason="superseded")
    kb.set_importance(harvest.id, 3.0)
    kb.set_analysis_excluded(_folder(pool, "orchard.drafts"), True)
    kb.set_entity_eligible(ideas.id, False, reason="noise")

    ada = kb.upsert_entity("Ada Example", categories=["person"], aliases=["Ada", "A. Example"])
    kb.set_entity_description(ada.node.id, "A grower who keeps the orchard notes.")
    kb.add_instance_class(ada.node.id, "gardener")
    kb.upsert_entity_class("tool", active=True, description="Something used in the orchard.",
                           kind="artifact")
    kb.set_class_pinned("person", True)
    with pool.connection() as conn:
        conn.execute("UPDATE entities SET kind = 'person', occurred_at = %s, "
                     "description_locked = true, pinned = true WHERE node_id = %s",
                     (_at(4), ada.node.id))
        conn.execute("UPDATE nodes SET recrawl_cursor_adoption_pending = true WHERE id = %s",
                     (ideas.id,))
        conn.execute("UPDATE entity_class_links SET weight = 0.75 WHERE origin = 'derived'")

    kb.link_entity(pruning.id, ada.node.id, "mentions", weight=0.8, role="owner")
    kb.link_entity(harvest.id, ada.node.id, "mentions")
    kb.link(pruning.id, harvest.id, "relates_to", weight=0.5)
    kb.link(harvest.id, cider_id, "cites")
    kb.record_access([pruning.id, harvest.id])

    class_hash, kind_hash = kb.active_class_hash(), kb.doc_kind_vocab_hash()
    for note in (pruning.id, harvest.id):
        kb.mark_enriched(note, class_hash=class_hash, kind_hash=kind_hash, gate=True)
    kb.mark_analyzed(pruning.id, class_hash=class_hash, kind_hash=kind_hash, gate=True)
    kb.mark_analyzed(harvest.id, attempted_class_hash="hash-of-an-earlier-vocabulary",
                     attempted_kind_hash="hash-of-an-earlier-kind-list")
    return {"pruning": pruning.id, "harvest": harvest.id, "cider": cider_id,
            "ideas": ideas.id, "reminder": reminder.id, "ada": ada.node.id,
            "class_hash": class_hash, "kind_hash": kind_hash}


# ---- the comparison ------------------------------------------------------------------------

_KEYS = {"nodes": "id", "entities": "node_id",
         "entity_links": "memory_id, entity_id, link_type",
         "entity_class_links": "instance_id, class_id",
         "edges": "source_id, target_id, relation_type"}


def _compared_columns(conn, table: str) -> list[str]:
    """Every column of `table` the database has, less those the format says it leaves
    out: read from the database, not from the column tables, so a field the export
    dropped is still compared."""
    rows = conn.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema = "
        "current_schema() AND table_name = %s ORDER BY ordinal_position", (table,)).fetchall()
    return [r["column_name"] for r in rows
            if (table, r["column_name"]) not in portable.NOT_CARRIED]


def _rows(pool, table: str) -> list[dict]:
    with pool.connection() as conn:
        columns = _compared_columns(conn, table)
        listed = ", ".join(f"{c}::text AS {c}" if c == "path" else c for c in columns)
        return conn.execute(f"SELECT {listed} FROM {table} ORDER BY {_KEYS[table]}").fetchall()


def differences(source, target) -> list[tuple]:
    """Each (table, row number, column) at which the target differs from the source,
    with the source's enrichment status as an import writes it: `done` kept, anything
    else `none`."""
    found = []
    for table in _KEYS:
        before, after = _rows(source, table), _rows(target, table)
        if len(before) != len(after):
            found.append((table, "rows", len(before), len(after)))
            continue
        for number, (was, now) in enumerate(zip(before, after)):
            if table == "nodes":
                was = {**was, "enrichment_status": "done"
                       if was["enrichment_status"] == "done" else "none"}
            found += [(table, number, column) for column in was if was[column] != now[column]]
    return found


# ---- the databases -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def source():
    """The filled database. Read only, by every test of this module."""
    with scratch_database("portsrc") as url:
        pool = open_pool(url, max_size=2)
        try:
            migrate_pool(pool)
            ids = seed_every_writer(pool)
            yield SimpleNamespace(url=url, pool=pool, ids=ids)
        finally:
            pool.close()


@pytest.fixture(scope="module")
def exported(source, tmp_path_factory) -> Path:
    """The source written by the library, for the tests of the import."""
    path = tmp_path_factory.mktemp("portable") / "orchard.jsonl"
    portable.export_to(source.pool, path)
    return path


@pytest.fixture(scope="module")
def _target():
    with scratch_database("porttgt") as url:
        pool = open_pool(url, max_size=2)
        try:
            migrate_pool(pool)
            yield SimpleNamespace(url=url, pool=pool)
        finally:
            pool.close()


@pytest.fixture
def target(_target):
    """A migrated database that holds nothing, for each test."""
    with _target.pool.connection() as conn:
        conn.execute("TRUNCATE nodes CASCADE")
        conn.execute("TRUNCATE ingest_log, llm_jobs, llm_usage, concepts CASCADE")
    return _target


def _count(pool, table: str, where: str = "true") -> int:
    with pool.connection() as conn:
        return conn.execute(f"SELECT count(*) AS n FROM {table} WHERE {where}").fetchone()["n"]


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


# ---- the round trip ------------------------------------------------------------------------

def test_kb_export_then_kb_import_hold_the_same_rows(source, database, tmp_path,
                                                     isolated_environ, capsys):
    """`kb export` from the filled database, `kb import` into a new one that has never
    been migrated (the import migrates it): every carried column of every row of the five
    tables is the same, ids, paths, text, times, tags and link ends included. Each command
    prints one line and nothing on stderr."""
    config = str(write_config(tmp_path))
    file = tmp_path / "orchard.jsonl"

    isolated_environ["HOST_DATABASE_URL"] = source.url
    assert main(["export", str(file), "--config", config]) == 0
    said = capsys.readouterr()
    counts = {table: _count(source.pool, table) for table in _KEYS}
    line = (f"node={counts['nodes']} entity={counts['entities']} "
            f"entity_link={counts['entity_links']} class_link={counts['entity_class_links']} "
            f"edge={counts['edges']}")
    assert (said.out, said.err) == (f"exported {line} to {file}\n", "")

    isolated_environ["HOST_DATABASE_URL"] = database
    assert main(["import", str(file), "--config", config]) == 0
    said = capsys.readouterr()
    assert (said.out, said.err) == (f"imported {line} from {file}\n", "")

    target = open_pool(database, max_size=1)
    try:
        assert differences(source.pool, target) == []
        # What the round trip had to keep, written by the writers that make it hard.
        with target.connection() as conn:
            ada = conn.execute("SELECT title, content, content_hash FROM nodes WHERE id = %s",
                               (source.ids["ada"],)).fetchone()
            winter = conn.execute("SELECT external_id, path::text AS path FROM nodes "
                                  "WHERE source = 'tree' AND external_id LIKE '%%winter'"
                                  ).fetchone()
            statuses = {r["id"]: r["enrichment_status"] for r in conn.execute(
                "SELECT id, enrichment_status FROM nodes WHERE id = ANY(%s)",
                ([source.ids["pruning"], source.ids["reminder"]],))}
        assert ada["content_hash"] != content_hash(ada["title"], ada["content"])
        assert (winter["external_id"], winter["path"]) == ("orchard.notes.winter",
                                                           "orchard.archive.winter")
        assert statuses == {source.ids["pruning"]: "done", source.ids["reminder"]: "none"}
        assert _count(target, "nodes", f"id = '{source.ids['cider']}' AND dead_at IS NOT NULL") == 1
    finally:
        target.close()


def test_the_writers_left_something_to_compare(source):
    """The comparison is worth something only where the source holds values: every table
    has rows, and the writers made the cases the round trip has to keep."""
    for table in _KEYS:
        assert _count(source.pool, table) > 0, table
    with source.pool.connection() as conn:
        row = conn.execute(
            "SELECT count(*) FILTER (WHERE enrichment_status = 'pending') AS pending, "
            "count(*) FILTER (WHERE analysis_excluded) AS excluded, "
            "count(*) FILTER (WHERE dead_at IS NOT NULL) AS dead, "
            "count(*) FILTER (WHERE importance <> 1) AS important FROM nodes").fetchone()
        origins = {r["origin"] for r in conn.execute("SELECT origin FROM entity_class_links")}
    assert row == {"pending": 1, "excluded": 1, "dead": 1, "important": 1}
    assert origins == {"derived", "human"}


# ---- a field that goes missing is seen ---------------------------------------------------

_FIELDS = [(kind, name) for kind, (_table, columns) in portable.KINDS.items()
           for name, _type, _null in columns]


@pytest.mark.parametrize(("kind", "name"), _FIELDS, ids=[f"{k}.{n}" for k, n in _FIELDS])
def test_a_file_whose_records_lack_a_field_is_refused(kind, name, exported, target, tmp_path):
    """Every record of the kind loses the field: the import refuses at the first of them,
    naming its line and the field, and writes nothing."""
    records = _records(exported)
    first = next(number for number, record in enumerate(records, start=1)
                 if record["record"] == kind)
    for record in records:
        if record["record"] == kind:
            del record[name]
    path = _write(tmp_path / "lacking.jsonl", records)
    with pytest.raises(portable.PortableError) as refused:
        portable.import_from(target.pool, path)
    assert (refused.value.line, refused.value.kind, refused.value.field) == (first, kind, name)
    assert str(refused.value) == f"line {first}, {kind}, field {name}: is missing"
    assert _count(target.pool, "nodes") == 0


@pytest.mark.parametrize(("kind", "name"), _FIELDS, ids=[f"{k}.{n}" for k, n in _FIELDS])
def test_an_export_that_leaves_a_field_out_fails_the_round_trip(kind, name, source, target,
                                                                tmp_path, monkeypatch):
    """The export's column table loses the field (and the import's with it, since they
    are one table): the round trip either refuses or differs in that very column."""
    kinds = dict(portable.KINDS)
    table, columns = kinds[kind]
    kinds[kind] = (table, tuple(column for column in columns if column[0] != name))
    select, insert = portable._statements(kinds)
    monkeypatch.setattr(portable, "KINDS", kinds)
    monkeypatch.setattr(portable, "_SELECT", select)
    monkeypatch.setattr(portable, "_INSERT", insert)
    path = tmp_path / "without.jsonl"
    try:
        portable.export_to(source.pool, path)
        portable.import_from(target.pool, path)
    except (portable.PortableError, KeyError, psycopg.Error):
        return
    assert any(found[0] == table and found[-1] == name
               for found in differences(source.pool, target.pool)), (
        f"{table}.{name} went missing and the comparison did not see it")


# ---- what an import leaves to be rebuilt, and what it does not start ---------------------

def test_an_import_starts_nothing_and_leaves_the_derived_layers_to_be_rebuilt(
        source, exported, target):
    """No vector, no chunk, no concept; nothing pending for enrichment, no job, no usage
    recorded; and nothing due for re-analysis, because the cursors were carried and the
    vocabulary they are compared with is read from the same rows. The source's
    vocabulary is not empty, so "nothing due" is a finding."""
    portable.import_from(target.pool, exported)
    pool = target.pool
    assert _count(pool, "nodes", "embedding IS NOT NULL") == 0
    assert _count(pool, "entities", "embedding IS NOT NULL OR NOT embed_dirty") == 0
    for table in ("node_chunks", "concepts", "concept_members", "llm_jobs", "llm_usage",
                  "entity_candidates", "embedding_identity"):
        assert _count(pool, table) == 0, table
    assert _count(pool, "node_processing", "status <> 'done'") == 0

    kb = KnowledgeBase(pool, default_registry())
    assert kb.has_pending_enrichment() is False
    class_hash, kind_hash = kb.active_class_hash(), kb.doc_kind_vocab_hash()
    assert (class_hash, kind_hash) == (source.ids["class_hash"], source.ids["kind_hash"])
    assert kb.active_class_names() and kb.doc_kinds_for_prompt()
    source_kb = KnowledgeBase(source.pool, default_registry())
    assert source_kb.due_for_reanalysis(SOURCES, class_hash=class_hash, kind_hash=kind_hash) == []
    assert kb.due_for_reanalysis(SOURCES, class_hash=class_hash, kind_hash=kind_hash) == []


def test_without_the_cursors_the_notes_would_be_due(exported, target, tmp_path):
    """The check above can fail: a file whose analysis cursors are null leaves every
    enriched note due for re-analysis."""
    cursors = ("analyzed_class_hash", "analyzed_kind_hash", "attempted_class_hash",
               "attempted_kind_hash", "last_gate_analyzed_at", "last_analyzed_at")
    records = _records(exported)
    for record in records:
        if record["record"] == "node":
            record.update(dict.fromkeys(cursors))
    portable.import_from(target.pool, _write(tmp_path / "no-cursors.jsonl", records))
    kb = KnowledgeBase(target.pool, default_registry())
    due = kb.due_for_reanalysis(SOURCES, class_hash=kb.active_class_hash(),
                                kind_hash=kb.doc_kind_vocab_hash())
    assert len(due) == 2


def test_a_vocabulary_that_moves_after_the_import_makes_the_notes_due(source, exported,
                                                                      target):
    """As the recipe says: once a class is activated on the new install, the enriched
    notes are due for the class pass, as they would be on the source."""
    portable.import_from(target.pool, exported)
    kb = KnowledgeBase(target.pool, default_registry())
    kb.upsert_entity_class("ladder", active=True)
    due = kb.due_for_reanalysis(SOURCES, class_hash=kb.active_class_hash(),
                                kind_hash=kb.doc_kind_vocab_hash())
    assert {node.id for node, reasons in due if reasons.due_class} == {
        source.ids["pruning"], source.ids["harvest"]}


class _Vectors:
    """An embedding client that makes a vector of every text, and calls nothing."""

    def embed(self, texts):
        return [[1.0] + [0.0] * 1023 for _ in texts]


def test_kb_embed_backfill_fills_the_vectors_an_import_left_out(exported, target):
    from kb_core.embed_backfill import backfill
    from kb_core.ingest.embedding import EmbeddingEnricher

    portable.import_from(target.pool, exported)
    kb = KnowledgeBase(target.pool, default_registry())
    waiting = len(kb.unembedded_nodes(limit=1000))
    assert waiting > 0
    assert backfill(kb, EmbeddingEnricher(_Vectors())) == waiting
    assert kb.unembedded_nodes(limit=1000) == []
    assert _count(target.pool, "nodes", "type = 'note' AND embedding IS NULL") == 0


# ---- the file ------------------------------------------------------------------------------

def _marked(url: str) -> str:
    """The database URL with a marker in it, so a test can say it was never written."""
    return make_conninfo(url, application_name="dsn-marker-9d2b")


def test_the_file_is_owner_only_and_holds_nothing_secret(source, tmp_path, isolated_environ,
                                                         never_written):
    """Under umask 000 the file is 0600. With every engine logger at DEBUG, neither
    stream nor any log record holds the database URL or the text of a note, and the
    file holds no URL; the only file left in the directory is the one named."""
    config = str(write_config(tmp_path))
    out = tmp_path / "out"
    out.mkdir()
    file = out / "orchard.jsonl"
    isolated_environ["HOST_DATABASE_URL"] = _marked(source.url)
    isolated_environ["KB_LOG_LEVEL"] = "DEBUG"
    previous = os.umask(0)
    try:
        assert main(["export", str(file), "--config", config]) == 0
    finally:
        os.umask(previous)
    said = never_written(_marked(source.url), "dsn-marker-9d2b", CONTENT_MARKER)
    assert said.out.startswith("exported node=")
    assert file.stat().st_mode & 0o777 == 0o600
    assert [p.name for p in out.iterdir()] == ["orchard.jsonl"]
    text = file.read_text(encoding="utf-8")
    assert CONTENT_MARKER in text                 # the notes, in clear text, as documented
    assert "dsn-marker-9d2b" not in text and "127.0.0.1" not in text and "postgresql:" not in text


def test_an_existing_file_is_refused_unless_forced(source, tmp_path, isolated_environ, capsys):
    config = str(write_config(tmp_path))
    file = tmp_path / "orchard.jsonl"
    file.write_bytes(b"kept as it was\n")
    isolated_environ["HOST_DATABASE_URL"] = source.url
    assert main(["export", str(file), "--config", config]) == 1
    said = capsys.readouterr()
    assert said.out == ""
    assert said.err == (f"kb export: {file}: the file already exists; give --force to "
                        "replace it\n")
    assert file.read_bytes() == b"kept as it was\n"
    assert main(["export", str(file), "--force", "--config", config]) == 0
    assert capsys.readouterr().out.startswith("exported node=")
    assert file.read_bytes().startswith(b'{"record":"header"')
    assert file.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("command", ["export", "import"])
def test_a_standard_stream_or_a_directory_is_a_usage_error(command, tmp_path,
                                                           isolated_environ, capsys):
    config = str(write_config(tmp_path))
    isolated_environ["HOST_DATABASE_URL"] = "postgresql://kb:kb@127.0.0.1:1/kb_absent"
    for file, says in (("-", "FILE is -: name a file"), (str(tmp_path), "FILE is a directory")):
        with pytest.raises(SystemExit) as stop:
            main([command, file, "--config", config])
        assert stop.value.code == 2
        said = capsys.readouterr()
        assert said.out == "" and f"usage: kb {command}" in said.err and says in said.err
    with pytest.raises(SystemExit) as stop:
        main([command, "--config", config])
    assert stop.value.code == 2


# ---- the refusals of kb import -------------------------------------------------------------

def test_a_database_that_holds_memories_is_refused_and_left_as_it_was(
        source, exported, tmp_path, isolated_environ, capsys):
    config = str(write_config(tmp_path))
    isolated_environ["HOST_DATABASE_URL"] = source.url
    before = {table: _rows(source.pool, table) for table in _KEYS}
    assert main(["import", str(exported), "--config", config]) == 1
    said = capsys.readouterr()
    held = len(before["nodes"])
    assert said.out == ""
    assert said.err == (f"kb import: the database already holds {held} nodes (memories, "
                        "folders, entities); import only into an empty migrated database\n")
    assert {table: _rows(source.pool, table) for table in _KEYS} == before


def test_another_version_is_refused_before_the_database_is_opened(exported, database, tmp_path,
                                                                  isolated_environ, capsys):
    """The exact line, and the new database is not even migrated."""
    records = _records(exported)
    records[0]["version"] = 2
    file = _write(tmp_path / "newer.jsonl", records)
    config = str(write_config(tmp_path))
    isolated_environ["HOST_DATABASE_URL"] = database
    assert main(["import", str(file), "--config", config]) == 1
    said = capsys.readouterr()
    assert (said.out, said.err) == (
        "", f"kb import: {file} is format version 2; this engine reads version 1\n")
    with psycopg.connect(database) as conn:
        assert conn.execute("SELECT to_regclass('schema_migrations')").fetchone()[0] is None


def test_a_refused_line_is_one_line_and_nothing_is_imported(exported, target, tmp_path,
                                                            isolated_environ, capsys):
    records = _records(exported)
    del records[3]["content"]
    file = _write(tmp_path / "broken.jsonl", records)
    config = str(write_config(tmp_path))
    isolated_environ["HOST_DATABASE_URL"] = target.url
    assert main(["import", str(file), "--config", config]) == 1
    said = capsys.readouterr()
    assert (said.out, said.err) == (
        "", f"kb import: {file}: line 4, node, field content: is missing; nothing was "
            "imported\n")
    assert _count(target.pool, "nodes") == 0

    missing = tmp_path / "absent.jsonl"
    assert main(["import", str(missing), "--config", config]) == 1
    assert capsys.readouterr().err == (f"kb import: {missing} cannot be read (No such file "
                                       "or directory)\n")


# ---- [database] migrate --------------------------------------------------------------------

def _refusal(missing: list[str]) -> str:
    count = "1 migration" if len(missing) == 1 else f"{len(missing)} migrations"
    return (f'[database] migrate is "manual" and the engine\'s tables in schema "public" '
            f'lack {count}: {", ".join(missing)}; nothing was applied; run kb migrate')


def test_a_stale_schema_under_manual_is_refused_by_both_commands(exported, database, tmp_path,
                                                                 isolated_environ, capsys):
    missing = migrate_as_an_older_engine(database, tmp_path / "older")
    config = str(write_config(tmp_path, migrate="manual"))
    isolated_environ["HOST_DATABASE_URL"] = database
    for command, file in (("export", tmp_path / "new.jsonl"), ("import", exported)):
        assert main([command, str(file), "--config", config]) == 1
        said = capsys.readouterr()
        assert (said.out, said.err) == ("", f"kb {command}: {_refusal(missing)}\n")
    assert not (tmp_path / "new.jsonl").exists()
    with psycopg.connect(database) as conn:
        applied = {r[0] for r in conn.execute("SELECT version FROM schema_migrations")}
    assert applied == set(every_version()) - set(missing)


def test_under_auto_export_refuses_a_stale_schema_and_import_migrates_it(
        exported, database, tmp_path, isolated_environ, capsys):
    """The export reads named columns, so it refuses a schema that lacks a migration
    under `auto` too, and applies nothing; the import applies them, as `kb sync` does."""
    missing = migrate_as_an_older_engine(database, tmp_path / "older")
    config = str(write_config(tmp_path))
    isolated_environ["HOST_DATABASE_URL"] = database
    assert main(["export", str(tmp_path / "new.jsonl"), "--config", config]) == 1
    said = capsys.readouterr()
    assert (said.out, said.err) == (
        "", f"kb export: the database lacks {len(missing)} migrations ({missing[0]} to "
            f"{missing[-1]}); run kb migrate first\n")
    assert main(["import", str(exported), "--config", config]) == 0
    assert capsys.readouterr().out.startswith("imported node=")
    with psycopg.connect(database) as conn:
        applied = {r[0] for r in conn.execute("SELECT version FROM schema_migrations")}
    assert applied == set(every_version())
