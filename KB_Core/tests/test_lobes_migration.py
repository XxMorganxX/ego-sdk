"""Migration 0056: concept regions renamed to concept lobes, in place, keeping every row.
Migration 0057: each lobe's stored memory set (concept_lobe_members)."""
import pytest

from kb_core.db import MIGRATIONS_DIR

# 0056 reversed: puts the schema back into the state 0054 left it in.
_BACK_TO_0054 = """
ALTER INDEX concepts_lobe RENAME TO concepts_region;
ALTER TABLE concepts RENAME CONSTRAINT concepts_lobe_id_fkey TO concepts_region_id_fkey;
ALTER TABLE concepts RENAME COLUMN lobe_id TO region_id;
ALTER INDEX concept_lobes_active RENAME TO concept_regions_active;
ALTER TABLE concept_lobes RENAME CONSTRAINT concept_lobes_last_run_id_fkey
    TO concept_regions_last_run_id_fkey;
ALTER TABLE concept_lobes RENAME CONSTRAINT concept_lobes_status_check
    TO concept_regions_status_check;
ALTER TABLE concept_lobes RENAME CONSTRAINT concept_lobes_name_source_check
    TO concept_regions_name_source_check;
ALTER TABLE concept_lobes RENAME CONSTRAINT concept_lobes_pkey TO concept_regions_pkey;
ALTER TABLE concept_lobes RENAME TO concept_regions;
"""

_NAMED_OBJECTS = """
SELECT relname AS name FROM pg_class
 WHERE relname IN ('concept_regions', 'concept_lobes', 'concepts_region', 'concepts_lobe')
    OR relname LIKE 'concept\\_regions\\_%' OR relname LIKE 'concept\\_lobes\\_%'
UNION
SELECT conname FROM pg_constraint
 WHERE conrelid IN (SELECT oid FROM pg_class WHERE relname IN
                    ('concepts', 'concept_regions', 'concept_lobes'))
   AND (conname LIKE '%region%' OR conname LIKE '%lobe%')
UNION
SELECT 'concepts.' || column_name FROM information_schema.columns
 WHERE table_name = 'concepts' AND (column_name LIKE '%region%' OR column_name LIKE '%lobe%')
"""

_LOBE_NAMES = {"concept_lobes", "concept_lobes_pkey", "concept_lobes_active",
               "concept_lobes_name_source_check", "concept_lobes_status_check",
               "concept_lobes_last_run_id_fkey", "concepts_lobe", "concepts_lobe_id_fkey",
               "concepts.lobe_id",
               # Added later by 0060; a plain new column, untouched by the rename.
               "concepts.lobe_affinity"}


def _names(conn) -> "set[str]":
    return {r["name"] for r in conn.execute(_NAMED_OBJECTS).fetchall()}


def test_0056_leaves_no_object_named_after_regions(kb):
    with kb._pool.connection() as conn:
        assert _names(conn) == _LOBE_NAMES


def test_0056_keeps_a_lobe_and_the_concept_that_points_at_it(kb):
    """Replays 0056 on a schema put back into its 0054 state, holding one region row and
    one concept assigned to it; rolled back afterwards."""
    sql = (MIGRATIONS_DIR / "0056_concept_lobes.sql").read_text()
    with kb._pool.connection() as conn, conn.transaction(force_rollback=True):
        conn.execute(_BACK_TO_0054)
        assert "concepts.region_id" in _names(conn)
        rid = conn.execute(
            "INSERT INTO concept_regions (name, description, name_source, position, "
            "color_index, concept_count, member_count) "
            "VALUES ('Example area', 'An invented area.', 'llm', 2, 5, 1, 3) "
            "RETURNING id").fetchone()["id"]
        cid = conn.execute("INSERT INTO concepts (name, region_id) VALUES ('Example', %s) "
                           "RETURNING id", (rid,)).fetchone()["id"]

        conn.execute(sql)

        assert _names(conn) == _LOBE_NAMES
        lobe = conn.execute("SELECT * FROM concept_lobes WHERE id = %s", (rid,)).fetchone()
        assert (lobe["name"], lobe["description"], lobe["name_source"], lobe["position"],
                lobe["color_index"], lobe["concept_count"], lobe["member_count"],
                lobe["status"]) == ("Example area", "An invented area.", "llm", 2, 5, 1, 3,
                                    "active")
        assert conn.execute("SELECT lobe_id FROM concepts WHERE id = %s",
                            (cid,)).fetchone()["lobe_id"] == rid
        # The foreign key still acts: deleting the lobe clears the concept's pointer.
        conn.execute("DELETE FROM concept_lobes WHERE id = %s", (rid,))
        assert conn.execute("SELECT lobe_id FROM concepts WHERE id = %s",
                            (cid,)).fetchone()["lobe_id"] is None



def test_0057_creates_the_snapshot_and_backfills_active_lobes_only(kb):
    """Replays 0057 with the table dropped: it comes back with its key and cascade, and
    holds the memories (not entities) of each ACTIVE lobe's active concepts."""
    from kb_core.domain import NodeRecord

    mems = [kb.upsert(NodeRecord(source="agent", external_id=f"m{i}", type="note",
                                 content="an invented note", slug=f"m{i}",
                                 title=f"m{i}")).id for i in range(4)]
    ent = kb.upsert_entity("ExampleTool", categories=["tool"]).node.id
    sql = (MIGRATIONS_DIR / "0057_concept_lobe_members.sql").read_text()
    with kb._pool.connection() as conn, conn.transaction(force_rollback=True):
        conn.execute("DROP TABLE concept_lobe_members")
        active = conn.execute("INSERT INTO concept_lobes (name) VALUES ('Active area') "
                              "RETURNING id").fetchone()["id"]
        retired = conn.execute("INSERT INTO concept_lobes (name, status, retired_at) "
                               "VALUES ('Old area', 'retired', now()) RETURNING id"
                               ).fetchone()["id"]
        for lobe, members in ((active, mems[:2] + [ent]), (retired, mems[2:])):
            cid = conn.execute("INSERT INTO concepts (name, lobe_id) VALUES ('c', %s) "
                               "RETURNING id", (lobe,)).fetchone()["id"]
            for m in members:
                kind = "entity" if m == ent else "memory"
                conn.execute("INSERT INTO concept_members (concept_id, node_id, "
                             "member_kind, score) VALUES (%s, %s, %s, 1.0)", (cid, m, kind))

        conn.execute(sql)

        rows = conn.execute("SELECT lobe_id, node_id FROM concept_lobe_members "
                            "ORDER BY node_id").fetchall()
        assert {(r["lobe_id"], r["node_id"]) for r in rows} == {(active, m) for m in mems[:2]}
        pk = conn.execute("SELECT array_agg(a.attname ORDER BY a.attname) AS cols "
                          "FROM pg_index i JOIN pg_attribute a ON a.attrelid = i.indrelid "
                          "AND a.attnum = ANY(i.indkey) "
                          "WHERE i.indrelid = 'concept_lobe_members'::regclass "
                          "AND i.indisprimary").fetchone()["cols"]
        assert pk == ["lobe_id", "node_id"]
        conn.execute("DELETE FROM concept_lobes WHERE id = %s", (active,))
        assert conn.execute("SELECT count(*) AS n FROM concept_lobe_members"
                            ).fetchone()["n"] == 0


def test_the_concept_reset_must_name_the_snapshot_table(kb):
    """Why every test reset lists concept_lobe_members: Postgres refuses to truncate
    concept_lobes alone while the snapshot references it."""
    import psycopg

    with kb._pool.connection() as conn, conn.transaction(force_rollback=True):
        with pytest.raises(psycopg.errors.FeatureNotSupported):
            with conn.transaction():
                conn.execute("TRUNCATE concept_runs, concept_run_requests, concepts, "
                             "concept_members, concept_constraints, "
                             "concept_member_overrides, concept_separations, concept_lobes")
        conn.execute("TRUNCATE concept_runs, concept_run_requests, concepts, "
                     "concept_members, concept_constraints, "
                     "concept_member_overrides, concept_separations, concept_lobes, "
                     "concept_lobe_members")
