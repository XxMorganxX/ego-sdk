"""Migration 0060: concepts.lobe_affinity (nullable jsonb) and concept_lobes.links (jsonb,
'{}' by default)."""
from kb_core.db import MIGRATIONS_DIR


def _columns(conn) -> dict:
    rows = conn.execute(
        "SELECT table_name, column_name, data_type, is_nullable, column_default "
        "FROM information_schema.columns "
        "WHERE (table_name = 'concepts' AND column_name = 'lobe_affinity') "
        "   OR (table_name = 'concept_lobes' AND column_name = 'links')").fetchall()
    return {f"{r['table_name']}.{r['column_name']}":
            (r["data_type"], r["is_nullable"], r["column_default"]) for r in rows}


def test_0060_adds_the_two_json_columns(kb):
    with kb._pool.connection() as conn:
        assert _columns(conn) == {"concepts.lobe_affinity": ("jsonb", "YES", None),
                                  "concept_lobes.links": ("jsonb", "NO", "'{}'::jsonb")}


def test_0060_keeps_existing_rows_with_nothing_written(kb):
    """Replays 0060 on a schema with the columns dropped, holding one lobe and one
    concept in it; rolled back afterwards."""
    sql = (MIGRATIONS_DIR / "0060_concept_lobe_affinity.sql").read_text()
    with kb._pool.connection() as conn, conn.transaction(force_rollback=True):
        conn.execute("ALTER TABLE concepts DROP COLUMN lobe_affinity")
        conn.execute("ALTER TABLE concept_lobes DROP COLUMN links")
        assert _columns(conn) == {}
        lid = conn.execute("INSERT INTO concept_lobes (name) VALUES ('Example area') "
                           "RETURNING id").fetchone()["id"]
        cid = conn.execute("INSERT INTO concepts (name, lobe_id) VALUES ('Example', %s) "
                           "RETURNING id", (lid,)).fetchone()["id"]

        conn.execute(sql)

        concept = conn.execute("SELECT name, lobe_id, lobe_affinity FROM concepts "
                               "WHERE id = %s", (cid,)).fetchone()
        assert (concept["name"], concept["lobe_id"], concept["lobe_affinity"]) == \
            ("Example", lid, None)
        lobe = conn.execute("SELECT name, links FROM concept_lobes WHERE id = %s",
                            (lid,)).fetchone()
        assert (lobe["name"], lobe["links"]) == ("Example area", {})
