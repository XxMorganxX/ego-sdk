"""Migrations 0058 and 0061: the concept map coordinates (layout_x, layout_y, layout_angle,
layout_radius) were added by 0058 and are dropped again by 0061."""
from kb_core.db import MIGRATIONS_DIR

COLUMNS = ("layout_x", "layout_y", "layout_angle", "layout_radius")


def _columns(conn) -> set:
    rows = conn.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name = 'concepts' AND column_name LIKE 'layout\\_%'").fetchall()
    return {r["column_name"] for r in rows}


def test_the_migrated_schema_has_no_layout_columns(kb):
    with kb._pool.connection() as conn:
        assert _columns(conn) == set()


def test_0061_drops_the_columns_and_keeps_the_concepts(kb):
    """Replays 0058 then 0061 around one concept that holds a point; rolled back
    afterwards."""
    add = (MIGRATIONS_DIR / "0058_concept_layout.sql").read_text()
    drop = (MIGRATIONS_DIR / "0061_drop_concept_layout.sql").read_text()
    with kb._pool.connection() as conn, conn.transaction(force_rollback=True):
        conn.execute(add)
        assert _columns(conn) == set(COLUMNS)
        cid = conn.execute(
            "INSERT INTO concepts (name, description, layout_x, layout_y) "
            "VALUES ('Example', 'An invented concept.', 0.25, 0.75) "
            "RETURNING id").fetchone()["id"]

        conn.execute(drop)

        assert _columns(conn) == set()
        row = conn.execute("SELECT name, description FROM concepts WHERE id = %s",
                           (cid,)).fetchone()
        assert (row["name"], row["description"]) == ("Example", "An invented concept.")
        # Safe to run where the columns are already gone.
        conn.execute(drop)
        assert _columns(conn) == set()
