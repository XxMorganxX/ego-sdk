"""The recipe's SQL is run as written, so the guide cannot drift from the engine.

The setup recipe for an engine that shares a database gives an administrator six
statements: a dedicated role, the schema it owns, the three extensions in `public`, and
`USAGE` on `public`. The first test lifts that block out of the Markdown and runs it,
changing only the role's name and password, then opens an engine as the role it made with
the settings the recipe gives. If the recipe ever asks for less than the engine needs, or
the engine comes to need more, this fails.

A tree that does not carry the guide (a package installed without the documentation) skips
every test here.
"""

import os
from pathlib import Path

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from kb_core.config import Database, EngineConfig, Secret
from kb_core.engine import Engine
from tests import schema_db as fixtures
from tests.conftest import TEST_DATABASE_URL
from tests.legacy_policy import LEGACY_POLICY
from tests.schema_db import PASSWORD, drop_role, scratch_database

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "setup" / "recipes" / "shared-database.md"


def _sql_after(marker: str) -> str:
    """The first fenced `sql` block that follows the HTML comment `<!-- marker -->`."""
    text = GUIDE.read_text(encoding="utf-8")
    block = text.split(f"<!-- {marker} -->", 1)[1].split("```sql", 1)[1].split("```", 1)[0]
    return block.strip()


def test_the_documented_role_and_schema_give_a_database_the_engine_accepts():
    if not GUIDE.exists():
        pytest.skip("the setup guide is not part of this tree")
    role = f"kb_s3_guide_{os.getpid()}"
    statements = _sql_after("role-and-schema").replace("kb_engine", role).replace("change-me", PASSWORD)
    assert "CREATE SCHEMA kb AUTHORIZATION" in statements and statements.count("CREATE EXTENSION") == 3
    try:
        # No extension is installed beforehand: the recipe's own statements must do it.
        with scratch_database("guide", extensions=()) as url:
            try:
                with psycopg.connect(url, autocommit=True) as c:
                    c.execute(statements)
            except psycopg.errors.InsufficientPrivilege as exc:
                pytest.skip(f"the suite's role cannot run an administrator's statements: {exc}")
            config = EngineConfig(database=Database(
                url=Secret.value(make_conninfo(url, user=role, password=PASSWORD)),
                schema="kb", mode="integrated"))
            with Engine.open(config, policy=LEGACY_POLICY, env={}) as eng:
                assert eng.migrate()[0] == "0001_init"
                with eng.pool.connection() as conn:
                    assert conn.execute("SELECT current_user AS u").fetchone()["u"] == role
    finally:
        # After the database is gone: a role that still owns a schema cannot be dropped.
        # `drop_role` does not raise for a suite role that may not drop roles, so the skip
        # above leaves this test as a skip.
        drop_role(role)


def test_a_suite_role_that_may_not_create_roles_skips_the_recipe_test(monkeypatch):
    """A developer's default test role may create databases and not roles. The test above
    must then end as a skip that says why. Its cleanup once raised the same missing
    privilege from the `finally`, which replaced the skip with an error."""
    if not GUIDE.exists():
        pytest.skip("the setup guide is not part of this tree")
    limited = f"kb_s3_limited_{os.getpid()}"
    drop_role(limited)
    try:
        with psycopg.connect(fixtures.admin_url(), autocommit=True) as c:
            c.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD {} NOSUPERUSER CREATEDB "
                              "NOCREATEROLE").format(sql.Identifier(limited),
                                                     sql.Literal(PASSWORD)))
    except psycopg.errors.InsufficientPrivilege as exc:
        pytest.skip(f"the suite's role cannot create the limited role this test logs in as: {exc}")
    try:
        with monkeypatch.context() as m:
            # The helpers build every login from this one URL: the suite is now that role.
            m.setattr(fixtures, "TEST_DATABASE_URL",
                      make_conninfo(TEST_DATABASE_URL, user=limited, password=PASSWORD))
            with pytest.raises(pytest.skip.Exception) as e:
                test_the_documented_role_and_schema_give_a_database_the_engine_accepts()
        assert "cannot run an administrator's statements" in str(e.value)
    finally:
        drop_role(limited)


def test_the_guide_says_what_is_supported():
    if not GUIDE.exists():
        pytest.skip("the setup guide is not part of this tree")
    text = GUIDE.read_text(encoding="utf-8")
    for phrase in ("One engine per database", 'schema = "public"', "integrated", "managed"):
        assert phrase in text, phrase
