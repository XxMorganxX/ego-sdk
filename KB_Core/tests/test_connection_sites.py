"""Shipped code opens a database connection in one module.

kb_core.db puts a connection on the engine's search path after the start-up check. A
connection opened anywhere else would skip both, and in a shared database an unqualified
table name on it could resolve to a host table."""
import ast

from tests.test_engine_single_construction import REPO, SHIPPED

DB = "KB_Core/src/kb_core/db.py"
ENGINE = "KB_Core/src/kb_core/engine.py"


def _calls(path):
    """The kind of each call in one file that opens a connection or a pool, or runs the
    migrations. Parsed, not searched as text, so a mention in a comment or a docstring is
    not a call."""
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == "connect" and isinstance(f.value, ast.Name) \
                and f.value.id == "psycopg":
            out.append("psycopg.connect")
        elif isinstance(f, ast.Attribute) and f.attr == "connect" \
                and isinstance(f.value, ast.Attribute) and f.value.attr == "AsyncConnection":
            out.append("AsyncConnection.connect")
        elif isinstance(f, ast.Name) and f.id in ("ConnectionPool", "open_pool", "migrate"):
            out.append(f.id)
    return out


def _sites():
    found = {}
    for root in SHIPPED:
        for path in sorted((REPO / root).rglob("*.py")):
            for kind in _calls(path):
                found.setdefault(kind, set()).add(path.relative_to(REPO).as_posix())
    return found


def test_no_shipped_module_connects_except_through_db():
    sites = _sites()
    assert sites.get("psycopg.connect") == {DB}
    assert sites.get("AsyncConnection.connect") == {DB}
    assert sites.get("ConnectionPool") == {DB}


def test_only_the_engine_opens_a_pool():
    assert _sites().get("open_pool") == {ENGINE}


def test_migrate_is_called_on_a_helper_connection_only():
    assert _sites().get("migrate") == {DB, "KB_Core/src/kb_core/backup.py",
                                       "KB_Core/src/kb_core/tenant_cli.py"}
    for rel in ("KB_Core/src/kb_core/backup.py", "KB_Core/src/kb_core/tenant_cli.py"):
        assert "psycopg.connect" not in _calls(REPO / rel)
