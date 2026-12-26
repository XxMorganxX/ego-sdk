"""Shipped code opens a database connection in one module.

kb_core.db puts a connection on the engine's search path after the start-up check. A
connection opened anywhere else would skip both, and in a shared database an unqualified
table name on it could resolve to a host table.

The second half holds `[database] migrate = "manual"` to every command: an entry point
applies the pending migrations only through `kb_core.engine.migrate_at_start`, which reads
the setting, and every installed command is listed here with what it does about
migrations, so a new one cannot ship without an answer."""
import ast
import tomllib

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


# ---- who may apply the migrations ----------------------------------------------------------

SERVE = "KB_SDK/src/ego_os/serve.py"
# Run by hand and not installed as commands, but shipped beside the engine and pointed at
# a real database: held to the same rule as the entry points.
SCRIPTS = ("KB_Core/scripts",)


def _engine_migrate_calls(path):
    """The name of each function in one file that holds a call of the form
    `<something>.migrate(...)`: the engine's own method, which applies the pending
    migrations whatever `[database] migrate` says."""
    out = []
    for function in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for node in ast.walk(function):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr == "migrate":
                out.append(function.name)
    return out


def test_no_entry_point_migrates_except_through_the_setting():
    """`engine.migrate()` is called in two places: `migrate_at_start`, which every entry
    point calls and which honours `[database] migrate`, and `apply_migrations`, which is
    what `kb migrate` runs. A daemon or a command that called it directly would apply
    migrations under `manual`.

    The engine's own scripts are searched too (`SCRIPTS`): one of them applied the
    migrations directly, whatever the setting said.

    `KB_SDK/examples` is outside the trees searched, on purpose: an application that
    embeds the engine calls `engine.migrate()` itself, and that is its own decision."""
    found = {}
    for root in (*SHIPPED, *SCRIPTS):
        assert (REPO / root).is_dir(), root
        for path in sorted((REPO / root).rglob("*.py")):
            functions = _engine_migrate_calls(path)
            if functions:
                found[path.relative_to(REPO).as_posix()] = sorted(set(functions))
    assert found == {ENGINE: ["migrate_at_start"], SERVE: ["apply_migrations"]}


# What each installed command does about migrations under `[database] migrate = "manual"`
# (docs/operations.md, "Migrations", has the same table). A command of the `kb` program is
# listed by its subcommand. `kb mcp --attach` is a mode of `kb mcp` that opens no database.
MIGRATES_OR_REFUSES = {      # applies them under `auto`; under `manual` refuses a stale schema
    "kb sync", "kb import", "kb-mcp-sync", "kb serve", "kb mcp", "kb-mcp", "kb-mcp-ingestd",
    "kb-mcp-reanalyzed", "kb-mcp-entity-resolved", "kb-mcp-consolidated", "kb-consolidate",
    "kb-denoise-instances", "kb-entity-hygiene", "kb-dashboard-api"}
REFUSES_WITHOUT_MIGRATING = {    # never applies one; under `manual` refuses a stale schema
    "kb-embed-backfill", "kb-prune-instances", "kb-reset-entities", "kb-turns-rebuild",
    "kb usage", "kb export"}     # `kb export` refuses one under `auto` too
REPORTS = {"kb-healthcheck",     # under `manual` names what is missing as a problem
           "kb doctor"}          # a failed check under either setting
OPERATOR = {"kb migrate", "kb-tenant", "kb-backup"}    # works whatever the setting says
NO_DATABASE = {                  # never opens the owner's database
    "kb init", "kb config", "kb-run", "kb-policy", "kb-library", "kb-check-publishable",
    "kb-publish", "kb-import-pr", "kb-agent", "kb-agent-gateway"}
# The one of those that opens a database at all: a tenant's, through `TenantPools`, which
# migrates it whatever the owner's `kb.toml` says. It refuses every request for the owner.
TENANTS_ONLY = {"kb-agent-gateway"}
CLASSES = (MIGRATES_OR_REFUSES, REFUSES_WITHOUT_MIGRATING, REPORTS, OPERATOR, NO_DATABASE)

PACKAGES = ("KB_Core", "KB_Connectors", "KB_Retrieval", "KB_MCP", "KB_SDK", "KB_Agent")
# Where a console script's module lives, by the first part of its import path.
_ROOTS = {"kb_core": "KB_Core/src", "dashboard": "KB_Core", "kb_mcp": "KB_MCP/src",
          "ego_os": "KB_SDK/src", "kb_agent": "KB_Agent/src"}
# The names through which a module takes part in the migrate setting.
_AT_START = {"start_schema", "migrate_at_start", "TenantPools"}
_CHECK = {"require_migrated"}


def _console_scripts():
    """`{command: "module:function"}` for every console script the six packages install."""
    scripts = {}
    for package in PACKAGES:
        project = tomllib.loads((REPO / package / "pyproject.toml").read_text(encoding="utf-8"))
        for name, target in project["project"].get("scripts", {}).items():
            assert name not in scripts, name
            scripts[name] = target
    return scripts


def _kb_subcommands():
    """The subcommands of `kb`, read from the calls that declare them in `ego_os.cli`
    (`commands.add_parser("sync", ...)`): this package's tests cannot import that one."""
    tree = ast.parse((REPO / "KB_SDK/src/ego_os/cli.py").read_text(encoding="utf-8"))
    return {f"kb {node.args[0].value}" for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_parser" and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "commands"}


def _names(target):
    """Every bare name and attribute name used in the module a console script runs."""
    module = target.split(":")[0].split(".")
    path = REPO / _ROOTS[module[0]] / "/".join(module)
    path = path.with_suffix(".py") if path.with_suffix(".py").is_file() else path / "__init__.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return ({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)})


def test_every_installed_command_is_classified_once():
    """A new console script or `kb` subcommand fails here until it is given a class, and
    so until somebody has decided what it does on a schema that lacks a migration."""
    scripts = _console_scripts()
    subcommands = _kb_subcommands()
    assert {"kb sync", "kb serve", "kb mcp", "kb migrate", "kb config"} <= subcommands
    # `kb` itself is its subcommands.
    commands = (set(scripts) - {"kb"}) | subcommands
    classified = [name for group in CLASSES for name in group]
    assert len(classified) == len(set(classified)), sorted(
        name for name in set(classified) if classified.count(name) > 1)
    assert set(classified) == commands, (sorted(commands - set(classified)),
                                         sorted(set(classified) - commands))


def test_each_command_does_what_its_class_says():
    """Read from the module each console script runs: one that migrates at start goes
    through the setting, one that only checks never migrates, the health check reads what
    is pending, and the operator's commands and the ones that open no database take no
    part in the setting at all."""
    scripts = _console_scripts()
    for name, target in sorted(scripts.items()):
        if name == "kb":
            continue
        names = _names(target)
        if name in MIGRATES_OR_REFUSES:
            assert names & _AT_START, name
        elif name in REFUSES_WITHOUT_MIGRATING:
            assert _CHECK <= names and not names & _AT_START, name
        elif name in REPORTS:
            assert "pending_migrations" in names and not names & (_AT_START | _CHECK), name
        elif name in TENANTS_ONLY:
            assert "TenantPools" in names, name
            assert not names & (_CHECK | {"open_owner_engine", "Engine", "load_config",
                                          "start_schema", "migrate_at_start"}), name
        else:
            assert name in OPERATOR | NO_DATABASE, name
            assert not names & (_AT_START | _CHECK | {"pending_migrations"}), name
            if name in NO_DATABASE:
                assert not names & {"Engine", "open_pool", "connect", "migrate",
                                    "migrate_pool", "open_owner_engine"}, name
