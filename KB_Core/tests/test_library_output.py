"""Library code logs and never prints, and every shipped command sets its logging up.

The engine's packages are walked as source (no module is imported): the engine and the
dashboard API here, and the retrieval, connector, MCP and `kb` packages beside them.
Three things are held.

**What writes to a stream is classified.** A call to `print`, `print` passed as a value,
`sys.stdout.write` / `sys.stderr.write` (also through a name bound to the stream:
`from sys import stderr`, or `err = sys.stderr`), `os.write(1 or 2, ...)` and
`traceback.print_*` are a command's own
answer to the person who ran it (a listing, a result, a usage or refusal line), or they
are a mistake: anything the engine has to say while it works is a log record
(`kb_core.logs`). `CLI_OUTPUT` lists every function that writes, with HOW MANY such calls
it holds, and the tree must equal it. So a `print` in a function that has none fails, and
so does one more in a function that is listed, until somebody decides which of the two
it is: convert it to a logger call, or raise the count here. `kb_core/publish/` is
allowed whole: those are release commands, and everything they write is their answer.

**Loggers are named after their module.** `logging.getLogger(__name__)`, or the module's
dotted path written out. A module with an `if __name__ == "__main__":` block must write
it out: started with `python -m`, as `kb serve` starts the daemons, its `__name__` is
`"__main__"`, and a logger of that name is outside every root a host or a command
routes. Nothing but `kb_core/logs.py` and the two commands in `OWN_LOGGING` adds a
handler or calls `logging.basicConfig`, and no module calls the module-level
`logging.info`, `logging.warning` and the rest of them: those log to the root logger, and
install a handler on it when it has none.

**Every command calls `kb_core.logs.configure_entry_point()` in its `main()`.** The
console scripts of the three packages that have them, and the modules run with `-m`.
`EXEMPT` names the ones that do not, and why.
"""
from __future__ import annotations

import ast
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# (the directory modules are imported from, the directory walked beneath it)
TREES = (
    ("KB_Core/src", "KB_Core/src/kb_core"),
    ("KB_Core", "KB_Core/dashboard"),
    ("KB_Retrieval/src", "KB_Retrieval/src"),
    ("KB_Connectors/src", "KB_Connectors/src"),
    ("KB_MCP/src", "KB_MCP/src"),
    ("KB_SDK/src", "KB_SDK/src"),
)
# The module-level functions of `logging` that log to the root logger.
ROOT_LOGGER_CALLS = {f"logging.{level}" for level in
                     ("debug", "info", "warning", "warn", "error", "exception", "critical",
                      "fatal", "log")}
ALLOWED_WHOLE = "KB_Core/src/kb_core/publish/"
LOGS = "KB_Core/src/kb_core/logs.py"

# Commands that give the root logger a handler of their own, by (file, function): the
# agent gateway (its lines carry a time, a name and a level) and `kb mcp --attach`.
OWN_LOGGING = {
    ("KB_Core/src/kb_core/gateway/app.py", "main"),
    ("KB_SDK/src/ego_os/attach.py", "run"),
}

# Commands that do not call `configure_entry_point`, as `module:function`.
EXEMPT = {
    # The release commands: nothing of the engine runs in them.
    "kb_core.publish.check:main": "a release command",
    "kb_core.publish.cli:main": "a release command",
    "kb_core.publish.import_pr:main": "a release command",
    # Served as one file to a device that has no engine installed: standard library
    # only, and no import of this package.
    "kb_core.library_client:main": "runs with no engine installed",
}

# A module run with `-m` whose `main` is another module's.
MAIN_OF = {
    "kb_core.config.__main__": "kb_core.config.cli:main",
    "ego_os.__main__": "ego_os.cli:main",
}

PYPROJECTS = ("KB_Core/pyproject.toml", "KB_MCP/pyproject.toml", "KB_SDK/pyproject.toml")

# Every function that writes to a stream itself, and how many calls that do so it holds.
# "<module>" is code outside any function.
CLI_OUTPUT: dict[tuple[str, str], int] = {
    ("KB_Core/dashboard/api/app.py", "_db_viewer_password"): 1,
    ("KB_Core/dashboard/api/app.py", "main"): 6,
    ("KB_Core/dashboard/api/app.py", "main.refuse_the_owner"): 1,
    ("KB_Core/src/kb_core/backup.py", "main"): 6,
    # The fifth is the one-line refusal of `[telemetry] enabled = true` without its extra.
    ("KB_Core/src/kb_core/cli.py", "main"): 5,
    ("KB_Core/src/kb_core/config/cli.py", "_without_policy_line"): 1,
    ("KB_Core/src/kb_core/config/cli.py", "main"): 6,
    ("KB_Core/src/kb_core/consolidate_cli.py", "_print_lobe_preview"): 3,
    ("KB_Core/src/kb_core/consolidate_cli.py", "_print_lobe_summary"): 2,
    ("KB_Core/src/kb_core/consolidate_cli.py", "main"): 6,
    ("KB_Core/src/kb_core/denoise_instances.py", "main"): 4,
    ("KB_Core/src/kb_core/embed_backfill.py", "_stale_under_manual"): 1,
    ("KB_Core/src/kb_core/embed_backfill.py", "main"): 8,
    ("KB_Core/src/kb_core/engine.py", "require_llm_passes"): 1,
    ("KB_Core/src/kb_core/engine.py", "start_schema"): 1,
    ("KB_Core/src/kb_core/entity_hygiene.py", "main"): 9,
    ("KB_Core/src/kb_core/healthcheck.py", "main"): 5,
    ("KB_Core/src/kb_core/ingest/daemon.py", "main"): 1,
    ("KB_Core/src/kb_core/library_client.py", "main"): 10,
    ("KB_Core/src/kb_core/library_client.py", "print_stage"): 4,
    ("KB_Core/src/kb_core/logs.py", "_LegacyHandler.emit"): 1,
    ("KB_Core/src/kb_core/policy.py", "main"): 6,
    ("KB_Core/src/kb_core/prune_instances.py", "main"): 7,
    ("KB_Core/src/kb_core/reset_entities.py", "main"): 12,
    ("KB_Core/src/kb_core/run_stack.py", "Supervisor._pump"): 4,
    ("KB_Core/src/kb_core/run_stack.py", "Supervisor.run"): 2,
    ("KB_Core/src/kb_core/run_stack.py", "main_with"): 4,
    ("KB_Core/src/kb_core/tenant_cli.py", "_drop_quietly"): 1,
    ("KB_Core/src/kb_core/tenant_cli.py", "_set_enabled"): 2,
    ("KB_Core/src/kb_core/tenant_cli.py", "cmd_create"): 15,
    ("KB_Core/src/kb_core/tenant_cli.py", "cmd_create_db"): 5,
    ("KB_Core/src/kb_core/tenant_cli.py", "cmd_delete"): 5,
    ("KB_Core/src/kb_core/tenant_cli.py", "cmd_list"): 1,
    ("KB_Core/src/kb_core/tenant_cli.py", "cmd_rotate"): 2,
    ("KB_Core/src/kb_core/tenant_cli.py", "cmd_rotate_db_password"): 3,
    ("KB_Core/src/kb_core/tenant_cli.py", "main"): 1,
    ("KB_Core/src/kb_core/tenants.py", "main"): 5,
    ("KB_Core/src/kb_core/turns_rebuild.py", "main"): 2,
    ("KB_MCP/src/kb_mcp/server.py", "main"): 1,
    ("KB_SDK/src/ego_os/attach.py", "_leave"): 1,
    ("KB_SDK/src/ego_os/attach.py", "run"): 1,
    ("KB_SDK/src/ego_os/cli.py", "_Version.__call__"): 1,
    ("KB_SDK/src/ego_os/cli.py", "_export"): 5,
    ("KB_SDK/src/ego_os/cli.py", "_import"): 7,
    ("KB_SDK/src/ego_os/cli.py", "_lacks_server"): 1,
    ("KB_SDK/src/ego_os/cli.py", "_migrate"): 4,
    ("KB_SDK/src/ego_os/cli.py", "_sync"): 1,
    ("KB_SDK/src/ego_os/cli.py", "_usage"): 8,
    ("KB_SDK/src/ego_os/doctor.py", "main"): 2,
    ("KB_SDK/src/ego_os/init.py", "_run"): 2,
    ("KB_SDK/src/ego_os/init.py", "_update"): 3,
    ("KB_SDK/src/ego_os/init.py", "run"): 2,
    ("KB_SDK/src/ego_os/serve.py", "_say"): 1,
    ("KB_SDK/src/ego_os/serve.py", "main"): 5,
}


# ---- the walk ----------------------------------------------------------------------------

def module_name(base: str, path: str) -> str:
    parts = Path(path).relative_to(base).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _dotted(node: ast.AST) -> str:
    return ast.unparse(node) if isinstance(node, (ast.Attribute, ast.Name)) else ""


def _is_main_block(node: ast.AST) -> bool:
    return (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and ast.unparse(node.test) in ("__name__ == '__main__'", '__name__ == "__main__"'))


def examine(path: str, source: str, module: str) -> tuple[Counter, list[str]]:
    """What one module writes to a stream itself, as {(path, function): calls}, and what
    is wrong with its logging, as sentences."""
    tree = ast.parse(source)
    writes: Counter = Counter()
    faults: list[str] = []
    has_main_block = any(_is_main_block(node) for node in tree.body)
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    # Names bound to a standard stream, by `from sys import stderr [as err]`.
    streams = {alias.asname or alias.name for node in ast.walk(tree)
               if isinstance(node, ast.ImportFrom) and node.module == "sys"
               for alias in node.names if alias.name in ("stdout", "stderr")}

    def visit(node: ast.AST, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            inside = function
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                inside = child.name if function == "<module>" else f"{function}.{child.name}"
            if path != LOGS and isinstance(child, (ast.Assign, ast.AnnAssign)) \
                    and child.value is not None and _dotted(child.value) in ("sys.stdout", "sys.stderr", *streams):
                writes[(path, function)] += 1          # a name bound to a stream
            if isinstance(child, ast.Call):
                name = _dotted(child.func)
                if (name in ("print", "sys.stdout.write", "sys.stderr.write")
                        or name.startswith("traceback.print_")
                        or (name.endswith(".write") and name.removesuffix(".write") in streams)
                        or (name == "os.write" and child.args
                            and ast.unparse(child.args[0]) in ("1", "2"))):
                    writes[(path, function)] += 1
                elif name in ROOT_LOGGER_CALLS:
                    faults.append(f"{path}: {function} calls {name}, which logs to the root "
                                  "logger; use a logger named after the module")
                elif name == "logging.basicConfig" or name.endswith(".addHandler"):
                    if path != LOGS and (path, function) not in OWN_LOGGING:
                        faults.append(f"{path}: {function} calls {name}; only kb_core/logs.py "
                                      "and the commands in OWN_LOGGING set up handlers")
                elif name == "logging.getLogger" and path != LOGS:
                    argument = ast.unparse(child.args[0]) if child.args else ""
                    literal = repr(module)
                    if has_main_block and argument not in (literal, f'"{module}"'):
                        faults.append(
                            f"{path}: {function} names its logger {argument or '(the root)'}; "
                            f"this module has a __main__ block, so it must be \"{module}\" "
                            "written out")
                    elif argument not in ("__name__", literal, f'"{module}"'):
                        faults.append(
                            f"{path}: {function} names its logger {argument or '(the root)'}; "
                            f"it must be __name__ or \"{module}\"")
            elif (isinstance(child, ast.Name) and child.id == "print"
                    and id(child) not in called):
                writes[(path, function)] += 1          # print handed over as a value
            visit(child, inside)

    visit(tree, "<module>")
    return writes, faults


def sources() -> dict[str, tuple[str, str]]:
    """{path from the repository root: (source, module name)} of every module walked."""
    found = {}
    for base, top in TREES:
        for file in sorted((ROOT / top).rglob("*.py")):
            path = file.relative_to(ROOT).as_posix()
            if "__pycache__" in file.parts or path.startswith(ALLOWED_WHOLE):
                continue
            found[path] = (file.read_text(encoding="utf-8"), module_name(base, path))
    return found


def differences(modules: dict[str, tuple[str, str]], table: dict) -> list[str]:
    """Every way `modules` and `table` disagree, and every logging fault, as sentences."""
    writes: Counter = Counter()
    said: list[str] = []
    for path, (source, module) in modules.items():
        found, faults = examine(path, source, module)
        writes.update(found)
        said.extend(faults)
    for key in sorted(set(writes) | set(table)):
        path, function = key
        have, listed = writes.get(key, 0), table.get(key, 0)
        if have == listed:
            continue
        if not listed:
            said.append(f"{path}: {function} writes to a stream itself ({have} call(s)) and "
                        "is not in CLI_OUTPUT. Library code logs; a command's own answer "
                        "is listed there")
        elif not have:
            said.append(f"{path}: {function} is in CLI_OUTPUT with {listed} call(s) and "
                        "holds none: remove the entry")
        else:
            said.append(f"{path}: {function} holds {have} call(s) that write to a stream "
                        f"and CLI_OUTPUT says {listed}")
    return said


# ---- the tests ---------------------------------------------------------------------------

def test_every_write_to_a_stream_is_a_classified_command_answer_and_loggers_are_named():
    assert differences(sources(), CLI_OUTPUT) == []


def test_the_walk_sees_what_it_is_for():
    """The walk fails for what it must fail for, on modules made up here."""
    def said(source: str, table: dict, path: str = "KB_Core/src/kb_core/made_up.py") -> list:
        return differences({path: (source, "kb_core.made_up")}, table)

    key = ("KB_Core/src/kb_core/made_up.py", "report")
    command = "def report():\n    print('one')\n"
    assert said(command, {key: 1}) == []
    # A print where there was none: named by its file.
    [new] = said("def sync():\n    print('x')\n", {})
    assert "KB_Core/src/kb_core/made_up.py: sync writes to a stream itself" in new
    [new] = said("print('x')\n", {})
    assert "made_up.py: <module> writes" in new
    # One more in a function that is listed: named by function and by both counts.
    [raised] = said(command + "    print('two')\n", {key: 1})
    assert "made_up.py: report holds 2 call(s)" in raised and "says 1" in raised
    # An entry nothing answers to.
    [gone] = said("def report():\n    return 1\n", {key: 1})
    assert "holds none" in gone
    # The other ways of writing, and a method.
    for line in ("sys.stderr.write('x')", "sys.stdout.write('x')", "traceback.print_exc()",
                 "run(log=print)"):
        [other] = said(f"class Worker:\n    def run(self):\n        {line}\n", {})
        assert "Worker.run writes to a stream itself (1 call(s))" in other, line
    # Logging: a handler, basicConfig, a logger not named after its module.
    assert said("import logging\nlog = logging.getLogger(__name__)\n", {}) == []
    assert said('import logging\nlog = logging.getLogger("kb_core.made_up")\n', {}) == []
    for line, fault in (('log = logging.getLogger("kb-made-up")', "it must be __name__"),
                        ("log = logging.getLogger()", "(the root)"),
                        ("logging.basicConfig(level=10)", "calls logging.basicConfig"),
                        ("logging.getLogger(__name__).addHandler(h)", "addHandler")):
        [wrong] = said(f"import logging\n{line}\n", {})
        assert fault in wrong, line
    # Run with -m, `__name__` is "__main__": the name must be written out.
    main_block = 'if __name__ == "__main__":\n    main()\n'
    [unnamed] = said(f"import logging\nlog = logging.getLogger(__name__)\n{main_block}", {})
    assert 'must be "kb_core.made_up" written out' in unnamed
    assert said(f'import logging\nlog = logging.getLogger("kb_core.made_up")\n{main_block}',
                {}) == []


def _calls_configure(function: ast.AST) -> bool:
    return any(isinstance(node, ast.Call)
               and _dotted(node.func).split(".")[-1] == "configure_entry_point"
               for node in ast.walk(function))


def _main_of(target: str, modules: dict[str, tuple[str, str]]) -> ast.AST | None:
    """The function a `module:function` target names, as source."""
    module, _, function = target.partition(":")
    for source, name in modules.values():
        if name == module:
            return next((node for node in ast.parse(source).body
                         if isinstance(node, ast.FunctionDef) and node.name == function), None)
    return None


def _with_the_release_commands() -> dict[str, tuple[str, str]]:
    """`sources()` and the release commands, which the walk above leaves out."""
    found = dict(sources())
    for file in sorted((ROOT / ALLOWED_WHOLE).rglob("*.py")):
        path = file.relative_to(ROOT).as_posix()
        if "__pycache__" not in file.parts:
            found[path] = (file.read_text(encoding="utf-8"), module_name("KB_Core/src", path))
    return found


def commands(modules: dict[str, tuple[str, str]]) -> dict[str, str]:
    """{what starts it: `module:function`} of every command: the console scripts of the
    packages that have them, and every module with a `__main__` block."""
    found = {}
    for pyproject in PYPROJECTS:
        project = tomllib.loads((ROOT / pyproject).read_text(encoding="utf-8"))["project"]
        found.update(project.get("scripts", {}))
    for source, module in modules.values():
        if any(_is_main_block(node) for node in ast.parse(source).body):
            started = module.removesuffix(".__main__")
            found[f"python -m {started}"] = MAIN_OF.get(module, f"{module}:main")
    return found


def test_every_command_sets_its_logging_up_in_main():
    modules = _with_the_release_commands()
    found = commands(modules)
    # The table is not empty by accident: the daemons `kb serve` starts are in it twice.
    assert found["kb-mcp-ingestd"] == found["python -m kb_core.ingest.daemon"]
    assert found["kb"] == found["python -m ego_os"] == "ego_os.cli:main"
    assert found["kb-mcp"] == "kb_mcp.server:main"
    missing = []
    for started, target in sorted(found.items()):
        function = _main_of(target, modules)
        assert function is not None, f"{started}: {target} was not found"
        if target in EXEMPT:
            assert not _calls_configure(function), (
                f"{target} is in EXEMPT ({EXEMPT[target]}) and calls configure_entry_point")
        elif not _calls_configure(function):
            missing.append(f"{started} ({target})")
    assert missing == [], (
        "these commands do not call kb_core.logs.configure_entry_point() in main(): "
        f"{missing}")
    assert set(EXEMPT) <= set(found.values())


def test_the_guard_sees_the_ways_around_print():
    """What the walk is for: each of these writes to a stream or to the root logger, and the
    walk says so."""
    cases = {
        "err = sys.stderr\n    err.write('x')": 1,
        "from sys import stderr\nstderr.write('x')": 1,
        "from sys import stdout as out\nout.write('x')": 1,
        "os.write(2, b'x')": 1,
        "os.write(fd, b'x')": 0,
    }
    for body, expected in cases.items():
        source = f"import os, sys\ndef f():\n    {body}\n".replace("\n    from", "\n    from")
        if body.startswith("from sys"):
            source = f"import os\n{body}\n"
        writes, faults = examine("x.py", source, "x")
        assert sum(writes.values()) == expected, (body, writes)
    for call in ("logging.warning('x')", "logging.info('x')", "logging.log(10, 'x')"):
        _, faults = examine("x.py", f"import logging\ndef f():\n    {call}\n", "x")
        assert faults and "root logger" in faults[0], call
    _, faults = examine("x.py", "import logging\nlogging.getLogger()\n", "x")
    assert faults
