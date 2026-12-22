"""The optional parts of an install: what the packages declare, and what a missing one does.

The engine's clustering packages and everything that serves HTTP are extras (`graph` and
`server`). Three things are held here, none of which needs a database:

- the declarations: the engine requires none of those packages outright, the two extras
  hold exactly them with the bounds the range passes test, and every environment a
  checkout or CI builds still installs them;
- `kb_core.extras`: the one line a missing extra gives, and the stand-in a guarded import
  binds;
- the modules that use an optional package, in a process where that package cannot be
  imported: each still imports, what needs no extra keeps working, the feature raises the
  one line, and a command stops with it before it opens a database or enters a loop.

The same is asked of a real install without extras in `KB_SDK/tests/test_install.py`.
Here the packages are present and are hidden from one process, so the check runs
wherever this suite does.
"""
import importlib.metadata
import inspect
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from kb_core import extras

ROOT = Path(__file__).resolve().parents[2]
GRAPH = ("igraph", "leidenalg")
HTTP = ("fastapi", "starlette", "uvicorn")


def _pyproject(package: str) -> dict:
    return tomllib.loads((ROOT / package / "pyproject.toml").read_text(encoding="utf-8"))


# The distributions an extra brings whose import name is not their own.
IMPORT_NAMES = {"opentelemetry-api": "opentelemetry"}


def _name(requirement: str) -> str:
    return re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", requirement).group(0)


# ---- the declarations -------------------------------------------------------------------

def test_the_engine_requires_none_of_the_optional_packages():
    project = _pyproject("KB_Core")["project"]
    required = {_name(requirement) for requirement in project["dependencies"]}
    assert not required & {*GRAPH, *HTTP}, sorted(required & {*GRAPH, *HTTP})
    assert "opentelemetry-api" not in required
    # The three extras hold exactly those six, with the bounds the range passes test: the
    # lowest pass runs each declared lower bound, and the caps are the first majors no
    # pass has run.
    assert project["optional-dependencies"] == {
        "graph": ["igraph>=0.11,<2", "leidenalg>=0.12,<1"],
        "server": ["fastapi>=0.110,<1", "starlette>=0.36.3,<2",
                   "uvicorn[standard]>=0.29,<1"],
        "telemetry": ["opentelemetry-api>=1.45,<2"],
    }


def test_the_table_of_extras_names_what_the_engines_extras_bring():
    declared = _pyproject("KB_Core")["project"]["optional-dependencies"]
    assert set(extras.EXTRAS) == set(declared)
    for extra, requirements in declared.items():
        # Every package the engine's extra brings is in the table, by the name it is
        # imported as. The table may hold more: the `server` extra of `ego-os` adds the
        # MCP server to it.
        imported = {IMPORT_NAMES.get(_name(r), _name(r)) for r in requirements}
        assert imported <= set(extras.EXTRAS[extra]), extra
    assert set(extras.EXTRAS["graph"]) == set(GRAPH)
    assert set(HTTP) < set(extras.EXTRAS["server"])
    # The API's distribution is named opentelemetry-api and imported as the namespace
    # package opentelemetry.
    assert extras.EXTRAS["telemetry"] == ("opentelemetry",)


def test_a_checkout_installs_every_extra():
    """A `uv sync` of a package installs its dev group, and the suites exercise the
    optional parts, so the dev group of each package whose suite needs them names them.
    The engine names its own extras; the others ask the engine, or `ego-os`, for them."""
    for package, entry in (("KB_Core", "ego-os-core[graph,server,telemetry]"),
                           ("KB_MCP", "ego-os-core[graph,server,telemetry]"),
                           ("KB_SDK", "ego-os[graph,server,telemetry]")):
        dev = _pyproject(package)["dependency-groups"]["dev"]
        assert entry in dev, package
        # The telemetry tests record into the SDK's in-memory exporter and reader. Its
        # bounds are the API's, so the lowest pass tests the API's lower bound.
        assert "opentelemetry-sdk>=1.45,<2" in dev, package
    assert "dev" in _pyproject("KB_Core")["tool"]["uv"]["default-groups"]
    # And in this environment, which is such a checkout, they are installed.
    assert extras.missing("graph") == []
    assert extras.missing("server", *HTTP) == []
    assert extras.missing("telemetry") == []


def test_the_range_passes_install_the_declared_extras_by_name():
    """The lowest and highest passes of scripts/ci/python-compat.sh install from the
    pyproject, not from a lock. They name the package's extras on the install line: an
    extra reached only through the dev group is not the package's own requirement to the
    resolver, and the lowest pass would install its newest release, leaving the declared
    lower bounds of fastapi, starlette and leidenalg untested."""
    script = (ROOT / "scripts" / "ci" / "python-compat.sh").read_text(encoding="utf-8")
    assert '["project"]' in script and '.get("optional-dependencies", {})' in script
    assert 'target=".[$extras]"' in script
    assert ('uv pip install --python "$python" --resolution "$mode" -e "$target" '
            '"${groups[@]}"') in script
    assert "-e . " not in script and "--all-extras" not in script


# ---- kb_core.extras ---------------------------------------------------------------------

def _installed(monkeypatch, *held: str) -> None:
    """Make the installed distributions, as `kb_core.extras` asks for them, exactly
    `held`."""
    def distribution(name: str) -> object:
        if name not in held:
            raise importlib.metadata.PackageNotFoundError(name)
        return object()

    monkeypatch.setattr(importlib.metadata, "distribution", distribution)


@pytest.mark.parametrize("held, named", [
    (("ego-os", "ego-os-core"), "ego-os"),
    # The engine alone, as a dependency of a host's own or of the tenant agent: the
    # requirement is the engine's, since `ego-os` is not there to add an extra to.
    (("ego-os-core",), "ego-os-core"),
])
def test_the_message_is_one_line_that_names_the_requirement_and_no_install_command(
        monkeypatch, held, named):
    _installed(monkeypatch, *held)
    assert extras.distribution_to_name() == named
    for extra in extras.EXTRAS:
        line = extras.message(extra, "kb-consolidate")
        assert line.startswith(f"kb-consolidate needs the optional [{extra}] packages")
        assert f"Install {named} with that extra, written '{named}[{extra}]'," in line
        assert line.count(f"{named}[") == 1 and line.count("[") == 2
        assert "\n" not in line
        # None of the packages is on a package index, so no command that asks one for a
        # name is ever printed: the line names the requirement and the README section.
        assert "pip install" not in line and "uv add" not in line
        assert "never by name from a package index" in line and '"Installing"' in line


def test_the_message_names_the_distribution_this_environment_holds():
    """Not patched: the answer is read from the installed metadata. A checkout of the
    engine alone has no `ego-os`; the environment of `KB_SDK` has."""
    try:
        importlib.metadata.distribution("ego-os")
    except importlib.metadata.PackageNotFoundError:
        expected = "ego-os-core"
    else:
        expected = "ego-os"
    assert extras.distribution_to_name() == expected
    assert f"'{expected}[graph]'" in extras.message("graph", "kb-consolidate")


def test_missing_asks_only_for_modules_the_extra_brings():
    assert extras.missing("graph", "igraph") == []
    with pytest.raises(ValueError, match="'fastapi' is not a module of the \\[graph\\] extra"):
        extras.missing("graph", "fastapi")
    with pytest.raises(KeyError):
        extras.missing("no-such-extra")


def test_require_passes_when_the_modules_are_installed():
    extras.require("graph", "concept clustering")
    extras.require("server", "the push receiver", "fastapi", "starlette")
    extras.require_or_exit("server", "kb-dashboard-api", *HTTP)


def test_require_raises_the_one_line_when_a_module_is_absent(monkeypatch):
    monkeypatch.setitem(sys.modules, "leidenalg", None)
    assert extras.missing("graph") == ["leidenalg"]
    with pytest.raises(extras.MissingExtra) as raised:
        extras.require("graph", "concept clustering")
    assert str(raised.value) == extras.message("graph", "concept clustering")
    assert isinstance(raised.value, ImportError)
    with pytest.raises(SystemExit) as stopped:
        extras.require_or_exit("graph", "kb-consolidate")
    # A string code: the interpreter prints it on stderr and exits with status 1.
    assert stopped.value.code == extras.message("graph", "kb-consolidate")


def test_a_stand_in_is_bound_only_for_a_module_of_the_extra():
    absent = extras.stand_in("graph", "concept clustering",
                             ModuleNotFoundError("No module named 'igraph'", name="igraph"))
    assert (absent.extra, absent.feature) == ("graph", "concept clustering")
    # A submodule of one counts: the top-level name is what the extra brings.
    extras.stand_in("server", "the push receiver",
                    ModuleNotFoundError("halted", name="starlette.concurrency"))
    # Any other module that fails to import is that module's failure, raised as it came.
    other = ModuleNotFoundError("No module named 'orchard'", name="orchard")
    with pytest.raises(ModuleNotFoundError) as raised:
        extras.stand_in("graph", "concept clustering", other)
    assert raised.value is other
    with pytest.raises(ModuleNotFoundError):
        extras.stand_in("graph", "concept clustering", ModuleNotFoundError("no name"))


def test_a_stand_in_raises_when_used_and_reads_as_an_ordinary_value_otherwise():
    absent = extras.Absent("graph", "concept clustering")
    line = extras.message("graph", "concept clustering")
    for use in (lambda: absent.Graph, lambda: absent(), lambda: absent.find_partition(1)):
        with pytest.raises(extras.MissingExtra) as raised:
            use()
        assert str(raised.value) == line
    # What inspects a module's members asks for special names and must get the ordinary
    # answer, not the error: decorator unwrapping, doctest discovery, hasattr.
    assert getattr(absent, "__wrapped__", None) is None
    assert not hasattr(absent, "__name__") and not hasattr(absent, "__path__")
    assert inspect.unwrap(absent) is absent
    assert "graph" in repr(absent)


# ---- the modules, where the packages cannot be imported ---------------------------------

def _without(modules: tuple[str, ...], code: str) -> subprocess.CompletedProcess:
    """Run `code` in a new interpreter in which importing any of `modules` fails as it
    does where they are not installed. Isolated (`-I`): no variable and no working
    directory reaches it, and no database is named."""
    hidden = "import sys\n" + "".join(f"sys.modules[{name!r}] = None\n" for name in modules)
    return subprocess.run([sys.executable, "-I", "-c", hidden + code],
                          capture_output=True, text=True, timeout=120,
                          env={"PATH": "/usr/bin:/bin"})


def _passes(done: subprocess.CompletedProcess) -> None:
    assert (done.returncode, done.stdout) == (0, "ok\n"), done.stderr


def _stops_with(done: subprocess.CompletedProcess, extra: str, feature: str) -> None:
    """Status 1 and exactly the one line on stderr: no traceback, and nothing before it,
    so nothing was opened or started first."""
    assert done.returncode == 1, (done.stdout, done.stderr)
    assert done.stderr == extras.message(extra, feature) + "\n"
    assert done.stdout == ""


def test_the_clustering_modules_import_without_the_graph_packages():
    _passes(_without(GRAPH, """
import inspect
import kb_core.concepts, kb_core.lobes, kb_core.consolidate
import kb_core.consolidate_cli, kb_core.consolidate_daemon
from kb_core import extras
from kb_core.consolidate import env_flag
from kb_core.lobes import LOBE_SCHEMA, LOBE_SYSTEM_FILE

# Constants and helpers that need no extra are as they always were: the prompt check of
# `kb serve` and the policy check read these.
assert LOBE_SYSTEM_FILE.endswith(".md") and isinstance(LOBE_SCHEMA, dict)
assert kb_core.concepts.MEMORY == "memory" and env_flag("off", True) is False
assert inspect.getmembers(kb_core.concepts) and inspect.getmembers(kb_core.lobes)
assert extras.missing("graph") == ["igraph", "leidenalg"]

line = extras.message("graph", "concept clustering")
for use in (lambda: kb_core.concepts.igraph.Graph,
            lambda: kb_core.lobes.leidenalg.find_partition,
            lambda: kb_core.concepts.build_graph([], [])):
    try:
        use()
    except extras.MissingExtra as error:
        assert str(error) == line, str(error)
    else:
        raise AssertionError("the graph packages were used although they are absent")
print("ok")
"""))


@pytest.mark.parametrize("module, command", [
    ("kb_core.consolidate_daemon", "kb-mcp-consolidated"),
    ("kb_core.consolidate_cli", "kb-consolidate"),
])
def test_a_consolidate_command_stops_at_once_without_the_graph_packages(module, command):
    """The daemon's loop survives any failed pass, so with a lazy import alone it would
    fail every pass and keep running, deriving no concept and saying so only in its log.
    It stops before the loop, and before it opens a database: this process names none,
    and a start that went further would fail on that with another message."""
    _stops_with(_without(GRAPH, f"import sys, {module}\nsys.argv = [{command!r}]\n"
                                f"{module}.main()\n"), "graph", command)


def test_listing_the_stored_concepts_needs_no_graph_package():
    """`kb-consolidate --list` runs no pass: it reads the layer the last pass stored. So
    it is not stopped for the clustering packages, and goes on to open its database,
    which this process does not name. `tests/test_consolidate_cli.py` lists a stored
    layer that way against a database."""
    done = _without(GRAPH, "import sys, kb_core.consolidate_cli as cli\n"
                           "sys.argv = ['kb-consolidate', '--list']\ncli.main()\n")
    assert done.returncode != 0
    assert "needs the optional" not in done.stderr and "KB_DATABASE_URL" in done.stderr


def test_the_consolidate_commands_check_before_anything_else():
    """With the packages present the check passes and the command goes on to open its
    engine, which this process cannot: the failure that follows is the database's, not
    the extra's. So the check is the first thing that can stop the command, and only
    that."""
    done = _without((), "import kb_core.consolidate_daemon as d\nd.main()\n")
    assert done.returncode != 0
    assert "needs the optional" not in done.stderr and done.stderr.strip()


def test_the_receiver_module_keeps_signing_without_the_server_packages():
    _passes(_without(HTTP, """
import kb_core.ingest.receiver as receiver
import kb_core.ingest.daemon
from kb_core import extras

key = "".join(chr(97 + (7 * i) % 26) for i in range(40))    # invented, never a real key
headers = receiver.signed_headers(key, "/ingest/orders", b"{}", ts=1)
assert headers["X-KB-Signature"] == receiver.sign(key, "1", "POST", "/ingest/orders", b"{}")
assert receiver.require_secret(key) == key
try:
    receiver.require_secret("changeme")
except receiver.InsecureSecretError:
    pass
else:
    raise AssertionError("a placeholder secret was accepted")

for build in (lambda: receiver.build_receiver(None, secret=key),
              lambda: kb_core.ingest.daemon.build_app(None, secret=key)):
    try:
        build()
    except extras.MissingExtra as error:
        assert str(error) == extras.message("server", "the push receiver"), str(error)
    else:
        raise AssertionError("a receiver was built without FastAPI")
print("ok")
"""))


@pytest.mark.parametrize("module, factory, feature, command", [
    ("kb_core.gateway.app", "create_gateway(None, None)", "the agent gateway",
     "kb-agent-gateway"),
    ("dashboard.api.app", "create_app(None)", "the dashboard API", "kb-dashboard-api"),
])
def test_an_http_service_refuses_without_the_server_packages(module, factory, feature,
                                                             command):
    _passes(_without(HTTP, f"""
import inspect
import {module} as app
from kb_core import extras

assert inspect.getmembers(app)
try:
    app.{factory}
except extras.MissingExtra as error:
    assert str(error) == extras.message("server", {feature!r}), str(error)
else:
    raise AssertionError("an application was built without FastAPI")
print("ok")
"""))
    _stops_with(_without(HTTP, f"import {module} as app\napp.main()\n"), "server", command)
    # uvicorn alone missing stops the command too: it is what would serve the application.
    _stops_with(_without(("uvicorn",), f"import {module} as app\napp.main()\n"),
                "server", command)


def test_the_ingest_daemon_needs_the_server_packages_only_for_the_receiver(tmp_path):
    """With the receiver on, the daemon stops before it reads the receiver's key or opens
    a database. With it off the same process gets past that point without the packages:
    what stops it then is the database it was not given."""
    def run(enabled: str) -> subprocess.CompletedProcess:
        config = tmp_path / f"receiver-{enabled}.toml"
        config.write_text('[database]\nurl = { env = "ORCHARD_DATABASE_URL" }\n'
                          f'schema = "kb"\n\n[ingest.receiver]\nenabled = {enabled}\n',
                          encoding="utf-8")
        return _without(HTTP, "import os, kb_core.ingest.daemon as daemon\n"
                              f"os.environ['KB_CONFIG'] = {str(config)!r}\ndaemon.main()\n")

    _stops_with(run("true"), "server", "the push receiver ([ingest.receiver] enabled = true)")
    off = run("false")
    assert off.returncode != 0
    assert "needs the optional" not in off.stderr and "ORCHARD_DATABASE_URL" in off.stderr


def test_without_a_kb_toml_the_ingest_daemon_names_the_variable_that_switches_the_receiver():
    """An install configured by the environment alone never wrote `[ingest.receiver]`:
    there the receiver is on unless KB_INGEST_RECEIVER switches it off. So the line names
    that variable, as what switched the receiver on when it is set and as the default
    when it is not, and says what turns it off. With the variable at 0 the daemon gets
    past the check without the packages."""
    def run(setting: str) -> subprocess.CompletedProcess:
        return _without(HTTP, f"import os, kb_core.ingest.daemon as daemon\n{setting}\n"
                              "daemon.main()\n")

    _stops_with(run(""), "server",
                "the push receiver (on by default without a kb.toml; KB_INGEST_RECEIVER=0 "
                "switches it off)")
    _stops_with(run("os.environ['KB_INGEST_RECEIVER'] = 'yes'"), "server",
                "the push receiver (switched on by KB_INGEST_RECEIVER; KB_INGEST_RECEIVER=0 "
                "switches it off)")
    off = run("os.environ['KB_INGEST_RECEIVER'] = '0'")
    assert off.returncode != 0
    assert "needs the optional" not in off.stderr and "KB_DATABASE_URL" in off.stderr


def test_the_receiver_switch_is_read_from_where_the_setting_came(tmp_path):
    from kb_core.config import load_config
    from kb_core.ingest.daemon import receiver_switch

    by_file = ("[ingest.receiver] enabled = true",
               "[ingest.receiver] enabled = false in the config")
    by_variable = ("switched on by KB_INGEST_RECEIVER", "KB_INGEST_RECEIVER=0")
    config = tmp_path / "kb.toml"
    config.write_text('[database]\nurl = { env = "ORCHARD_DATABASE_URL" }\nschema = "kb"\n\n'
                      "[ingest.receiver]\nenabled = true\n", encoding="utf-8")

    assert receiver_switch(load_config(config, env={})) == by_file
    # A variable that is set outranks the file, so it is the one to change.
    assert receiver_switch(load_config(config, env={"KB_INGEST_RECEIVER": "1"})) == by_variable
    assert receiver_switch(load_config(env={"KB_INGEST_RECEIVER": ""})) == by_variable
    assert receiver_switch(load_config(env={})) == (
        "on by default without a kb.toml", "KB_INGEST_RECEIVER=0")
    # Set in code, for an engine a host builds: a setting of the config, like the file's.
    in_code = load_config(env={}, overrides={"ingest": {"receiver": {"enabled": True}}})
    assert in_code.provenance["ingest.receiver.enabled"] == "code"
    assert receiver_switch(in_code) == by_file
