"""The default output of the `kb` command and of the `kb-mcp` server, held to goldens.

The harness is the engine package's (`KB_Core/tests/output_harness.py`); the scenarios
and how each server is ended are in `output_scenarios.py`. Each scenario is run three
ways, and each way is a test of its own, so a scenario that needs a database gets a new
one every time.
"""
import dataclasses
import json
from pathlib import Path

import pytest

from tests.output_scenarios import MODULES, SCENARIOS, SURFACE_SCENARIOS, H

DRIVER = Path(__file__).with_name("output_scenarios.py")
GOLDENS = Path(__file__).with_name("output_goldens")


def _newest_migration() -> str:
    from kb_core import db

    return max(path.stem for path in db.MIGRATIONS_DIR.glob("*.sql"))


@pytest.fixture
def raw(request, tmp_path):
    """`raw(name, mode)`: one capture of a scenario as it was written, and the context it
    ran in. A scenario with `database` gets a database of this test's own, and its seed."""
    def capture(name: str, mode: str) -> tuple:
        scenario = SCENARIOS[name]
        database = request.getfixturevalue("database") if scenario.database else None
        with H.reserved_port() as dead_port:
            context = H.Context(tmp=tmp_path, dead_port=dead_port, dsn=database)
            if scenario.seed is not None:
                scenario.seed(context, database)
            got = H.capture(DRIVER, name, H.environment(scenario, context), tmp_path, mode)
        return got, context
    return capture


@pytest.fixture
def run(raw):
    """`run(name, mode)`: one capture of a scenario, normalised."""
    def capture(name: str, mode: str) -> dict:
        got, context = raw(name, mode)
        newest = _newest_migration()
        return {key: value if key == "exit"
                else H.normalise(value, SCENARIOS[name], context, newest)
                for key, value in got.items()}
    return capture


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_each_stream_is_what_it_was(name, run):
    """stdout and stderr on a pipe each, and the exit status."""
    H.compare(GOLDENS, name, SCENARIOS[name], run(name, "pipes"))


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_the_two_streams_come_in_the_order_they_did(name, run):
    """Both streams on one pipe, unbuffered: the order in which the lines were written."""
    H.compare(GOLDENS, name, SCENARIOS[name], run(name, "merged"))


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_a_shared_log_file_holds_the_same_lines(name, run):
    """Both streams sent to one file, as a service manager that gives a daemon one log
    file does, with Python's own buffering: the same lines as the unbuffered run. Their
    order may differ (a buffered stdout lands late); none may change or be lost."""
    if H.recording():
        pytest.skip("recording: this capture is compared with the golden, never written")
    scenario = SCENARIOS[name]
    got = run(name, "file")
    exact = not scenario.argparse or H.recorded_with(GOLDENS) == H.this_python()
    golden = (GOLDENS / f"{name}.merged").read_text()
    assert got["exit"] == int((GOLDENS / f"{name}.exit").read_text())
    if exact:
        assert sorted(got["merged"].splitlines()) == sorted(golden.splitlines())
    else:
        assert bool(got["merged"]) == bool(golden)


def test_every_scenario_has_its_goldens_and_every_golden_its_scenario():
    assert H.golden_files(GOLDENS) == H.expected_files(SCENARIOS)


def test_the_goldens_that_follow_the_public_surface_are_scenarios():
    assert SURFACE_SCENARIOS == ("kb_help",)
    assert set(SURFACE_SCENARIOS) <= set(SCENARIOS)


@pytest.mark.parametrize("module", MODULES)
def test_a_module_kb_serve_starts_is_pinned_both_ways(module):
    """`kb serve` runs the MCP server with `python -m`, where the module is `__main__`;
    the `kb-mcp` script imports it under its own name. It has a scenario of both kinds."""
    starts = {scenario.starts for scenario in SCENARIOS.values() if scenario.module == module}
    assert starts >= {"module", "main"}, f"{module} is started only as {sorted(starts)}"


def test_every_module_kb_serve_starts_is_one_the_goldens_pin():
    """The two scenario files between them name exactly the modules `kb serve` can start,
    the optional `http` service included, so a service added to the command without a
    pinned default output fails here. The engine's list is read from its file: this
    package's tests cannot import the engine's `tests` package."""
    import ast

    import ego_os.serve

    source = (Path(__file__).resolve().parents[2] / "KB_Core" / "tests"
              / "output_scenarios.py").read_text(encoding="utf-8")
    (engine,) = [ast.literal_eval(node.value) for node in ast.parse(source).body
                 if isinstance(node, ast.Assign)
                 and [target.id for target in node.targets
                      if isinstance(target, ast.Name)] == ["MODULES"]]
    assert not set(engine) & set(MODULES)
    assert {*engine, *MODULES} == set(ego_os.serve.MODULES.values())
    assert set(ego_os.serve.MODULES) == {*ego_os.serve.SERVICES,
                                         *ego_os.serve.OPTIONAL_SERVICES}


def test_no_server_scenario_is_handed_a_chosen_port(tmp_path):
    """Both HTTP servers bind port 0 and the requests go to the port each bound: a port
    chosen before the process starts can be taken first, and the server would stop at
    start with none of its lines (see "Ports" in the harness's docstring)."""
    servers = {name for name, scenario in SCENARIOS.items() if H.starts_a_server(scenario)}
    assert servers == {"mcp_http", "mcp_http_auth"}
    assert H.chosen_ports(SCENARIOS, tmp_path) == []
    assert "port" not in {field.name for field in dataclasses.fields(H.Context)}


def test_the_stdio_server_writes_only_the_protocol_to_stdout(raw):
    """Over stdio the standard output is the protocol: every line of it is a JSON-RPC
    message, with a retired routing variable set whose warning the engine writes while
    the server starts. The warning is on stderr."""
    got, _context = raw("mcp_stdio", "pipes")
    lines = got["stdout"].splitlines()
    assert len(lines) == 2, got
    for line in lines:
        assert json.loads(line)["jsonrpc"] == "2.0"
    assert "KB_INFERENCE_PROVIDER is set but no longer read" in got["stderr"]
