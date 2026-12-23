"""The default output of this package's entry points, held to goldens.

What is captured, how it is normalised and how a golden is recorded is in
`output_harness.py`; the scenarios and how each daemon is ended are in
`output_scenarios.py`. Each scenario is run three ways, and each way is a test of its
own, so a scenario that needs the database gets it clean every time.
"""
import dataclasses
import errno
import http.client
import socket
import sys
from pathlib import Path

import pytest

from tests import output_harness as H
from tests.conftest import TEST_DATABASE_URL
from tests.output_scenarios import MODULES, SCENARIOS, SURFACE_SCENARIOS

DRIVER = Path(__file__).with_name("output_scenarios.py")
GOLDENS = Path(__file__).with_name("output_goldens")


def _newest_migration() -> str:
    from kb_core import db

    return max(path.stem for path in Path(db.__file__).with_name("migrations").glob("*.sql"))


@pytest.fixture
def run(request, tmp_path):
    """`run(name, mode)`: one capture of a scenario, normalised. A scenario with
    `database` gets this suite's database, emptied by the `kb` fixture, and its seed."""
    def capture(name: str, mode: str) -> dict:
        scenario = SCENARIOS[name]
        if scenario.database:
            kb = request.getfixturevalue("kb")
        with H.reserved_port() as dead_port:
            context = H.Context(tmp=tmp_path, dead_port=dead_port,
                                dsn=TEST_DATABASE_URL if scenario.database else None)
            if scenario.database and scenario.seed is not None:
                scenario.seed(context, kb)
            got = H.capture(DRIVER, name, H.environment(scenario, context), tmp_path, mode)
        newest = _newest_migration()
        return {key: value if key == "exit" else H.normalise(value, scenario, context, newest)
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
    assert set(SURFACE_SCENARIOS) <= set(SCENARIOS)


@pytest.mark.parametrize("module", MODULES)
def test_a_module_kb_serve_starts_is_pinned_both_ways(module):
    """`kb serve` runs these with `python -m`, where the module is `__main__`; a console
    script imports them under their own name. Each has a scenario of both kinds."""
    starts = {scenario.starts for scenario in SCENARIOS.values() if scenario.module == module}
    assert starts >= {"module", "main"}, f"{module} is started only as {sorted(starts)}"


# ---- the harness: no server is handed a port chosen before it starts -------------------
#
# A port picked by binding port 0 and closing the socket is free for anyone to take
# before a server binds it. A server that loses that race stops at start: uvicorn logs
# "address already in use" (one of the third-party lines a capture drops) and exits 1,
# and the capture ends at the last line written before the bind. That is how this
# suite's receiver capture once failed on CI, ending at "scheduler up". The tests below
# hold the parts of the harness that close that race.

def test_no_server_scenario_is_handed_a_chosen_port(tmp_path):
    """Every server a scenario starts binds port 0, and the requests go to the port it
    bound: no scenario's environment carries a port chosen before the process started."""
    servers = {name for name, scenario in SCENARIOS.items() if H.starts_a_server(scenario)}
    assert servers == {"ingestd_receiver", "agent_gateway", "dashboard", "httpapi",
                       "httpapi_main"}
    assert H.chosen_ports(SCENARIOS, tmp_path) == []
    assert not hasattr(H, "free_port") and not hasattr(H, "port")
    assert "port" not in {field.name for field in dataclasses.fields(H.Context)}


def test_the_port_rule_sees_a_chosen_port(tmp_path):
    """The check above can fail: a server scenario given a fixed port, or none, is named."""
    fixed = H.Scenario(run=lambda: H.serve_until(None),
                       env=lambda c: {"KB_INGEST_PORT": "8030"})
    unnamed = H.Scenario(run=lambda: None, drop=H.UVICORN_LINES, env=lambda c: {})
    url = H.Scenario(run=lambda: None, env=lambda c: {"KB_X_URL": "http://127.0.0.1:8030"})
    assert H.chosen_ports({"fixed": fixed, "unnamed": unnamed, "url": url}, tmp_path) == [
        "fixed: KB_INGEST_PORT=8030", "unnamed: starts a server and names no port",
        "url: KB_X_URL=http://127.0.0.1:8030"]


def test_request_dials_the_port_the_server_bound(monkeypatch):
    """A real uvicorn server on port 0 under `serve_until`: the port recorded is the one
    its socket listens on, and the request arrives on it."""
    import uvicorn

    monkeypatch.setattr(uvicorn.Server, "__init__", uvicorn.Server.__init__)
    monkeypatch.setattr(H, "_bound", [])
    seen: dict = {}

    async def app(scope, receive, send):
        assert scope["type"] == "http"
        seen["arrived_on"] = scope["server"][1]
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    def client(server):
        seen["listening"] = server.servers[0].sockets[0].getsockname()[1]
        seen["status"] = H.request("GET", "/")[0]

    H.serve_until(client)
    uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, lifespan="off",
                                  log_config=None, access_log=False)).run()
    assert seen["status"] == 204, seen
    assert seen["listening"] != 0
    assert H._bound == [seen["listening"]] == [seen["arrived_on"]]


def test_request_refuses_without_a_server_and_dials_only_the_bound_port(monkeypatch):
    dialled = []

    class Connection:
        def __init__(self, host, port, timeout):
            dialled.append((host, port))
            raise ConnectionRefusedError

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", Connection)
    monkeypatch.setattr(H, "_bound", [])
    with pytest.raises(RuntimeError, match="no server has started under serve_until"):
        H.request("GET", "/")
    assert dialled == []
    H._bound.extend([40001, 40002])
    with pytest.raises(ConnectionRefusedError):
        H.request("GET", "/")
    assert dialled == [("127.0.0.1", 40002)]


def test_a_reserved_port_is_held_and_refuses_connections():
    """While held, the port cannot be bound, and a connection to it is refused at once,
    not left to time out; when the block ends it can be bound. On Linux, where CI runs,
    it cannot be bound with SO_REUSEADDR either (uvicorn and the standard library's HTTP
    server set it); macOS lets such a socket bind beside a connected one."""
    with H.reserved_port() as port:
        assert port != 0
        for reuse in (0, 1) if sys.platform.startswith("linux") else (0,):
            with socket.socket() as other, pytest.raises(OSError) as taken:
                other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, reuse)
                other.bind(("127.0.0.1", port))
            assert taken.value.errno == errno.EADDRINUSE
        with socket.socket() as caller, pytest.raises(ConnectionRefusedError):
            caller.settimeout(5)
            caller.connect(("127.0.0.1", port))
    with socket.socket() as after:
        after.bind(("127.0.0.1", port))


def test_a_run_that_stopped_early_fails_on_its_exit_status(tmp_path, monkeypatch):
    """The exit status is compared before the text: a server that never started is named
    by its status, not by the lines it never wrote."""
    monkeypatch.delenv(H.RECORD_SWITCH, raising=False)
    (tmp_path / "x.merged").write_text("started\nanswered\n")
    (tmp_path / "x.exit").write_text("0\n")
    with pytest.raises(AssertionError, match=r"^x: exit status 1, the golden says 0$"):
        H.compare(tmp_path, "x", H.Scenario(run=lambda: None),
                  {"merged": "started\n", "exit": 1})
