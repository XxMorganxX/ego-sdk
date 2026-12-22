"""`kb mcp --attach`: a client that speaks MCP on a process's standard streams, relayed to
a listener that is already running.

The listener is the real one (`python -m kb_mcp.server` over HTTP) on a database of the
tests' own, started with an environment built from nothing and a port the system chose.
The attach process is the real command. A session is opened both ways, straight to the
listener over HTTP and through the attach process, and what the two see is compared.

What is pinned: instructions, the tool list, results and errors pass through unchanged;
the attach process loads no database driver and needs no database URL; it says so and
exits 1 when nothing listens; it leaves, instead of hanging, when the listener goes away
while the client still holds its streams open, whether a call was waiting or not; and
nothing but protocol is ever written to its stdout.
"""
import json
import logging
import queue
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import anyio
import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

import kb_core.config
import kb_mcp.server
from ego_os import attach
from ego_os.cli import main
from tests.conftest import scratch_database
from tests.hosts import write_config
from tests.processes import Running, clean_env, free_port, running, stop, wait_for_port

ATTACH = [sys.executable, "-m", "ego_os", "mcp", "--attach"]

# The modules that would mean the attach process is not thin: the database driver, the
# engine's database code, and the MCP server itself.
_HEAVY = ("psycopg", "psycopg_pool", "kb_core.db", "kb_core.engine", "kb_mcp")

# Each response frames its prose with a boundary of its own; two answers to one question
# differ in nothing else.
_BOUNDARY = re.compile(r"untrusted-[0-9a-f]{8}")


# ---- the processes ----------------------------------------------------------------------

@contextmanager
def _listener(database: str, directory: Path) -> Iterator[tuple[str, Running]]:
    """The MCP server over HTTP on `database`, in a directory of its own; yields its URL
    and the running process. It has no inference server, so its search is keyword-only."""
    port = free_port()
    env = clean_env(directory / "home", KB_DATABASE_URL=database, KB_MCP_TRANSPORT="http",
                    KB_MCP_HOST="127.0.0.1", KB_MCP_PORT=str(port))
    with running([sys.executable, "-m", "kb_mcp.server"], env=env, cwd=directory) as run:
        wait_for_port(port, run)
        yield f"http://127.0.0.1:{port}/mcp", run


@pytest.fixture(scope="module")
def listener(tmp_path_factory) -> Iterator[str]:
    """One listener for the tests that only talk to it, on a database of its own."""
    with scratch_database("attach") as database:
        with _listener(database, tmp_path_factory.mktemp("listener")) as (url, _):
            yield url


class _Client:
    """The client's side of an attach process: JSON lines down its stdin, JSON lines back
    from its stdout. Every line it wrote to stdout is kept in `lines`, as written."""

    def __init__(self, proc: subprocess.Popen, stderr_path: Path) -> None:
        self.proc = proc
        self.lines: list[str] = []
        self._stderr_path = stderr_path
        self._inbox: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for raw in self.proc.stdout:
            line = raw.decode("utf-8")
            self.lines.append(line)
            self._inbox.put(line)
        self._inbox.put(None)

    def send(self, message: dict) -> None:
        self.proc.stdin.write(json.dumps(message).encode("utf-8") + b"\n")
        self.proc.stdin.flush()

    def receive(self, timeout: float = 60) -> dict:
        """The next line the process wrote to stdout, parsed."""
        try:
            line = self._inbox.get(timeout=timeout)
        except queue.Empty:
            raise AssertionError(f"no answer within {timeout:g}s\n{self.errors()}") from None
        assert line is not None, f"stdout closed before an answer came\n{self.errors()}"
        return json.loads(line)

    def start_session(self) -> dict:
        """The handshake a client opens with; returns the answer to `initialize`."""
        self.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26", "capabilities": {},
            "clientInfo": {"name": "attach-test", "version": "0"}}})
        answer = self.receive()
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return answer

    def errors(self) -> str:
        return self._stderr_path.read_text(encoding="utf-8", errors="replace")


@contextmanager
def _client(argv: list[str], *, env: dict[str, str], cwd: Path) -> Iterator[_Client]:
    """Start `argv` with pipes on its stdin and stdout, as an MCP client starts a server,
    in a session of its own; it is killed when the block ends, whatever happened."""
    cwd.mkdir(parents=True, exist_ok=True)
    stderr_path = cwd / "stderr"
    with open(stderr_path, "wb") as err:
        proc = subprocess.Popen(argv, env=env, cwd=cwd, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=err, start_new_session=True)
    try:
        yield _Client(proc, stderr_path)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=15)
        with suppress(BrokenPipeError):  # a message the process never read
            proc.stdin.close()
        proc.stdout.close()


def _same(result) -> str:
    """A tool result as text, with each response's own frame boundary made one."""
    return _BOUNDARY.sub("untrusted-ID", json.dumps(result.model_dump(mode="json"),
                                                    sort_keys=True))


# ---- the relay --------------------------------------------------------------------------

def test_attach_relays_instructions_tools_results_and_errors_unchanged(listener, tmp_path):
    """One session straight to the listener, one through the attach process. The server
    each of them sees is the same server: its instructions, its tools, what a call
    returns and how a call fails."""
    home = tmp_path / "home"
    server = StdioServerParameters(command=ATTACH[0], args=[*ATTACH[1:], "--url", listener],
                                   env=clean_env(home), cwd=str(home))

    async def both() -> dict:
        with anyio.fail_after(180):
            async with streamable_http_client(listener) as (read, write, _), \
                    ClientSession(read, write) as direct, \
                    stdio_client(server) as (relayed_read, relayed_write), \
                    ClientSession(relayed_read, relayed_write) as relayed:
                seen = {"started": (await direct.initialize(), await relayed.initialize())}
                seen["tools"] = ([t.model_dump() for t in (await direct.list_tools()).tools],
                                 [t.model_dump() for t in (await relayed.list_tools()).tools])
                seen["added"] = await relayed.call_tool("add_memory", {
                    "title": "Refund window",
                    "content": "Orchard Pay refunds are accepted for thirty days after a sale."})
                for name, tool, arguments in (
                        ("found", "search_memories", {"query": "refund window"}),
                        ("refused", "get_memory", {"id": "not-a-uuid"}),
                        ("unknown", "no_such_tool", {})):
                    seen[name] = (await direct.call_tool(tool, arguments),
                                  await relayed.call_tool(tool, arguments))
                return seen

    seen = anyio.run(both)

    direct, relayed = seen["started"]
    assert relayed.instructions == direct.instructions == kb_mcp.server.SERVER_INSTRUCTIONS
    assert relayed.serverInfo == direct.serverInfo
    assert relayed.capabilities == direct.capabilities
    assert relayed.protocolVersion == direct.protocolVersion

    direct, relayed = seen["tools"]
    assert relayed == direct
    assert "search_memories" in {tool["name"] for tool in relayed}

    assert not seen["added"].isError

    direct, relayed = seen["found"]
    assert not direct.isError and not relayed.isError
    assert _same(relayed) == _same(direct)
    rows = relayed.structuredContent["results"]
    assert [row["title"] for row in rows] == ["Refund window"]
    assert rows[0]["rank"] is not None

    # A call the listener refuses, and a tool it does not have.
    for name in ("refused", "unknown"):
        direct, relayed = seen[name]
        assert direct.isError and relayed.isError, name
        assert relayed.model_dump() == direct.model_dump(), name
    assert "no_such_tool" in seen["unknown"][1].content[0].text


def test_attach_loads_no_database_driver(listener, tmp_path):
    """The attach process holds a session with the listener without ever importing the
    database driver, the engine's database code or the server, and with no database URL
    anywhere in its environment. When the client closes stdin it exits 0."""
    home = tmp_path / "home"
    env = clean_env(home)
    assert not [name for name in env if "DATABASE" in name]
    driver = (
        "import sys\n"
        "from ego_os.cli import main\n"
        "try:\n"
        "    status = main(['mcp', '--attach', '--url', sys.argv[1]])\n"
        "finally:\n"
        f"    loaded = any(name in sys.modules for name in {_HEAVY!r})\n"
        "    print(f'DRIVER_LOADED={loaded}', file=sys.stderr)\n"
        "raise SystemExit(status)\n")

    with _client([sys.executable, "-c", driver, listener], env=env, cwd=home) as client:
        started = client.start_session()
        assert started["id"] == 1
        assert started["result"]["instructions"] == kb_mcp.server.SERVER_INSTRUCTIONS
        client.send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        listed = client.receive()
        assert listed["id"] == 2
        assert "search_memories" in {tool["name"] for tool in listed["result"]["tools"]}

        client.proc.stdin.close()
        assert client.proc.wait(timeout=30) == 0, client.errors()
        assert "DRIVER_LOADED=False" in client.errors()

    # The other way to the address, through the config: reading a kb.toml loads no
    # driver either.
    config = write_config(tmp_path / "host")
    config.write_text(config.read_text(encoding="utf-8")
                      + '\n[mcp]\nhost = "127.0.0.1"\nport = 3555\n', encoding="utf-8")
    script = ("import sys; from ego_os import attach; "
              "print(attach.resolve_url(None, sys.argv[1])); "
              f"print(any(name in sys.modules for name in {_HEAVY[:4]!r}))")
    done = subprocess.run([sys.executable, "-c", script, str(config)], env=env, cwd=home,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["http://127.0.0.1:3555/mcp", "False"]


def test_attach_fails_clearly_when_nothing_listens(tmp_path):
    """No listener at the address: one line on stderr that names the address and the
    command that starts one, exit status 1, and nothing on stdout, where a client would
    read it as protocol."""
    url = f"http://127.0.0.1:{free_port()}/mcp"
    home = tmp_path / "home"

    done = subprocess.run([*ATTACH, "--url", url], env=clean_env(home), cwd=home,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=10)

    assert done.returncode == 1
    assert done.stdout == ""
    assert f"kb mcp --attach: no MCP listener answers at {url}" in done.stderr
    assert "kb serve" in done.stderr


def test_a_credential_in_the_address_is_never_printed(tmp_path):
    """A URL may carry a credential before the host or in its query. The message names
    the address by scheme, host, port and path, and nothing else of it."""
    port = free_port()
    home = tmp_path / "home"

    done = subprocess.run(
        [*ATTACH, "--url", f"http://agent:not-a-real-key@127.0.0.1:{port}/mcp?key=not-a-real-key"],
        env=clean_env(home), cwd=home, stdin=subprocess.DEVNULL, capture_output=True,
        text=True, timeout=10)

    assert done.returncode == 1
    assert f"no MCP listener answers at http://127.0.0.1:{port}/mcp (" in done.stderr
    assert "not-a-real-key" not in done.stderr and "agent" not in done.stderr
    assert done.stdout == ""


@contextmanager
def _refusing_listener(status: int) -> Iterator[int]:
    """Something on a loopback port that answers every request with `status` and no
    body: what an attach process meets behind an address that wants a credential it was
    not given, or the wrong one. Yields the port."""
    import http.server

    class Refuse(http.server.BaseHTTPRequestHandler):
        def _answer(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST = do_DELETE = _answer

        def log_message(self, *args) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Refuse)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


@pytest.mark.parametrize("status", [401, 503])
def test_a_credential_is_not_printed_when_the_listener_refuses_either(tmp_path, status):
    """The HTTP client reports a refused request by quoting the address in a spelling of
    its own: the host in lower case, a space in the query as `%20`. Whatever reaches
    stderr, from this command or from the libraries' logs and their tracebacks, holds
    none of what the address carried before the host or after the path."""
    home = tmp_path / "home"
    with _refusing_listener(status) as port:
        url = (f"http://agent:not-a-real-key@LocalHost:{port}/mcp"
               "?key=not-a-real-key&desk=orchard pay")
        with _client([*ATTACH, "--url", url], env=clean_env(home), cwd=home) as client:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-03-26", "capabilities": {},
                "clientInfo": {"name": "attach-test", "version": "0"}}})
            # A second message, so that a failure of either kind of request is seen.
            client.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            time.sleep(3)
            client.proc.stdin.close()
            client.proc.wait(timeout=30)
            errors = client.errors()

    assert errors.strip(), "the refusal was never reported"
    for secret in ("not-a-real-key", "agent", "orchard", "pay", "key=", "desk="):
        assert secret not in errors, errors
    # What was said still names the address, in the form that is safe to print.
    assert f"localhost:{port}/mcp" in errors.lower()


def test_a_message_is_made_safe_however_the_address_is_spelled():
    """The three spellings the HTTP client gives an address that differ from the one
    typed, and one that is the address as typed, with a space in it."""
    typed = "http://agent:not-a-real-key@Example.COM:80/mcp?key=not-a-real-key&desk=orchard pay"
    spellings = (
        # Lower-case host, default port dropped, the space percent-encoded.
        "http://agent:not-a-real-key@example.com/mcp?key=not-a-real-key&desk=orchard%20pay",
        "http://agent:not-a-real-key@example.com:80/mcp?key=not-a-real-key&desk=orchard+pay",
        typed,
    )
    for spelling in spellings:
        said = attach._safe(f"Client error '401 Unauthorized' for url '{spelling}'\n"
                            "For more information check: https://example.com/status/401",
                            typed)
        for secret in ("not-a-real-key", "agent", "orchard", "pay", "key=", "desk="):
            assert secret not in said, said
        # The address is still named, and an address that is not the listener's is left
        # as it was.
        assert "://example.com" in said and "/mcp" in said
        assert said.endswith("https://example.com/status/401")
        assert "401 Unauthorized" in said

    # A password quoted outside any URL is taken out too.
    assert attach._safe("refused the password not-a-real-key", typed) == (
        "refused the password <hidden>")
    # An address with nothing to hide leaves a message alone.
    plain = "http://127.0.0.1:3000/mcp"
    assert attach._safe(f"no answer from {plain}", plain) == f"no answer from {plain}"


def test_a_short_credential_is_cut_with_its_address_and_left_alone_elsewhere():
    """A short password or query value is a common word or digit: replaced wherever it
    stands, it garbled the rest of a message (every `1` of the host and port, the word
    `mcp` in this command's own name). Inside an address it goes with the rest of what
    stands after the path or before the host; elsewhere it is left as it is."""
    url = "http://127.0.0.1:3100/mcp?v=1"
    said = attach._safe(f"Client error for url '{url}' line 41", url)
    assert said == "Client error for url 'http://127.0.0.1:3100/mcp' line 41"
    assert "v=1" not in said and attach._HIDDEN not in said

    url = "http://u:mcp@localhost:3100/mcp"
    formatter = attach._SafeFormatter(f"{attach._PROG}: %(name)s: %(message)s", url)
    record = logging.LogRecord("mcp.client.streamable_http", logging.WARNING, __file__, 1,
                               "Error posting to %s", (url,), None)
    line = formatter.format(record)
    assert line.startswith("kb mcp --attach: mcp.client.streamable_http: "), line
    assert line.endswith("Error posting to http://localhost:3100/mcp"), line
    assert "u:mcp@" not in line and attach._HIDDEN not in line


def test_attach_leaves_when_the_listener_goes_away(database, tmp_path):
    """The listener stops while the client still holds the attach process's stdin open.
    The next request cannot be delivered, and the process says so and exits 1 instead of
    waiting for the client to give up. Everything it wrote to stdout is still protocol."""
    with _listener(database, tmp_path / "listener") as (url, run):
        with _client([*ATTACH, "--url", url], env=clean_env(tmp_path / "home"),
                     cwd=tmp_path / "home") as client:
            assert client.start_session()["id"] == 1

            stop(run)
            # It may notice the loss and leave before this is written; either way it has to
            # exit 1 and say why.
            with suppress(BrokenPipeError):
                client.send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})

            assert client.proc.wait(timeout=20) == 1, client.errors()
            assert f"kb mcp --attach: lost the MCP listener at {url}" in client.errors()
            written = [line for line in client.lines if line.strip()]
            assert written
            for line in written:
                assert json.loads(line)["jsonrpc"] == "2.0"


# A listener of the test's own with one tool that never answers in time: what a long sync
# looks like to a client. It says on stdout when the call has reached it.
_SLOW_LISTENER = '''\
import sys

import anyio
from mcp.server.fastmcp import FastMCP

server = FastMCP("slow", host="127.0.0.1", port=int(sys.argv[1]))


@server.tool()
async def wait_a_long_time() -> str:
    """Answer after ten minutes."""
    print("CALLED", flush=True)
    await anyio.sleep(600)
    return "done"


server.run(transport="streamable-http")
'''


def test_attach_leaves_when_the_listener_dies_under_a_call(tmp_path):
    """The listener is killed while a tool call is waiting for its answer. No answer will
    ever come, so the attach process must not sit there with the client waiting on it: it
    reports the loss and exits 1."""
    port = free_port()
    script = tmp_path / "listener" / "slow_listener.py"
    script.parent.mkdir()
    script.write_text(_SLOW_LISTENER, encoding="utf-8")
    url = f"http://127.0.0.1:{port}/mcp"

    with running([sys.executable, str(script), str(port)],
                 env=clean_env(tmp_path / "listener" / "home"), cwd=script.parent) as run:
        wait_for_port(port, run)
        with _client([*ATTACH, "--url", url], env=clean_env(tmp_path / "home"),
                     cwd=tmp_path / "home") as client:
            assert client.start_session()["id"] == 1
            client.send({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                         "params": {"name": "wait_a_long_time", "arguments": {}}})
            end = time.monotonic() + 30
            while "CALLED" not in run.output():
                assert time.monotonic() < end, run.output() + run.errors()
                time.sleep(0.1)

            stop(run, signal.SIGKILL)

            assert client.proc.wait(timeout=30) == 1, client.errors()
            assert f"kb mcp --attach: lost the MCP listener at {url}" in client.errors()
            for line in client.lines:
                assert json.loads(line)["jsonrpc"] == "2.0"


# ---- the address and the first connection -----------------------------------------------

def test_the_first_connection_can_be_waited_for():
    """With no wait, a closed port is reported at once, with the reason. With a wait, a
    listener that comes up meanwhile is found."""
    port = free_port()
    url = f"http://127.0.0.1:{port}/mcp"

    assert isinstance(attach.wait_for_listener(url, 0), str)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    def listen_later() -> None:
        time.sleep(1)
        server.bind(("127.0.0.1", port))
        server.listen()

    later = threading.Thread(target=listen_later)
    later.start()
    try:
        started = time.monotonic()
        assert attach.wait_for_listener(url, 10) is None
        assert time.monotonic() - started < 9
    finally:
        later.join()
        server.close()


def test_a_url_without_a_port_is_tried_on_its_scheme_default(monkeypatch):
    """`http` means port 80 and `https` 443 when the URL names none."""
    tried = []

    def refuse(address, timeout=None):
        tried.append(address)
        raise ConnectionRefusedError(61, "Connection refused")

    monkeypatch.setattr(socket, "create_connection", refuse)

    assert attach.wait_for_listener("http://kb.example.com/mcp") == "Connection refused"
    assert attach.wait_for_listener("https://kb.example.com/mcp") == "Connection refused"
    assert attach.wait_for_listener("http://[::1]:3555/mcp") == "Connection refused"
    assert tried == [("kb.example.com", 80), ("kb.example.com", 443), ("::1", 3555)]


def test_the_address_comes_from_the_config_unless_one_is_given(tmp_path, monkeypatch):
    """Without a URL the address is the config's `[mcp]` host and port, a variable that
    is set outranking the file as everywhere. A URL that is given is used as written and
    no config is read at all."""
    def config(host: str) -> str:
        path = write_config(tmp_path / host.replace(":", "_"))
        path.write_text(path.read_text(encoding="utf-8")
                        + f'\n[mcp]\nhost = "{host}"\nport = 3555\n', encoding="utf-8")
        return str(path)

    assert attach.listener_url("127.0.0.1", 3000) == "http://127.0.0.1:3000/mcp"
    assert attach.resolve_url(None, config("localhost"), env={}) == "http://localhost:3555/mcp"
    assert attach.resolve_url(None, config("::1"), env={}) == "http://[::1]:3555/mcp"
    assert attach.resolve_url(None, config("localhost"),
                              env={"KB_MCP_PORT": "3999"}) == "http://localhost:3999/mcp"

    def unreadable(*args, **kwargs):
        raise AssertionError("a URL was given, so no config is read")

    monkeypatch.setattr(kb_core.config, "load_config", unreadable)
    monkeypatch.setattr(kb_core.config, "command_config_path", unreadable)
    assert attach.resolve_url("http://127.0.0.1:1/mcp", None) == "http://127.0.0.1:1/mcp"
    assert attach.resolve_url("http://127.0.0.1:1/mcp",
                              config("localhost")) == "http://127.0.0.1:1/mcp"

    for refused in ("ftp://example.com/mcp", "127.0.0.1:3000/mcp", "http:///mcp",
                    "http://example.com:port/mcp"):
        with pytest.raises(ValueError):
            attach.resolve_url(refused, None)


def test_a_config_that_cannot_be_read_is_a_usage_error(tmp_path, capsys):
    """Without a URL the config is the only source of the address, so a file that is not
    there stops the command as a usage error, before anything is connected."""
    with pytest.raises(SystemExit) as stopped:
        main(["mcp", "--attach", "--config", str(tmp_path / "missing.toml")])
    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert "kb mcp: error:" in captured.err and captured.out == ""


def test_attach_options_need_attach(capsys):
    """`--url` and `--wait` describe the relay. Given to the stdio server they are usage
    errors, reported before anything is read; so is a wait that is not a duration."""
    for argv in (["mcp", "--url", "http://127.0.0.1:1/mcp"],
                 ["mcp", "--wait", "5"],
                 ["mcp", "--attach", "--wait", "-1"],
                 ["mcp", "--attach", "--wait", "soon"],
                 ["mcp", "--attach", "--url", "ftp://example.com/mcp"]):
        with pytest.raises(SystemExit) as stopped:
            main(argv)
        assert stopped.value.code == 2, argv
        captured = capsys.readouterr()
        assert "kb mcp: error:" in captured.err and captured.out == "", argv


def test_the_relay_never_cuts_off_a_slow_tool_call():
    """The HTTP client the relay brings has no limit on how long an answer may take: a
    tool call that runs for ten minutes is still answered, as it is over stdio. The other
    limits are the library's own, and redirects are not followed."""
    client = attach.http_client()
    try:
        assert client.timeout.read is None
        assert client.timeout.connect == 30.0
        assert client.timeout.write == 30.0
        assert client.timeout.pool == 30.0
        assert client.follow_redirects is False
    finally:
        anyio.run(client.aclose)
