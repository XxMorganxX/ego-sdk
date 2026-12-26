"""`kb doctor`: one line per part of an install, one failure per fault, and nothing written.

Every database here is a scratch one, every embedder the loopback fake, and every listener
one the test started on a free port. The command is called through `ego_os.cli.main`, the
way a shell calls it, except where a whole process is the point.
"""
import json
import os
import socket
import sys
import threading
import time
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from ego_os import doctor
from ego_os.cli import main
from kb_core.inference_probe import EMBED_PROBE_TEXT
from tests.conftest import EXTENSIONS, admin_url
from tests.fake_embeddings import fake_embeddings, remote_routing
from tests.hosts import migrate_as_an_older_engine
from tests.processes import clean_env, free_port, running, wait_for_port

KEY = "fake-endpoint-key-for-tests-0000"
NAMES = ["config", "database", "extensions", "migrations", "notes folder", "embedder",
         "MCP listener"]


class Lines(dict):
    """The report by check name: `lines["database"]` is (status, detail)."""

    def failed(self) -> list:
        return [name for name, (status, _) in self.items() if status == "failed"]


def parse(output: str) -> Lines:
    """The report, held to its shape: seven lines, in order, the status word first and the
    three columns aligned."""
    lines = Lines()
    for line in output.splitlines():
        assert line[7:9] == "  " and line[21:23] == "  ", line
        assert line[:7].strip() in ("passed", "failed", "skipped"), line
        lines[line[9:21].strip()] = (line[:7].strip(), line[23:])
    assert list(lines) == NAMES, output
    return lines


class Install:
    """A directory with a `kb.toml`, and the environment `kb doctor` is run in."""

    def __init__(self, directory, monkeypatch, capsys) -> None:
        self.directory, self.monkeypatch, self.capsys = directory, monkeypatch, capsys
        self.port = free_port()
        self.vault = directory / "vault"
        self.vault.mkdir()
        self.path = directory / "kb.toml"
        self.secrets = [KEY]

    def write(self, *, database: str = "", embedding: bool = True, sources: str | None = None,
              extra: str = "", mcp: str = "") -> None:
        if sources is None:
            sources = self.source("notes", self.vault)
        self.path.write_text(
            f'[database]\nurl = {{ env = "KB_DATABASE_URL" }}\nschema = "kb"\n{database}\n'
            f'[mcp]\nport = {self.port}\n{mcp}\n'
            f'[embedding]\nenabled = {str(embedding).lower()}\n\n{sources}\n{extra}',
            encoding="utf-8")

    @staticmethod
    def source(name: str, vault, *, enabled: bool = True) -> str:
        return (f'[[source]]\nname = "{name}"\n'
                'connector = "kb_connectors.obsidian:ObsidianAdapter"\n'
                f'every = "tick"\nenabled = {str(enabled).lower()}\n'
                f'[source.options]\nvault = "{vault}"\n')

    def use(self, database: str | None = None, **env: str) -> None:
        if database is not None:
            env["KB_DATABASE_URL"] = database
            password = conninfo_to_dict(database).get("password")
            self.secrets += [database, f":{password}@", f"password={password}"]
        for name, value in env.items():
            self.monkeypatch.setenv(name, value)

    def run(self, *arguments: str) -> tuple[int, Lines]:
        status = main(["doctor", *(arguments or ("--config", str(self.path)))])
        out, err = self.capsys.readouterr()
        assert err == ""
        for secret in self.secrets:
            assert secret not in out
        lines = parse(out)
        assert status == (1 if lines.failed() else 0)
        return status, lines


@pytest.fixture
def install(tmp_path, monkeypatch, capsys) -> Install:
    monkeypatch.chdir(tmp_path)
    made = Install(tmp_path, monkeypatch, capsys)
    made.write()
    return made


def migrated(database: str, schema: str = "kb") -> None:
    import kb_core.db as db

    with db.connect(database, schema=schema) as conn:
        db.migrate(conn, schema=schema)


@contextmanager
def remote_embedder(install: Install, **settings):
    """The fake as an OpenAI-compatible endpoint this install embeds with."""
    with fake_embeddings(**settings) as fake:
        install.use(KB_INFERENCE_ROUTING=remote_routing(install.directory, fake.openai_url),
                    KB_EMBED_API_KEY=KEY)
        yield fake


@contextmanager
def http_program(answer, port: int = 0):
    """An HTTP program whose `answer(handler, method)` answers each POST and DELETE. Gives
    the list of requests it had, as (method, headers, body)."""
    requests: list = []

    class Handler(BaseHTTPRequestHandler):
        def _handle(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            requests.append((self.command, dict(self.headers.items()), body))
            answer(self, self.command)

        do_POST = do_DELETE = _handle

        def log_message(self, *args):
            pass

    class Quiet(ThreadingHTTPServer):
        daemon_threads = True

        def handle_error(self, request, client_address):
            pass                                       # a client that gave up

    server = Quiet(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02},
                     daemon=True).start()
    try:
        yield requests
    finally:
        server.shutdown()
        server.server_close()


def reply(handler, body: bytes, *, status: int = 200, kind: str = "application/json",
          **headers: str) -> None:
    handler.send_response(status)
    handler.send_header("Content-Type", kind)
    handler.send_header("Content-Length", str(len(body)))
    for name, value in headers.items():
        handler.send_header(name.replace("_", "-"), value)
    handler.end_headers()
    handler.wfile.write(body)


def initialized(name: str) -> bytes:
    return json.dumps({"jsonrpc": "2.0", "id": 1, "result": {
        "protocolVersion": "2025-03-26", "capabilities": {},
        "serverInfo": {"name": name, "version": "1"}}}).encode()


def engine_answer(handler, method: str) -> None:
    """What the engine's listener says: the reply as an event stream, with a session."""
    if method == "DELETE":
        return reply(handler, b"")
    reply(handler, b"event: message\r\ndata: " + initialized("kb-mcp") + b"\r\n\r\n",
          kind="text/event-stream", Mcp_Session_Id="session-1")


def catalog(database: str) -> dict:
    """Everything a run might have created or changed: every relation with the pages and
    rows it is known to hold, every schema, every extension and every setting of a role."""
    with psycopg.connect(database) as c:
        return {query: c.execute(query).fetchall() for query in (
            "SELECT oid, relname, relnamespace, relfilenode FROM pg_class ORDER BY oid",
            "SELECT oid, nspname, nspacl::text FROM pg_namespace ORDER BY oid",
            "SELECT oid, extname, extversion, extnamespace FROM pg_extension ORDER BY oid",
            "SELECT setdatabase, setrole, setconfig FROM pg_db_role_setting ORDER BY 1, 2")}


# ---- a whole install ------------------------------------------------------------------------

def test_a_working_install_passes_every_check_and_its_session_is_closed(install, database):
    migrated(database)
    install.use(database)
    with remote_embedder(install) as fake, http_program(engine_answer, install.port) as asked:
        status, lines = install.run()
    assert status == 0 and {found for found, _ in lines.values()} == {"passed"}
    assert lines["config"][1] == str(install.path)
    assert "KB_DATABASE_URL" in lines["database"][1]
    assert lines["notes folder"][1] == str(install.vault)
    assert "1024 wide; the database holds no vectors yet" in lines["embedder"][1]
    # Whose engine it is cannot be told, so it is not claimed.
    assert lines["MCP listener"][1] == (
        f"an ego-OS engine answers at http://127.0.0.1:{install.port}/mcp")
    # One embed of the fixed text and nothing else.
    [request] = fake.requests
    assert request["body"]["input"] == [EMBED_PROBE_TEXT]
    # One `initialize`, and the session it opened ended.
    [(first, _, body), (second, headers, _)] = asked
    assert (first, json.loads(body)["method"], second) == ("POST", "initialize", "DELETE")
    assert headers["Mcp-Session-Id"] == "session-1"


def test_kb_serve_stopped_is_one_failure_and_running_is_none(tmp_path, database):
    """The real listener, in processes: the engine's own answer to `initialize`."""
    vault, port = tmp_path / "vault", free_port()
    vault.mkdir()
    (tmp_path / "kb.toml").write_text(
        '[database]\nurl = { env = "KB_DATABASE_URL" }\nschema = "kb"\n'
        f'[mcp]\nport = {port}\n[embedding]\nenabled = true\n'
        + Install.source("notes", vault), encoding="utf-8")
    kb = [sys.executable, "-m", "ego_os"]

    def report() -> tuple[int, Lines]:
        with running([*kb, "doctor"], env=env, cwd=tmp_path) as run:
            status = run.proc.wait(timeout=60)
            output, errors = run.output(), run.errors()
        assert errors == "" and database not in output
        return status, parse(output)

    with fake_embeddings() as fake:
        env = clean_env(tmp_path / "home", KB_DATABASE_URL=database, KB_EMBED_API_KEY=KEY,
                        KB_INFERENCE_ROUTING=remote_routing(tmp_path, fake.openai_url))
        with running([*kb, "serve", "--only", "mcp"], env=env, cwd=tmp_path) as serve:
            wait_for_port(port, serve)
            status, lines = report()
            assert status == 0 and lines.failed() == [], lines
            assert lines["MCP listener"][0] == "passed"
        status, lines = report()
    assert status == 1 and lines.failed() == ["MCP listener"]
    assert "start it with kb serve" in lines["MCP listener"][1]


# ---- it writes nothing ----------------------------------------------------------------------

@pytest.mark.parametrize("extensions", ["with extensions", "without extensions"])
def test_an_empty_database_is_no_fault_and_is_left_empty(install, database, extensions):
    if extensions == "without extensions":
        with psycopg.connect(database, autocommit=True) as c:
            for name in EXTENSIONS:
                c.execute(sql.SQL("DROP EXTENSION {}").format(sql.Identifier(name)))
    before = catalog(database)
    install.use(database)
    with remote_embedder(install), http_program(engine_answer, install.port):
        status, lines = install.run()
    assert status == 0, lines
    assert catalog(database) == before
    assert lines["database"][0] == "passed"
    assert lines["migrations"][0] == "skipped"
    assert 'schema "kb" holds no engine yet; kb serve' in lines["migrations"][1]
    if extensions == "without extensions":
        assert lines["extensions"][0] == "skipped"
        assert "ltree, vector, pg_trgm: not created yet; kb serve" in lines["extensions"][1]
    else:
        assert lines["extensions"][0] == "passed"


def test_a_populated_database_is_unchanged(install, database):
    migrated(database)
    before = catalog(database)
    install.use(database)
    with remote_embedder(install):
        _, lines = install.run()
    assert lines["migrations"] == ("passed", 'schema "kb" is current')
    assert catalog(database) == before
    with psycopg.connect(database) as c:
        assert c.execute("SELECT count(*) FROM kb.embedding_identity").fetchone()[0] == 0


def test_the_connection_may_not_write(install, database, monkeypatch):
    """Not only that nothing was written: the server refuses a write on it."""
    seen = []

    def examine(conn, *_, **__):
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            conn.execute("CREATE TABLE public.left_behind ()")
        seen.append(conn)
        conn.rollback()
        return [doctor.Check(name, "passed", "") for name in ("extensions", "migrations")], None

    monkeypatch.setattr(doctor, "_examine", examine)
    install.use(database)
    install.write(embedding=False)
    install.run()
    assert len(seen) == 1 and seen[0].closed


# ---- the config -----------------------------------------------------------------------------

def test_without_a_kb_toml_the_config_is_the_one_failure(install, tmp_path):
    (tmp_path / "elsewhere").mkdir()
    install.monkeypatch.chdir(tmp_path / "elsewhere")
    install.monkeypatch.setattr(sys, "argv", ["kb"])
    status = main(["doctor"])
    lines = parse(install.capsys.readouterr().out)
    assert status == 1 and lines.failed() == ["config"]
    assert "there is no kb.toml" in lines["config"][1] and "kb init" in lines["config"][1]
    assert {lines[name] for name in NAMES[1:]} == {("skipped", "needs the config")}


@pytest.mark.parametrize("text, says", [
    ("[database\n", "kb.toml"),
    ("[mcp]\nport = 70000\n", "mcp.port"),
    ('[[source]]\nname = "notes"\nconnector = "kb_connectors.obsidian:ObsidianAdapter"\n'
     'every = "tick"\n[source.options]\nfolder = "/notes"\n', "source.notes"),
])
def test_a_config_that_does_not_validate_is_the_one_failure(install, text, says):
    install.path.write_text(text, encoding="utf-8")
    status, lines = install.run()
    assert status == 1 and lines.failed() == ["config"]
    assert says in lines["config"][1]


def test_a_config_that_is_not_there_is_a_failed_check_and_not_a_usage_error(install):
    _, lines = install.run("--config", str(install.directory / "missing.toml"))
    assert lines.failed() == ["config"] and "missing.toml" in lines["config"][1]


def test_a_routing_file_that_does_not_load_leaves_the_database_checked(install, database):
    install.use(database, KB_INFERENCE_ROUTING=str(install.directory / "none.toml"))
    _, lines = install.run()
    assert lines.failed() == ["config"]
    assert lines["database"][0] == "passed"
    assert lines["embedder"] == ("skipped", "needs the inference routing")
    assert lines["MCP listener"][0] == "skipped"


def test_a_tenant_process_and_an_unknown_option_are_usage_errors(install, capsys):
    install.use(KB_TENANT="example")
    assert main(["doctor"]) == 2
    assert "KB_TENANT" in capsys.readouterr().err
    with pytest.raises(SystemExit) as caught:
        main(["doctor", "--fix"])
    assert caught.value.code == 2


# ---- the database ---------------------------------------------------------------------------

def test_postgres_unreachable_is_one_failure(install):
    install.use(f"postgresql://someone:hunter2@127.0.0.1:{free_port()}/example")
    install.secrets.append("hunter2")
    with remote_embedder(install):
        started = time.monotonic()
        status, lines = install.run()
    assert time.monotonic() - started < 20
    assert status == 1 and lines.failed() == ["database"], lines
    assert "KB_DATABASE_URL names cannot be reached" in lines["database"][1]
    assert "start Postgres" in lines["database"][1]
    assert lines["extensions"] == lines["migrations"] == ("skipped", "needs the database")
    assert lines["embedder"][0] == "passed"
    assert "vectors are its own needs the checks above" in lines["embedder"][1]
    # `kb serve` could not have started either.
    assert lines["MCP listener"][0] == "skipped"


@pytest.mark.parametrize("url, says", [
    (None, "the environment variable KB_DATABASE_URL is not set"),
    ("postgresql://someone:hunter2@[broken/example", "is not a database URL"),
])
def test_a_url_that_is_unset_or_unreadable_names_its_variable(install, url, says):
    install.write(embedding=False)
    if url is not None:
        install.use(KB_DATABASE_URL=url)
        install.secrets += [url, "hunter2"]
    _, lines = install.run()
    assert lines.failed() == ["database"]
    assert says in lines["database"][1] and "KB_DATABASE_URL" in lines["database"][1]


@pytest.mark.parametrize("password", ["My@Sekr3tPW", "My/Sekr3tPW", "My/S@ekr3tPW",
                                      "My?x@Sekr3tPW", "My?x@Se/kr3tPW", "My?x@Se:kr3tPW"])
def test_a_password_that_is_not_escaped_is_never_shown_in_part(install, password):
    """The driver reads the end of such a password as the host or the database, and its
    errors name both."""
    install.write(embedding=False)
    install.use(KB_DATABASE_URL=f"postgresql://kb:{password}@127.0.0.1:{free_port()}/example")
    install.secrets += ["Sekr3tPW", "ekr3tPW", "kr3tPW", "'Se"]
    _, lines = install.run()
    assert lines.failed() == ["database"]
    assert "@ is written %40" in lines["database"][1]


def test_a_lock_on_the_engines_tables_is_not_called_a_wrong_role(install, database, monkeypatch):
    migrated(database)
    monkeypatch.setattr(doctor, "_QUERY_SECONDS", 1)
    install.write(embedding=False)
    install.use(database)
    with psycopg.connect(database) as other:
        other.execute("LOCK TABLE kb.schema_migrations IN ACCESS EXCLUSIVE MODE")
        _, lines = install.run()
        other.rollback()
    assert lines.failed() == ["database"]
    assert "did not answer it within 1 seconds" in lines["database"][1]
    assert "lock" in lines["database"][1] and "role" not in lines["database"][1]


@pytest.mark.parametrize("answers", [6, 9])
def test_a_database_that_goes_quiet_after_the_login_is_given_up_on(install, database,
                                                                   monkeypatch, answers):
    """A proxy that stops passing on what the server says: no limit the server enforces
    ends that wait."""
    migrated(database)
    parts = conninfo_to_dict(database)
    listener = socket.create_server(("127.0.0.1", 0))
    ends: list = [listener]

    def serve():
        client, _ = listener.accept()
        server = socket.create_connection((parts["host"], int(parts["port"])))
        ends.extend((client, server))

        def up():
            with suppress(OSError):
                while data := client.recv(65536):
                    server.sendall(data)

        threading.Thread(target=up, daemon=True).start()
        with suppress(OSError):
            for _ in range(answers):
                client.sendall(server.recv(65536))

    threading.Thread(target=serve, daemon=True).start()
    monkeypatch.setattr(doctor, "_DATABASE_SECONDS", 1.0)
    install.write(embedding=False)
    install.use(make_conninfo(database, host="127.0.0.1", port=listener.getsockname()[1],
                              sslmode="disable"))
    try:
        started = time.monotonic()
        _, lines = install.run()
        assert time.monotonic() - started < 10
    finally:
        for end in ends:
            end.close()
    assert lines.failed() == ["database"]
    assert "stopped answering (1 seconds)" in lines["database"][1]


@pytest.fixture
def role(database):
    """A login with no right in the scratch database but to connect."""
    name, password = f"kb_sdk_doctor_{os.getpid()}", "hunter2"
    url = admin_url(conninfo_to_dict(database)["dbname"])
    with psycopg.connect(url, autocommit=True) as c:
        try:
            c.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                sql.Identifier(name), sql.Literal(password)))
        except psycopg.errors.InsufficientPrivilege as exc:
            pytest.skip(f"cannot create a role here: {exc}")
    yield make_conninfo(database, user=name, password=password)
    with psycopg.connect(url, autocommit=True) as c:
        c.execute(sql.SQL("DROP OWNED BY {}").format(sql.Identifier(name)))
        c.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(name)))


def test_a_wrong_password_and_a_role_without_rights_are_the_databases_failure(
        install, database, role):
    install.write(embedding=False)
    install.use(make_conninfo(role, password="hunter3"))
    _, lines = install.run()
    assert lines.failed() == ["database"]
    assert "authentication failed" in lines["database"][1]

    install.use(role)
    _, lines = install.run()                       # may not create the engine's schema
    assert lines.failed() == ["database"]
    assert "CREATE SCHEMA" in lines["database"][1]

    migrated(database)
    _, lines = install.run()                       # may not read the engine's tables
    assert lines.failed() == ["database"], lines


def test_an_install_in_another_schema_is_the_databases_failure(install, database):
    migrated(database, "public")
    install.write(embedding=False)
    install.use(database)
    _, lines = install.run()                       # the config says kb, it is in public
    assert lines.failed() == ["database"]
    assert "public" in lines["database"][1]

    install.path.write_text(install.path.read_text().replace('schema = "kb"',
                                                             'schema = "public"'))
    _, lines = install.run()
    assert lines["migrations"] == ("passed", 'schema "public" is current')


def test_a_public_config_beside_an_install_elsewhere_is_the_databases_failure(install, database):
    migrated(database, "engine")        # not `kb`: a role of that name finds it by itself
    install.write(embedding=False)
    install.path.write_text(install.path.read_text().replace('schema = "kb"',
                                                             'schema = "public"'))
    install.use(database)
    _, lines = install.run()
    assert lines.failed() == ["database"], lines
    assert '"engine"' in lines["database"][1]


# ---- extensions and migrations --------------------------------------------------------------

def test_vector_dropped_under_an_install_is_one_failure(install, database):
    migrated(database)
    with psycopg.connect(database, autocommit=True) as c:
        c.execute("DROP EXTENSION vector CASCADE")
    install.use(database)
    with remote_embedder(install):
        status, lines = install.run()
    assert status == 1 and lines.failed() == ["extensions"], lines
    assert "uses vector" in lines["extensions"][1] and "backup" in lines["extensions"][1]
    assert lines["migrations"] == ("skipped", "needs the extensions")
    assert lines["MCP listener"][0] == "skipped"


def test_a_role_that_may_not_create_vector_is_given_the_statement_for_an_administrator(
        install, database, role):
    with psycopg.connect(database, autocommit=True) as c:
        c.execute("DROP EXTENSION vector")
        c.execute(sql.SQL("GRANT CREATE ON DATABASE {} TO {}").format(
            sql.Identifier(conninfo_to_dict(database)["dbname"]),
            sql.Identifier(conninfo_to_dict(role)["user"])))
    install.write(embedding=False)
    install.use(role)
    _, lines = install.run()
    assert lines["database"][0] == "passed" and lines["extensions"][0] == "skipped", lines
    assert ("have an administrator run first: CREATE EXTENSION IF NOT EXISTS vector SCHEMA "
            "public;") in lines["extensions"][1]


def test_an_extension_the_server_does_not_have_names_what_to_install(install, database,
                                                                     monkeypatch):
    """Stood in for by asking after a name no server has: this server has all three."""
    import kb_core.db as db

    monkeypatch.setattr(db, "ENGINE_EXTENSIONS", ("ltree", "vector", "pg_nowhere"))
    install.write(embedding=False)
    install.use(database)
    _, lines = install.run()
    assert lines.failed() == ["extensions"]
    assert "the server does not have pg_nowhere" in lines["extensions"][1]


@pytest.mark.parametrize("schema", ["kb", "public"])
def test_integrated_mode_is_told_the_sql_for_a_missing_extension(install, database, schema):
    with psycopg.connect(database, autocommit=True) as c:
        c.execute("DROP EXTENSION vector")
    install.write(database='mode = "integrated"', embedding=False)
    install.path.write_text(install.path.read_text().replace('schema = "kb"',
                                                             f'schema = "{schema}"'))
    install.use(database)
    _, lines = install.run()
    assert lines.failed() == ["extensions"]
    assert "CREATE EXTENSION" in lines["extensions"][1] and "vector" in lines["extensions"][1]


@pytest.mark.parametrize("migrate, listener", [("auto", "failed"), ("manual", "skipped")])
def test_pending_migrations_are_one_fault_under_either_setting(install, database, migrate,
                                                               listener):
    """Under `manual` `kb serve` will not start on them, so the silent listener is their
    consequence. Under `auto` it applies them, so it is a fault of its own."""
    first, last = migrate_as_an_older_engine(database, install.directory / "older", schema="kb")
    install.write(database=f'migrate = "{migrate}"', embedding=False)
    install.use(database)
    _, lines = install.run()
    assert lines["migrations"][0] == "failed"
    assert f"lack 2 migrations ({first} to {last}); run kb migrate" in lines["migrations"][1]
    assert lines["MCP listener"][0] == listener


def test_under_manual_an_empty_database_is_sent_to_kb_migrate(install, database):
    install.write(database='migrate = "manual"', embedding=False)
    install.use(database)
    _, lines = install.run()
    assert lines["migrations"][0] == "skipped"
    assert f"kb migrate --config {install.path} creates its tables" in lines["migrations"][1]


# ---- the notes folder -----------------------------------------------------------------------

def test_a_notes_folder_that_cannot_be_read_names_the_source(install, database):
    gone, file = install.directory / "gone", install.directory / "file.md"
    file.write_text("# A note\n")
    install.use(database)
    install.write(embedding=False, sources=install.source("notes", install.vault)
                  + install.source("work", gone) + install.source("one", file))
    _, lines = install.run()
    status, detail = lines["notes folder"]
    assert status == "failed"
    assert f'{gone} of the source "work"' in detail and f'{file} of the source "one"' in detail
    assert str(install.vault) not in detail


def test_a_source_that_is_off_or_of_another_connector_is_no_notes_folder(install, database):
    install.use(database)
    install.write(embedding=False,
                  sources=install.source("notes", install.directory / "gone", enabled=False)
                  + '[[source]]\nname = "orders"\nconnector = "kb_core.connectors:RecordDecoder"\n'
                    'every = "tick"\n')
    _, lines = install.run()
    assert lines["notes folder"] == ("skipped", "no enabled source reads a folder of notes")


# ---- the embedder ---------------------------------------------------------------------------

def test_the_embedder_down_is_one_failure(install, database):
    migrated(database)
    install.use(database)
    with remote_embedder(install):
        pass                                       # its port is closed from here
    with http_program(engine_answer, install.port):
        status, lines = install.run()
    assert status == 1 and lines.failed() == ["embedder"], lines
    assert "nothing answers at http://127.0.0.1:" in lines["embedder"][1]


def test_embedding_off_and_a_key_that_is_not_set(install, database):
    install.use(database)
    install.write(embedding=False)
    _, lines = install.run()
    assert lines["embedder"] == ("skipped", "[embedding] enabled is false; search is by words")
    install.write()
    with remote_embedder(install) as fake:
        install.monkeypatch.delenv("KB_EMBED_API_KEY")
        _, lines = install.run()
        assert fake.requests == []
    assert lines.failed() == ["embedder"]
    assert "KB_EMBED_API_KEY" in lines["embedder"][1]


@pytest.mark.parametrize("settings, says", [
    ({"status": 404}, "(HTTP 404); correct the url or the model"),
    ({"status": 401, "echo_auth": True}, "(HTTP 401); correct the key in KB_EMBED_API_KEY"),
    ({"status": 500}, "(HTTP 500); look at the endpoint's own log"),
    ({"dimensions": 768}, "768 values; every stored vector has 1024; choose a model"),
])
def test_an_embedder_that_answers_wrongly_is_given_its_own_fix(install, database, settings, says):
    install.use(database)
    with remote_embedder(install, **settings), http_program(engine_answer, install.port):
        _, lines = install.run()
    assert lines.failed() == ["embedder"] and says in lines["embedder"][1], lines


@pytest.mark.parametrize("url, probe, says", [
    ("http://127.0.0.1:11434/v1", {"answered": False}, "ollama serve"),
    ("http://localhost:11434/v1", {"status": 404}, "ollama pull example-embed"),
    ("http://embeddings.example.com:11434/v1", {"answered": False}, "correct its url"),
    ("http://127.0.0.1:8000/v1", {"status": 404}, "correct the url or the model"),
    ("http://127.0.0.1:11434", {"status": 404}, "end its url in the inference routing file in /v1"),
])
def test_ollamas_own_commands_are_named_for_ollama_on_this_machine(tmp_path, url, probe, says):
    from kb_core.inference_probe import EmbedProbe
    from kb_core.inference_routing import load_embedder_config

    embedder = load_embedder_config({"KB_INFERENCE_ROUTING": remote_routing(tmp_path, url)})
    assert says in doctor._embedder_fix(embedder, EmbedProbe(None, False, failure="x", **probe))


def test_an_ollama_kb_init_put_elsewhere_is_told_to_fetch_its_model(install, database):
    """What `kb init --embed ollama --url` leaves when the model is not there yet: editing
    the routing file by hand is not the way out."""
    from ego_os import init

    install.use(database)
    with fake_embeddings(status=404) as fake:
        work = install.directory / "work"
        work.mkdir()
        install.monkeypatch.chdir(work)
        assert main(["init", "--embed", "ollama", "--llm", "none", "--url",
                     fake.openai_url]) == 0
        install.capsys.readouterr()
        _, lines = install.run("--config", str(work / "kb.toml"))
    assert f"ollama pull {init.OLLAMA_MODEL}" in lines["embedder"][1]


@pytest.mark.parametrize("url, body", [("myhost", None), ("http://[::1", None), (None, b"[1,2]")])
def test_a_wrong_inference_url_is_a_line_and_not_a_traceback(install, database, url, body):
    migrated(database)
    install.use(database)
    with (fake_embeddings(raw_body=body) as fake,
          http_program(engine_answer, install.port)):
        install.use(KB_INFERENCE_URL=url or fake.url)
        _, lines = install.run()
    assert lines.failed() == ["embedder"]
    assert lines["embedder"][1].endswith("KB_INFERENCE_URL")


def test_the_local_embedder_is_asked_at_its_own_address(install, database):
    migrated(database)
    install.use(database)
    with fake_embeddings(model="example-local") as fake:
        install.use(KB_INFERENCE_URL=fake.url)
        _, lines = install.run()
    assert lines["embedder"][0] == "passed"
    assert f"{fake.url}/embed embeds with example-local" in lines["embedder"][1]
    _, lines = install.run()
    assert "embedder" in lines.failed() and "KB_INFERENCE_URL" in lines["embedder"][1]


def _record(database: str, provider: str, model: str) -> None:
    with psycopg.connect(database, options="-c search_path=kb,public") as c:
        c.execute("INSERT INTO embedding_identity (provider, model, dimensions, "
                  "query_instruction, adopted) VALUES (%s, %s, 1024, '', false)",
                  (provider, model))


def test_an_embedder_that_did_not_make_the_databases_vectors_is_a_failure(install, database):
    migrated(database)
    _record(database, "openai-compatible", "example-other")
    install.use(database)
    with remote_embedder(install) as fake, http_program(engine_answer, install.port):
        _, lines = install.run()
        assert fake.requests == []                 # settled without asking the endpoint
    assert lines.failed() == ["embedder"]
    assert "were made by openai-compatible:example-other" in lines["embedder"][1]
    assert "restore the previous setting" in lines["embedder"][1]


def test_the_databases_own_embedder_is_said_to_be_it(install, database):
    migrated(database)
    _record(database, "openai-compatible", "example-embed")
    install.use(database)
    with remote_embedder(install):
        _, lines = install.run()
    assert lines["embedder"][0] == "passed"
    assert "the database's vectors are its own" in lines["embedder"][1]


def test_a_local_embedder_with_another_model_is_a_failure_once_it_has_answered(install, database):
    migrated(database)
    _record(database, "local", "example-before")
    install.use(database)
    with fake_embeddings(model="example-local") as fake:
        install.use(KB_INFERENCE_URL=fake.url)
        _, lines = install.run()
    assert lines["embedder"][0] == "failed"
    assert "local:example-before" in lines["embedder"][1]


# ---- the listener ---------------------------------------------------------------------------

@pytest.fixture
def listening(install, database):
    """An install whose every other part is in order or off."""
    migrated(database)
    install.write(embedding=False)
    install.use(database)
    return install


@pytest.mark.parametrize("answer", [
    lambda h, m: reply(h, b"not here", status=404),
    lambda h, m: reply(h, b"<html>hello</html>", kind="text/html"),
    lambda h, m: reply(h, initialized("another-server")),
    lambda h, m: reply(h, b'{"jsonrpc": "2.0", "id": 1, "error": {"code": -32600}}', status=400),
    lambda h, m: h.wfile.write(b"SSH-2.0-example\r\n"),
], ids=["404", "a page", "another mcp server", "an mcp error", "not http"])
def test_another_program_on_the_port_is_told_from_the_engine(listening, answer):
    with http_program(answer, listening.port):
        _, lines = listening.run()
    assert lines.failed() == ["MCP listener"]
    assert "is not the engine's MCP listener" in lines["MCP listener"][1]


def test_a_json_answer_is_read_as_well(listening):
    def answer(handler, method):
        reply(handler, initialized("kb-mcp"))

    with http_program(answer, listening.port) as asked:
        status, _ = listening.run()
    assert status == 0 and [method for method, _, _ in asked] == ["POST"]   # no session, no DELETE


def test_a_program_that_hangs_is_given_up_on(listening, monkeypatch):
    """One that says nothing, and one that sends a little for ever: the limit is on the
    whole exchange."""
    monkeypatch.setattr(doctor, "_LISTENER_SECONDS", 0.5)
    release = threading.Event()

    def silent(handler, method):
        release.wait(20)

    def dripping(handler, method):
        handler.send_response(200)
        handler.end_headers()
        while not release.wait(0.1):
            handler.wfile.write(b": still here\n")
            handler.wfile.flush()

    try:
        for answer in (silent, dripping):
            with http_program(answer, listening.port):
                started = time.monotonic()
                _, lines = listening.run()
                assert time.monotonic() - started < 10
            assert lines.failed() == ["MCP listener"]
            assert "gave no answer within 0.5 seconds" in lines["MCP listener"][1]
    finally:
        release.set()


def test_what_would_stop_kb_serve_is_said_and_not_to_run_it(listening):
    """The key of the LLM passes, which no other check looks at."""
    from ego_os import init

    work = listening.directory / "work"
    work.mkdir()
    listening.monkeypatch.chdir(work)
    port = str(free_port())
    assert main(["init", "--notes", str(listening.vault), "--port", port, "--llm",
                 "openai-compatible", "--llm-model", "example-chat", "--embed", "none", "--url",
                 init.OLLAMA_URL, "--key-env", "ORCHARD_LLM_KEY"]) == 0
    listening.capsys.readouterr()
    config = str(work / "kb.toml")
    _, lines = listening.run("--config", config)
    assert lines.failed() == ["MCP listener"]
    assert "would not start: the inference routing names ORCHARD_LLM_KEY" in (
        lines["MCP listener"][1])
    listening.use(ORCHARD_LLM_KEY=KEY)
    _, lines = listening.run("--config", config)
    assert lines["MCP listener"][1].endswith(f"start it with kb serve --config {config}")


def test_a_host_kb_serve_refuses_is_the_listeners_failure(listening):
    listening.write(embedding=False, mcp='host = "0.0.0.0"')
    _, lines = listening.run()
    assert lines.failed() == ["MCP listener"]
    assert "[mcp] host must be 127.0.0.1" in lines["MCP listener"][1]


def test_without_the_server_extra_a_silent_listener_is_skipped(listening, monkeypatch):
    from kb_core import extras

    find = extras.find_spec
    monkeypatch.setattr(extras, "find_spec",
                        lambda name: None if name in extras.EXTRAS["server"] else find(name))
    status, lines = listening.run()
    assert status == 0
    assert lines["MCP listener"][0] == "skipped" and "ego-os[server]" in lines["MCP listener"][1]
    with http_program(engine_answer, listening.port):
        _, lines = listening.run()                 # another install's listener still answers
    assert lines["MCP listener"][0] == "passed"
