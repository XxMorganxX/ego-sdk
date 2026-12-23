"""Who may call the HTTP API, and whether it may start (`kb_core.httpapi.auth`, and the
process in `kb_core.httpapi.__main__`).

There is no setting that opens the listener. Held here: it starts without a secret only
on one of three loopback names; a secret that is named and resolves to nothing, or to a
weak value, stops it, in a line that names the variable the operator has to set; with a
secret every route but `/healthz` needs it, a denial is one neutral body whatever the
reason, and the credential is written nowhere; without one, a foreign `Host` or `Origin`
is refused; and starting the module directly makes the same decisions with the same
function, before a database is opened.

No test binds a socket. The process tests call `main()` with the server's `run`
replaced, so they end where a real start would begin to listen.
"""
from __future__ import annotations

import json
import logging
from uuid import uuid4

import pytest

import kb_core.httpapi.__main__ as process
from kb_core.config import Http, Secret
from kb_core.db import MigrationsPending
from kb_core.engine import Engine
from kb_core.httpapi import auth
from kb_core.httpapi.auth import BindRefused, bind_plan
from kb_core.ingest.receiver import MIN_SECRET_LEN
from kb_core.memories import Memories
from tests.conftest import TEST_DATABASE_URL
from tests.httpapi_support import (
    BEARER,
    HOST,
    SECRET,
    SECRET_ENV,
    build,
    call,
    client,
    with_secret,
)
from tests.legacy_policy import LEGACY_POLICY
from tests.test_memories_async import Stand, run

LOGGER = "kb_core.httpapi"
HINT = "generate one with: openssl rand -hex 32"
NEUTRAL = {"error": {"code": "unauthorized", "message": "a valid credential is required"}}


@pytest.fixture(autouse=True)
def _the_test_client_keeps_its_urls_to_itself():
    """As in `test_httpapi.py`: the test client's own log of each URL is kept out."""
    client_logs = [logging.getLogger(name) for name in ("httpx", "httpx2")]
    before = [log.level for log in client_logs]
    for log in client_logs:
        log.setLevel(logging.WARNING)
    yield
    for log, level in zip(client_logs, before):
        log.setLevel(level)


# ---- whether it may start ---------------------------------------------------------------------

@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_the_three_loopback_names_start_without_a_secret(host):
    plan = bind_plan(Http(enabled=True, host=host, port=8123), {})
    assert (plan.host, plan.port, plan.loopback, plan.guarded) == (host, 8123, True, True)
    assert plan.authenticate([]) == auth.LOOPBACK_CALLER
    assert auth.LOOPBACK_HOSTS == ("127.0.0.1", "localhost", "::1")


@pytest.mark.parametrize("host", ["0.0.0.0", "127.0.0.2", "::", "192.0.2.10", "[::1]",
                                  "LOCALHOST", "localhost.", "kb.example.com", ""])
def test_refuses_to_start_off_loopback_without_a_secret(host):
    """Another loopback address is another interface as far as this rule goes, and so is
    any other spelling of the three names."""
    with pytest.raises(BindRefused) as refused:
        bind_plan(Http(enabled=True, host=host), {SECRET_ENV: SECRET})
    line = str(refused.value)
    assert "[http] secret" in line and json.dumps(host) in line and "\n" not in line


@pytest.mark.parametrize("env", [{}, {SECRET_ENV: ""}, {SECRET_ENV: "   "},
                                 {"KB_INGEST_SECRET": SECRET}, {"KB_HTTP_SECRET": SECRET}],
                         ids=["unset", "empty", "blank", "another-variable", "a-default"])
@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0"])
def test_a_named_secret_that_is_empty_refuses_to_start(host, env):
    """A secret that is named and resolves to nothing is never read as "no secret", on
    loopback either: the operator asked for a credential. No other variable stands in
    for the one the config names."""
    http = Http(enabled=True, host=host, secret=Secret.env(SECRET_ENV))
    with pytest.raises(BindRefused) as refused:
        bind_plan(http, env)
    assert str(refused.value) == f"[http] secret: {SECRET_ENV} is unset or empty; {HINT}"


def test_a_blank_secret_given_in_code_refuses_to_start():
    for value in ("", "   "):
        with pytest.raises(BindRefused) as refused:
            bind_plan(Http(enabled=True, secret=Secret.value(value)), {})
        assert str(refused.value) == f"[http] secret is unset or empty; {HINT}"


@pytest.mark.parametrize("value, said", [
    ("s3cr3t-but-short", f"is shorter than {MIN_SECRET_LEN} characters"),
    ("change-me-" + "k" * 40, "is a placeholder value"),
    ("dev-secret", "is a placeholder value"),
    ("<generate with openssl>" + "k" * 30, "is a placeholder value"),
    ("kq" * 32, "has almost no entropy"),
], ids=["short", "placeholder-prefix", "placeholder", "template", "low-entropy"])
def test_a_weak_secret_is_refused_by_name(value, said):
    """The receiver's strength rule, in a line that names the variable this config
    reads, never the receiver's, and never the value."""
    with pytest.raises(BindRefused) as refused:
        bind_plan(Http(enabled=True, secret=Secret.env(SECRET_ENV)), {SECRET_ENV: value})
    assert str(refused.value) == f"[http] secret: {SECRET_ENV} {said}; {HINT}"
    assert "KB_INGEST_SECRET" not in str(refused.value) and value not in str(refused.value)
    with pytest.raises(BindRefused) as refused:
        bind_plan(Http(enabled=True, secret=Secret.value(value)), {})
    assert str(refused.value) == f"[http] secret {said}; {HINT}"
    assert value not in str(refused.value)


def test_a_plan_never_shows_its_secret():
    http, env = with_secret(host="0.0.0.0")
    plan = bind_plan(http, env)
    assert (plan.loopback, plan.guarded) == (False, False)
    shown = f"{plan!r} {plan} {vars(plan)!r} {http!r} {http.model_dump()!r}"
    assert SECRET not in shown
    # A literal resolves as a variable does, and the environment is read once: a plan
    # made earlier keeps the secret it was made with.
    literal = bind_plan(Http(enabled=True, secret=Secret.value(SECRET)), {})
    assert literal.authenticate([(b"authorization", f"Bearer {SECRET}".encode())])
    env[SECRET_ENV] = "another" * 8
    assert plan.authenticate([(b"authorization", f"Bearer {SECRET}".encode())])


# ---- with a secret ----------------------------------------------------------------------------

def test_with_a_secret_every_route_but_healthz_needs_it(kb, pool):
    http, env = with_secret()
    memories = Memories(Engine.open(pool=pool, policy=LEGACY_POLICY,
                                    env={"KB_EMBED_ENABLED": "0"}))
    app = build(memories, http, env)
    api = client(app)
    walled = 0
    for route in app.routes:
        path = route.path.replace("{id}", str(uuid4()))
        for method in route.methods:
            without = api.request(method, path)
            if route.path == "/healthz":
                assert without.status_code == 200
                continue
            walled += 1
            assert without.status_code == 401 and without.json() == NEUTRAL, route.path
            assert without.headers["www-authenticate"] == "Bearer"
            sent = api.request(method, path, headers=BEARER,
                               **({"json": {"query": "orchard"}} if method == "POST" else {}))
            assert sent.status_code in (200, 404), (route.path, sent.text)
    assert walled == 4
    # A path that is no route, and a method a route does not have, are walled too: an
    # answer of 404 or 405 would say what exists.
    for method, path in (("GET", "/v1/entities"), ("DELETE", "/v1/search"),
                         ("GET", "/docs"), ("POST", "/healthz/"), ("GET", "/")):
        assert api.request(method, path).status_code == 401, path
    assert api.get("/v1/entities", headers=BEARER).status_code == 404
    assert api.delete("/v1/search", headers=BEARER).status_code == 405
    # With a secret there is no Host rule: the credential is what a forged request lacks.
    assert api.get("/v1/memories", headers={**BEARER, "host": "kb.example.com",
                                           "origin": "https://app.example.com"}
                   ).status_code == 200


def test_the_bearer_scheme_name_is_case_insensitive():
    http, env = with_secret()
    api = client(build(Stand(), http, env))
    for scheme in ("Bearer", "bearer", "BEARER", "bEaReR"):
        ok = api.get("/v1/openapi.json", headers={"Authorization": f"{scheme} {SECRET}"})
        assert ok.status_code == 200, scheme
    # Only the scheme is folded: the credential stays exact.
    for value in (f"bearer {SECRET.upper()}", f"bearer {SECRET} ", f"bearer  {SECRET}"):
        assert api.get("/v1/openapi.json", headers={"Authorization": value}).status_code == 401


def test_denials_are_neutral_and_never_log_the_credential(never_logged):
    http, env = with_secret()
    api = client(build(Stand(), http, env))
    wrong = "nope" * 16
    attempts = {
        "no Authorization header": {},
        "wrong credential": {"Authorization": f"Bearer {wrong}"},
        "the Authorization header is not a Bearer credential":
            {"Authorization": f"Basic {SECRET}"},
    }
    more = [
        {"Authorization": f"Bearer {SECRET} "},         # the whole value is compared
        {"Authorization": f"Bearer {SECRET}x"},
        {"Authorization": f"Bearer {SECRET[:-1]}"},
        {"Authorization": SECRET},
        {"Authorization": "Bearer "},
        {"Authorization": "Bearer caf\u00e9".encode()},  # not ASCII: still one comparison
        {"X-Api-Key": SECRET},
        {"Cookie": f"secret={SECRET}"},
    ]
    for headers in (*attempts.values(), *more):
        denied = api.get("/v1/memories?secret=" + SECRET, headers=headers)
        assert denied.status_code == 401 and denied.json() == NEUTRAL, headers
        assert denied.content == json.dumps(NEUTRAL, separators=(",", ":")).encode()
    records = never_logged(SECRET, wrong, "caf")
    warnings = [r.getMessage() for r in records
                if r.name == LOGGER and r.levelname == "WARNING"]
    assert warnings[:3] == [f"denied GET /v1/memories: {reason}" for reason in attempts]
    assert len(warnings) == len(attempts) + len(more)
    assert set(warnings[3:]) <= {f"denied GET /v1/memories: {reason}" for reason in attempts}


def test_two_authorization_headers_are_denied():
    """One of them right is not enough: which one a proxy in front would have passed on
    is not something to guess."""
    async def scenario():
        http, env = with_secret()
        app = build(Stand(), http, env)
        right = (b"authorization", f"Bearer {SECRET}".encode())
        host = (b"host", HOST.encode())
        for headers in ([host, right, right], [host, (b"authorization", b"Bearer x"), right]):
            status, _, body = await call(app, "GET", "/v1/memories", raw_headers=headers)
            assert status == 401 and json.loads(body) == NEUTRAL

    run(scenario)


def test_the_credential_is_compared_once_in_constant_time_whatever_was_sent(monkeypatch):
    """`hmac.compare_digest`, over bytes, on the whole header value, and once for every
    request: one with no header is compared too, against the empty value, so a request
    costs the same whether it brought a credential or not."""
    compared: list[tuple[bytes, bytes]] = []
    real = auth.hmac.compare_digest

    def compare(a, b):
        compared.append((a, b))
        return real(a, b)

    monkeypatch.setattr(auth.hmac, "compare_digest", compare)
    http, env = with_secret()
    api = client(build(Stand(), http, env))
    expected = f"Bearer {SECRET}".encode()
    assert api.get("/v1/openapi.json").status_code == 401
    assert api.get("/v1/openapi.json", headers={"Authorization": "Bearer no"}).status_code == 401
    assert api.get("/v1/openapi.json", headers=BEARER).status_code == 200
    assert api.get("/healthz").status_code == 200           # never compared: it has no wall
    assert compared == [(b"", expected), (b"Bearer no", expected), (expected, expected)]
    assert all(type(a) is bytes and type(b) is bytes for a, b in compared)


def test_a_denied_request_has_none_of_its_body_read():
    async def scenario():
        http, env = with_secret()
        app = build(Stand(), http, env)

        async def never() -> dict:
            raise AssertionError("the body of a denied request was read")

        status, _, body = await call(app, "POST", "/v1/search", receive=never, headers={
            "content-type": "application/json", "content-length": "20"})
        assert status == 401 and json.loads(body) == NEUTRAL

    run(scenario)


# ---- without one ------------------------------------------------------------------------------

def test_a_foreign_host_or_origin_is_refused_on_loopback(engine_log):
    api = client(build(Stand()))

    def get(path="/v1/openapi.json", **headers):
        return api.get(path, headers=headers)

    for host in ("127.0.0.1", "127.0.0.1:8050", "localhost", "localhost:9", "LocalHost:8050",
                 "[::1]", "[::1]:8050"):
        assert get(host=host).status_code == 200, host
    for host in ("evil.example", "evil.example:8050", "127.0.0.2", "127.0.0.1.evil.example",
                 "localhost.evil.example", "::1", "127.0.0.1:", "127.0.0.1:80a",
                 "127.0.0.1:8050:1", "0.0.0.0", "kb.localhost"):
        refused = get(host=host)
        assert refused.status_code == 421, host
        assert refused.json()["error"]["code"] == "misdirected"
    for origin in ("http://127.0.0.1", "http://127.0.0.1:3000", "http://localhost:5173",
                   "http://[::1]:8050"):
        assert get(origin=origin).status_code == 200, origin
    for origin in ("https://evil.example", "http://evil.example", "null",
                   "https://127.0.0.1", "http://127.0.0.1.evil.example",
                   "http://localhost@evil.example", "file://", ""):
        refused = get(origin=origin)
        assert refused.status_code == 403, origin
        assert refused.json()["error"]["code"] == "forbidden"
    # The guard stands in front of every path, the health check included, and it is the
    # Host that is judged first.
    assert get("/healthz", host="evil.example").status_code == 421
    assert get("/healthz", origin="https://evil.example").status_code == 403
    assert get(host="evil.example", origin="https://evil.example").status_code == 421
    # A refusal by the guard is not a denial: nothing is logged at WARNING for it.
    assert [m for level, m in engine_log(LOGGER) if level == "WARNING"] == []


def test_a_request_with_no_host_or_two_is_misdirected():
    async def scenario():
        app = build(Stand())
        for headers in ([], [(b"host", b"127.0.0.1"), (b"host", b"127.0.0.1")],
                        [(b"host", b"127.0.0.1\xff")]):
            status, _, body = await call(app, "GET", "/v1/openapi.json", raw_headers=headers)
            assert status == 421 and json.loads(body)["error"]["code"] == "misdirected"
        two = [(b"host", b"127.0.0.1"), (b"origin", b"http://127.0.0.1"),
               (b"origin", b"https://evil.example")]
        assert (await call(app, "GET", "/v1/openapi.json", raw_headers=two))[0] == 403

    run(scenario)


# ---- the process ------------------------------------------------------------------------------

def _config(tmp_path, monkeypatch, http: str, *, url: str = TEST_DATABASE_URL,
            database: str = "") -> None:
    """A kb.toml with this `[http]` table, named by KB_CONFIG, whose database is `url`."""
    path = tmp_path / "kb.toml"
    path.write_text(f'[database]\nurl = {{ env = "ORCHARD_DATABASE_URL" }}\n'
                    f'schema = "public"\n{database}[http]\n{http}')
    monkeypatch.setenv("KB_CONFIG", str(path))
    monkeypatch.setenv("ORCHARD_DATABASE_URL", url)
    monkeypatch.setenv("KB_EMBED_ENABLED", "0")
    for name in ("KB_DATABASE_URL", "KB_TENANT", SECRET_ENV):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def started(monkeypatch):
    """What the process handed the server's `run`, which is replaced: nothing listens."""
    seen: list = []
    monkeypatch.setattr(process.uvicorn, "run",
                        lambda app, **options: seen.append((app, options)))
    return seen


def _never_opened(monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("the database was opened")
    monkeypatch.setattr(process, "open_or_exit", refuse)


def _refusal(capsys) -> str:
    """The one line a refused start wrote, from the exit `main` raised."""
    with pytest.raises(SystemExit) as stopped:
        process.main()
    out, err = capsys.readouterr()
    assert out == "" and err == ""          # the line is the exit's own, printed by Python
    line = stopped.value.code
    assert isinstance(line, str) and "\n" not in line and line.startswith("[httpapi] ")
    return line


def test_running_the_module_directly_applies_the_same_plan(tmp_path, monkeypatch, capsys,
                                                           started):
    """`python -m kb_core.httpapi` is not a way round `kb serve`: it refuses a listener
    that is switched off, and it asks `bind_plan` the same question, before it opens
    the database."""
    _never_opened(monkeypatch)
    _config(tmp_path, monkeypatch, "enabled = false\n")
    assert _refusal(capsys) == (
        f"[httpapi] config: http.enabled: the HTTP API is off; set [http] enabled = true "
        f"in {tmp_path / 'kb.toml'} to start it")
    # A kb.toml with no [http] table at all, and an install with no kb.toml, are off too.
    (tmp_path / "kb.toml").write_text('[database]\nurl = { env = "ORCHARD_DATABASE_URL" }\n'
                                      'schema = "public"\n')
    assert "http.enabled" in _refusal(capsys)
    monkeypatch.delenv("KB_CONFIG")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KB_DATABASE_URL", TEST_DATABASE_URL)
    for name, value in (("KB_HTTP_ENABLED", "1"), ("KB_HTTP", "1"), ("KB_HTTP_HOST", "0.0.0.0"),
                        ("KB_HTTP_PORT", "8050"), ("KB_API_ENABLED", "true")):
        monkeypatch.setenv(name, value)     # no variable switches it on
    assert "a kb.toml named by KB_CONFIG" in _refusal(capsys)

    for http, env, said in (
        ('enabled = true\nhost = "0.0.0.0"\n', {}, "[http] secret is not set"),
        ('enabled = true\nhost = "127.0.0.2"\n', {}, "[http] secret is not set"),
        (f'enabled = true\nsecret = {{ env = "{SECRET_ENV}" }}\n', {},
         f"{SECRET_ENV} is unset or empty"),
        (f'enabled = true\nsecret = {{ env = "{SECRET_ENV}" }}\n', {SECRET_ENV: "  "},
         f"{SECRET_ENV} is unset or empty"),
        (f'enabled = true\nhost = "0.0.0.0"\nsecret = {{ env = "{SECRET_ENV}" }}\n',
         {SECRET_ENV: "short"}, f"{SECRET_ENV} is shorter than"),
    ):
        _config(tmp_path, monkeypatch, http)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        line = _refusal(capsys)
        assert line.startswith("[httpapi] config: ") and said in line, line
        with pytest.raises(BindRefused) as refused:
            bind_plan(process.load_config(env=dict(process.os.environ)).config.http,
                      dict(process.os.environ))
        assert line == f"[httpapi] config: {refused.value}"
    assert started == []


def test_a_tenant_process_never_starts_the_listener(tmp_path, monkeypatch, capsys, started):
    """A tenant's process never reads a kb.toml, so nothing can switch the listener on
    there: only the owner's database is ever served."""
    _never_opened(monkeypatch)
    _config(tmp_path, monkeypatch, "enabled = true\n")
    monkeypatch.setenv("KB_TENANT", "orchard")
    monkeypatch.setenv("KB_DATABASE_URL", TEST_DATABASE_URL)
    assert "http.enabled: the HTTP API is off" in _refusal(capsys)
    assert started == []


def test_the_process_serves_what_the_plan_allows(tmp_path, monkeypatch, capsys, started, kb):
    _config(tmp_path, monkeypatch, 'enabled = true\nhost = "localhost"\nport = 8123\n'
                                   f'secret = {{ env = "{SECRET_ENV}" }}\npool_max = 3\n'
                                   "max_inflight = 2\n")
    monkeypatch.setenv(SECRET_ENV, SECRET)
    process.main()
    ((app, options),) = started
    assert options == {"host": "localhost", "port": 8123, "proxy_headers": False,
                       "access_log": False, "server_header": False}
    api = client(app)
    assert api.get("/healthz").status_code == 200
    assert api.get("/v1/memories").status_code == 401
    # The engine the process opened is closed once the server returns.
    assert api.get("/v1/memories", headers=BEARER).status_code == 503
    out, err = capsys.readouterr()
    assert SECRET not in out + err


def test_the_listener_never_serves_from_a_stale_schema(tmp_path, monkeypatch, capsys,
                                                       started, stale_db):
    """Under `migrate = "manual"`, on a database that lacks the newest migrations, the
    process names them and the command that applies them, and never reaches the
    server. Nothing is applied."""
    from tests.schema_db import database_name
    from kb_core.db import applied_versions, connect

    url = TEST_DATABASE_URL.rsplit("/", 1)[0] + "/" + database_name(stale_db.url)

    def applied() -> set:
        with connect(url) as conn:
            return applied_versions(conn, "public")

    before = applied()
    _config(tmp_path, monkeypatch, "enabled = true\n", url=url,
            database='migrate = "manual"\n')
    with pytest.raises(SystemExit) as stopped:
        process.main()
    out, err = capsys.readouterr()
    assert stopped.value.code == 1 and out == ""
    assert err.splitlines() == [f"[httpapi] {MigrationsPending(stale_db.missing, 'public')}"]
    assert all(version in err for version in stale_db.missing) and "kb migrate" in err
    assert started == [] and applied() == before


def test_the_memory_api_refuses_a_stale_schema_whatever_the_schema_step_did(
        tmp_path, monkeypatch, capsys, started, stale_db):
    """The second wall: were the schema step ever to let a stale database through, the
    memory API the listener is built over refuses it, in one line, before the server."""
    from tests.schema_db import database_name

    url = TEST_DATABASE_URL.rsplit("/", 1)[0] + "/" + database_name(stale_db.url)
    _config(tmp_path, monkeypatch, "enabled = true\n", url=url,
            database='migrate = "manual"\n')
    monkeypatch.setattr(process, "start_schema", lambda engine, label: None)
    with pytest.raises(SystemExit) as stopped:
        process.main()
    line = stopped.value.code
    assert isinstance(line, str) and line.startswith("[httpapi] ") and "\n" not in line
    assert all(version in line for version in stale_db.missing) and "kb migrate" in line
    assert started == []


def test_main_sets_up_logging_first_and_checks_the_extra_before_the_config(monkeypatch):
    """The order the module docstring gives, read from the source: logging, the extra,
    the config, the switch, the plan, and only then the database."""
    import ast
    import inspect

    body = ast.parse(inspect.getsource(process.main)).body[0].body
    first = body[0]
    assert isinstance(first, ast.Expr) and ast.unparse(first.value) == "logs.configure_entry_point()"
    source = inspect.getsource(process.main)
    order = [source.index(marker) for marker in (
        "logs.configure_entry_point()", "extras.require_or_exit(", "load_config(",
        "http.enabled", "auth.bind_plan(", "open_or_exit(",
        "start_schema(", "Memories(engine)", "uvicorn.run(")]
    assert order == sorted(order)
