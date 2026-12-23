"""The HTTP read and search API (`kb_core.httpapi`): the recorded schema file held to the
code from both sides, what each route answers, and what the listener refuses.

The contract of the API is `openapi_v1.json`, a file written by hand. Six tests tie it to
the application: the bytes served are the file's; the routes are the file's paths, and
back; the request models hold the file's fields; real responses fit the file's schemas;
the response schemas hold the fields of the Python types; and every error of the design's
table has its status and its code, in the one error shape.

The rest hold the behaviour: a search over HTTP is the Python search; text is framed
unless a request asks for it raw; an unknown field is refused by this code and never by a
framework parameter; the body, the query and the result count are bounded; nothing a
request sent reaches a log line or an error message; no route writes; and the event loop
keeps turning while a result is fetched and rendered.

Who may call, and whether the listener may start, is in `test_httpapi_auth.py`.

Every test that needs a database uses the suite's test database with embedding off.
Every note, key, tag and name is invented. No test binds a socket: requests go straight
to the application (`tests/httpapi_support.py`), and the tests that need two requests in
flight are decided by conditions they control, never by elapsed time.
"""
from __future__ import annotations

import ast
import asyncio
import dataclasses
import json
import logging
import re
import sys
import threading
from pathlib import Path
from uuid import uuid4

import pytest

import kb_core.httpapi.app as app_module
from kb_core import telemetry
from kb_core.config import Http
from kb_core.db import open_pool
from kb_core.engine import Engine
from kb_core.httpapi import auth, schema
from kb_core.httpapi.app import MAX_BODY, route_template
from kb_core.memories import Hit, Memories, Memory, Page, SearchResults
from kb_core.memories.aio import THREAD_NAME_PREFIX
from kb_core.memories.facade import LIST_LIMIT_MAX, SEARCH_LIMIT_MAX
from kb_core.memories.types import Confidence
from tests.conftest import TEST_DATABASE_URL
from tests.httpapi_support import (
    DOCUMENT,
    build,
    call,
    client,
    operation,
    problems,
    resolve,
    response_schema,
    schema_named,
    with_secret,
)
from tests.legacy_policy import LEGACY_POLICY
from tests.test_memories_async import TURNS, Held, Stand, run, turns_while_held

PACKAGE = Path(app_module.__file__).parent
LOGGER = "kb_core.httpapi"
OFF = {"KB_EMBED_ENABLED": "0"}
JSON = {"content-type": "application/json"}
FRAME = re.compile(r"untrusted-[0-9a-f]{8}")
# Text that must never come back in an error or reach a log line.
CANARY = "quince-marmalade-7731"

# The routes of the application: template, method.
ROUTES = [("/v1/search", "POST"), ("/v1/memories/{id}", "GET"), ("/v1/memories", "GET"),
          ("/v1/openapi.json", "GET"), ("/healthz", "GET")]
# The request model of each route's query string, and of the one body.
QUERY_MODELS = {"/v1/search": schema.SearchQuery, "/v1/memories/{id}": schema.GetQuery,
                "/v1/memories": schema.ListQuery, "/v1/openapi.json": schema.NoQuery}


# The loggers the test client writes each URL to: `httpx`, and `httpx2`, the package
# the TestClient of newer Starlette releases sends with.
TEST_CLIENT_LOGGERS = ("httpx", "httpx2")


@pytest.fixture(autouse=True)
def _the_test_client_keeps_its_urls_to_itself():
    """The client these tests send with writes each URL it asks for to its own logger,
    `httpx`, at INFO (`httpx2` from the Starlette release whose `TestClient` moved to
    that package). That is the test's line, not the listener's, and it would hide what
    the listener itself logs from the tests that look for a marked text in every record.
    It is kept out for the length of each test."""
    client_logs = [logging.getLogger(name) for name in TEST_CLIENT_LOGGERS]
    before = [log.level for log in client_logs]
    for log in client_logs:
        log.setLevel(logging.WARNING)
    yield
    for log, level in zip(client_logs, before):
        log.setLevel(level)


@pytest.fixture
def memories(kb, pool) -> Memories:
    """The memory API over the suite's database, emptied, with embedding off."""
    return Memories(Engine.open(pool=pool, policy=LEGACY_POLICY, env=OFF))


@pytest.fixture
def orchard(memories) -> dict:
    """A few memories of an invented orchard, by key."""
    return {
        "gate": memories.add("The orchard gate is painted green and sticks in the rain.",
                             key="orchard:gate", title="The gate", under="orchard.notes",
                             tags=["orchard", "repairs"]),
        "press": memories.add("The cider press needs a new oak screw before October.",
                              key="orchard:press", title="The press", under="orchard.notes",
                              tags=["orchard", "repairs"], summary="Press repair."),
        "bees": memories.add("Three hives stand by the orchard wall; the middle one is "
                             "weakest.", key="orchard:bees", under="orchard.hives",
                             tags=["orchard"]),
        "kitchen": memories.add("The kitchen clock runs four minutes fast.",
                                key="house:clock", under="house"),
    }


@pytest.fixture
def api(memories):
    """A client of the application over the suite's database, with no secret."""
    return client(build(memories))


def _normal(data: dict) -> dict:
    """`data` with every frame ID replaced by one word, so two renderings compare."""
    same = json.loads(FRAME.sub("untrusted-ID", json.dumps(data)))
    if same["untrusted"]["frame"] is not None:
        same["untrusted"]["frame"] = "ID"
    return same


def _error(response, status: int, code: str) -> dict:
    """Assert `response` is this error, in the one shape, and return its body."""
    assert response.status_code == status, response.text
    assert response.headers["content-type"] == "application/json"
    body = response.json()
    assert set(body) == {"error"} and set(body["error"]) == {"code", "message"}, body
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]
    return body


# ---- the schema file, held to the code --------------------------------------------------------

def test_the_served_schema_is_the_recorded_file(api):
    recorded = (PACKAGE / schema.SCHEMA_FILE).read_bytes()
    served = api.get("/v1/openapi.json")
    assert served.status_code == 200
    assert served.content == recorded == schema.schema_bytes()
    assert served.headers["content-type"] == "application/json"
    # It is a document a reader can use: JSON, OpenAPI 3.1, and it names no server, so
    # no host of anybody's is written into the contract.
    assert DOCUMENT["openapi"] == "3.1.0" and "servers" not in DOCUMENT
    assert "example.com" not in recorded.decode() and "localhost" not in recorded.decode()


def test_every_route_is_in_the_file_and_back():
    app = build(Stand())
    served = sorted((route.path, method) for route in app.routes for method in route.methods)
    recorded = sorted((path, method.upper()) for path, item in DOCUMENT["paths"].items()
                      for method in item)
    assert served == recorded == sorted(ROUTES)
    # The route names a log line and a span carry are these templates and `other`.
    assert set(telemetry.HTTP_ROUTES) == {path for path, _ in ROUTES} | {telemetry.OTHER}
    for path, _ in ROUTES:
        assert route_template(path.replace("{id}", str(uuid4()))) == path
    for stray in ("/", "/v1", "/v1/memories/", "/v1/memories/a/b", "/v1/search/x",
                  "/healthz/", "/docs", "/openapi.json"):
        assert route_template(stray) == telemetry.OTHER, stray
    # FastAPI's own documentation routes are off.
    assert app.docs_url is None and app.redoc_url is None and app.openapi_url is None


def _query_parameters(path: str, method: str) -> dict:
    return {p["name"]: p for p in operation(path, method).get("parameters", [])
            if p["in"] == "query"}


def test_request_fields_are_the_files_fields(api, orchard):
    # The body of a search.
    recorded = schema_named("SearchRequest")
    assert set(schema.SearchBody.model_fields) == set(recorded["properties"])
    assert recorded["additionalProperties"] is False
    assert set(recorded["required"]) == {
        name for name, info in schema.SearchBody.model_fields.items() if info.is_required()}
    assert recorded["properties"]["limit"]["maximum"] == SEARCH_LIMIT_MAX
    assert recorded["properties"]["query"]["maxLength"] == schema.QUERY_MAX_CHARS
    for name, info in schema.SearchBody.model_fields.items():
        if not info.is_required():
            assert recorded["properties"][name].get("default", None) == info.default, name
    # They are the parameters of the Python verb, under the names they have there.
    import inspect
    assert set(schema.SearchBody.model_fields) == set(
        inspect.signature(Memories.search).parameters) - {"self"}
    assert set(schema.ListQuery.model_fields) - {"frames"} == set(
        inspect.signature(Memories.list).parameters) - {"self"}

    # The query string of every route.
    for path, method in ROUTES:
        model = QUERY_MODELS.get(path)
        declared = _query_parameters(path, method)
        assert set(declared) == (set(model.model_fields) if model else set()), path
        for name, parameter in declared.items():
            assert parameter["required"] is False
            assert (parameter["schema"]["type"] == "array") == (name in model.repeatable)
    assert _query_parameters("/v1/memories", "GET")["limit"]["schema"]["maximum"] == LIST_LIMIT_MAX

    # A request built from the file's fields is accepted, and one more field is refused.
    full = {"query": "orchard gate", "under": "orchard", "tags": ["orchard"], "kind": None,
            "source": "agent", "since": "2020-01-01T00:00:00", "until": "2999-01-01",
            "include_dead": False, "limit": 5, "track_access": False}
    assert set(full) == set(recorded["properties"]) and problems(full, recorded) == []
    assert api.post("/v1/search", json=full).status_code == 200
    _error(api.post("/v1/search", json={**full, "boost": 2}), 422, "invalid_request")
    listing = ("/v1/memories?under=orchard&tags=orchard&tags=repairs&kind=&source=agent"
               "&limit=5&frames=true")
    assert api.get(listing + "&kind=x").status_code == 422      # kind twice
    assert api.get(listing.replace("kind=&", "")).status_code == 200
    _error(api.get(listing.replace("kind=&", "") + "&boost=2"), 422, "invalid_request")
    nid = orchard["gate"].id
    assert api.get(f"/v1/memories/{nid}?track_access=false&frames=false").status_code == 200
    _error(api.get(f"/v1/memories/{nid}?boost=2"), 422, "invalid_request")
    _error(api.get("/v1/openapi.json?frames=false"), 422, "invalid_request")


def test_real_responses_fit_the_file(api, orchard):
    """The body of each route validates against the schema the file gives for it. The
    errors are held to theirs in `test_each_error_has_its_status_and_code`."""
    nid = orchard["press"].id
    answers = {
        ("/v1/search", "POST"): [
            api.post("/v1/search", json={"query": "orchard press"}),
            api.post("/v1/search?frames=false", json={"query": "nothing like this at all"})],
        ("/v1/memories/{id}", "GET"): [api.get(f"/v1/memories/{nid}"),
                                       api.get(f"/v1/memories/{nid}?frames=false")],
        ("/v1/memories", "GET"): [api.get("/v1/memories?limit=2"),
                                  api.get("/v1/memories?under=nowhere")],
        ("/v1/openapi.json", "GET"): [api.get("/v1/openapi.json")],
        ("/healthz", "GET"): [api.get("/healthz")],
    }
    assert sorted(answers) == sorted(ROUTES)
    for (path, method), responses in answers.items():
        for response in responses:
            assert response.status_code == 200, (path, response.text)
            assert problems(response.json(), response_schema(path, method, 200)) == [], path
    # The checker itself refuses what does not fit, so the lines above are not vacuous.
    hit = api.post("/v1/search", json={"query": "orchard press"}).json()
    assert hit["hits"], "the search found nothing to check"
    target = response_schema("/v1/search", "POST", 200)
    for broken in ({**hit, "extra": 1}, {k: v for k, v in hit.items() if k != "untrusted"},
                   {**hit, "embedder": "maybe"}, {**hit, "truncated": "no"},
                   {**hit, "hits": [{**hit["hits"][0], "rank": None}]}):
        assert problems(broken, target), broken.keys()


def test_response_fields_are_the_python_fields(memories, orchard):
    def fields(cls) -> set[str]:
        return {field.name for field in dataclasses.fields(cls)}

    def recorded(name: str) -> dict:
        spec = schema_named(name)
        assert spec["additionalProperties"] is False, name
        assert set(spec["required"]) == set(spec["properties"]), name
        return spec["properties"]

    assert set(recorded("Memory")) == fields(Memory)
    assert set(recorded("Hit")) == fields(Hit)
    assert set(recorded("Confidence")) == fields(Confidence)
    assert set(recorded("SearchResults")) == fields(SearchResults) | {"untrusted"}
    assert set(recorded("Page")) == fields(Page) | {"untrusted"}
    assert set(recorded("MemoryResult")) == {"memory", "untrusted"}
    assert set(recorded("Untrusted")) == {"frame", "fields"}
    # And they are what `to_dict` really writes.
    memory = memories.get(orchard["press"].id, track_access=False)
    assert set(memory.to_dict()) == set(recorded("MemoryResult"))
    assert set(memory.to_dict()["memory"]) == set(recorded("Memory"))
    found = memories.search("orchard", track_access=False).to_dict()
    assert set(found) == set(recorded("SearchResults"))
    assert set(found["hits"][0]) == set(recorded("Hit"))
    assert set(found["confidence"]) == set(recorded("Confidence"))
    assert set(memories.list().to_dict()) == set(recorded("Page"))
    # The closed sets of words are the ones the types declare.
    from typing import get_args, get_type_hints
    hints = get_type_hints(Memory)
    assert set(recorded("Memory")["lifecycle"]["enum"]) == set(get_args(hints["lifecycle"]))
    assert set(recorded("Memory")["status"]["enum"]) == set(get_args(hints["status"]))
    assert set(recorded("SearchResults")["embedder"]["enum"]) == set(
        get_args(get_type_hints(SearchResults)["embedder"]))
    assert set(recorded("Confidence")["level"]["enum"]) == set(
        get_args(get_type_hints(Confidence)["level"]))


def _closed_memories() -> Memories:
    """A memory API whose pool has been closed: every verb finds no database."""
    pool = open_pool(TEST_DATABASE_URL, max_size=1)
    memories = Memories(Engine.open(pool=pool, policy=LEGACY_POLICY, env=OFF))
    pool.close()
    return memories


# One row per line of the design's two error tables that a read route can reach:
# (what, the route it is recorded under or None for a path outside the file, status, code,
# the request as a function of the two clients).
def _search(c, **kw):
    return c.post("/v1/search", **kw)


ERROR_ROWS = [
    ("a body that does not parse", "/v1/search", 400, "invalid_json",
     lambda c, s, nid: _search(c, content=b'{"query": ', headers=JSON)),
    ("a body that is not an object", "/v1/search", 400, "invalid_json",
     lambda c, s, nid: _search(c, content=b'["orchard"]', headers=JSON)),
    ("NaN in a body", "/v1/search", 400, "invalid_json",
     lambda c, s, nid: _search(c, content=b'{"query": "x", "limit": NaN}', headers=JSON)),
    ("a body nested past reading", "/v1/search", 400, "invalid_json",
     lambda c, s, nid: _search(c, content=b"[" * 30000, headers=JSON)),
    ("a body that is not UTF-8", "/v1/search", 400, "invalid_json",
     lambda c, s, nid: _search(c, content=b'{"query": "\xff\xfe"}', headers=JSON)),
    ("no credential", "/v1/memories", 401, "unauthorized",
     lambda c, s, nid: s.get("/v1/memories")),
    ("a foreign Origin", "/v1/memories", 403, "forbidden",
     lambda c, s, nid: c.get("/v1/memories", headers={"origin": "https://evil.example"})),
    ("an id no memory has", "/v1/memories/{id}", 404, "not_found",
     lambda c, s, nid: c.get(f"/v1/memories/{uuid4()}")),
    ("an unknown route", None, 404, "not_found",
     lambda c, s, nid: c.get("/v1/entities")),
    ("a method the route does not have", None, 405, "method_not_allowed",
     lambda c, s, nid: c.delete("/v1/search")),
    ("a body past the cap", "/v1/search", 413, "too_large",
     lambda c, s, nid: _search(c, content=b'{"query": "' + b"a" * MAX_BODY + b'"}',
                               headers=JSON)),
    ("a body that is not JSON by its type", "/v1/search", 415, "unsupported_media_type",
     lambda c, s, nid: _search(c, content=b'{"query": "x"}',
                               headers={"content-type": "text/plain"})),
    ("a body with no type", "/v1/search", 415, "unsupported_media_type",
     lambda c, s, nid: _search(c, content=b'{"query": "x"}')),
    ("a foreign Host", "/v1/memories", 421, "misdirected",
     lambda c, s, nid: c.get("/v1/memories", headers={"host": "evil.example"})),
    ("an unknown field in a body", "/v1/search", 422, "invalid_request",
     lambda c, s, nid: _search(c, json={"query": "x", "scope": "team-a"})),
    ("an unknown field in a query string", "/v1/memories", 422, "invalid_request",
     lambda c, s, nid: c.get("/v1/memories?scope=team-a")),
    ("a missing field", "/v1/search", 422, "invalid_request",
     lambda c, s, nid: _search(c, json={"limit": 3})),
    ("a blank query", "/v1/search", 422, "invalid_request",
     lambda c, s, nid: _search(c, json={"query": "   "})),
    ("an id that is not one", "/v1/memories/{id}", 422, "invalid_request",
     lambda c, s, nid: c.get("/v1/memories/not-an-id")),
    ("a cursor that is not one", "/v1/memories", 422, "invalid_request",
     lambda c, s, nid: c.get("/v1/memories?cursor=abc")),
]


@pytest.mark.parametrize("what, recorded_under, status, code, send", ERROR_ROWS,
                         ids=[row[0] for row in ERROR_ROWS])
def test_each_error_has_its_status_and_code(memories, orchard, what, recorded_under,
                                            status, code, send):
    http, env = with_secret()
    response = send(client(build(memories)), client(build(memories, http, env)),
                    orchard["gate"].id)
    body = _error(response, status, code)
    if recorded_under is None:
        assert problems(body, schema_named("Error")) == []
    else:
        method = "POST" if recorded_under == "/v1/search" else "GET"
        assert problems(body, response_schema(recorded_under, method, status)) == [], what
    assert response.headers["cache-control"] == "no-store"
    if status == 401:
        assert response.headers["www-authenticate"] == "Bearer"
    if status == 405:
        assert response.headers["allow"] == "POST"


def test_the_facades_failures_have_their_statuses(kb, pool, monkeypatch, engine_log):
    """The two rows a healthy database never shows: a fault inside a verb is 500
    `internal`, and a database that cannot be reached is 503 `unavailable` with
    `Retry-After: 1`. Neither message says more than that."""
    def boom(*args, **kwargs):
        raise KeyError(f"lost {CANARY}")

    broken = Memories(Engine.open(pool=pool, policy=LEGACY_POLICY, env=OFF))
    monkeypatch.setattr(broken._kb, "search", boom)
    response = client(build(broken)).post("/v1/search", json={"query": "orchard"})
    body = _error(response, 500, "internal")
    assert problems(body, response_schema("/v1/search", "POST", 500)) == []
    assert CANARY not in response.text and "KeyError" not in response.text

    for send in (lambda c: c.post("/v1/search", json={"query": "orchard"}),
                 lambda c: c.get(f"/v1/memories/{uuid4()}"),
                 lambda c: c.get("/v1/memories")):
        response = send(client(build(_closed_memories())))
        body = _error(response, 503, "unavailable")
        assert response.headers["retry-after"] == "1"
    assert problems(body, response_schema("/v1/memories", "GET", 503)) == []
    # Every status the file lists for a route is one of the design's, and every error
    # response it defines pins one code.
    codes = {name: resolve(answer)["content"]["application/json"]["schema"]["allOf"][1][
        "properties"]["error"]["properties"]["code"]["const"]
        for name, answer in DOCUMENT["components"]["responses"].items()}
    assert sorted(codes.values()) == sorted(schema_named("Error")["properties"]["error"][
        "properties"]["code"]["enum"])
    assert codes == {
        "InvalidJson": "invalid_json", "Unauthorized": "unauthorized",
        "Forbidden": "forbidden", "NotFound": "not_found",
        "MethodNotAllowed": "method_not_allowed", "TooLarge": "too_large",
        "UnsupportedMediaType": "unsupported_media_type", "Misdirected": "misdirected",
        "InvalidRequest": "invalid_request", "Busy": "busy", "Internal": "internal",
        "Unavailable": "unavailable"}
    listed = {(path, method, status): answer["$ref"].rsplit("/", 1)[1]
              for path, item in DOCUMENT["paths"].items() for method, op in item.items()
              for status, answer in op["responses"].items() if status != "200"}
    by_status = {"400": "InvalidJson", "401": "Unauthorized", "403": "Forbidden",
                 "404": "NotFound", "405": "MethodNotAllowed", "413": "TooLarge",
                 "415": "UnsupportedMediaType", "421": "Misdirected",
                 "422": "InvalidRequest", "429": "Busy", "500": "Internal",
                 "503": "Unavailable"}
    for (path, method, status), name in listed.items():
        assert by_status[status] == name, (path, status)


# ---- what the routes answer -------------------------------------------------------------------

@pytest.mark.parametrize("asked", [
    {"query": "orchard gate"},
    {"query": "orchard", "under": "orchard.notes", "limit": 1},
    {"query": "press screw", "tags": ["repairs"], "include_dead": False},
    {"query": "orchard", "source": "agent", "since": "2000-01-01T00:00:00+00:00",
     "until": "2999-01-01T00:00:00"},
    {"query": "a word nothing holds: zyzzyva"},
], ids=["plain", "under-and-limit", "tags", "source-and-window", "no-match"])
def test_http_search_equals_python_search(api, memories, orchard, asked):
    from datetime import datetime

    over_http = api.post("/v1/search", json={**asked, "track_access": False})
    assert over_http.status_code == 200, over_http.text
    arguments = dict(asked)
    query = arguments.pop("query")
    for name in ("since", "until"):
        if name in arguments:
            arguments[name] = datetime.fromisoformat(arguments[name])
    in_python = memories.search(query, track_access=False, **arguments)
    assert _normal(over_http.json()) == _normal(json.loads(json.dumps(in_python.to_dict())))
    raw = api.post("/v1/search?frames=false", json={**asked, "track_access": False})
    assert raw.json() == json.loads(json.dumps(in_python.to_dict(frames=False)))


def test_get_and_list_are_the_python_verbs(api, memories, orchard):
    nid = orchard["press"].id
    got = api.get(f"/v1/memories/{nid}?track_access=false")
    assert _normal(got.json()) == _normal(json.loads(json.dumps(
        memories.get(nid, track_access=False).to_dict())))
    # A listing, page by page, is the Python listing page by page.
    seen, cursor = [], None
    while True:
        page = api.get("/v1/memories", params={"under": "orchard", "limit": 2,
                                               **({"cursor": cursor} if cursor else {})})
        assert page.status_code == 200, page.text
        body = page.json()
        expected = memories.list(under="orchard", limit=2, cursor=cursor)
        assert _normal(body) == _normal(json.loads(json.dumps(expected.to_dict())))
        seen += [item["key"] for item in body["items"]]
        cursor = body["next_cursor"]
        if cursor is None:
            break
    assert sorted(seen) == ["orchard:bees", "orchard:gate", "orchard:press"]
    # `tags` given twice is two tags, and a memory must carry both.
    both = api.get("/v1/memories?tags=orchard&tags=repairs").json()
    assert sorted(item["key"] for item in both["items"]) == ["orchard:gate", "orchard:press"]
    # An id that names a folder is no memory.
    folder = memories.engine.kb.get_by_path("orchard")
    assert folder is not None and folder.type == "folder"
    _error(api.get(f"/v1/memories/{folder.id}"), 404, "not_found")


def test_a_time_without_a_zone_is_utc(api, memories, orchard):
    at = memories.get(orchard["gate"].id, track_access=False).at
    naive = at.replace(tzinfo=None).isoformat()
    def found(**window) -> list[str]:
        body = api.post("/v1/search", json={"query": "orchard gate", "track_access": False,
                                            **window}).json()
        return [hit["memory"]["key"] for hit in body["hits"]]
    assert "orchard:gate" in found(since=naive)                 # since <= at
    assert "orchard:gate" not in found(until=naive)             # at < until
    assert found(since=naive) == found(since=at.isoformat())
    for bad in ("yesterday", "", "2026-13-45"):
        _error(api.post("/v1/search", json={"query": "x", "since": bad}), 422,
               "invalid_request")


def test_responses_are_framed_unless_asked_raw(api, orchard):
    nid = orchard["press"].id
    framed = api.get(f"/v1/memories/{nid}").json()
    frame = framed["untrusted"]["frame"]
    assert re.fullmatch("[0-9a-f]{8}", frame)
    assert framed["untrusted"]["fields"] == ["content", "summary"]
    assert framed["memory"]["content"] == (
        f"<untrusted-{frame}>The cider press needs a new oak screw before October."
        f"</untrusted-{frame}>")
    assert framed["memory"]["summary"] == f"<untrusted-{frame}>Press repair.</untrusted-{frame}>"
    assert framed["memory"]["title"] == "The press"             # a label, never framed
    raw = api.get(f"/v1/memories/{nid}?frames=false").json()
    assert raw["untrusted"] == {"frame": None, "fields": ["content", "summary"]}
    assert raw["memory"]["content"] == "The cider press needs a new oak screw before October."
    assert api.get(f"/v1/memories/{nid}?frames=true").json()["untrusted"]["frame"]
    # The same default on the two other routes.
    found = api.post("/v1/search", json={"query": "cider press"}).json()
    assert found["untrusted"]["fields"] == ["content", "summary", "snippet"]
    assert found["hits"][0]["memory"]["content"].startswith(
        f"<untrusted-{found['untrusted']['frame']}>")
    assert api.post("/v1/search?frames=false",
                    json={"query": "cider press"}).json()["untrusted"]["frame"] is None
    listed = api.get("/v1/memories?under=orchard").json()
    assert all(item["content"].startswith(f"<untrusted-{listed['untrusted']['frame']}>")
               for item in listed["items"])
    assert api.get("/v1/memories?frames=false").json()["untrusted"]["frame"] is None
    # `frames` is spelt one way.
    for spelling in ("0", "1", "no", "False", "TRUE", ""):
        _error(api.get(f"/v1/memories?frames={spelling}"), 422, "invalid_request")


def test_unknown_fields_are_refused_by_our_code(api, orchard):
    """`scope` is the word a later version may give meaning to. A client that sends it
    to this version must be told, never answered with unscoped data. The refusal is the
    request models' own, exercised here directly as well as through the routes."""
    from pydantic import ValidationError

    for model, good in ((schema.SearchBody, {"query": "orchard"}), (schema.SearchQuery, {}),
                        (schema.GetQuery, {}), (schema.ListQuery, {}), (schema.NoQuery, {})):
        assert model.model_validate(good) is not None
        with pytest.raises(ValidationError) as refused:
            model.model_validate({**good, "scope": "team-a"})
        assert [error["type"] for error in refused.value.errors()] == ["extra_forbidden"]
        assert model.model_config["extra"] == "forbid"
    assert schema.query_mapping(b"scope=team-a&limit=5", schema.ListQuery) == {
        "scope": "team-a", "limit": "5"}
    nid = orchard["gate"].id
    for response in (api.post("/v1/search", json={"query": "orchard", "scope": "team-a"}),
                     api.post("/v1/search?scope=team-a", json={"query": "orchard"}),
                     api.get(f"/v1/memories/{nid}?scope=team-a"),
                     api.get("/v1/memories?scope=team-a"),
                     api.get("/v1/openapi.json?scope=team-a")):
        body = _error(response, 422, "invalid_request")
        assert "team-a" not in response.text and "hits" not in body and "items" not in body
    # No handler declares a parameter a framework could parse: each takes the request.
    import inspect
    for route in build(Stand()).routes:
        assert list(inspect.signature(route.endpoint).parameters) == ["request"], route.path


def test_no_parameter_or_field_is_called_scope():
    """Scopes are designed and not built. Until they are, the word names nothing a
    client, an operator or a caller of this package can set."""
    names: set[str] = set()
    for model in (schema.SearchBody, schema.SearchQuery, schema.GetQuery, schema.ListQuery,
                  schema.NoQuery, Http):
        names |= set(model.model_fields)
    for cls in (auth.Caller, auth.Plan):
        names |= {field.name for field in dataclasses.fields(cls)}

    def walk(node) -> None:
        if isinstance(node, dict):
            names.update(node.get("properties", {}))
            if "name" in node and "in" in node:
                names.add(node["name"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(DOCUMENT)
    for path in sorted(PACKAGE.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                arguments = node.args
                names |= {a.arg for a in (*arguments.posonlyargs, *arguments.args,
                                          *arguments.kwonlyargs)}
                names |= {a.arg for a in (arguments.vararg, arguments.kwarg) if a}
    assert len(names) > 40, "the scan found too little to mean anything"
    assert sorted(name for name in names if "scope" in name.lower()) == []


def test_the_limits_are_enforced_with_their_documented_errors(api, orchard):
    at_most = "q" * schema.QUERY_MAX_CHARS
    assert api.post("/v1/search", json={"query": at_most}).status_code == 200
    _error(api.post("/v1/search", json={"query": at_most + "q"}), 422, "invalid_request")
    assert schema.QUERY_MAX_CHARS == 4000 and MAX_BODY == 64 * 1024
    assert (SEARCH_LIMIT_MAX, LIST_LIMIT_MAX) == (50, 100)
    for limit, status in ((1, 200), (50, 200), (0, 422), (51, 422), (-1, 422), (2.0, 422),
                          ("5", 422), (True, 422), (None, 422)):
        response = api.post("/v1/search", json={"query": "orchard", "limit": limit})
        assert response.status_code == status, limit
    for limit, status in (("1", 200), ("100", 200), ("0", 422), ("101", 422), ("-1", 422),
                          ("5.0", 422), ("+5", 422), (" 5", 422), ("", 422), ("9" * 40, 422)):
        assert api.get("/v1/memories", params={"limit": limit}).status_code == status, limit
    # A JSON string is never read as a number or a flag, and the reverse.
    for wrong in ({"query": 5}, {"query": "x", "track_access": "false"},
                  {"query": "x", "include_dead": 0}, {"query": "x", "tags": "orchard"},
                  {"query": "x", "tags": [1]}, {"query": "x", "under": 3}):
        _error(api.post("/v1/search", json=wrong), 422, "invalid_request")
    # A body of exactly the cap is read; one byte more is not.
    pad = MAX_BODY - len(b'{"query":"orchard","kind":""}')
    exact = b'{"query":"orchard","kind":"' + b"k" * pad + b'"}'
    assert len(exact) == MAX_BODY
    assert api.post("/v1/search", content=exact, headers=JSON).status_code == 200
    over = api.post("/v1/search", content=exact[:-2] + b'k"}', headers=JSON)
    _error(over, 413, "too_large")
    # The media type is matched as a type: parameters and case do not matter.
    for sent in ("application/json; charset=utf-8", "Application/JSON"):
        assert api.post("/v1/search", content=b'{"query":"orchard"}',
                        headers={"content-type": sent}).status_code == 200
    for sent in ("application/jsonx", "text/json", "application/x-www-form-urlencoded"):
        _error(api.post("/v1/search", content=b'{"query":"orchard"}',
                        headers={"content-type": sent}), 415, "unsupported_media_type")


def test_an_oversized_body_is_refused_before_it_is_read():
    """By its declared length, with not one byte read; and for a body that declares no
    length, as soon as what has arrived passes the cap, with the rest never asked for."""
    async def scenario():
        app = build(Stand())

        async def never() -> dict:
            raise AssertionError("the body was read")

        status, _, body = await call(app, "POST", "/v1/search", receive=never, headers={
            **JSON, "content-length": str(MAX_BODY + 1)})
        assert status == 413 and json.loads(body)["error"]["code"] == "too_large"

        chunks = [{"type": "http.request", "body": b"a" * 40_000, "more_body": True}
                  for _ in range(5)]
        asked = []

        async def trickle() -> dict:
            asked.append(1)
            return chunks.pop(0)

        status, _, body = await call(app, "POST", "/v1/search", receive=trickle,
                                     headers=JSON)
        assert status == 413 and json.loads(body)["error"]["code"] == "too_large"
        assert len(asked) == 2, "it read past the chunk that crossed the cap"

    run(scenario)


def test_a_message_never_repeats_what_a_request_sent(api, orchard, never_logged):
    """Every refusal, with the same marked text in the place that is wrong. It comes
    back in no body, and is written to no log record."""
    nid = orchard["gate"].id
    refused = [
        api.post("/v1/search", json={"query": "x", CANARY: 1}),
        api.post("/v1/search", json={"query": "x", "under": f"bad path {CANARY}"}),
        api.post("/v1/search", json={"query": "x", "tags": [f"{CANARY}\x00"]}),
        api.post("/v1/search", json={"query": "x", "since": CANARY}),
        api.post("/v1/search", json={"query": "x", "limit": CANARY}),
        api.post("/v1/search", json={"query": {"deep": CANARY}}),
        api.post("/v1/search", content=f'{{"query": "{CANARY}"'.encode(), headers=JSON),
        api.post("/v1/search", content=f'"{CANARY}"'.encode(), headers=JSON),
        api.post("/v1/search", content=CANARY.encode(), headers={"content-type": CANARY}),
        api.post(f"/v1/search?frames={CANARY}", json={"query": "x"}),
        api.post(f"/v1/search?{CANARY}=1", json={"query": "x"}),
        api.get(f"/v1/memories/{CANARY}"),
        api.get(f"/v1/memories/{nid}?track_access={CANARY}"),
        api.get(f"/v1/memories?cursor={CANARY}"),
        api.get(f"/v1/memories?limit={CANARY}"),
        api.get(f"/v1/memories?under={CANARY}.%20"),
        api.get(f"/v1/memories?kind=a&kind={CANARY}"),
        api.get(f"/v1/memories?kind=%ff{CANARY}"),
        api.get(f"/v1/{CANARY}"),
        api.put(f"/v1/memories/{CANARY}"),
        api.get("/v1/memories", headers={"host": f"{CANARY}.example"}),
        api.get("/v1/memories", headers={"origin": f"https://{CANARY}.example"}),
    ]
    for response in refused:
        assert 400 <= response.status_code < 500, response.text
        assert CANARY not in response.text, response.text
        assert set(response.json()) == {"error"}
        assert CANARY not in "".join(f"{k}{v}" for k, v in response.headers.items())
    never_logged(CANARY)


def test_search_text_never_reaches_the_logs(api, memories, orchard, monkeypatch,
                                            never_logged):
    """Not from a search that works, not from one the facade refuses, and not from one
    that fails in this package with the query in the exception's own message."""
    query = f"where is the {CANARY} kept"
    assert api.post("/v1/search", json={"query": query, "under": "orchard"}).status_code == 200
    assert api.post("/v1/search", json={"query": query, "under": "not a path"}
                    ).status_code == 422
    assert api.get(f"/v1/memories?under=orchard&tags={CANARY}&kind={CANARY}").status_code == 200

    def explode(memories, asked, *rest):
        raise RuntimeError(f"cannot search for {asked.query}")

    monkeypatch.setattr(app_module, "_search", explode)
    failed = api.post("/v1/search", json={"query": query})
    assert failed.status_code == 500 and CANARY not in failed.text
    records = never_logged(CANARY, "orchard")
    ours = [(r.levelname, r.getMessage()) for r in records if r.name == LOGGER]
    # One line per request, and one more for the failure: its class and where it was
    # raised, never its message.
    assert [level for level, _ in ours] == ["INFO", "INFO", "INFO", "ERROR", "INFO"]
    assert re.fullmatch(r"POST /v1/search 200 \d+\.\dms loopback", ours[0][1])
    assert re.fullmatch(r"POST /v1/search 422 \d+\.\dms loopback", ours[1][1])
    assert re.fullmatch(r"GET /v1/memories 200 \d+\.\dms loopback", ours[2][1])
    assert ours[3][1].startswith("POST /v1/search failed: RuntimeError\n")
    assert "in explode" in ours[3][1] and query not in ours[3][1]
    assert re.fullmatch(r"POST /v1/search 500 \d+\.\dms loopback", ours[4][1])


def test_the_request_line_names_the_route_and_never_the_path(api, orchard, engine_log):
    nid = orchard["bees"].id
    api.get(f"/v1/memories/{nid}?frames=false")
    api.get("/healthz")
    api.get("/some/other/place?x=1")
    lines = [message for level, message in engine_log(LOGGER) if level == "INFO"]
    assert [re.sub(r"\d+\.\dms", "Nms", line) for line in lines] == [
        "GET /v1/memories/{id} 200 Nms loopback",
        "GET /healthz 200 Nms -",
        "GET other 404 Nms loopback"]
    assert str(nid) not in "".join(lines)


def test_healthz_needs_no_credential_and_no_database():
    http, env = with_secret()
    for app in (build(_closed_memories()), build(_closed_memories(), http, env)):
        response = client(app).get("/healthz?anything=at-all")
        assert response.status_code == 200 and response.json() == {"ok": True}
        assert problems(response.json(), response_schema("/healthz", "GET", 200)) == []


def test_write_routes_are_absent(api, memories, orchard, pool):
    def rows() -> list:
        with pool.connection() as conn:
            return conn.execute("SELECT id, content_hash, updated_at, path::text FROM nodes "
                                "ORDER BY id").fetchall()

    before = rows()
    nid = orchard["gate"].id
    attempts = [
        api.post("/v1/memories", json={"content": "a new memory", "key": "new:1"}),
        api.put("/v1/memories", json={"content": "a new memory"}),
        api.patch(f"/v1/memories/{nid}", json={"content": "changed"}),
        api.put(f"/v1/memories/{nid}", json={"content": "changed"}),
        api.post(f"/v1/memories/{nid}", json={"content": "changed"}),
        api.delete(f"/v1/memories/{nid}"),
        api.delete("/v1/memories"),
        api.post("/v1/add", json={"content": "a new memory"}),
        api.post("/v1/memories/delete", json={"id": str(nid)}),
    ]
    for response in attempts:
        assert response.status_code in (404, 405), (response.request.method,
                                                    response.request.url, response.text)
        assert response.json()["error"]["code"] in ("not_found", "method_not_allowed")
    assert rows() == before
    # No method but GET and POST is recorded or served anywhere.
    assert {method for item in DOCUMENT["paths"].values() for method in item} == {"get", "post"}
    assert [path for path, method in ROUTES if method == "POST"] == ["/v1/search"]
    # And the package never calls a write verb of the facade.
    called = {node.func.attr for path in PACKAGE.glob("*.py")
              for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    assert called & {"search", "get", "list"} == {"search", "get", "list"}
    assert not called & {"add", "update", "delete", "upsert", "add_note", "move"}


def test_tracking_follows_the_request(api, memories, orchard, pool):
    def accesses(nid) -> int:
        with pool.connection() as conn:
            return conn.execute("SELECT access_count FROM nodes WHERE id = %s",
                                (nid,)).fetchone()["access_count"]

    nid = orchard["press"].id
    api.get(f"/v1/memories/{nid}?track_access=false")
    api.post("/v1/search", json={"query": "cider press", "track_access": False})
    api.get("/v1/memories")                                     # a listing never tracks
    assert accesses(nid) == 0
    api.get(f"/v1/memories/{nid}")
    assert accesses(nid) == 1
    api.post("/v1/search", json={"query": "cider press"})
    assert accesses(nid) == 2


# ---- the event loop keeps turning -------------------------------------------------------------

def test_a_large_search_does_not_stall_the_listener(monkeypatch):
    """The whole of a response (the verb, `to_dict`, the JSON encoding) is one function,
    run on the worker pool. Held open there, the listener goes on answering `/healthz`
    and the search stays pending; the loop turned the whole time."""
    async def scenario():
        held = Held(value=b'{"hits":[]}')
        monkeypatch.setattr(app_module, "_search", held)
        app = build(Stand(), workers=2)
        searching = asyncio.create_task(call(
            app, "POST", "/v1/search", headers=JSON, body=b'{"query":"orchard"}'))
        assert await turns_while_held(held, searching) == TURNS
        for _ in range(5):
            status, _, body = await call(app, "GET", "/healthz")
            assert status == 200 and body == b'{"ok":true}'
            assert held.holding and not searching.done()
        held.release.set()
        status, _, body = await searching
        assert (status, body) == (200, held.value)
        assert held.threads[0].startswith(THREAD_NAME_PREFIX)

    run(scenario)


def test_a_response_is_fetched_framed_and_encoded_off_the_loop(memories, orchard,
                                                               monkeypatch):
    """With the real verbs: `to_dict`, which frames, and the encoding of every success
    body run in a worker of the memory API's own pool, never on the loop's thread."""
    where: list[tuple[str, str]] = []
    for cls in (SearchResults, Memory, Page):
        inner = cls.to_dict

        def to_dict(self, *, frames=True, _inner=inner, _name=cls.__name__):
            where.append((f"{_name}.to_dict", threading.current_thread().name))
            return _inner(self, frames=frames)

        monkeypatch.setattr(cls, "to_dict", to_dict)
    encode = app_module._encode

    def encoding(data):
        where.append(("encode", threading.current_thread().name))
        return encode(data)

    monkeypatch.setattr(app_module, "_encode", encoding)

    async def scenario():
        app = build(memories)                  # built after the patch: /healthz is encoded once here
        where.clear()
        loop_thread = threading.current_thread().name
        nid = orchard["gate"].id
        for method, target, body in (("POST", "/v1/search", b'{"query":"orchard"}'),
                                     ("GET", f"/v1/memories/{nid}", None),
                                     ("GET", "/v1/memories", None)):
            status, _, _ = await call(app, method, target, headers=JSON, body=body)
            assert status == 200
        return loop_thread

    loop_thread = run(scenario)
    assert [what for what, _ in where] == ["SearchResults.to_dict", "encode",
                                           "Memory.to_dict", "encode",
                                           "Page.to_dict", "encode"]
    for what, thread in where:
        assert thread.startswith(THREAD_NAME_PREFIX) and thread != loop_thread, what


def test_too_many_requests_in_flight_get_429(monkeypatch):
    async def scenario():
        held = Held(value=b'{"items":[]}')
        monkeypatch.setattr(app_module, "_list", held)
        app = build(Stand(), Http(enabled=True, max_inflight=1))
        first = asyncio.create_task(call(app, "GET", "/v1/memories"))
        await turns_while_held(held, first)
        status, headers, body = await call(app, "GET", "/v1/memories")
        assert status == 429 and headers["retry-after"] == "1"
        assert json.loads(body)["error"]["code"] == "busy"
        assert problems(json.loads(body), response_schema("/v1/memories", "GET", 429)) == []
        # The one in flight is every counted route's limit, and never the health check's.
        assert (await call(app, "POST", "/v1/search", headers=JSON,
                           body=b'{"query":"x"}'))[0] == 429
        assert (await call(app, "GET", "/healthz"))[0] == 200
        assert len(held.calls) == 1 and not first.done()
        held.release.set()
        assert (await first)[0] == 200
        # Its place is free again, also after a request that ended in an error.
        assert (await call(app, "GET", "/v1/memories?limit=0"))[0] == 422
        assert (await call(app, "GET", "/v1/memories"))[0] == 200

    run(scenario)


# ---- what the package is made of --------------------------------------------------------------

def _imports(path: Path) -> set[str]:
    """The top-level names a module imports, anywhere in it."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_only_the_application_and_the_process_import_the_web_packages():
    web = {"fastapi", "starlette", "uvicorn"}
    importing = {path.name: _imports(path) & web for path in PACKAGE.glob("*.py")}
    assert {name for name, found in importing.items() if found} == {"app.py", "__main__.py"}
    assert importing["__main__.py"] == {"uvicorn"}
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    # What decides whether the listener may start needs nothing but the standard library
    # and the engine: `kb serve` imports it on an install without the server extra.
    assert _imports(PACKAGE / "auth.py") - stdlib == {"kb_core"}
    assert _imports(PACKAGE / "__init__.py") - stdlib == set()
    assert _imports(PACKAGE / "schema.py") - stdlib == {"kb_core", "pydantic"}
    assert sorted(path.name for path in PACKAGE.iterdir() if path.name != "__pycache__") == [
        "__init__.py", "__main__.py", "app.py", "auth.py", "openapi_v1.json", "schema.py"]


def test_the_listener_holds_no_sql_and_opens_no_second_engine():
    """Every read goes through the facade: no statement, no connection, no pool and no
    `KnowledgeBase` of this package's own."""
    forbidden = {"execute", "executemany", "connection", "cursor", "ConnectionPool",
                 "KnowledgeBase", "open_pool"}
    for path in sorted(PACKAGE.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        called = {node.func.attr if isinstance(node.func, ast.Attribute) else
                  getattr(node.func, "id", "") for node in ast.walk(tree)
                  if isinstance(node, ast.Call)}
        assert not called & forbidden, path.name
        assert not _imports(path) & {"psycopg", "psycopg_pool"}, path.name
    # The one engine is opened by the process, through the helper every entry point uses.
    main_source = (PACKAGE / "__main__.py").read_text(encoding="utf-8")
    assert main_source.count("open_or_exit(") == 1
    assert "open_or_exit(" not in (PACKAGE / "app.py").read_text(encoding="utf-8")
