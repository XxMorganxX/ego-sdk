"""The HTTP read and search API as an application: `build_api`.

    POST /v1/search            the parameters of Memories.search, as a JSON object
    GET  /v1/memories/{id}     one memory
    GET  /v1/memories          one page of a listing
    GET  /v1/openapi.json      the recorded schema file
    GET  /healthz              {"ok": true}; no credential, no database

There is no write route, and no /docs or generated schema.

**A request passes the gate before any route sees it.** The gate is one ASGI wrapper
around the application. In order, it:

1. applies the `Host` and `Origin` guard where the plan has no secret (421, 403);
2. authenticates every path but `/healthz` (401, the same body for every reason, and one
   WARNING line with the method, the route and the reason, never the credential);
3. counts the request in flight and answers 429 past `max_inflight` (`/healthz` is not
   counted);
4. hands the request on with its `Caller`.

So a request that is denied has had none of its body read, and an unknown path is
answered 401 before it is answered 404. The gate also opens the request's span, writes
its one INFO line (method, route template, status, duration, caller id; never the URL,
which carries paths and tags) and turns anything a route lets escape into a 500 with the
one error shape.

**Nothing in a request is parsed by a framework feature.** A handler takes the raw
request, reads the body under a cap, parses it with `json` and validates it with the
models of `kb_core.httpapi.schema`; a query string goes through the same kind of model.
The verb, `to_dict` and the JSON encoding run in one call on the worker pool of
`AsyncMemories`, so framing a large result never runs on the event loop.

**Every error is `{"error": {"code": ..., "message": ...}}`**, the framework's own 404
and 405 included. A message is a fixed sentence: it never repeats a value the request
sent. The one answer that is not this module's is the server's own reply to bytes that
are not HTTP (uvicorn's `400 Invalid HTTP request received.`, a request line or headers
past its limit among them), which is sent before any application runs.

FastAPI and Starlette come with the `server` extra; without them this module imports and
`build_api` raises the one-line `MissingExtra`. `Caller`, `Authenticator`, `memories_for`
and `build_api` are internal and may change.
"""
from __future__ import annotations

import json
import time
import traceback
from collections.abc import Awaitable, Callable, MutableMapping
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ValidationError

from kb_core import extras, telemetry
from kb_core.config.models import Http
from kb_core.httpapi import auth, log, schema
from kb_core.memories.aio import AsyncMemories
from kb_core.memories.errors import MemoriesError
from kb_core.memories.facade import Memories

try:
    from fastapi import FastAPI
    from starlette.exceptions import HTTPException
    from starlette.requests import Request
    from starlette.responses import Response
except ModuleNotFoundError as error:
    FastAPI = HTTPException = Request = Response = extras.stand_in(
        "server", "the HTTP API", error)

# The largest request body, in bytes. Checked against Content-Length before anything is
# read, and against what has arrived while it is read.
MAX_BODY = 64 * 1024

# The routes, as the log line and the span name them. A path outside them is `other`.
SEARCH, MEMORY, MEMORIES = "/v1/search", "/v1/memories/{id}", "/v1/memories"
SCHEMA, HEALTH = "/v1/openapi.json", auth.HEALTH_PATH

# Status for each code of `kb_core.memories.errors`.
_STATUS = {"internal": 500, "invalid_request": 422, "too_large": 413, "not_found": 404,
           "conflict": 409, "unavailable": 503}
# The sentence sent for a failure whose own message is the server's business.
_INTERNAL = "the request failed on the server; the cause is logged there"
_UNAVAILABLE = "the database could not be reached in time; try again"
_RETRY = (("retry-after", "1"),)

# Where the gate leaves the request's `Caller` for the handlers.
_CALLER = "kb_core.httpapi.caller"

_ASGI = MutableMapping[str, Any]
_Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]
_Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
_Header = tuple[str, str]


class Refusal(Exception):
    """A request this listener answers with an error: its status, its code, the
    sentence, and any header the answer carries."""

    def __init__(self, status: int, code: str, message: str,
                 headers: tuple[_Header, ...] = ()) -> None:
        super().__init__(code)
        self.status, self.code, self.message, self.headers = status, code, message, headers


def route_template(path: str) -> str:
    """The route a path belongs to, or `other`. Never the path itself: a memory's id is
    not written to a log line or a span."""
    if path in (SEARCH, MEMORIES, SCHEMA, HEALTH):
        return path
    head, _, last = path.rpartition("/")
    if head == MEMORIES and last:
        return MEMORY
    return telemetry.OTHER


def _encode(data: object) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _error_body(code: str, message: str) -> bytes:
    return _encode({"error": {"code": code, "message": message}})


def _json(body: bytes, status: int = 200, headers: tuple[_Header, ...] = ()) -> Response:
    # no-store: a response holds memories, and no cache between here and the caller
    # should keep one.
    return Response(body, status_code=status, media_type="application/json",
                    headers={"cache-control": "no-store", **dict(headers)})


def _refused(refusal: Refusal) -> Response:
    return _json(_error_body(refusal.code, refusal.message), refusal.status,
                 refusal.headers)


def _outcome(status: int) -> str:
    if status >= 500:
        return telemetry.ERROR
    return telemetry.REFUSED if status >= 400 else telemetry.OK


def _fault(method: str, template: str, exc: BaseException) -> None:
    """One ERROR line for a failure nothing expected: the class and where it was raised.
    The exception's own message is left out, because it can repeat what a request sent."""
    log.error("%s %s failed: %s\n%s", method, template, type(exc).__name__,
              "".join(traceback.format_tb(exc.__traceback__)).rstrip())


class Gate:
    """The ASGI wrapper every request passes: guard, credential, in-flight count, span
    and log line. See the module docstring for the order and why."""

    def __init__(self, app: Any, *, plan: auth.Plan, max_inflight: int) -> None:
        self._app = app
        self._plan = plan
        self._max_inflight = max_inflight
        self._inflight = 0

    async def __call__(self, asgi: _ASGI, receive: _Receive, send: _Send) -> None:
        if asgi["type"] != "http":
            await self._app(asgi, receive, send)
            return
        method, template = str(asgi["method"]), route_template(asgi["path"])
        began = time.monotonic()
        sent = {"status": 0, "caller": "-"}

        async def watched(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.start":
                sent["status"] = int(message["status"])
            await send(message)

        with telemetry.span(telemetry.SPAN_HTTP_REQUEST) as span:
            span.set(telemetry.ATTR_HTTP_ROUTE, template)
            try:
                await self._pass(asgi, receive, watched, method, template, sent)
            except Exception as exc:
                _fault(method, template, exc)
                if not sent["status"]:
                    await self._answer(watched, Refusal(500, "internal", _INTERNAL))
            span.set(telemetry.ATTR_OUTCOME, _outcome(int(sent["status"])))
        log.info("%s %s %s %.1fms %s", method, template, sent["status"],
                 (time.monotonic() - began) * 1000, sent["caller"])

    async def _pass(self, asgi: _ASGI, receive: _Receive, send: _Send, method: str,
                    template: str, sent: dict[str, Any]) -> None:
        headers: auth.Headers = asgi["headers"]
        if self._plan.guarded:
            if not auth.host_allowed(headers):
                await self._answer(send, Refusal(
                    421, "misdirected", "this listener answers only to a loopback Host"))
                return
            if not auth.origin_allowed(headers):
                await self._answer(send, Refusal(
                    403, "forbidden", "this listener answers no request from another "
                                      "origin"))
                return
        if asgi["path"] == HEALTH:
            await self._app(asgi, receive, send)
            return
        caller = self._plan.authenticate(headers)
        if caller is None:
            log.warning("denied %s %s: %s", method, template, auth.denial_reason(headers))
            await self._answer(send, Refusal(
                401, "unauthorized", "a valid credential is required",
                (("www-authenticate", "Bearer"),)))
            return
        sent["caller"] = caller.id
        if self._inflight >= self._max_inflight:
            await self._answer(send, Refusal(
                429, "busy", "too many requests are in flight; try again", _RETRY))
            return
        asgi[_CALLER] = caller
        self._inflight += 1
        try:
            await self._app(asgi, receive, send)
        finally:
            self._inflight -= 1

    @staticmethod
    async def _answer(send: _Send, refusal: Refusal) -> None:
        body = _error_body(refusal.code, refusal.message)
        headers = [(b"content-type", b"application/json"),
                   (b"content-length", str(len(body)).encode("ascii")),
                   (b"cache-control", b"no-store")]
        headers += [(name.encode("ascii"), value.encode("ascii"))
                    for name, value in refusal.headers]
        await send({"type": "http.response.start", "status": refusal.status,
                    "headers": headers})
        await send({"type": "http.response.body", "body": body})


# ---- reading a request ----------------------------------------------------------------------

def _invalid(model: type[BaseModel], exc: ValidationError) -> Refusal:
    """A model's first complaint as a fixed sentence. It names a field only when the
    field is one the model declares: a name the request invented is never repeated, and
    neither is any value."""
    first = exc.errors(include_url=False, include_context=False, include_input=False)[0]
    name = first["loc"][0] if first["loc"] else None
    if first["type"] == "extra_forbidden" or name not in model.model_fields:
        return Refusal(422, "invalid_request",
                       "the request has a field this API does not know")
    if first["type"] == "missing":
        return Refusal(422, "invalid_request", f"{name} is required")
    return Refusal(422, "invalid_request",
                   f"{name} is not valid; GET {SCHEMA} says what it may be")


def _query(request: Request, model: type[schema._Request]) -> Any:
    try:
        mapping = schema.query_mapping(request.scope.get("query_string", b""), model)
    except schema.Repeated:
        raise Refusal(422, "invalid_request",
                      "a query parameter that takes one value is given more than "
                      "once") from None
    except ValueError:
        raise Refusal(422, "invalid_request",
                      "the query string cannot be read") from None
    try:
        return model.model_validate(mapping)
    except ValidationError as exc:
        raise _invalid(model, exc) from None


def _is_json(request: Request) -> bool:
    sent = request.headers.get("content-type", "")
    return sent.split(";", 1)[0].strip().lower() == "application/json"


def _too_large() -> Refusal:
    return Refusal(413, "too_large", f"the body is larger than {MAX_BODY} bytes")


async def _read_capped(request: Request) -> bytes:
    """The raw body, refused as soon as it passes `MAX_BODY`: by its declared length
    before a byte is read, and by what has arrived for a body that declared none."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_BODY:
        raise _too_large()
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BODY:
            raise _too_large()
        chunks.append(chunk)
    return b"".join(chunks)


def _no_constant(_name: str) -> object:
    raise ValueError("NaN and Infinity are not JSON")


def _object(raw: bytes) -> dict[str, Any]:
    """The body as a JSON object. `ValueError` covers bytes that are not UTF-8, text that
    is not JSON and a number too long to read; `RecursionError` a body nested past what
    the parser will follow."""
    try:
        parsed = json.loads(raw, parse_constant=_no_constant)
    except (ValueError, RecursionError):
        raise Refusal(400, "invalid_json", "the body is not JSON") from None
    if not isinstance(parsed, dict):
        raise Refusal(400, "invalid_json", "the body must be a JSON object")
    return parsed


def _moment(name: str, text: str | None) -> datetime | None:
    if text is None:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        raise Refusal(422, "invalid_request",
                      f"{name} must be an ISO 8601 date and time") from None


# ---- the work a worker does -------------------------------------------------------------------

def _search(memories: Memories, asked: schema.SearchBody, since: datetime | None,
            until: datetime | None, frames: bool) -> bytes:
    found = memories.search(
        asked.query, under=asked.under, tags=asked.tags, kind=asked.kind,
        source=asked.source, since=since, until=until, include_dead=asked.include_dead,
        limit=asked.limit, track_access=asked.track_access)
    return _encode(found.to_dict(frames=frames))


def _get(memories: Memories, id: str, track_access: bool, frames: bool) -> bytes | None:
    memory = memories.get(id, track_access=track_access)
    return None if memory is None else _encode(memory.to_dict(frames=frames))


def _list(memories: Memories, asked: schema.ListQuery) -> bytes:
    page = memories.list(under=asked.under, tags=asked.tags, kind=asked.kind,
                         source=asked.source, limit=asked.limit, cursor=asked.cursor)
    return _encode(page.to_dict(frames=asked.frames))


def _from_facade(exc: MemoriesError) -> Refusal:
    """A facade error as this listener answers it: by its code. What the caller got
    wrong is said in the facade's own sentence, which names an argument and never its
    value; a failure of the server's is said in a fixed one."""
    status = _STATUS.get(exc.code, 500)
    if status == 503:
        return Refusal(503, "unavailable", _UNAVAILABLE, _RETRY)
    if status >= 500:
        return Refusal(500, "internal", _INTERNAL)
    return Refusal(status, exc.code, str(exc))


_Handler = Callable[[Request], Awaitable[Response]]


def _answering(handler: _Handler) -> _Handler:
    """`handler` with every way it can fail turned into the one error shape."""

    async def answer(request: Request) -> Response:
        try:
            return await handler(request)
        except Refusal as refusal:
            return _refused(refusal)
        except MemoriesError as exc:
            return _refused(_from_facade(exc))
        except Exception as exc:
            _fault(request.method, route_template(request.scope["path"]), exc)
            return _refused(Refusal(500, "internal", _INTERNAL))

    return answer


def build_api(memories: AsyncMemories, plan: auth.Plan, http: Http) -> FastAPI:
    """The application, over one `AsyncMemories` and the plan `auth.bind_plan` made.

    `memories` stays the caller's: nothing here closes it. Its worker pool is where every
    verb runs and every response is rendered, so its `workers` is how many results are
    being fetched or rendered at once."""
    extras.require("server", "the HTTP API", "fastapi", "starlette")
    app = FastAPI(title="ego-OS HTTP API", docs_url=None, redoc_url=None, openapi_url=None)
    # A path with a slash too many is an unknown path, not a redirect to a known one.
    app.router.redirect_slashes = False
    recorded = schema.schema_bytes()
    healthy = _encode({"ok": True})

    def memories_for(caller: auth.Caller) -> AsyncMemories:
        """The memories this caller reads. One instance in this version, whoever asks:
        a later version decides it from the credential, never from a field a request
        can set."""
        return memories

    def caller_of(request: Request) -> auth.Caller:
        caller: auth.Caller = request.scope[_CALLER]
        return caller

    async def search(request: Request) -> Response:
        if not _is_json(request):
            raise Refusal(415, "unsupported_media_type",
                          "the body must be sent as application/json")
        frames = _query(request, schema.SearchQuery).frames
        raw = await _read_capped(request)
        body = _object(raw)
        try:
            asked = schema.SearchBody.model_validate(body)
        except ValidationError as exc:
            raise _invalid(schema.SearchBody, exc) from None
        since, until = _moment("since", asked.since), _moment("until", asked.until)
        api = memories_for(caller_of(request))
        return _json(await api._run(_search, api.sync, asked, since, until, frames))

    async def get(request: Request) -> Response:
        asked = _query(request, schema.GetQuery)
        api = memories_for(caller_of(request))
        body = await api._run(_get, api.sync, str(request.path_params["id"]),
                              asked.track_access, asked.frames)
        if body is None:
            raise Refusal(404, "not_found", "no memory has this id")
        return _json(body)

    async def list_(request: Request) -> Response:
        asked = _query(request, schema.ListQuery)
        api = memories_for(caller_of(request))
        return _json(await api._run(_list, api.sync, asked))

    async def recorded_schema(request: Request) -> Response:
        _query(request, schema.NoQuery)
        return _json(recorded)

    async def healthz(request: Request) -> Response:
        return _json(healthy)

    def route(path: str, handler: _Handler, method: str) -> None:
        app.add_api_route(path, _answering(handler), methods=[method],
                          response_model=None, include_in_schema=False)

    route(SEARCH, search, "POST")
    route(MEMORY, get, "GET")
    route(MEMORIES, list_, "GET")
    route(SCHEMA, recorded_schema, "GET")
    route(HEALTH, healthz, "GET")

    async def not_served(request: Request, exc: HTTPException) -> Response:
        """Starlette's own answers, in this API's shape: an unknown path, and a method
        a path does not have."""
        if exc.status_code == 404:
            return _refused(Refusal(404, "not_found", "there is no such route"))
        if exc.status_code == 405:
            allow = (exc.headers or {}).get("Allow") or (exc.headers or {}).get("allow")
            return _refused(Refusal(405, "method_not_allowed",
                                    "the route does not have this method",
                                    (("allow", allow),) if allow else ()))
        log.error("%s %s: an unexpected status %s from the framework", request.method,
                  route_template(request.scope["path"]), exc.status_code)
        return _refused(Refusal(500, "internal", _INTERNAL))

    app.add_exception_handler(HTTPException, not_served)
    app.add_middleware(Gate, plan=plan, max_inflight=http.max_inflight)
    return app
