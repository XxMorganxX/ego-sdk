"""What the HTTP API's tests share: a way to drive the application without a socket, and
a reader of the recorded schema file.

**Driving it.** `call` sends one request straight to the ASGI application on the running
loop and returns the status, headers and body. Nothing is bound and nothing sleeps: a
test that needs two requests in flight starts two tasks. `TestClient` is used where one
request at a time is enough. Both name the listener `127.0.0.1`, because a listener with
no secret answers only to a loopback `Host`.

**Reading the file.** `fits` checks a value against a schema of `openapi_v1.json`. It is
written for exactly the keywords that file uses, and refuses a schema that uses any
other, so a keyword nobody checks cannot be added to the contract. (`jsonschema` is not
among this package's dependencies.)
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from fastapi.testclient import TestClient

from kb_core.config import Http, Secret
from kb_core.httpapi import auth, schema
from kb_core.httpapi.app import build_api
from kb_core.memories.aio import AsyncMemories

# 64 characters, four distinct: it passes the strength rule, and its low entropy keeps a
# secret scanner from reading it as a credential.
SECRET = "wxyz" * 16
BEARER = {"Authorization": f"Bearer {SECRET}"}
HOST = "127.0.0.1:8050"
SECRET_ENV = "ORCHARD_HTTP_SECRET"


def with_secret(**settings: Any) -> tuple[Http, dict[str, str]]:
    """An `[http]` section that names a secret variable, and the environment that sets
    it."""
    return (Http(enabled=True, secret=Secret.env(SECRET_ENV), **settings),
            {SECRET_ENV: SECRET})


def build(memories: Any, http: Http | None = None, env: Mapping[str, str] | None = None,
          *, workers: int = 2) -> Any:
    """The application over `memories` (a `Memories`, or a stand-in for one), with the
    plan `bind_plan` makes for `http`. No secret unless `http` names one."""
    http = Http(enabled=True) if http is None else http
    api = AsyncMemories(memories, workers=workers)
    return build_api(api, auth.bind_plan(http, env or {}), http)


def client(app: Any) -> TestClient:
    return TestClient(app, base_url=f"http://{HOST}")


async def call(app: Any, method: str, target: str, *, headers: Mapping[str, str] | None = None,
               body: bytes | None = None, receive: Any = None,
               raw_headers: list[tuple[bytes, bytes]] | None = None
               ) -> tuple[int, dict[str, str], bytes]:
    """One request to the ASGI application: `(status, headers, body)`.

    `Host` is the listener's own unless `headers` says otherwise; `raw_headers` replaces
    the whole list, for a request with a header twice or none at all. `receive` replaces
    the function the application reads the body from."""
    path, _, query = target.partition("?")
    if raw_headers is None:
        sent = {"host": HOST, **{k.lower(): v for k, v in (headers or {}).items()}}
        if body is not None:
            sent.setdefault("content-length", str(len(body)))
        raw_headers = [(k.encode("latin-1"), v.encode("latin-1")) for k, v in sent.items()]
    asgi = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
            "method": method, "scheme": "http", "path": path, "raw_path": path.encode(),
            "query_string": query.encode(), "root_path": "", "headers": raw_headers,
            "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8050)}
    chunks = [{"type": "http.request", "body": body or b"", "more_body": False}]

    async def read() -> dict:
        return chunks.pop(0) if chunks else {"type": "http.disconnect"}

    answer: dict[str, Any] = {"status": None, "headers": {}, "body": b""}

    async def send(message: dict) -> None:
        if message["type"] == "http.response.start":
            assert answer["status"] is None, "the response was started twice"
            answer["status"] = message["status"]
            answer["headers"] = {k.decode("latin-1").lower(): v.decode("latin-1")
                                 for k, v in message.get("headers", [])}
        elif message["type"] == "http.response.body":
            answer["body"] += message.get("body", b"")

    await app(asgi, receive or read, send)
    return answer["status"], answer["headers"], answer["body"]


# ---- the recorded file ----------------------------------------------------------------------

DOCUMENT = json.loads(schema.schema_bytes())

# The keywords `fits` checks, and the ones that only describe.
_CHECKED = {"type", "properties", "required", "additionalProperties", "items", "enum",
            "const", "allOf", "$ref", "minimum", "maximum", "maxLength"}
_DESCRIBING = {"description", "format", "default"}
_TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,), "array": (list,), "string": (str,), "boolean": (bool,),
    "integer": (int,), "number": (int, float), "null": (type(None),)}


def resolve(node: Any) -> Any:
    """`node`, or what its `$ref` points at in the document."""
    while isinstance(node, dict) and "$ref" in node:
        assert set(node) == {"$ref"}, f"a $ref with siblings: {node}"
        target: Any = DOCUMENT
        assert node["$ref"].startswith("#/"), node
        for part in node["$ref"][2:].split("/"):
            target = target[part]
        node = target
    return node


def _is(value: Any, kind: str) -> bool:
    if kind in ("integer", "number") and isinstance(value, bool):
        return False
    return isinstance(value, _TYPES[kind])


def problems(value: Any, spec: Any, where: str = "$") -> list[str]:
    """Every way `value` does not fit the schema `spec`; empty when it fits."""
    spec = resolve(spec)
    unknown = set(spec) - _CHECKED - _DESCRIBING
    assert not unknown, f"{where}: the schema uses {sorted(unknown)}, which nothing checks"
    found: list[str] = []
    for part in spec.get("allOf", []):
        found += problems(value, part, where)
    if "type" in spec:
        kinds = spec["type"] if isinstance(spec["type"], list) else [spec["type"]]
        if not any(_is(value, kind) for kind in kinds):
            return [*found, f"{where}: {type(value).__name__} is not {kinds}"]
    if "const" in spec and (value != spec["const"] or type(value) is not type(spec["const"])):
        found.append(f"{where}: is not {spec['const']!r}")
    if "enum" in spec and value not in spec["enum"]:
        found.append(f"{where}: is not one of {spec['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in spec and value < spec["minimum"]:
            found.append(f"{where}: below {spec['minimum']}")
        if "maximum" in spec and value > spec["maximum"]:
            found.append(f"{where}: above {spec['maximum']}")
    if isinstance(value, str) and "maxLength" in spec and len(value) > spec["maxLength"]:
        found.append(f"{where}: longer than {spec['maxLength']}")
    if isinstance(value, dict):
        declared = spec.get("properties", {})
        for name in spec.get("required", []):
            if name not in value:
                found.append(f"{where}: lacks {name}")
        for name, item in value.items():
            if name in declared:
                found += problems(item, declared[name], f"{where}.{name}")
            elif spec.get("additionalProperties") is False:
                found.append(f"{where}: holds {name}, which the schema does not")
    if isinstance(value, list) and "items" in spec:
        for position, item in enumerate(value):
            found += problems(item, spec["items"], f"{where}[{position}]")
    return found


def operation(path: str, method: str) -> dict:
    return DOCUMENT["paths"][path][method.lower()]


def response_schema(path: str, method: str, status: int) -> Any:
    """The schema the file gives for the body of `status` on this operation. Raises
    `KeyError` for a status the operation does not list."""
    answer = resolve(operation(path, method)["responses"][str(status)])
    return answer["content"]["application/json"]["schema"]


def schema_named(name: str) -> dict:
    return DOCUMENT["components"]["schemas"][name]
