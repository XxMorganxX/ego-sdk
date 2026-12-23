"""The push receiver: an HMAC-authenticated endpoint that only durably stages events.

Every `POST /ingest/{source}` must carry:

    X-KB-Timestamp: <unix seconds>
    X-KB-Signature: hex(HMAC-SHA256(KB_INGEST_SECRET,
                        "{ts}\\n{METHOD}\\n{path}\\n{sha256_hex(body)}"))

This is the webhook scheme: simpler than the agent gateway's (`kb_core.gateway.auth`, which
also signs a per-request nonce and the query string), so a shell sender can produce it with
openssl. The route takes no query parameters, and the signature itself serves as the nonce.

The path (so the target source) and the body hash are both signed. The timestamp must be
within MAX_SKEW_S of the server clock, and a signature already accepted inside that window
is refused, so a captured request cannot be replayed. The timestamp is checked before the
body is read; the body is capped at MAX_BODY before it is read in full, parsed or
authenticated. Auth failures are logged with their reason; the client always sees a
neutral 401.

`/healthz` is the only unauthenticated route. There is no /docs, /openapi.json or log view.
"""
from __future__ import annotations

import hmac
import json
import logging
import time

from kb_core import extras

# FastAPI and Starlette come with the server extra. Without them this module still
# imports, because a sender needs only `sign` and `signed_headers` from it, and
# `build_receiver` raises the one-line MissingExtra.
try:
    from fastapi import FastAPI, HTTPException, Request
    from starlette.concurrency import run_in_threadpool
except ModuleNotFoundError as error:
    FastAPI = HTTPException = Request = run_in_threadpool = extras.stand_in(
        "server", "the push receiver", error)

from kb_core.ingest.inbox import Inbox
from kb_core.ingest.signing import HDR_SIG, HDR_TS, MAX_SKEW_S, ReplayCache
# The signing itself lives in kb_core.ingest.signing, which imports only the standard
# library. `sign` and `signed_headers` stay importable from here, where senders and the
# guides have always found them.
from kb_core.ingest.signing import sign as sign, signed_headers as signed_headers

log = logging.getLogger(__name__)

_VALID_EVENTS = {"upsert", "delete"}
MAX_BODY = 8 * 1024 * 1024
MIN_SECRET_LEN = 32

# Values that have appeared in example env files or docs. A key printed in a repo is not
# a secret, however long it is.
_PLACEHOLDERS = {"dev-secret", "secret", "test-secret", "changeme", "change-me", "password"}
_PLACEHOLDER_PREFIXES = ("change-me", "changeme", "replace-me", "replaceme", "your-", "dev-secret")


class InsecureSecretError(ValueError):
    """A shared secret is unset, too short, or a known placeholder."""


def require_secret(value: str | None, *, name: str = "KB_INGEST_SECRET") -> str:
    """Return a shared secret, or refuse to run with one anyone could guess.

    `name` is what the refusal calls the secret: the variable the operator has to set.
    Left out, it is the ingest HMAC key's variable, and the four messages are the ones
    this function always gave."""
    hint = "generate one with: openssl rand -hex 32"
    if value is None or not value.strip():
        raise InsecureSecretError(f"{name} is unset or empty; {hint}")
    low = value.strip().lower()
    if (low in _PLACEHOLDERS or low.startswith(_PLACEHOLDER_PREFIXES)
            or "<" in low or ">" in low):
        raise InsecureSecretError(f"{name} is a placeholder value; {hint}")
    if len(value) < MIN_SECRET_LEN:
        raise InsecureSecretError(
            f"{name} is shorter than {MIN_SECRET_LEN} characters; {hint}")
    if len(set(value)) < 4:
        raise InsecureSecretError(f"{name} has almost no entropy; {hint}")
    return value


def _too_large() -> HTTPException:
    return HTTPException(status_code=413, detail="body too large")


async def _read_capped(request: Request, max_body: int) -> bytes:
    """The raw body, refused with 413 as soon as it passes max_body — before it is parsed
    or authenticated, and without buffering a chunked upload that never declared a length."""
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > max_body:
        raise _too_large()
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > max_body:
            raise _too_large()
        chunks.append(chunk)
    return b"".join(chunks)


def build_receiver(inbox: Inbox, *, secret: str, max_body: int = MAX_BODY) -> FastAPI:
    extras.require("server", "the push receiver", "fastapi", "starlette")
    key = require_secret(secret)
    replay = ReplayCache()
    app = FastAPI(title="kb-mcp-ingest", docs_url=None, redoc_url=None, openapi_url=None)

    def _deny(request: Request, reason: str) -> HTTPException:
        log.warning("denied %s %s: %s", request.method, request.url.path, reason)
        return HTTPException(status_code=401, detail="unauthorized")

    def _fresh_timestamp(request: Request) -> tuple[str, int]:
        """Checked before the body is read: a stale or missing timestamp costs no body read."""
        ts = request.headers.get(HDR_TS, "")
        try:
            ts_i = int(ts)
        except ValueError:
            raise _deny(request, "missing or bad timestamp") from None
        skew = abs(time.time() - ts_i)
        if skew > MAX_SKEW_S:
            raise _deny(request, f"timestamp skew {skew:.0f}s")
        return ts, ts_i

    def _authenticate(request: Request, ts: str, ts_i: int, raw: bytes) -> bytes:
        """Verify the signature and RESERVE it in the replay cache in one synchronous step
        (no await in between), so a second copy arriving while the first is still staging
        is refused. The caller releases the reservation if the request is not accepted."""
        # Compare bytes: compare_digest raises TypeError on non-ASCII str.
        got = request.headers.get(HDR_SIG, "").encode("utf-8", "replace")
        expected = sign(key, ts, request.method, request.url.path, raw).encode()
        if not hmac.compare_digest(expected, got):
            raise _deny(request, "bad signature")
        if replay.seen(expected, time.time()):
            raise _deny(request, "replayed signature")
        replay.add(expected, ts_i)
        return expected

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    @app.post("/ingest/{source}", status_code=202)
    async def ingest(source: str, request: Request) -> dict:
        ts, ts_i = _fresh_timestamp(request)
        raw = await _read_capped(request, max_body)
        sig = _authenticate(request, ts, ts_i, raw)
        # Only a staged request burns its signature: a 400 below or a failed inbox write
        # releases the reservation so the sender is free to retry, and nothing
        # unauthenticated can grow the cache.
        try:
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                raise HTTPException(status_code=400, detail="invalid JSON") from None
            if not isinstance(body, dict):
                raise HTTPException(status_code=400, detail="body must be a JSON object")
            event_type = body.get("event_type", "upsert")
            if event_type not in _VALID_EVENTS:
                raise HTTPException(status_code=400, detail="bad event_type")
            # Blocking psycopg INSERT -> threadpool, so the event loop stays free.
            inbox_id = await run_in_threadpool(
                inbox.append, source, external_id=body.get("external_id"),
                event_type=event_type, payload=body.get("payload", {}),
            )
        except BaseException:
            replay.discard(sig)
            raise
        return {"queued": inbox_id}

    return app
