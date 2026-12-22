"""Request signing for the push receiver: the webhook scheme, and its replay cache.

A sender signs every `POST /ingest/{source}` with the shared ingest secret:

    X-KB-Timestamp: <unix seconds>
    X-KB-Signature: hex(HMAC-SHA256(KB_INGEST_SECRET,
                        "{ts}\\n{METHOD}\\n{path}\\n{sha256_hex(body)}"))

`signed_headers` builds those headers for a sender, `sign` is the signature alone, and the
receiver (`kb_core.ingest.receiver`) verifies with the same `sign`. The timestamp must be
within MAX_SKEW_S of the receiver's clock, and `ReplayCache` holds what was accepted
inside that window so that a captured request cannot be sent twice.

This module imports only the standard library and nothing of `kb_core`, so a sender can
sign in an install that holds no HTTP server, and the receiver needs no tenant-hosting
code to verify. The agent gateway (`kb_core.gateway.auth`) has a scheme of its own, which
also signs a per-request nonce and the query string; it takes the header names, the skew
window and the replay cache from here, never the other way round.
"""
from __future__ import annotations

import hashlib
import hmac
import time
from collections import OrderedDict
from collections.abc import Hashable

MAX_SKEW_S = 300
HDR_TS = "x-kb-timestamp"
HDR_SIG = "x-kb-signature"
REPLAY_CACHE_MAX = 100_000            # per tenant at the gateway; whole receiver at /ingest


def sign(secret: str, ts: str, method: str, path: str, body: bytes) -> str:
    """The webhook signature (see the module docstring)."""
    canonical = f"{ts}\n{method.upper()}\n{path}\n{hashlib.sha256(body).hexdigest()}".encode()
    return hmac.new(secret.encode(), canonical, hashlib.sha256).hexdigest()


def signed_headers(secret: str, path: str, body: bytes, *, ts: int | None = None,
                   method: str = "POST") -> dict[str, str]:
    """Headers a sender attaches to `body` posted to `path` (e.g. "/ingest/webhook")."""
    ts_s = str(int(time.time()) if ts is None else int(ts))
    return {"X-KB-Timestamp": ts_s, "X-KB-Signature": sign(secret, ts_s, method, path, body),
            "Content-Type": "application/json"}


class ReplayCache:
    """Keys (nonces, signatures) accepted within the skew window. An entry expires once its
    timestamp falls outside the window, after which the skew check refuses the request
    anyway. Bounded: past `max_entries` the oldest entries are dropped, which needs more than
    `max_entries` authenticated requests inside one window."""

    def __init__(self, max_entries: int = REPLAY_CACHE_MAX) -> None:
        self._seen: OrderedDict[Hashable, float] = OrderedDict()
        self._max = max_entries

    def __len__(self) -> int:
        return len(self._seen)

    def seen(self, key: Hashable, now: float) -> bool:
        while self._seen:
            oldest, expires = next(iter(self._seen.items()))
            if expires >= now:
                break
            del self._seen[oldest]
        return key in self._seen

    def add(self, key: Hashable, ts: int) -> None:
        self._seen[key] = ts + MAX_SKEW_S
        while len(self._seen) > self._max:
            self._seen.popitem(last=False)

    def discard(self, key: Hashable) -> None:
        """Release a reservation whose request was not accepted after all."""
        self._seen.pop(key, None)
