"""Client for a remote OpenAI-compatible embeddings endpoint (`POST <url>/embeddings`).

The second embedding transport, beside `HTTPInferenceClient.embed` for the local server.
Transport only, stdlib urllib like its sibling: it clips, batches, puts the vectors back in
input order and says whether a failure is an outage of the provider or a failure of the
call. It does not check the width of a vector and knows nothing of the database; whoever
wraps it does both, for either transport.

Note text leaves this machine when this client is used. Two things follow, and both are
built in here instead of being left to callers:

  * the API key goes to the configured endpoint and nowhere else: not into an error message
    (even when the server repeats it back), not into a repr, and not to another address by
    way of a redirect;
  * no error carries the request, its headers or the texts that were sent.
"""

import http.client
import json
import math
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

from kb_core.ingest.inference import (LOCAL_UNREACHABLE_PAUSE, RETRY_AFTER_MAX,
                                      InferenceError, ProviderUnavailable, _never_reached,
                                      _retry_after)

# The local server clips each input to 6000 characters before it embeds (its own setting);
# a remote endpoint would reject an over-long input or bill for all of it, and callers send
# whole notes. The same number, so a note is embedded from the same text by either provider.
REMOTE_EMBED_MAX_CHARS = 6000

# Inputs per request. Callers hand over anything from one query to every concept label of a
# consolidation run; hosted endpoints cap the size of one request, and a small batch keeps
# one bad reply from costing a large one.
REMOTE_EMBED_BATCH = 32

# Seconds one request may take when the caller states no limit of its own.
REMOTE_EMBED_TIMEOUT = 60.0

# How long a rejected key (401, 403) pauses the provider: the ceiling a stated Retry-After
# is clamped to. A bad key is not mended by a retry in a minute, and it is an outage of the
# provider (every note would be refused alike), never a failure of one note.
REMOTE_AUTH_PAUSE = RETRY_AFTER_MAX

# What an error shows of the server's reply, after the key has been taken out of it.
_EXCERPT_CHARS = 200
# The most of an error reply that is read at all. Far more than the excerpt needs, so the
# cut below works on the whole of any ordinary error body.
_ERROR_BODY_BYTES = 64 * 1024

_REDACTED = "<secret>"

_OVERLOADED = (429, 503)
_KEY_REJECTED = (401, 403)


class _Key:
    """Holds the API key so that nothing which prints the client prints the key: a repr of
    the client, of its attributes or of this object shows the marker."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        self._value = value

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return _REDACTED


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib follows a 301/302/303 answer to a POST by repeating the request at the new
    address, Authorization header included. The key is for the configured endpoint only, so
    a redirect is not followed: it surfaces as its HTTP status and fails the call."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class OpenAICompatibleEmbeddingClient:
    """Embeds through `POST <url>/embeddings` with the body `{"model", "input"}` (plus
    `"dimensions"` unless told to leave it out) and an optional bearer key.

    Failures, as the enrichment workers need them told apart:
      * the host cannot be reached, or it answers 503 or 429: ProviderUnavailable, paused
        for the stated Retry-After (clamped; 60 s when none is given);
      * it answers 401 or 403: ProviderUnavailable, paused 15 minutes;
      * a timeout, any other status, or a body that is not one well-formed vector per
        input: InferenceError.
    Either way nothing is returned: a reply is all of the vectors, in input order, or an
    error.
    """

    provider = "openai-compatible"

    def __init__(self, url: str, model: str, *, api_key: "str | None" = None,
                 dimensions: "int | None" = 1024, timeout: "float | None" = None) -> None:
        self._endpoint = url.rstrip("/") + "/embeddings"
        # The configured name, not whatever a reply echoes: an endpoint may answer with a
        # resolved alias, and this is the name the vectors are attributed to.
        self.embed_model = model
        self._dimensions = dimensions
        self._timeout = timeout if timeout is not None else REMOTE_EMBED_TIMEOUT
        key = (api_key or "").strip()
        self.__key = _Key(key) if key else None
        self._opener = urllib.request.build_opener(_NoRedirect)

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(endpoint={self._where()!r}, "
                f"model={self.embed_model!r}, api_key={self.__key!r})")

    def embed(self, texts: "list[str]") -> "list[list[float]]":
        """One vector per input, in input order. An empty list sends nothing."""
        clipped = [text[:REMOTE_EMBED_MAX_CHARS] for text in texts]
        vectors: "list[list[float]]" = []
        for start in range(0, len(clipped), REMOTE_EMBED_BATCH):
            vectors.extend(self._embed_batch(clipped[start:start + REMOTE_EMBED_BATCH]))
        return vectors

    def _embed_batch(self, batch: "list[str]") -> "list[list[float]]":
        body: dict = {"model": self.embed_model, "input": batch}
        if self._dimensions is not None:
            body["dimensions"] = self._dimensions
        headers = {"Content-Type": "application/json"}
        if self.__key is not None:
            headers["Authorization"] = f"Bearer {self.__key.reveal()}"
        where = self._where()
        try:
            request = urllib.request.Request(self._endpoint, data=json.dumps(body).encode(),
                                             method="POST", headers=headers)
            with self._opener.open(request, timeout=self._timeout) as reply:
                raw = reply.read()
        except urllib.error.HTTPError as exc:
            # `from None`: the HTTPError's own text is the server's status line, which is the
            # server's to word, and a chained traceback would print it unredacted.
            raise self._status_error(exc, where) from None
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            detail = self._redact(str(exc))
            if _never_reached(exc):
                raise ProviderUnavailable(
                    f"embedding endpoint unreachable at {where}: {detail}",
                    provider=self.provider,
                    until=datetime.now(timezone.utc) + LOCAL_UNREACHABLE_PAUSE) from None
            # A timeout or a reset happens after the texts were sent, so it may be about
            # them: a failure of this call, not an outage.
            raise InferenceError(f"embed call to {where} failed: {detail}") from None
        except ValueError:
            # urllib refuses a URL or a header value it cannot send by quoting it, and the
            # header value is the key: say what happened without repeating either.
            raise InferenceError(
                f"embed call to {where} could not be sent: the URL or the API key holds "
                "characters that cannot go into a request") from None
        return self._vectors(raw, len(batch), where)

    def _status_error(self, exc: urllib.error.HTTPError, where: str) -> InferenceError:
        """The error for a non-2xx answer: always names the status and shows an excerpt of
        the reply, with the key taken out first. The status is also on the error, as
        `status`, for a caller that must act on it without reading the excerpt."""
        now = datetime.now(timezone.utc)
        code = exc.code
        try:
            raw = exc.read(_ERROR_BODY_BYTES)
        except (OSError, http.client.HTTPException):
            raw = b""
        finally:
            exc.close()
        text = self._redact(raw.decode("utf-8", errors="replace"))
        if len(raw) >= _ERROR_BODY_BYTES and self.__key is not None:
            # The read stopped at the limit, so the text may end in the first part of a key
            # the replacement could not match. Drop that much from the end.
            text = text[:-len(self.__key.reveal())]
        # Replace, then cut. In the other order a key lying across the cut would leave its
        # first characters in the excerpt with nothing left to match them against.
        excerpt = " ".join(text[:_EXCERPT_CHARS].split())
        message = f"embedding endpoint {where} answered HTTP {code}: {excerpt or '(empty reply)'}"
        if code in _OVERLOADED:
            error = ProviderUnavailable(message, provider=self.provider,
                                        until=now + _retry_after(exc.headers, now))
        elif code in _KEY_REJECTED:
            error = ProviderUnavailable(
                f"{message} (the API key was refused; pausing this provider)",
                provider=self.provider, until=now + REMOTE_AUTH_PAUSE)
        else:
            error = InferenceError(f"embed call failed: {message}")
        error.status = code
        return error

    def _vectors(self, raw: bytes, expected: int, where: str) -> "list[list[float]]":
        """The reply's vectors ordered by `index`: exactly one per input, each a non-empty
        list of finite numbers. The messages describe the shape and never quote the body."""
        def malformed(why: str) -> InferenceError:
            return InferenceError(f"embed call to {where} returned a malformed reply: {why}")

        try:
            data = json.loads(raw)
        except ValueError:                      # bad JSON, or bytes that are not UTF-8
            raise malformed("the body is not JSON") from None
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise malformed('no "data" list')
        if len(items) != expected:
            raise malformed(f"{len(items)} embedding(s) for {expected} input(s)")
        ordered: "list[list[float] | None]" = [None] * expected
        for item in items:
            index = item.get("index") if isinstance(item, dict) else None
            if type(index) is not int or not 0 <= index < expected:
                raise malformed(f'an item has no "index" in 0..{expected - 1}')
            if ordered[index] is not None:
                raise malformed(f"index {index} appears twice")
            values = item.get("embedding")
            if not isinstance(values, list) or not values:
                raise malformed(f'the "embedding" at index {index} is not a non-empty list')
            if not all(_is_number(value) for value in values):
                raise malformed(f'the "embedding" at index {index} holds a value that is '
                                "not a finite number")
            ordered[index] = [float(value) for value in values]
        return ordered

    def _redact(self, text: str) -> str:
        if self.__key is None:
            return text
        return text.replace(self.__key.reveal(), _REDACTED)

    def _where(self) -> str:
        """The endpoint as an error or a repr may show it: scheme, host, port and path. Any
        user-info, query or fragment is left out, because that is where a credential typed
        into a URL would sit."""
        parts = urllib.parse.urlsplit(self._endpoint)
        host = parts.hostname or ""
        if ":" in host:                         # an IPv6 literal needs its brackets back
            host = f"[{host}]"
        try:
            port = parts.port
        except ValueError:
            port = None
        return self._redact(f"{parts.scheme}://{host}{f':{port}' if port else ''}{parts.path}")


def _is_number(value) -> bool:
    # bool is an int to Python and JSON's NaN/Infinity parse as floats; neither is a
    # coordinate the database can store. The int bound keeps float() from overflowing.
    if type(value) is float:
        return math.isfinite(value)
    return type(value) is int and abs(value) < 2 ** 53
