"""Whether the HTTP API may start, and what a request must carry.

`bind_plan` is the one place that decision is made. `kb serve` calls it in its start-up
checks and `python -m kb_core.httpapi` calls it in `main`, so starting the module directly
cannot skip it. There is no setting that opens the listener:

| `[http] host` | `[http] secret` | What happens |
|---|---|---|
| `127.0.0.1`, `localhost` or `::1` | not set | Served with no credential, behind the `Host` and `Origin` guard below |
| any | set | Every route but `/healthz` needs `Authorization: Bearer <secret>` |
| anything else, `127.0.0.2` included | not set | Refused |
| any | set, and it resolves to nothing, or to a weak value | Refused |

The guard is the DNS-rebinding guard the local MCP listener has: a request whose `Host`
is not one of the three loopback names is answered 421, and one that carries an `Origin`
that is not `http://` one of them is answered 403. With a secret there is no guard: a
page in a browser cannot put the header on a request it forges.

The secret is resolved once, here, and kept only inside the authenticator this returns:
no attribute of a `Plan` holds it, so it cannot reach a log line, an error body or a
span. It is compared with `hmac.compare_digest` over the whole header value, and a
request with no header is compared too, against the empty value.

Standard library and `kb_core` only: `ego_os.serve` imports this on an install without
the `server` extra.
"""
from __future__ import annotations

import hmac
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from kb_core.config.models import Http
from kb_core.ingest.receiver import InsecureSecretError, require_secret

# The hosts served without a credential. Exactly these three names: another loopback
# address (127.0.0.2) is another interface as far as this rule goes.
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")

# How a refusal names the setting.
SECRET_SETTING = "[http] secret"

# The path that never needs a credential, in either mode.
HEALTH_PATH = "/healthz"

# What a request's headers are here: the ASGI list, names in lower case.
Headers = Sequence[tuple[bytes, bytes]]

_BEARER = b"Bearer "
_PORT = r"(?::[0-9]{1,5})?"
_HOST = re.compile(rf"(?:127\.0\.0\.1|localhost|\[::1\]){_PORT}")
_ORIGIN = re.compile(rf"http://(?:127\.0\.0\.1|localhost|\[::1\]){_PORT}")


class BindRefused(Exception):
    """The listener may not start with this config. The message is one line that names
    the setting, and never holds a secret."""


@dataclass(frozen=True)
class Caller:
    """Who a request is from. In this version there are two, one per mode; neither
    carries rights of its own."""

    id: str


# From a request's headers to who sent it, or None for a request to deny.
Authenticator = Callable[[Headers], "Caller | None"]

LOOPBACK_CALLER = Caller("loopback")
SECRET_CALLER = Caller("shared-secret")


@dataclass(frozen=True)
class Plan:
    """What `bind_plan` decided: where the listener binds and what a request must carry.

    `guarded` says the `Host` and `Origin` guard applies (the mode with no secret).
    `loopback` says the host is one of the three loopback names, which a mode with a
    secret may or may not be. `authenticate` holds the secret, when there is one, where
    nothing can read it back."""

    host: str
    port: int
    loopback: bool
    guarded: bool
    authenticate: Authenticator = field(repr=False, compare=False)


def values(headers: Headers, name: bytes) -> list[bytes]:
    """Every value of the header `name` (lower case), in the order they came."""
    return [value for key, value in headers if key == name]


def _no_credential(_headers: Headers) -> Caller | None:
    return LOOPBACK_CALLER


def _shared_secret(secret: str) -> Authenticator:
    expected = _BEARER + secret.encode("utf-8")

    def authenticate(headers: Headers) -> Caller | None:
        sent = values(headers, b"authorization")
        # One header, compared whole. None, or more than one, is compared as the empty
        # value, so every request costs one comparison of the same kind.
        presented = sent[0] if len(sent) == 1 else b""
        # The scheme name is case-insensitive (RFC 9110 section 11.1): fold only it, so
        # the credential is still compared whole, once, in constant time.
        if presented[: len(_BEARER)].lower() == _BEARER.lower():
            presented = _BEARER + presented[len(_BEARER):]
        return SECRET_CALLER if hmac.compare_digest(presented, expected) else None

    return authenticate


def denial_reason(headers: Headers) -> str:
    """Why a request was denied, for the log line: never anything it sent."""
    sent = values(headers, b"authorization")
    if not sent:
        return "no Authorization header"
    if len(sent) > 1:
        return "more than one Authorization header"
    if sent[0][: len(_BEARER)].lower() != _BEARER.lower():
        return "the Authorization header is not a Bearer credential"
    return "wrong credential"


def host_allowed(headers: Headers) -> bool:
    """Whether the request names this listener by one of its loopback names: exactly one
    `Host` header, a loopback name with or without a port."""
    sent = values(headers, b"host")
    return len(sent) == 1 and _matches(_HOST, sent[0])


def origin_allowed(headers: Headers) -> bool:
    """Whether the request comes from no web page, or from one served on a loopback
    name. A request with no `Origin` is not a browser's cross-site request."""
    return all(_matches(_ORIGIN, value) for value in values(headers, b"origin"))


def _matches(pattern: re.Pattern[str], value: bytes) -> bool:
    try:
        text = value.decode("ascii")
    except UnicodeDecodeError:
        return False
    return pattern.fullmatch(text.strip().lower()) is not None


def bind_plan(http: Http, env: Mapping[str, str]) -> Plan:
    """The plan for this `[http]` section, or `BindRefused`.

    Nothing is bound and nothing is connected to. The secret is read from `env` here and
    nowhere else. A secret that is set and resolves to nothing is refused; it is never
    read as "no secret". One that is set must pass the push receiver's strength rule
    (`kb_core.ingest.receiver.require_secret`), and the refusal names the variable the
    operator has to set, or `[http] secret` for a value given in code."""
    loopback = http.host in LOOPBACK_HOSTS
    if http.secret is None:
        if not loopback:
            raise BindRefused(
                f"{SECRET_SETTING} is not set and [http] host is {json.dumps(http.host)}: "
                "without a secret the HTTP API is served only on 127.0.0.1, localhost or "
                "::1. Set the secret, or one of those hosts")
        return Plan(host=http.host, port=http.port, loopback=True, guarded=True,
                    authenticate=_no_credential)
    variable = http.secret.env_name
    try:
        if variable is None:
            secret = require_secret(http.secret.resolve(env), name=SECRET_SETTING)
        else:
            secret = require_secret(http.secret.resolve(env), name=variable)
    except InsecureSecretError as exc:
        # The rule's own sentence, which names the variable and never the value.
        raise BindRefused(str(exc) if variable is None
                          else f"{SECRET_SETTING}: {exc}") from None
    return Plan(host=http.host, port=http.port, loopback=loopback, guarded=False,
                authenticate=_shared_secret(secret))
