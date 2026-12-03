"""Which inference providers the routing needs, and whether each one answers.

Two providers are servers this process can ask: the local inference server and a remote
OpenAI-compatible embedder. A health signal that requires the local server on an install
that routes nothing to it reports a failure that is not one, and an install that embeds
remotely wants to know its endpoint is there before the first note is sent. Two questions
are answered here.

"Is it routed to" is asked here by every caller: the start-up warning of `kb serve`,
`kb-healthcheck` and the dashboard's `/healthz` (`local_inference_in_use`,
`remote_embedder`, `routing_view`).

"Does it answer" is asked here by `kb serve` for both providers (`unreachable_providers`)
and by `kb-healthcheck` for a remote embedder (`probe_remote`). "Does it embed" is asked
here by `kb serve` alone, of a remote embedder, before it starts anything
(`probe_remote_embed`). The two health signals still make their own request to the local
server: each had one before this module, with its own time limit and its own wording,
which an install's alerts were written against.
`probe_local` is that question for a caller with no such history.

What is asked, and nothing else:

  local               GET <KB_INFERENCE_URL>/health, with the inference token when one is
                      set. Healthy is HTTP 200.
  openai-compatible   GET <url>/models, with the bearer key when its variable is set.
                      Reachable is any answer except 401 or 403: an endpoint that has no
                      such route is still there, and only a refused key is a finding.

Neither request has a body. No note, query or prompt is sent, no model is run and no
inference client is built. A redirect is never followed: the token and the key are for the
configured address only.

`probe_remote_embed` is the exception, and the one inference call site here (it has its
row in the inference map): one real embed of one fixed text (`EMBED_PROBE_TEXT`), never a
note, through the remote client the engine embeds with, built with this module's time
limit. It is asked only when `embed` routes to a remote embedder and embedding is on.

Nothing returned from here holds a credential. An address is shown as scheme, host, port
and path; the reason for a failure has the token, the key and any password written into a
URL taken out of it.

The claude-cli, anthropic and agent providers are not asked: none is a server with an
address to try, and the Claude login has its own check (`kb_core.claude_auth`).
"""
from __future__ import annotations

import http.client
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass

from kb_core.config import config_path, load_config
from kb_core.inference_routing import (
    EMBED_DIMENSIONS,
    EmbedderConfig,
    build_embedding_client,
    load_embedder_config,
    load_routing,
)
from kb_core.ingest.inference import LOCAL_INFERENCE_URL, InferenceError, inference_auth_headers
from kb_core.ingest.openai_embeddings import _NoRedirect

# Seconds one probe may take. A start-up warning and a periodic check both wait for it, so
# it is short; a server that takes longer to say it is healthy is reported as unreachable.
PROBE_TIMEOUT = 5.0

LOCAL = "local"
REMOTE = "openai-compatible"

_KEY_REFUSED = (401, 403)
_REDACTED = "<secret>"

# The one text `probe_remote_embed` sends. Fixed, and never a note: it is all the endpoint
# learns from the probe, and no line or log here repeats it.
EMBED_PROBE_TEXT = "kb serve start-up check"

# The answers to that embed that refuse a start: the endpoint will not embed for this
# config (a bad request or model, a refused key, no such route), and waiting will not
# change that. An overloaded or failing endpoint (429, 5xx) may answer in a minute.
_EMBED_REJECTED = (400, 401, 403, 404)


@dataclass(frozen=True)
class Unreachable:
    """One provider that is routed to and did not pass its probe. Safe to print."""

    provider: str              # "local" or "openai-compatible"
    target: str                # scheme://host[:port]/path, no userinfo, no query
    tasks: tuple[str, ...]     # the routed task names that need it, sorted
    detail: str                # one line; never a credential


def routing_view(env: Mapping[str, str] | None = None) -> Mapping[str, str]:
    """The environment the routing is read from, as the engine reads it.

    `env` itself when no `kb.toml` is named. When one is, `env` with the config's
    `[files]` paths in place of their variables, so a caller that holds no engine still
    reads the routing file the daemons read. Raises `ConfigError` exactly as the loader
    does; a caller that must answer anyway decides what an unreadable config means."""
    env = os.environ if env is None else env
    if config_path(env) is None:
        return env
    # Imported here: the engine loads the database driver, and a process that names no
    # config (or only asks one of the questions below) has no use for it.
    from kb_core.engine import engine_env
    return engine_env(load_config(env=env).config, env)


def local_inference_in_use(env: Mapping[str, str] | None = None) -> bool:
    """Whether any task routes to the local inference server. A routing file that cannot
    be read answers True: unsure means keep watching, the rule `claude_cli_in_use` follows
    for the Claude login."""
    try:
        return any(route.provider == LOCAL for route in load_routing(env).values())
    except Exception:
        return True


def remote_embedder(env: Mapping[str, str] | None = None) -> EmbedderConfig | None:
    """The remote embedder's config when `embed` routes to one; None when it routes to the
    local server, and None when the routing cannot be read (there is then no address to
    ask, and whatever needs the routing reports why)."""
    try:
        # The route is read before the config is built: the local embedder's config comes
        # from a module that loads the database driver, and is not wanted here.
        if load_routing(env)["embed"].provider != REMOTE:
            return None
        return load_embedder_config(env)
    except Exception:
        return None


def probe_local(env: Mapping[str, str] | None = None, *,
                timeout: float = PROBE_TIMEOUT) -> str | None:
    """None when the local inference server says it is healthy; otherwise one line that
    starts with the address asked and gives the status it answered with or the reason
    nothing answered."""
    target, detail = _ask_local(os.environ if env is None else env, timeout)
    return None if detail is None else f"{target} {detail}"


def probe_remote(config: EmbedderConfig, env: Mapping[str, str] | None = None, *,
                 timeout: float = PROBE_TIMEOUT) -> str | None:
    """None when the remote embedder's endpoint answers and does not refuse the key;
    otherwise one line that starts with the address asked. The key is never in it."""
    target, detail = _ask_remote(config, os.environ if env is None else env, timeout)
    return None if detail is None else f"{target} {detail}"


def probe_remote_embed(config: EmbedderConfig, env: Mapping[str, str] | None = None, *,
                       timeout: float = PROBE_TIMEOUT) -> str | None:
    """One line saying why the remote embedder will not embed for this install, or None.

    One real embed of `EMBED_PROBE_TEXT`, through the client the engine embeds with, given
    `timeout` for the request. The line starts with the address asked and gives the status
    of a rejection (400, 401, 403, 404) or the width of a vector that is not the one every
    stored vector has. It never holds the key, the text sent, or anything the endpoint
    said. None when the vector came back at that width, and also when nothing answered,
    the request timed out, or the endpoint answered with any other failure: those may pass,
    and whether the endpoint is there at all is `probe_remote`'s to say."""
    env = os.environ if env is None else env
    target = f"{_printable((config.url or '').rstrip('/'))}/embeddings"
    client = build_embedding_client(env, config, timeout=timeout)
    try:
        vectors = client.embed([EMBED_PROBE_TEXT])
    except InferenceError as exc:
        status = getattr(exc, "status", None)
        if status in _EMBED_REJECTED:
            return f"{target} rejected a one-text embed (HTTP {status})"
        return None
    width = len(vectors[0])
    if width != EMBED_DIMENSIONS:
        return (f"{target} answered a one-text embed with a vector of {width} values; "
                f"every stored vector has {EMBED_DIMENSIONS}")
    return None


def unreachable_providers(env: Mapping[str, str] | None = None, *,
                          timeout: float = PROBE_TIMEOUT) -> list[Unreachable]:
    """Every provider some task routes to that did not pass its probe, the local server
    first. A provider nothing routes to is not asked.

    Strict where the two questions above are lenient: a routing file that cannot be read
    raises `RoutingError`, because a caller that warns about providers has to know which
    ones there are. `env` is read as given; pass `routing_view(env)` for a process that
    follows a `kb.toml`."""
    env = os.environ if env is None else env
    routes = load_routing(env)

    def tasks_of(provider: str) -> tuple[str, ...]:
        return tuple(sorted(name for name, route in routes.items()
                            if route.provider == provider))

    found: list[Unreachable] = []
    if tasks_of(LOCAL):
        target, detail = _ask_local(env, timeout)
        if detail is not None:
            found.append(Unreachable(LOCAL, target, tasks_of(LOCAL), detail))
    if tasks_of(REMOTE):
        target, detail = _ask_remote(load_embedder_config(env), env, timeout)
        if detail is not None:
            found.append(Unreachable(REMOTE, target, tasks_of(REMOTE), detail))
    return found


def _ask_local(env: Mapping[str, str], timeout: float) -> tuple[str, str | None]:
    """(the address shown, what is wrong with it or None) for the local server."""
    # The same base the local client is built with, trailing slash dropped as it drops it.
    base = (env.get("KB_INFERENCE_URL") or LOCAL_INFERENCE_URL).rstrip("/")
    headers = inference_auth_headers(env)
    token = (env.get("KB_INFERENCE_TOKEN") or "").strip()
    status, reason = _get(f"{base}/health", headers, timeout, (token, _password(base)))
    target = f"{_printable(base)}/health"
    if status == 200:
        return target, None
    if status is not None:
        return target, f"answered HTTP {status}"
    return target, f"unreachable: {reason}"


def _ask_remote(config: EmbedderConfig, env: Mapping[str, str],
                timeout: float) -> tuple[str, str | None]:
    """(the address shown, what is wrong with it or None) for a remote embedder."""
    base = (config.url or "").rstrip("/")
    # Read now and held only for this request, as the embedding client reads it.
    key = ((config.api_key.resolve(env) if config.api_key is not None else None) or "").strip()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    status, reason = _get(f"{base}/models", headers, timeout, (key, _password(base)))
    target = f"{_printable(base)}/models"
    if status in _KEY_REFUSED:
        return target, f"refused the key (HTTP {status})"
    if status is not None:
        return target, None
    return target, f"unreachable: {reason}"


def _get(url: str, headers: dict, timeout: float,
         secrets: tuple[str, ...]) -> tuple[int | None, str]:
    """One GET with no body. (status, "") for any HTTP answer, 2xx or not; (None, reason)
    when nothing answered. The reason is the exception's own text with `secrets` taken out,
    and is never built from the request or its headers."""
    try:
        request = urllib.request.Request(url, method="GET", headers=headers)
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=timeout) as reply:
            return reply.status, ""
    except urllib.error.HTTPError as exc:
        # An error status is an answer. With redirects not followed, so is a 3xx.
        exc.close()
        return exc.code, ""
    except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
        reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        return None, _redact(str(reason) or type(reason).__name__, secrets)
    except ValueError:
        # urllib refuses a URL or a header value it cannot send by quoting it, and the
        # header value is the credential: say what happened without repeating either.
        return None, ("the request could not be sent (the address or the credential holds "
                      "characters that cannot go into a request)")


def _redact(text: str, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, _REDACTED)
    return text


def _password(url: str) -> str:
    """The password written into `url`, or "". The remote embedder's url is refused with
    one when the routing loads; KB_INFERENCE_URL is not checked anywhere."""
    try:
        return urllib.parse.urlsplit(url).password or ""
    except ValueError:
        return ""


def _printable(url: str) -> str:
    """`url` as a line may show it: scheme, host, port and path. User-info, query and
    fragment are left out, because that is where a credential typed into a URL sits."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        return "(an address that cannot be parsed)"
    if ":" in host:                             # an IPv6 literal needs its brackets back
        host = f"[{host}]"
    return f"{parts.scheme}://{host}{f':{port}' if port else ''}{parts.path}"
