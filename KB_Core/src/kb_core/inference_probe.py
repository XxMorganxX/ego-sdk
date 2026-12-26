"""Which inference providers the routing needs, and whether each one answers.

Two providers are servers this process can ask: the local inference server and a remote
OpenAI-compatible endpoint, which may serve completion tasks, the embedder or both. A
third is a command on this machine, the `claude` CLI, which can be asked whether it is
there and signed in. A
health signal that requires the local server on an install that routes nothing to it
reports a failure that is not one, and an install that sends its notes to a remote
endpoint wants to know it is there before the first note is sent. Two questions are
answered here.

"Is it routed to" is asked here by every caller: the start-up warning of `kb serve`,
`kb-healthcheck` and the dashboard's `/healthz` (`local_inference_in_use`,
`remote_embedder`, `routing_view`).

"Does it answer" is asked here by `kb serve` for both providers (`unreachable_providers`)
and by `kb-healthcheck` for a remote embedder (`probe_remote`). `kb serve` asks only about
tasks its install uses: with the LLM passes off it passes `completions=False`, the
completion tasks are left out of every provider's list, and a provider that only they
route to is not asked at all. With embedding off it passes `embedding=False`, and the
same holds for `embed`: an install with no embedder asks no embedding provider anything.
"Does it embed" is asked
here by `kb serve`, of a remote embedder, before it starts anything
(`probe_remote_embed`), and by `kb init` and `kb doctor` (`embed_probe`). The two health signals still make their own request to the local
server: each had one before this module, with its own time limit and its own wording,
which an install's alerts were written against.
`probe_local` is that question for a caller with no such history.

What is asked, and nothing else:

  local               GET <KB_INFERENCE_URL>/health, with the inference token when one is
                      set. Healthy is HTTP 200.
  openai-compatible   GET <url>/models, with the bearer key when its variable is set:
                      the address and the key of the routing file's one block, whichever
                      kind of task routes there. Reachable is any answer except 401 or
                      403: an endpoint that has no such route is still there, and only a
                      refused key is a finding.

Neither request has a body. No note, query or prompt is sent, no model is run and no
inference client is built. A redirect is never followed: the token and the key are for the
configured address only.

`embed_probe` is the exception, and the one inference call site here (it has its row in
the inference map): one real embed of one fixed text (`EMBED_PROBE_TEXT`), never a note,
through the client the engine embeds with, built with this module's time limit or the
caller's.
`kb serve` asks it, through `probe_remote_embed`, which keeps only the refusal, and only
when `embed` routes to a remote embedder and embedding is on. `kb init` asks it of the
endpoint it is about to write into a routing file (`ego_os.init`), before any file is
kept, and reads from it also whether the width was verified. `kb doctor` asks it of
whichever embedder the install has, the local server included, to say in one line why no
vector came back.

Nothing returned from here holds a credential. An address is shown as scheme, host, port
and path; the reason for a failure has the token, the key and any password written into a
URL taken out of it.

The anthropic and agent providers are not asked: neither is a server with an address to
try. The claude-cli provider has no address either, and it is asked another way
(`claude_cli_unready`): `claude auth status` is run, through the one reader of the CLI's
sign-in (`kb_core.ingest.claude_cli_client.cli_login_status`), and a CLI that is missing,
cannot be read, is signed out, or whose sign-in ends within days is named with the tasks
routed to it. The first three cannot run those tasks; the last still runs them, and the
finding says which it is (`Unreachable.serving`). `kb serve` asks it at start, and only
while the LLM passes are on. That command sends no text to a model and prints no
credential, and nothing returned from it holds one or an email address.
"""
from __future__ import annotations

import http.client
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from kb_core.config import config_path, load_config
from kb_core.inference_routing import (
    COMPLETION,
    EMBED,
    EMBED_DIMENSIONS,
    TASKS,
    EmbedderConfig,
    OpenAIEndpoint,
    build_embedding_client,
    load_embedder_config,
    load_openai_endpoint,
    load_routing,
)
from kb_core.ingest.inference import (
    LOCAL_INFERENCE_URL,
    InferenceError,
    ProviderUnavailable,
    inference_auth_headers,
)
from kb_core.ingest.openai_embeddings import _NoRedirect

# Seconds one probe may take. A start-up warning and a periodic check both wait for it, so
# it is short; a server that takes longer to say it is healthy is reported as unreachable.
PROBE_TIMEOUT = 5.0

LOCAL = "local"
REMOTE = "openai-compatible"
CLAUDE_CLI = "claude-cli"
# The names a routing file may give that provider.
_CLAUDE_CLI_NAMES = (CLAUDE_CLI, "claude-p")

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

    provider: str              # "local", "openai-compatible" or "claude-cli"
    target: str                # scheme://host[:port]/path, no userinfo, no query; for
                               # claude-cli the executable asked, or its name when absent
    tasks: tuple[str, ...]     # the routed task names that need it, sorted
    detail: str                # one line; never a credential
    serving: bool = False      # True when the provider runs its tasks all the same: a
                               # claude-cli that is signed in and gives an end of sign-in
                               # in sight. Then the finding is a notice that the tasks
                               # will stop, and a caller must not say that they fail.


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


@dataclass(frozen=True)
class EmbedProbe:
    """What one embed of the probe text showed about an embedder.

    `refusal` is one line saying why the embedder will not embed for this install, or
    None. `verified` is whether a vector came back at the width every stored vector has.
    Both are empty when nothing answered, the request timed out, or the endpoint answered
    with a failure that is not a rejection: nothing is refused, and nothing was verified
    either.

    The rest is for a caller that reports the embedder's state (`kb doctor`), and takes no
    part in comparing two probes. `failure` is one line for every way of getting no usable
    vector, the refusal when there is one; None exactly when `verified`. `answered` is
    False when nothing accepted the connection, `status` the HTTP status of an answer that
    was an error, and `model` the name the client gives the model."""
    refusal: str | None
    verified: bool
    target: str = field(default="", compare=False)
    failure: str | None = field(default=None, compare=False)
    answered: bool = field(default=True, compare=False)
    status: int | None = field(default=None, compare=False)
    model: str | None = field(default=None, compare=False)


def embed_probe(config: EmbedderConfig, env: Mapping[str, str] | None = None, *,
                timeout: float = PROBE_TIMEOUT) -> EmbedProbe:
    """One real embed of `EMBED_PROBE_TEXT`, through the client the engine embeds with,
    given `timeout` for the request, and what it showed. The client's limit is on each wait
    for the endpoint, so one that sends a little now and then is given up on a second after
    `timeout`, whatever it still sends.

    The refusal line starts with the address asked and gives the status of a rejection
    (400, 401, 403, 404) or the width of a vector that is not the one every stored vector
    has. No line holds the key, the text sent, or anything the endpoint said."""
    env = os.environ if env is None else env
    if config.provider == LOCAL:
        base, path = env.get("KB_INFERENCE_URL") or LOCAL_INFERENCE_URL, "embed"
    else:
        base, path = config.url or "", "embeddings"
    if not _askable(base):
        # Only KB_INFERENCE_URL gets here: the routing loader has checked a remote url. It
        # is not repeated, because what it holds is not known to be an address.
        return EmbedProbe(None, False, failure="KB_INFERENCE_URL is not an http:// or "
                          "https:// address with a host", answered=False)
    target = f"{_printable(base.rstrip('/'))}/{path}"
    client = build_embedding_client(env, config, timeout=timeout)
    try:
        vectors = _within(timeout + 1.0, lambda: client.embed([EMBED_PROBE_TEXT]))
    except TimeoutError:
        return EmbedProbe(None, False, target,
                          f"{target} gave no vector (no answer within {timeout:g} seconds)")
    except (ValueError, TypeError, AttributeError, LookupError):
        # A program that answers 200 with something else than the local client reads: bytes
        # that are not text, JSON that is not an object. The remote client refuses both.
        # The error is not repeated: a token that cannot be a header is quoted in one.
        return EmbedProbe(None, False, target, f"{target} gave no vector (the request could "
                          "not be sent, or the answer is not one vector)")
    except (InferenceError, http.client.HTTPException) as exc:
        # An HTTPException is a program that does not speak HTTP, which only the local
        # client lets through as it is. The remote client puts the status on its error; the
        # local one raises its error from the HTTP error itself.
        status = getattr(exc, "status", None) or getattr(exc.__cause__, "code", None)
        if status in _EMBED_REJECTED:
            line = f"{target} rejected a one-text embed (HTTP {status})"
            return EmbedProbe(line, False, target, line, status=status)
        if status is not None:
            return EmbedProbe(None, False, target, f"{target} gave no vector (HTTP {status})",
                              status=status)
        if isinstance(exc, ProviderUnavailable):
            return EmbedProbe(None, False, target, f"nothing answers at {target}",
                              answered=False)
        why = (f"no answer within {timeout:g} seconds" if "timed out" in str(exc)
               else "the connection broke, or the answer is not one vector")
        return EmbedProbe(None, False, target, f"{target} gave no vector ({why})")
    if not isinstance(vectors, list) or len(vectors) != 1 or not isinstance(vectors[0], list):
        # The remote client has refused such a reply itself; the local one hands it on.
        return EmbedProbe(None, False, target,
                          f"{target} gave no vector (the answer is not one vector)")
    width = len(vectors[0])
    if width != EMBED_DIMENSIONS:
        line = (f"{target} answered a one-text embed with a vector of {width} "
                f"values; every stored vector has {EMBED_DIMENSIONS}")
        return EmbedProbe(line, False, target, line)
    return EmbedProbe(None, True, target, model=client.embed_model)


def _within(seconds: float, ask: Callable[[], Any]) -> Any:
    """What `ask()` returns or raises, or `TimeoutError` when it has done neither after
    `seconds`. It is then left behind, in a thread that does not keep the process alive."""
    done: list[tuple[Any, Exception | None]] = []

    def run() -> None:
        try:
            done.append((ask(), None))
        except Exception as exc:
            done.append((None, exc))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    if not done:
        raise TimeoutError
    value, error = done[0]
    if error is not None:
        raise error
    return value


def probe_remote_embed(config: EmbedderConfig, env: Mapping[str, str] | None = None, *,
                       timeout: float = PROBE_TIMEOUT) -> str | None:
    """One line saying why the remote embedder will not embed for this install, or None.

    The refusal of `embed_probe`: one real embed of one fixed text. None when the vector
    came back at the stored width, and also when nothing answered, the request timed out,
    or the endpoint answered with any other failure: those may pass, and whether the
    endpoint is there at all is `probe_remote`'s to say. A caller that has to tell a
    verified width from no answer asks `embed_probe` itself."""
    return embed_probe(config, env, timeout=timeout).refusal


def unreachable_providers(env: Mapping[str, str] | None = None, *,
                          timeout: float = PROBE_TIMEOUT,
                          completions: bool = True,
                          embedding: bool = True) -> list[Unreachable]:
    """Every provider some task in use routes to that did not pass its probe, the local
    server first. A provider nothing in use routes to is not asked.

    `completions=False` is for an install that runs no LLM pass (`[enrichment] llm_passes
    = false`): its completion tasks are routed, because a routing file names every task,
    and never run. They are left out of every provider's tasks, so a provider that only
    they route to gets no request, and one that also embeds is named for `embed` alone.

    `embedding=False` is for an install with embedding off (`[embedding] enabled = false`):
    it has no embedder, so `embed` is routed, because a routing file names every task, and
    never run. It is left out the same way: the local server that only `embed` routes to
    (the shipped route) gets no request and no line, and an endpoint that also completes
    is named for its completion tasks alone.

    The OpenAI-compatible endpoint is asked at the address and with the key of its own
    block, whichever kind of task routes to it: the embedder's config would answer for
    the local server whenever `embed` is local.

    Strict where the two questions above are lenient: a routing file that cannot be read
    raises `RoutingError`, because a caller that warns about providers has to know which
    ones there are. `env` is read as given; pass `routing_view(env)` for a process that
    follows a `kb.toml`."""
    env = os.environ if env is None else env
    routes = load_routing(env)

    def tasks_of(provider: str) -> tuple[str, ...]:
        return tuple(sorted(
            name for name, route in routes.items()
            if route.provider == provider
            and (completions or TASKS[name].kind != COMPLETION)
            and (embedding or TASKS[name].kind != EMBED)))

    found: list[Unreachable] = []
    if tasks_of(LOCAL):
        target, detail = _ask_local(env, timeout)
        if detail is not None:
            found.append(Unreachable(LOCAL, target, tasks_of(LOCAL), detail))
    if tasks_of(REMOTE):
        # A task routes there, so the loader has already refused a file with no block.
        target, detail = _ask_remote(load_openai_endpoint(env), env, timeout)
        if detail is not None:
            found.append(Unreachable(REMOTE, target, tasks_of(REMOTE), detail))
    return found


def claude_cli_unready(env: Mapping[str, str] | None = None, *,
                       timeout: float = PROBE_TIMEOUT) -> Unreachable | None:
    """The `claude` CLI as a provider that cannot serve the completion tasks routed to
    it, or is signed in with the end of its sign-in in sight, or None.

    None when no completion task routes to claude-cli (then the CLI is not run at all),
    and when the CLI is signed in with no end of sign-in in sight. Otherwise the provider
    `claude-cli`, the sorted names of the tasks routed to it, and one of five details:

        claude was not found on PATH
        its sign-in could not be read
        claude is signed out
        its sign-in ends in N days (date)
        claude gives an end of sign-in less than a day ahead, or past (date)

    With the first three the tasks fail, and `serving` is False. With the last two the
    CLI is signed in and the tasks run: `serving` is True, and the finding is a notice
    that they will stop. The fourth is said from `LOGIN_WARN_DAYS` before the end the CLI
    reports. The fifth is the reader's `unconfirmed_end` (see `SHORT_EXPIRY_DAYS` beside
    it): the last day of a sign-in, or a date that is not the sign-in's end, and said
    either way so that a sign-in about to end never starts without a word. A date the CLI
    does not report is no finding. The CLI is found and run with `env` alone, by the rule
    the provider runs it with, within `timeout` seconds. Nothing returned holds a
    credential or an email address.

    Whether the LLM passes are on is the caller's question: an install that runs none
    routes its completion tasks all the same, and should not call this. Strict like
    `unreachable_providers`: a routing file that cannot be read raises `RoutingError`.
    `env` is read as given; pass `routing_view(env)` for a process that follows a
    `kb.toml`."""
    # Imported here: the reader is the provider's own module, and a caller that asks only
    # the questions above has no use for it.
    from kb_core.ingest.claude_cli_client import (
        DEFAULT_CLI_BINARY,
        LOGIN_WARN_DAYS,
        MISSING,
        SIGNED_OUT,
        UNREADABLE,
        cli_login_status,
    )

    env = os.environ if env is None else env
    tasks = tuple(sorted(name for name, route in load_routing(env).items()
                         if route.provider in _CLAUDE_CLI_NAMES
                         and TASKS[name].kind == COMPLETION))
    if not tasks:
        return None
    login = cli_login_status(env, timeout=timeout)
    serving = False
    if login.state == MISSING:
        detail = "claude was not found on PATH"
    elif login.state == UNREADABLE:
        detail = "its sign-in could not be read"
    elif login.state == SIGNED_OUT:
        detail = "claude is signed out"
    elif (login.days_left is not None and login.expires_at is not None
          and login.days_left < LOGIN_WARN_DAYS):
        serving = True
        detail = (f"its sign-in ends in {login.days_left:.1f} days "
                  f"({login.expires_at.date().isoformat()})")
    elif login.unconfirmed_end is not None:
        serving = True
        detail = ("claude gives an end of sign-in less than a day ahead, or past "
                  f"({login.unconfirmed_end.date().isoformat()})")
    else:
        return None
    return Unreachable(CLAUDE_CLI, login.binary or DEFAULT_CLI_BINARY, tasks, detail,
                       serving=serving)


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


def _ask_remote(config: EmbedderConfig | OpenAIEndpoint, env: Mapping[str, str],
                timeout: float) -> tuple[str, str | None]:
    """(the address shown, what is wrong with it or None) for the OpenAI-compatible
    endpoint. `config` is whichever description of it the caller holds: both carry the
    block's `url` and `api_key`."""
    base = (config.url or "").rstrip("/")
    # Read now and held only for this request, as the clients read it.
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


def _askable(url: str) -> bool:
    """Whether `url` is an address a request can be sent to at all."""
    try:
        parts = urllib.parse.urlsplit(url)
        return (parts.scheme in ("http", "https") and bool(parts.hostname)
                and (parts.port is None or parts.port > 0))
    except ValueError:
        return False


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
