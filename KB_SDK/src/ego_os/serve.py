"""`kb serve`: run the engine's services from an installed package, in the foreground.

    kb serve [--config PATH] [--only A,B] [--except A,B]

Five services, each a child process of this one and a module of the same interpreter,
started with the import path this process has:

    ingest        pulls the configured sources, runs the push receiver, enriches, embeds
    reanalyze     re-runs enrichment passes over notes whose inputs changed
    resolve       promotes and merges entities
    consolidate   derives concepts
    mcp           the MCP listener an agent connects to, on this machine only

With `[enrichment] llm_passes = false` in the config, the three in the middle only make
model calls and do not run: the default is `ingest` and `mcp`, `--except` may still name
the three, and `--only` naming one of them is refused in one line naming the setting.

One more service runs only where the config switches it on:

    http          the HTTP read and search API (`kb_core.httpapi`), with `[http] enabled = true`

It is off for every install with no `kb.toml` and for every config that does not say
otherwise, so those start the five and nothing else. With it on, `http` joins the
default selection, after the five; `--except http` leaves it out and `--only http` runs
it alone. `--only` naming `http` while the setting is off is refused in one line naming
the setting. It makes no model call, so `llm_passes = false` leaves it running.

The dashboard API and the local inference server are not started: neither is needed to
ingest, embed or serve an agent, the dashboard has a web application beside it that an
installed package does not carry, and the inference server is a separate program that a
host points the engine at with `KB_INFERENCE_URL` when its routing uses one.

**Before any child starts.** A child that cannot start exits, and a supervisor restarts
what exits: a mistake in the config would be the same error printed every thirty seconds
for ever. So everything that would stop a child at start-up is checked here first, in this
order, and the first failure is one line on stderr and exit status 1:

1. The optional packages the selection needs. `consolidate` needs the `graph` extra;
   `mcp` needs the `server` extra, and so do `http` and, when the receiver is on,
   `ingest`. A
   service whose packages are not installed is never left out quietly: the start is
   refused with the line every missing extra gives (`kb_core.extras.message`), which
   names the requirement to install, followed by how to run without that service.
2. The config and its sources, exactly as `kb config check` judges them. Every child
   loads the same file.
3. The database URL: the variable the config reads it from must be set. No child falls
   back to an address built from other variables, because none is given the chance.
4. The receiver's key, when the ingest daemon is selected and the receiver is on. The
   daemon refuses a missing, short or placeholder key.
5. The MCP listener's host, when the listener is selected. It is served without
   authentication, and the MCP library checks the Host header of a request (what stops a
   web page in a browser on the same machine from reaching it) only for a listener bound
   to `127.0.0.1`, `localhost` or `::1`. Any other host is refused, another loopback
   address included. The HTTP API, when it is selected, is held to the rule its own
   module applies (`kb_core.httpapi.auth.bind_plan`): on one of those three hosts it is
   served without a credential, on any other it needs `[http] secret`, and a secret
   that is set must resolve to a value the receiver's rule for a key accepts.
6. The ports of the listener, of the receiver and of the HTTP API: something already
   listening there would make the child fail to bind.
7. The inference routing file and the key variable of its OpenAI-compatible endpoint. A
   daemon and the listener both refuse to start with a routing file that does not
   validate, and, while embedding is on, with the key variable of a remote embedder
   unset. With the LLM passes on, the same variable unset is also refused when a
   completion task routes to that endpoint: a daemon would stop at the first client it
   builds. Off means nothing is asked, a key included: with the passes off no completion
   provider is, and with embedding off no embedding provider is.
8. The policy file, which every child loads, and what a selected daemon reads from the
   enrichment file and the prompt directory as it starts: the passes (ingest and
   reanalysis), the meaning judge's prompt (ingest, unless `KB_INSTANCE_MEANING_GATE` is
   `off`), and the concept and area labellers' prompts (consolidation). A prompt is
   looked for beside the enrichment file in use and then among the ones shipped with the
   engine, so a host that names an enrichment file of its own needs no prompt beside it;
   what is refused is a policy that does not load, an enrichment file that does not
   read, a prompt or schema found in neither place, and, for reanalysis, recrawl passes
   that are some but not all of the ones a re-crawl reason needs (the daemon finishes
   with none and stops at start with only some). With the LLM passes off the ingest
   daemon reads neither its passes nor the meaning judge's prompt, and neither is checked.
9. The config's `[preferences]`, when it sets any, exactly as an engine opened with it
   applies them when it builds its `KnowledgeBase`, which every child does: the
   categories are added to the policy's taxonomy, and each preference must have a place
   to render in the prompts the install sends. A preference with nowhere to render (a
   prompt the overlay replaces without its marker, a pass of the host's own, a policy
   with a taxonomy of its own) would stop every child at start. A config that sets no
   preference reads nothing more for this check.

Then, when `embed` routes to a remote embedder and embedding is on, that embedder is
asked for one real embed of one fixed text (never a note), within the probe's five
seconds. An endpoint that rejects it (HTTP 400, 401, 403 or 404), or answers with a vector
of another width than every stored vector has, refuses the start in one line naming the
endpoint and the status or the width; the key and the text are never in it.

Then the database is opened and migrated, once, in this process. An unreachable database,
a database the engine must not install itself in and a failed migration are refusals too,
and the children start against a schema that is already current. With `[database]
migrate = "manual"` nothing is applied here or by any child: a schema that lacks a
migration is a refusal that names the missing versions and `kb migrate`, the command
that applies them, and no child is started.

**What is only a warning.** An inference provider that is routed to and does not answer
fails the tasks sent to it, which are retried; the services have other work, and the
provider may simply come up later. So it is said on stderr and the start goes on. The
question asked of a provider to learn whether it is there carries no text. With the LLM
passes off the completion tasks are not counted: a provider that only they route to is
not asked, and no line names them. With embedding off `embed` is not counted either: an
install that never configured an embedder is told nothing about the local inference
server its routing file still names.

The `claude` command-line tool is a provider too, and has no address to try. With the LLM
passes on and a completion task routed to `claude-cli`, the command is asked whether it is
signed in (`claude auth status`, which sends nothing to a model), and one line names the
tasks when it is not found, its sign-in cannot be read, it is signed out, or its sign-in
ends within seven days. The line says how to sign in, and never holds a token or an
address. It is a warning for the same reason: the tasks are retried, and signing in needs
no restart. With the passes off the command is never run.

**Each child's environment** is this process's own, with:

- `KB_DATABASE_URL` set to the URL the config points at, so that the URL this command
  resolved, checked and migrated is the one every child opens. Each child would resolve
  the same URL from the config file by itself; the variable is what every one of them
  reads first.
- `KB_CONFIG` set to the config file in use, so a child reads the file this command
  chose, the one in the working directory included; removed when there is no file.
- `KB_SUPERVISOR=none`, which tells the health check that neither launchd nor systemd
  runs these services, and `PYTHONUNBUFFERED=1`, so a child's lines arrive as written.
- for the listener only: `KB_MCP_TRANSPORT=http` with the host and port of `[mcp]`, and
  `KB_MCP_AUTH` and `KB_MCP_PUBLIC_HOSTNAME` removed. Those two belong to the
  authenticated public listener; left in a shell, one would put an auth wall on this
  listener and the other would stop it at start-up. `[mcp] transport` is not consulted:
  a listener is what this command starts.

A child inherits the working directory, where a relative path in the environment still
means what it meant to the operator. It does not import from there. `python -m` would put
the working directory first on a child's import path, ahead of the standard library and
of every installed package, and the `kb` command that ran the checks above has no such
entry: a file of the host's own named like a module a service imports would pass every
check and then stop each child at its first import, for ever, and a connector that only
the working directory holds would be refused here although the children could load it.
So each child is started with `-P`, and imports exactly what this process can import. A
host whose connector lives in its working directory puts that directory on `PYTHONPATH`,
which this process and every child read alike.

**Stopping.** Ctrl-C, SIGTERM or a closed terminal stops every child's process group and
exits 0. A child that exits by itself with status 0 has finished (the reanalysis daemon
does when no pass is configured for it) and is not started again; when every child has
finished that way the command exits 0. A child that fails, or that cannot be started at
all, is tried again with a growing delay.

**Exit status.** 0 after a stop; 1 for a start that was refused, and when no service is
left running although one of them never finished cleanly; 2 for a usage error (a service
name this command does not know, an empty selection, a tenant process).

Only the owner's services are run. Under `KB_TENANT` naming a tenant the command stops at
once: a tenant process never reads `kb.toml`, and a tenant's services are started by the
command that knows the tenant registry.
"""
from __future__ import annotations

import io
import os
import socket
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import redirect_stderr

import psycopg
from psycopg.conninfo import conninfo_to_dict

from ego_os.attach import listener_url
from kb_core import extras
from kb_core.config import (
    ConfigError,
    LoadedConfig,
    command_config_path,
    load_config,
    tenant_process,
)
from kb_core.config.cli import check_loaded, check_preferences_loaded
from kb_core.db import SchemaRefusal, pending_migrations
from kb_core.engine import Engine, engine_env, migrate_at_start, policy_error_for
from kb_core.httpapi.auth import LOOPBACK_HOSTS, BindRefused, bind_plan
from kb_core.inference_probe import (
    PROBE_TIMEOUT,
    claude_cli_unready,
    probe_remote_embed,
    unreachable_providers,
)
from kb_core.inference_routing import (
    COMPLETION,
    TASKS,
    EmbedderConfig,
    OpenAIEndpoint,
    RoutingError,
    TaskRoute,
    load_embedder_config,
    load_openai_endpoint,
    load_routing,
)
from kb_core.ingest.daemon import receiver_switch
from kb_core.ingest.llm import load_passes, passes_for_phase
from kb_core.ingest.receiver import InsecureSecretError, require_secret
from kb_core.policy import PolicyError, load_policy
from kb_core.preferences import start_up_line
from kb_core.prompts import PromptResolver, prompts_base_dir
from kb_core.run_stack import Supervisor

# The services, in the order they are started and listed whatever order was typed.
SERVICES = ("ingest", "reanalyze", "resolve", "consolidate", "mcp")

# The services that exist only to make model calls. None of them runs for a config with
# `[enrichment] llm_passes = false`.
MODEL_SERVICES = ("reanalyze", "resolve", "consolidate")

# The services that run only where the config switches them on: the HTTP API, with
# `[http] enabled = true`. Never part of the default selection otherwise, and started
# after the five.
OPTIONAL_SERVICES = ("http",)

# Every name `--only` and `--except` know, in the order services are started and listed.
_KNOWN = (*SERVICES, *OPTIONAL_SERVICES)

# The module each service is, run as `python -m <module>` by this interpreter. No console
# script is looked up, so a child is the code this process was installed with.
MODULES = {
    "ingest": "kb_core.ingest.daemon",
    "reanalyze": "kb_core.analysis.daemon",
    "resolve": "kb_core.entity_resolve_daemon",
    "consolidate": "kb_core.consolidate_daemon",
    "mcp": "kb_mcp.server",
    "http": "kb_core.httpapi",
}

# The hosts the unauthenticated listener may be bound to: the ones for which the MCP
# server checks a request's Host header (`kb_mcp.server.local_transport_security`). The
# server is not imported for its own list, because this process has no other use for it;
# a test holds the two lists together.
MCP_HOSTS = ("127.0.0.1", "localhost", "::1")

# What this command's own lines start with: the supervisor's on stdout, and refusals and
# warnings on stderr under the name the operator typed.
_LABEL = "kb-serve"
_PROG = "kb serve"

# The variables the engine reads the database URL and the receiver's key from when a
# config names no other.
_DSN_ENV = "KB_DATABASE_URL"
_RECEIVER_SECRET_ENV = "KB_INGEST_SECRET"

# Seconds a connection to a configured port may take before the port counts as free.
_PORT_PROBE_TIMEOUT = 0.5


class ServeRefusal(Exception):
    """Why `kb serve` will not start. `str(exc)` is the line for the operator, and never
    holds a credential or a database URL."""


def select_services(only: str | None, excluded: str | None) -> list[str]:
    """The services to run: `only` (the five of `SERVICES` when None) less `excluded`,
    in the order they are started whatever order was typed. Both are comma-separated;
    blanks around a name and empty items are ignored.

    `http`, the service a config switches on, is a name both options know, and is in
    the answer only when `only` names it: whether it joins a default selection is the
    config's to say, which is not read here (`with_http`).

    Raises `ValueError`, listing the names, for a name that is not one of them and for a
    selection that leaves nothing to run."""
    known = ", ".join(_KNOWN)
    chosen = set(SERVICES) if only is None else _names(only)
    chosen -= _names(excluded)
    if not chosen:
        raise ValueError(f"no service is left to run; the services are {known}")
    return [service for service in _KNOWN if service in chosen]


def _names(text: str | None) -> set[str]:
    """The service names in one option as typed, or `ValueError` for one that is not a
    service."""
    found = {item.strip() for item in (text or "").split(",")} - {""}
    unknown = sorted(found - set(_KNOWN))
    if unknown:
        raise ValueError(f"unknown service {', '.join(map(repr, unknown))}; "
                         f"the services are {', '.join(_KNOWN)}")
    return found


def with_http(services: Sequence[str], *, only: str | None, excluded: str | None,
              enabled: bool) -> list[str]:
    """The services to run once the config's `[http] enabled` is known.

    Off, `services` as they are, which is the selection every install had before the
    HTTP API existed; and `ServeRefusal` naming the setting when `only` asked for
    `http`, because a child started with the setting off would stop at once, for ever.
    `--except http` is accepted either way. On, `http` joins a default selection, last,
    unless `excluded` names it; with `only`, it runs when `only` names it."""
    if not enabled:
        if "http" in services:
            raise ServeRefusal("http.enabled is false; --only names the http service, "
                               "which runs only with [http] enabled = true")
        return list(services)
    if only is None and "http" not in _names(excluded) and "http" not in services:
        return [*services, "http"]
    return list(services)


def drop_model_services(services: Sequence[str], *, only: str | None,
                        llm_passes: bool) -> list[str]:
    """The services to run once the config's `[enrichment] llm_passes` is known.

    On, `services` as they are. Off, `services` without the three that only make model
    calls (`MODEL_SERVICES`); and when `only` was given and still selects one of them,
    `ServeRefusal` naming the setting and those services, because the operator asked for
    something this config cannot run. `--except` may name them as before, unless it
    leaves nothing but them: then nothing is left to run, and that is refused too, as a
    selection that leaves no service is, instead of migrating and stopping at once."""
    if llm_passes:
        return list(services)
    asked = [service for service in services if service in MODEL_SERVICES]
    if only is not None and asked:
        raise ServeRefusal("enrichment.llm_passes is false; --only names what only makes "
                           f"model calls: {', '.join(asked)}")
    kept = [service for service in services if service not in MODEL_SERVICES]
    if not kept:
        raise ServeRefusal("enrichment.llm_passes is false; no service is left to run, "
                           f"because {', '.join(asked)} only make model calls")
    return kept


def child_command(service: str) -> list[str]:
    """The argv of one service: its module, run by the interpreter running this.

    `-P` keeps the working directory off the child's import path, so the child imports
    what this process imports and nothing a host keeps beside its `kb.toml` can stand in
    for an installed module (see the module docstring)."""
    return [sys.executable, "-P", "-m", MODULES[service]]


def child_env(service: str, loaded: LoadedConfig, env: Mapping[str, str],
              dsn: str) -> dict[str, str]:
    """The whole environment of one service: `env` with what the module docstring lists
    laid over it. A new dict every time; `env` is never written."""
    child = dict(env)
    child["KB_SUPERVISOR"] = "none"
    child["PYTHONUNBUFFERED"] = "1"
    child[_DSN_ENV] = dsn
    if loaded.path is None:
        # No file is in use. A blank or stale value must not make a child look for one.
        child.pop("KB_CONFIG", None)
    else:
        child["KB_CONFIG"] = str(loaded.path)
    if service == "mcp":
        mcp = loaded.config.mcp
        child["KB_MCP_TRANSPORT"] = "http"
        child["KB_MCP_HOST"] = mcp.host
        child["KB_MCP_PORT"] = str(mcp.port)
        # The public listener's two settings. With either present this child would not be
        # the local listener: one adds an auth wall, the other stops it at start-up.
        child.pop("KB_MCP_AUTH", None)
        child.pop("KB_MCP_PUBLIC_HOSTNAME", None)
    return child


def start_up_checks(loaded: LoadedConfig, services: Sequence[str],
                    env: Mapping[str, str]) -> str:
    """Refuse a start that would leave a child restarting in a loop, and return the
    database URL the children are given.

    Raises `ServeRefusal` for the first check that fails, in the order of the module
    docstring. Nothing is started and no database is connected to; the port check makes
    one loopback connection per configured port."""
    config = loaded.config

    _check_extras(services, loaded)

    try:
        check_loaded(loaded)
    except ConfigError as exc:
        raise ServeRefusal(str(exc)) from exc

    url = config.database.url
    dsn = (url.resolve(env) or "").strip()
    if not dsn:
        raise ServeRefusal(f"database.url: the environment variable "
                           f"{url.env_name or _DSN_ENV} is not set")

    receiver = config.ingest.receiver
    with_receiver = "ingest" in services and receiver.enabled
    if with_receiver:
        try:
            # The check words its refusal for the variable it is told. A config that
            # reads the key from another one than the engine's own is told about the
            # variable it has to set.
            require_secret(receiver.secret.resolve(env),
                           name=receiver.secret.env_name or _RECEIVER_SECRET_ENV)
        except InsecureSecretError as exc:
            raise ServeRefusal(str(exc)) from exc

    with_listener = "mcp" in services
    if with_listener:
        check_listener_host(config.mcp.host)
    with_api = "http" in services
    if with_api:
        # The one rule, made by the function the child's own `main` calls again: there
        # is no way to start the HTTP API open.
        try:
            bind_plan(config.http, env)
        except BindRefused as exc:
            raise ServeRefusal(str(exc)) from exc

    if with_listener and _in_use(config.mcp.host, config.mcp.port):
        raise ServeRefusal(f"[mcp] port {config.mcp.port} on {config.mcp.host} is in use")
    if with_receiver and _in_use(receiver.host, receiver.port):
        raise ServeRefusal(
            f"[ingest] receiver port {receiver.port} on {receiver.host} is in use")
    if with_api and _in_use(config.http.host, config.http.port):
        raise ServeRefusal(
            f"[http] port {config.http.port} on {config.http.host} is in use")

    # The routing as the children will read it: the file `[files] inference` names when
    # the config names one. Loading the embedder's settings validates the whole file
    # first, as a daemon does. Only the file and the key's presence are examined; no
    # client is built here, and no provider is asked anything by this check.
    view = engine_env(config, env)
    embedder, routes, endpoint = read_routing(view)
    # The embedder's key, asked for only while the install embeds. With embedding off no
    # child builds an embedder, so none reads the variable and none would stop for it.
    if config.embedding.enabled:
        check_embedder_key(embedder, view)
    # The same endpoint's completion tasks, which run only with the LLM passes on. Off,
    # nothing is asked of a completion provider, so its key is not asked for either.
    completes = sorted(name for name, route in routes.items()
                       if TASKS[name].kind == COMPLETION
                       and route.provider == "openai-compatible")
    key = endpoint.api_key if endpoint is not None else None
    if (config.enrichment.llm_passes and completes and key is not None
            and not (key.resolve(view) or "").strip()):
        raise ServeRefusal(
            f"the inference routing names {key.env_name} for the key of the "
            f"openai-compatible endpoint, which {', '.join(completes)} route to, and "
            "that variable is not set")

    _check_policy_and_prompts(services, view, loaded, env)

    # Last, and whatever is selected: every child builds a `KnowledgeBase`, and that is
    # where an engine applies its preferences. With none set this reads and imports
    # nothing.
    try:
        check_preferences_loaded(loaded, env)
    except PolicyError as exc:
        raise ServeRefusal(str(exc)) from exc
    return dsn


def check_listener_host(host: str) -> None:
    """Refuse a `[mcp] host` the unauthenticated listener is not started on."""
    if host not in MCP_HOSTS:
        # The value is not repeated: what the operator needs is the three that are taken.
        raise ServeRefusal("[mcp] host must be 127.0.0.1, localhost or ::1 for the listener "
                           "kb serve starts (it serves without authentication)")


def read_routing(view: Mapping[str, str]) -> tuple[EmbedderConfig, dict[str, TaskRoute],
                                                   OpenAIEndpoint | None]:
    """The embedder, the route of every task and the OpenAI-compatible endpoint, if any,
    of the inference routing file `view` names, or `ServeRefusal` when it does not load.
    `view` is the environment as the config sees it (`engine_env`)."""
    try:
        return load_embedder_config(view), load_routing(view), load_openai_endpoint(view)
    except RoutingError as exc:
        raise ServeRefusal(str(exc)) from exc
    except (OSError, ValueError) as exc:
        # What the loader does not put in words of its own: a file that is not TOML, a
        # directory, a file this process may not read. Each stops a daemon just the same.
        raise ServeRefusal("the inference routing file does not load "
                           f"({type(exc).__name__}: {exc})") from exc


def check_embedder_key(embedder: EmbedderConfig, view: Mapping[str, str]) -> None:
    """Refuse an embedder whose key is named by a variable that is not set."""
    key = embedder.api_key
    if key is not None and not (key.resolve(view) or "").strip():
        raise ServeRefusal(f"the inference routing names {key.env_name} for the embedding "
                           "endpoint's key, and that variable is not set")


def _check_extras(services: Sequence[str], loaded: LoadedConfig) -> None:
    """Refuse a selection that needs optional packages this install does not hold.

    One refusal, for the first service found short, which also says when the selection
    needs the other extra too and how to run without. A service is never dropped to make
    the start succeed. For the receiver, "how to run without" is the switch that applies:
    with no kb.toml the receiver is on by default and a variable turns it off, so the
    line names the variable and not a config setting nobody wrote."""
    short: list[tuple[str, str]] = []       # (extra, what needs it)
    leave_out: list[str] = []               # how to run without each
    if "consolidate" in services and extras.missing("graph"):
        short.append(("graph", "the consolidate service of kb serve"))
        leave_out.append("consolidate")
    if "mcp" in services and extras.missing("server", "kb_mcp", "mcp"):
        short.append(("server", "the mcp service of kb serve"))
        leave_out.append("mcp")
    if "http" in services and extras.missing("server", "fastapi", "starlette", "uvicorn"):
        short.append(("server", "the http service of kb serve"))
        leave_out.append("http")
    without = [f"kb serve --except {','.join(leave_out)}"] if leave_out else []
    if ("ingest" in services and loaded.config.ingest.receiver.enabled
            and extras.missing("server", "fastapi", "starlette", "uvicorn")):
        on, off = receiver_switch(loaded)
        short.append(("server", f"the push receiver of kb serve ({on})"))
        without.append(off)
    if not short:
        return
    extra, feature = short[0]
    line = extras.message(extra, feature)
    also = sorted({other for other, _ in short} - {extra})
    if also:
        line += (f" This selection needs [{also[0]}] as well: 'ego-os[graph,server]' "
                 f"holds both.")
    raise ServeRefusal(f"{line} To run without: {' and '.join(without)}.")


def _check_policy_and_prompts(services: Sequence[str], view: Mapping[str, str],
                              loaded: LoadedConfig, env: Mapping[str, str]) -> None:
    """Load what a selected child loads from the policy file, the enrichment file and
    the prompt directory before it does anything else, and raise `ServeRefusal` for the
    first of them that does not load. `view` is the environment as the config sees it
    (`engine_env(loaded.config, env)`), which is how the children read all three. A
    policy file that `[files] policy` names and that does not load is reported as named
    there, as the engine reports it, not by the variable the view carries it in.

    Nothing is sent anywhere: the files are read and their prompts expanded, as each
    daemon does once at start. With `[enrichment] llm_passes = false` the ingest daemon
    reads neither its passes nor the meaning judge's prompt, so neither is checked: the
    policy is all that is left."""
    llm_passes = loaded.config.enrichment.llm_passes
    try:
        # The loader says on stderr when it falls back to the built-in policy. Every
        # child says so too, under its own name; once more here would only be noise.
        with redirect_stderr(io.StringIO()):
            policy = load_policy(view)
    except PolicyError as exc:
        raise ServeRefusal(str(policy_error_for(exc, loaded.config, env, loaded.path))) from exc
    except OSError as exc:
        # A policy path that names a directory, or a file this process may not read: the
        # loader words only a missing file and one that is not TOML.
        raise ServeRefusal(f"the policy file does not load ({type(exc).__name__}: {exc})") from exc

    if llm_passes and ("ingest" in services or "reanalyze" in services):
        try:
            passes = load_passes(view, policy)
        except PolicyError as exc:
            raise ServeRefusal(f"the enrichment passes do not load: {exc}") from exc
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            # A file a pass names that is nowhere, a file that is not TOML or not JSON, a
            # pass with no name, a `pass` that is not a list of tables: each stops the
            # daemon the same way it stops this.
            raise ServeRefusal("the enrichment passes do not load "
                               f"({type(exc).__name__}: {exc})") from exc
        recrawl = passes_for_phase(passes, "recrawl")
        if "reanalyze" in services and recrawl:
            # The reanalysis daemon finishes when no recrawl pass is configured, and
            # stops at start when some are and not every pass a re-crawl reason needs.
            # Imported here: only that daemon's rule is wanted, and only for this check.
            from kb_core.analysis.daemon import validate_recrawl_passes
            try:
                validate_recrawl_passes(recrawl)
            except RuntimeError as exc:
                raise ServeRefusal(f"the enrichment passes do not load: {exc}") from exc

    names: list[str] = []
    if "ingest" in services and llm_passes and _meaning_gate_on(view):
        from kb_core.meaning_judge import SYSTEM_FILE as meaning_prompt
        names.append(meaning_prompt)
    if "consolidate" in services:
        # Imported here: the module behind the area labeller loads the graph libraries,
        # which a start without the consolidation daemon has no use for.
        from kb_core.concept_judge import SYSTEM_FILE as concept_prompt
        from kb_core.consolidate import env_flag
        from kb_core.lobes import LOBE_SYSTEM_FILE
        names.append(concept_prompt)
        if env_flag(view.get("KB_CONSOLIDATE_LOBES"), True):
            names.append(LOBE_SYSTEM_FILE)
    prompts = PromptResolver(policy, prompts_base_dir(view))
    for name in names:
        try:
            prompts.load(name)
        except PolicyError as exc:
            raise ServeRefusal(str(exc)) from exc


def _meaning_gate_on(env: Mapping[str, str]) -> bool:
    """Whether the ingest daemon builds its meaning judge, read as the daemon reads it."""
    return env.get("KB_INSTANCE_MEANING_GATE", "on").strip().lower() != "off"


def _in_use(host: str, port: int) -> bool:
    """Whether something accepts a connection on `host` and `port` right now.

    Decided by connecting, not by binding: a bind would have to use the very socket
    options the child's server uses to agree with it about what counts as taken."""
    try:
        with socket.create_connection((host, port), timeout=_PORT_PROBE_TIMEOUT):
            return True
    except (OSError, OverflowError):
        # Refused, unreachable, unresolvable, timed out, or a port no socket can name:
        # nothing listens there. Whether the child can bind it is the child's to find out.
        return False


def apply_migrations(engine: Engine) -> list[str]:
    """What `kb migrate` runs on the engine it opened: every pending migration is
    applied, whatever `[database] migrate` says, and the versions applied are returned.
    Under `manual` this command is the step that applies them."""
    return engine.migrate()


def list_pending(engine: Engine) -> list[str]:
    """What `kb migrate --list` runs on the engine it opened: the versions the database
    lacks, in the order they would be applied. It reads and applies nothing."""
    with engine.pool.connection() as conn:
        return pending_migrations(conn, schema=engine.schema)


def safe_reason(dsn: str, variable: str) -> Callable[[Exception], str]:
    """What puts an error of the driver's into one line without the database URL or its
    password. Raises `ServeRefusal`, naming `variable` and quoting nothing, for a `dsn` the
    driver cannot read: its complaint about one repeats pieces of it. So is a URL with a
    bare @ or / in its password, which the driver reads as one with a shorter password and
    the rest of it in the host's or the database's name. A bare @ in the database's own name
    looks the same, so it is refused too."""
    scheme, found, rest = dsn.partition("://")
    if found and scheme in ("postgresql", "postgres"):
        # As the driver splits it: the login ends at the first @, unless a / comes before
        # it, and only what follows the login ends at a ?.
        login, _, after = rest.partition("@")
        if "@" in (rest if "/" in login else after).partition("?")[0]:
            raise ServeRefusal(
                f"database.url: the value of {variable} is not a database URL the driver can "
                "read as it is meant: in a user name, a password or a database name, @ is "
                "written %40, / is %2F and : is %3A")
    try:
        password = str(conninfo_to_dict(dsn).get("password") or "")
    except psycopg.Error as exc:
        raise ServeRefusal(f"database.url: the value of {variable} is not a database URL "
                           "or connection string the driver can read") from exc

    def reason(exc: Exception) -> str:
        text = " ".join(str(exc).split())
        for secret in (dsn, password):
            if secret:
                text = text.replace(secret, "<hidden>")
        return text or type(exc).__name__

    return reason


def migrate_database(loaded: LoadedConfig, dsn: str, env: Mapping[str, str], *,
                     action: Callable[[Engine], list[str]] = migrate_at_start,
                     doing: str = "the migration") -> list[str]:
    """Apply the pending migrations in this process and return their names.

    Through the engine, like every process that migrates: the engine opens the
    connection, puts it on the config's schema and runs the start-up check first.

    Done here, before any child starts, so that a database that cannot be reached or
    must not be installed into stops the command once instead of stopping every child
    again and again. The pool it opens holds one connection and is closed before this
    returns.

    `action` is what is run on the opened engine, and its result is returned. Left out,
    it is what every entry point does at start (`kb_core.engine.migrate_at_start`): the
    migrations are applied, unless the config says `[database] migrate = "manual"`, and
    then a schema that lacks one is a refusal naming what is missing. `kb migrate` passes
    its own (`apply_migrations`, `list_pending`) and so shares every refusal below, word
    for word. `doing` names the action in the one line a failure inside it is given.

    Raises `ServeRefusal` for a URL the driver cannot read, a database that does not
    answer, one the engine refuses to start in, and a migration that fails. The text
    names the variable the URL is read from and never the URL: what the driver reports
    has the URL and its password taken out, and a URL the driver cannot read is not
    quoted at all, because the driver's complaint about one repeats pieces of it."""
    variable = loaded.config.database.url.env_name or _DSN_ENV
    reason = safe_reason(dsn, variable)
    try:
        engine = Engine.open(loaded, dsn=dsn, max_size=1, env=env)
        try:
            return action(engine)
        finally:
            engine.close()
    except SchemaRefusal as exc:
        # The problem, then on the following lines what to change or the SQL to run.
        raise ServeRefusal(str(exc)) from exc
    except psycopg.OperationalError as exc:
        # Also what a pool raises when no connection could be had within its own limit.
        raise ServeRefusal(
            f"the database {variable} names cannot be reached ({reason(exc)})") from exc
    except psycopg.Error as exc:
        raise ServeRefusal(f"{doing} failed in the database {variable} names "
                           f"({type(exc).__name__}: {reason(exc)})") from exc


def remote_embedder_check(loaded: LoadedConfig, env: Mapping[str, str], *,
                          timeout: float = PROBE_TIMEOUT) -> None:
    """Prove a remote embedder before anything starts: when `embed` routes to one and
    embedding is on, send it one real embed of one fixed text, and raise `ServeRefusal`
    when it rejects that embed (400, 401, 403, 404) or answers with a vector of another
    width than every stored vector has. The line names the endpoint and the status or the
    width, never the key or the text.

    Nothing is sent for a local embedder or with embedding off. An endpoint that does not
    answer within `timeout`, or answers with a failure that may pass, is left to
    `inference_warnings`, as before. The routing was loaded by `start_up_checks`."""
    if not loaded.config.embedding.enabled:
        return
    view = engine_env(loaded.config, env)
    embedder = load_embedder_config(view)
    if embedder.provider == "local":
        return
    line = probe_remote_embed(embedder, view, timeout=timeout)
    if line is not None:
        raise ServeRefusal(f"the remote embedder at {line}; nothing was started")


def inference_warnings(loaded: LoadedConfig, env: Mapping[str, str], *,
                       timeout: float = 5.0) -> list[str]:
    """One line for each inference provider the routing sends a task in use to and that
    does not answer: the local inference server, an OpenAI-compatible endpoint. Empty
    when all answer.

    With `[enrichment] llm_passes = false` the completion tasks are not in use: a provider
    that only they route to is not asked, and no line names them. With `[embedding]
    enabled = false` the same holds for `embed`: the install has no embedder, so the
    local inference server its routing names for `embed` is not asked and not named.

    Never a reason to stop. The routing was loaded by `start_up_checks`, so reading it
    again here does not fail; a provider is asked whether it is there with a request that
    carries no text."""
    return [
        f"the {found.provider} inference provider is unreachable at {found.target} "
        f"({found.detail}); tasks that need it: {', '.join(found.tasks)}; "
        "they fail until it answers"
        for found in unreachable_providers(
            engine_env(loaded.config, env), timeout=timeout,
            completions=loaded.config.enrichment.llm_passes,
            embedding=loaded.config.embedding.enabled)
    ]


def claude_cli_warnings(loaded: LoadedConfig, env: Mapping[str, str], *,
                        timeout: float = 5.0) -> list[str]:
    """One line when the LLM passes are on, a completion task routes to `claude-cli`, and
    the `claude` command is not found, cannot say whether it is signed in, is signed out,
    or has a sign-in that ends within days. The line names every such task and the two
    ways to sign in. Empty otherwise.

    Two wordings, because they are two conditions. A command that is missing, cannot be
    read or is signed out "is not ready", and its tasks "fail until it is". A command
    that is signed in and gives an end of its sign-in within days "is signed in, with an
    end in sight": its tasks run, and the line says so, and never that they fail.

    Never a reason to stop, as for a provider that does not answer: the tasks fail and
    are retried, and signing in needs no restart. With `[enrichment] llm_passes = false`
    nothing is asked and the command is not run. It is found and run with `env`, the
    environment the children are given, so the answer is about the `claude` they would
    run; `claude auth status` sends no text to a model, and the line holds no credential
    and no address."""
    if not loaded.config.enrichment.llm_passes:
        return []
    found = claude_cli_unready(engine_env(loaded.config, env), timeout=timeout)
    if found is None:
        return []
    tasks = ", ".join(found.tasks)
    if found.serving:
        return [
            f"the {found.provider} inference provider is signed in, with an end in sight "
            f"({found.detail}); tasks that run through it: {tasks}; they run until the "
            "sign-in ends; sign in again before then with claude auth login, or set "
            "CLAUDE_CODE_OAUTH_TOKEN from claude setup-token"
        ]
    return [
        f"the {found.provider} inference provider is not ready ({found.detail}); "
        f"tasks that need it: {tasks}; they fail until it is; "
        "sign in with claude auth login, or set CLAUDE_CODE_OAUTH_TOKEN from "
        "claude setup-token"
    ]


def http_url(host: str, port: int) -> str:
    """The address of the HTTP API bound to `host` and `port`. An IPv6 address is put in
    brackets, as a URL requires."""
    return f"http://{f'[{host}]' if ':' in host else host}:{port}"


def http_warnings(loaded: LoadedConfig, services: Sequence[str]) -> list[str]:
    """One line when the HTTP API is selected and bound off this machine's loopback
    names. By then the start-up checks have made sure it has a secret; the line says
    what a secret does not do. Empty otherwise."""
    api = loaded.config.http
    if "http" not in services or api.host in LOOPBACK_HOSTS:
        return []
    return [f"the HTTP API is bound to {api.host!r}, which other machines may reach; its "
            "secret is a bearer token sent over plain HTTP, so put TLS in front of it (a "
            "reverse proxy or a tunnel)"]


def main(config: str | None = None, *, only: str | None = None,
         excluded: str | None = None, env: Mapping[str, str] | None = None) -> int:
    """Run `kb serve` and return its exit status.

    `config` is the path given on the command line, if any; `only` and `excluded` are the
    two selections as typed; `env` is the environment to read and to hand the children
    (the process's own when omitted). Refusals and warnings go to stderr under the
    command's name; the supervisor's lines and each child's output go to stdout."""
    env = os.environ if env is None else env

    tenant = tenant_process(env)
    if tenant is not None:
        _say("runs the owner's services; for a tenant use kb-run --tenant <slug>")
        return 2
    try:
        services = select_services(only, excluded)
    except ValueError as exc:
        _say(str(exc))
        return 2

    try:
        loaded = load_config(command_config_path(config, env=env), env=env)
        services = with_http(services, only=only, excluded=excluded,
                             enabled=loaded.config.http.enabled)
        services = drop_model_services(services, only=only,
                                       llm_passes=loaded.config.enrichment.llm_passes)
        dsn = start_up_checks(loaded, services, env)
        remote_embedder_check(loaded, env)
        migrate_database(loaded, dsn, env)
    except (ConfigError, ServeRefusal) as exc:
        _say(str(exc))
        return 1
    for line in (*inference_warnings(loaded, env), *claude_cli_warnings(loaded, env),
                 *http_warnings(loaded, services)):
        _say(f"warning: {line}")

    where = loaded.path if loaded.path is not None else "the environment (no kb.toml)"
    print(f"[{_LABEL}] config: {where}", flush=True)
    preferences = start_up_line(loaded.config.preferences,
                                None if loaded.path is None else str(loaded.path))
    if preferences is not None:
        print(f"[{_LABEL}] {preferences}", flush=True)
    if "mcp" in services:
        # The address `kb mcp --attach` works out from the same config, built by the
        # same function, so what is printed here is what an agent attaches to.
        listener = loaded.config.mcp
        print(f"[{_LABEL}] MCP listener: {listener_url(listener.host, listener.port)}",
              flush=True)
    if "http" in services:
        api = loaded.config.http
        print(f"[{_LABEL}] HTTP API: {http_url(api.host, api.port)}", flush=True)
    print(f"[{_LABEL}] starting: {', '.join(services)} (Ctrl-C stops everything)", flush=True)

    return Supervisor(
        services, command=child_command,
        env=lambda service: child_env(service, loaded, env, dsn),
        label=_LABEL, restart_clean_exit=False).run()


def _say(line: str) -> None:
    print(f"{_PROG}: {line}", file=sys.stderr, flush=True)
