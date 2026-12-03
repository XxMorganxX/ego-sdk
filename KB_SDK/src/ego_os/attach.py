"""`kb mcp --attach`: relay a client that speaks MCP on this process's standard streams to
an MCP listener that is already running.

    kb mcp --attach [--url URL] [--wait SECONDS] [--config PATH]

A client that can only start a server as a subprocess is given this command. The server
it reaches is the listener `kb serve` runs: one process holds the database pool, and any
number of clients attach to it without each opening the database, migrating it and
loading the engine for itself.

**A relay, not a server.** Every message the client writes is posted to the listener and
every message the listener sends is written back, as it came. The instructions, the tool
list, each result and each error are the listener's own; nothing is declared, filtered
or rewritten here. The session with the listener (the handshake, the session header, the
stream the listener may speak on unasked) is the MCP library's HTTP client, which
recognises those messages as they pass.

**Thin.** This module imports the standard library at the top and nothing else. The MCP
library, the HTTP client and the config loader are imported by the functions that need
them, and no engine or database code is imported at all: the process never loads a
database driver and needs no database URL.

**The address.** `--url` is used as written and no config is read. Without it the
address is `http://<host>:<port>/mcp` from the `[mcp]` table of the config the `kb`
command resolves, so an agent started in the directory `kb serve` runs in needs no
argument.

**Exit status.** 0 when the client closes stdin. 1 when no listener answers at the
address, or when the listener is lost while the client is attached. 2 for a usage or
config error, which the command line reports.

**A lost listener ends the process at once.** The client is a program waiting on a pipe:
it learns that its server is gone when the process on the other end exits, not from a
line on stderr. Stdin is read in a worker thread that cannot be interrupted, so an
orderly return would wait for the client to close stdin first, which is the one thing a
client that is still waiting for an answer will not do. The process therefore says what
happened on stderr and leaves through `os._exit(1)`. A request that was waiting for its
answer gets none; the client sees its server exit instead.

The loss is noticed in two ways. A message that can no longer be delivered fails in the
library's client, and that failure ends the relay. A listener that dies while nothing is
being sent, a call waiting for its answer included, fails nothing: the library drops the
broken response and says so only in its log. So the relay also asks the address, every
couple of seconds, whether anything still accepts a connection there.

**Stdout carries protocol only.** Every refusal, warning and log line goes to stderr.

**No address on stderr carries a credential, and a long credential is removed wherever
it stands.** A URL given with `--url` may hold one before the host, in its query or in
its fragment, and stderr is often kept in a log. This command's own messages print the
address as scheme, host, port and path. The HTTP client's errors, and the libraries' log
lines with their tracebacks, quote the address in full and in a spelling of their own
(the host in lower case, a default port dropped, the query percent-encoded), so matching
the URL as it was typed would miss them. Everything that reaches stderr is therefore
rewritten first. Every URL in it is cut down to that same safe form, which removes the
user name, the password, the query and the fragment whatever their length. The
password, the whole query, each of the query's values and the fragment are also taken
out wherever else they stand, in each of three spellings (as written, percent-encoded and
decoded), when that spelling is six characters or longer or holds a character that ends
an address (white space, a quote or an angle bracket). A shorter spelling standing outside an address is left alone, so that a
value such as `1` does not garble every host, port and word of the message around it: a
credential of five characters or fewer is therefore not removed from a message that
quotes it by itself.
"""
from __future__ import annotations

import logging
import os
import re
import socket
import sys
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, NoReturn
from urllib.parse import parse_qsl, quote, quote_plus, unquote, urlsplit

if TYPE_CHECKING:
    import httpx

# The path the listener serves MCP on.
_PATH = "/mcp"
# What a URL means when it names no port.
_DEFAULT_PORTS = {"http": 80, "https": 443}
# How long one attempt to reach the listener may take, and the pause between two attempts
# while `--wait` has time left.
_CONNECT_SECONDS = 3.0
_RETRY_SECONDS = 0.2
# The limit on connecting to the listener, on writing a request and on waiting for a free
# connection: the MCP library's own value for its HTTP client.
_HTTP_SECONDS = 30.0
# How often the relay asks whether the listener is still there, and how long everything
# already handed to the stdout writer is given to reach the client before a lost listener
# ends the process.
_WATCH_SECONDS = 2.0
_DRAIN_SECONDS = 2.0

_PROG = "kb mcp --attach"

# Anything in a line of text that is an HTTP URL, up to the first character that cannot
# be part of one or that ends a quotation.
_URL = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
# What stands where a credential was, and what stands there while a text is being made
# safe: a word that can sit inside a URL without ending it.
_HIDDEN = "<hidden>"
_MARK = "kb-attach-hidden-piece"
# The shortest piece of a credential that is taken out wherever it stands. A shorter one
# is a common word or a digit (`1`, `mcp`), and replacing it everywhere garbled the rest
# of a message: the host and port of every address, this command's own name. Inside an
# address it needs no such search, because every URL is cut down to scheme, host, port
# and path. Only a piece that ends a URL where it stands (it holds a space or a quote)
# could be left behind by that cut, so such a piece is taken out whatever its length.
_SHORTEST_LOOSE_SECRET = 6
_URL_STOP = re.compile(r"[\s'\"<>]")


# ---- the address ------------------------------------------------------------------------

def listener_url(host: str, port: int) -> str:
    """The URL of the MCP listener bound to `host` and `port`. An IPv6 address is put in
    brackets, as a URL requires."""
    return f"http://{f'[{host}]' if ':' in host else host}:{port}{_PATH}"


def _endpoint(url: str) -> tuple[str, int]:
    """The host and port a URL is reached on, or `ValueError` when it is not an HTTP URL
    with a host. The message describes what is missing and never repeats the URL."""
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        # A port that is not a number, or a bracket that is never closed.
        raise ValueError("--url is not a URL that can be parsed") from None
    if parts.scheme not in _DEFAULT_PORTS:
        raise ValueError("--url must start with http:// or https://")
    if not host:
        raise ValueError("--url names no host")
    return host, port if port is not None else _DEFAULT_PORTS[parts.scheme]


def _shown(url: str) -> str:
    """The URL as this command's own messages print it: scheme, host, port and path. A
    URL can carry a credential before the host or in its query, and stderr is often kept
    in a log."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    port = "" if parts.port is None else f":{parts.port}"
    return f"{parts.scheme}://{f'[{host}]' if ':' in host else host}{port}{parts.path}"


def _secrets(url: str) -> tuple[str, ...]:
    """Every piece of `url` that may be a credential, in each spelling a message may
    print it in: the password, the query, each of the query's values and the fragment, as
    written, percent-encoded and decoded. Longest first, so a piece is taken out whole
    before a shorter piece of it is looked for.

    Only the spellings `_safe` must look for outside an address are returned: those of
    `_SHORTEST_LOOSE_SECRET` characters or more, and those holding a character that ends
    a URL. A shorter one is still removed wherever it stands inside an address, by the
    cut that reduces every URL to scheme, host, port and path.

    The user name is not among them: by itself it is an ordinary word that a message may
    hold for other reasons, and it only ever appears before the password inside a URL,
    where `_safe` removes it with the rest of what stands before the host."""
    try:
        parts = urlsplit(url)
        pieces = [parts.password, parts.query, parts.fragment,
                  *(value for _, value in parse_qsl(parts.query))]
    except ValueError:
        return ()
    spellings: set[str] = set()
    for piece in pieces:
        if piece:
            spellings.update((piece, quote(piece, safe=""), quote(piece), quote_plus(piece),
                              unquote(piece)))
    loose = (spelling for spelling in spellings
             if len(spelling) >= _SHORTEST_LOOSE_SECRET or _URL_STOP.search(spelling))
    return tuple(sorted(loose, key=len, reverse=True))


def _safe(text: str, url: str) -> str:
    """`text` as it may be written to stderr when the address in use is `url`.

    Whatever `_secrets` finds in `url` is taken out first, wherever it stands: inside an
    address or quoted by itself. That has to come first because a piece may hold a space,
    and a URL is only recognised up to one. Then every URL in the text is cut down to
    scheme, host, port and path, whichever address it is and however it is spelled: that
    is what removes a user name, and the names of a query's fields, from an address the
    HTTP client quoted in its own normalised form."""

    def cut(match: re.Match[str]) -> str:
        try:
            return _shown(match.group(0))
        except ValueError:
            return "(an address that cannot be parsed)"

    for secret in _secrets(url):
        text = text.replace(secret, _MARK)
    return _URL.sub(cut, text).replace(_MARK, _HIDDEN)


class _SafeFormatter(logging.Formatter):
    """Formats a log record for stderr and passes the whole result, the message and any
    traceback under it, through `_safe`. The MCP library logs a request it could not
    deliver with the HTTP client's exception attached, and that exception's text is the
    full address."""

    def __init__(self, fmt: str, url: str) -> None:
        super().__init__(fmt)
        self._url = url

    def format(self, record: logging.LogRecord) -> str:
        return _safe(super().format(record), self._url)


def resolve_url(url: str | None, config: str | None,
                env: Mapping[str, str] | None = None) -> str:
    """The address to attach to.

    A `url` that is given is checked (an `http` or `https` URL with a host; `ValueError`
    otherwise) and returned as written; no config is read, so the command works where
    there is none, or one that does not validate. Without a `url` the address is the
    listener of the config the `kb` command resolves from `config` and `env` (the
    process's own environment when omitted): `[mcp] host` and `port`, where a variable
    that is set outranks the file. A config that cannot be read raises `ConfigError`,
    which is a `ValueError`.

    Reading the config loads no database driver: the loader parses and validates, and
    resolves no secret."""
    if url is not None:
        _endpoint(url)
        return url

    from kb_core.config import command_config_path, load_config

    listener = load_config(command_config_path(config, env=env), env=env).config.mcp
    return listener_url(listener.host, listener.port)


# ---- the first connection ---------------------------------------------------------------

def wait_for_listener(url: str, wait: float = 0.0) -> str | None:
    """None once something accepts a connection at the URL's host and port; otherwise why
    nothing did, after trying again every fifth of a second until `wait` seconds have
    passed. With no wait there is one attempt.

    Only the connection is tried. Whether what answers is an MCP listener is found out by
    the first message, whose error is the listener's own to give."""
    address = _endpoint(url)
    end = time.monotonic() + wait
    while True:
        try:
            with socket.create_connection(address, timeout=_CONNECT_SECONDS):
                return None
        except OSError as exc:
            reason = exc.strerror or str(exc) or type(exc).__name__
        if time.monotonic() >= end:
            return reason
        time.sleep(_RETRY_SECONDS)


# ---- the relay --------------------------------------------------------------------------

def http_client() -> httpx.AsyncClient:
    """The HTTP client the relay talks to the listener with: the MCP library's own
    settings, with the limit on reading removed.

    The library's client gives up on a response after five minutes of silence. A tool
    call may run longer than that (a sync of a large source), and the same call over
    stdio has no such limit, so a client that attaches must not get one either. A
    listener that goes away is still noticed without it, because its connections close.
    Redirects stay off, the client's default: the library follows the ones that remain
    on the listener's own origin itself."""
    import httpx

    return httpx.AsyncClient(timeout=httpx.Timeout(_HTTP_SECONDS, read=None))


class _ListenerLost(Exception):
    """The listener ended the session, or stopped answering at its address."""


def _reason(exc: BaseException) -> str:
    """One line that says why the listener was lost. A failure inside the library's task
    group arrives as a group; its members are what happened."""
    if isinstance(exc, BaseExceptionGroup):
        return "; ".join(dict.fromkeys(_reason(inner) for inner in exc.exceptions))
    text = " ".join(str(exc).split())
    if isinstance(exc, _ListenerLost):
        return text
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


async def _relay(url: str) -> None:
    """Pump messages between the client on the standard streams and the listener at
    `url`, until the client closes stdin (returns) or the listener is lost (the process
    exits 1 and this never returns).

    The MCP library's stdio transport ends only when the stream it handed out for
    writing is closed, and a server session normally does that. Nothing here is a
    session, so the stream is closed below when the relay is over; without that the
    process would wait for ever after the client closed stdin."""
    import anyio
    from mcp.client.streamable_http import streamable_http_client
    from mcp.server.stdio import stdio_server

    log = logging.getLogger("ego_os.attach")

    async with stdio_server() as (from_client, to_client):

        async def up(to_listener, relay) -> None:
            """Client to listener. The stream ends when the client closes stdin, which
            is the end of the relay: whatever the listener still had to say has nobody
            left to read it."""
            async for item in from_client:
                if isinstance(item, Exception):
                    # A line that is not a protocol message. A server would not answer
                    # it either; the listener is never shown it.
                    log.warning("a line from the client is not an MCP message: %s", item)
                    continue
                try:
                    await to_listener.send(item)
                except (anyio.BrokenResourceError, anyio.ClosedResourceError):
                    # The library gave the session up and closed both of its streams.
                    # The loop below sees the other one end and says so.
                    return
            relay.cancel_scope.cancel()

        async def down(from_listener) -> None:
            """Listener to client. The stream ends only when the library has given the
            session up, after a message it could not deliver."""
            async for item in from_listener:
                if isinstance(item, Exception):
                    log.warning("a message from the listener could not be read: %s", item)
                    continue
                await to_client.send(item)
            raise _ListenerLost("the listener closed the session")

        async def watch() -> None:
            """Notice a listener that is gone while nothing is being sent to it.

            A request that cannot be sent fails, and ends the relay, by itself. A
            request that was already waiting for its answer when the listener died does
            not: the library logs the broken response and drops the request, and the
            client would wait on a process that will never answer. So the address is
            asked, every couple of seconds, whether anything still accepts a connection
            there. Twice in a row without an answer is a listener that is gone."""
            missed = 0
            while missed < 2:
                await anyio.sleep(_WATCH_SECONDS)
                # Abandoned when the relay ends, so a slow refusal never delays the exit.
                reason = await anyio.to_thread.run_sync(wait_for_listener, url,
                                                        abandon_on_cancel=True)
                missed = 0 if reason is None else missed + 1
            raise _ListenerLost(f"nothing answers at its address any more ({reason})")

        try:
            async with http_client() as client:
                async with streamable_http_client(url, http_client=client) as (
                        from_listener, to_listener, _):
                    async with anyio.create_task_group() as relay:
                        relay.start_soon(up, to_listener, relay)
                        relay.start_soon(down, from_listener)
                        relay.start_soon(watch)
        except Exception as exc:
            # Everything but this relay's own end: that one is a cancellation the task
            # group above absorbs, and it leaves through the `finally`.
            await _drain(to_client)
            _leave(url, exc)
        finally:
            await to_client.aclose()


async def _drain(to_client) -> None:
    """Wait, briefly, until every message already handed to the stdout writer has been
    written and flushed. The writer waits on its stream exactly when it has nothing in
    hand, so that is what is asked. A client that has stopped reading is not waited for
    longer than the limit."""
    import anyio

    with anyio.move_on_after(_DRAIN_SECONDS):
        while not to_client.statistics().tasks_waiting_receive:
            await anyio.sleep(0.01)


def _leave(url: str, exc: BaseException) -> NoReturn:
    """Report a lost listener on stderr and end the process with status 1, now.

    `os._exit`, not a return: the thread blocked reading stdin cannot be interrupted, and
    an orderly shutdown would wait for it, that is, for the client to close a pipe it is
    still waiting for an answer on."""
    try:
        # The HTTP client's errors quote the address they were sent to, in full.
        print(f"{_PROG}: lost the MCP listener at {_shown(url)}: {_safe(_reason(exc), url)}",
              file=sys.stderr, flush=True)
    finally:
        os._exit(1)


def run(url: str, *, wait: float = 0.0) -> int:
    """Attach the standard streams to the listener at `url` and return the exit status.

    1, with one line on stderr, when nothing accepts a connection there within `wait`
    seconds; that is decided before the MCP library is imported, so the answer is quick.
    0 when the client closed stdin. A listener lost in between ends the process with
    status 1 from inside the relay."""
    # Before anything else: the library logs what it could not deliver, and none of it
    # may reach stdout, which carries the protocol. Nor may a credential typed into the
    # address reach stderr: every record is formatted through `_safe`.
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_SafeFormatter(f"{_PROG}: %(name)s: %(message)s", url))
    logging.basicConfig(level=logging.WARNING, handlers=[handler])

    reason = wait_for_listener(url, wait)
    if reason is not None:
        print(f"{_PROG}: no MCP listener answers at {_shown(url)} ({reason}); "
              "start it with `kb serve`", file=sys.stderr)
        return 1

    import anyio

    anyio.run(_relay, url)
    return 0
