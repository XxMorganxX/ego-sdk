"""`AsyncMemories`: the memory API for an asyncio host.

    from ego_os import AsyncMemories

    async with await AsyncMemories.open(max_size=16) as memories:
        await memories.add("Dana prefers morning meetings.", key="crm:42:meeting-pref")
        found = await memories.search("when does Dana like to meet?")

It is not a second implementation. It wraps a `Memories` and runs each verb of it in a
worker thread, so the six verbs take the same arguments, return the same types and raise
the same classes as the sync ones, unchanged.

How it stays off the event loop:

- Its own thread pool, a `ThreadPoolExecutor` this object owns. The loop's default
  executor is never used: asyncio runs a host's name lookups there, and they must not
  queue behind database calls.
- `workers`, the size of that pool, defaults to the engine pool's `max_size`. A verb holds
  at most one connection at a time, so with as many workers as connections the facade's
  own calls never wait on the pool. That holds only while the facade is the pool's one
  user: with a pool the host passes to `open(pool=...)`, `workers` must be given.
- Each call runs in a copy of the caller's context (`contextvars`), so a host's context
  variables, its tracing span among them, reach the worker.
- `open` runs `Memories.open`, which connects and reads the schema, in a short-lived
  thread of its own, and `aclose` closes the engine in another.

Cancelling the task that awaits a verb drops the call if it is still queued. A call that
is already running is not stopped: it keeps its worker and its connection until the
database answers, and a cancelled `add` may have been written. `aclose` waits for it.

Standard library and `kb_core` only: `ego-os-core` declares no `anyio`, and asyncio is the
one event loop supported.
"""
from __future__ import annotations

import asyncio
import builtins
import concurrent.futures
import contextvars
import functools
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar
from uuid import UUID

from kb_core.config import EngineConfig, LoadedConfig
from kb_core.memories.errors import Unavailable
from kb_core.memories.facade import Memories
from kb_core.memories.types import Memory, Page, SearchResults

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

_log = logging.getLogger(__name__)

_P = ParamSpec("_P")
_T = TypeVar("_T")

# The name every worker thread of the pool starts with, so a thread dump says whose it is.
THREAD_NAME_PREFIX = "kb-memories"


def _workers(workers: object) -> int | None:
    if workers is None:
        return None
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a whole number of 1 or more")
    return workers


def _close_quietly(memories: Memories) -> None:
    """Close what an `open` nobody waits for any more opened."""
    try:
        memories.close()
    except Exception as exc:
        _log.warning("closing a memory API whose open was abandoned failed (%s)",
                     type(exc).__name__)


async def _in_thread(fn: Callable[[], _T], *, name: str,
                     abandon: Callable[[_T], None] | None = None) -> _T:
    """`fn()` in a thread of its own, started for this call and ended by it, in a copy
    of the caller's context. The loop is never blocked and its default executor is never
    used. If the awaiting task is cancelled, the thread runs on; what it returns is then
    handed to `abandon`, in another such thread, so nothing it opened is left open."""
    loop = asyncio.get_running_loop()
    done: asyncio.Future[_T] = loop.create_future()
    context = contextvars.copy_context()

    def settle(value: _T) -> None:
        if not done.cancelled():
            done.set_result(value)
        elif abandon is not None:
            threading.Thread(target=abandon, args=(value,), name=f"{name}-abandon").start()

    def fail(exc: BaseException) -> None:
        if not done.cancelled():
            done.set_exception(exc)

    def target() -> None:
        try:
            value = context.run(fn)
        except BaseException as exc:
            try:
                loop.call_soon_threadsafe(fail, exc)
            except RuntimeError:            # the loop is closed: nobody is waiting
                pass
            return
        try:
            loop.call_soon_threadsafe(settle, value)
        except RuntimeError:                # the loop is closed: nobody is waiting
            if abandon is not None:
                abandon(value)

    threading.Thread(target=target, name=name).start()
    return await done


class AsyncMemories:
    """The memory API for an asyncio host: `add`, `get`, `search`, `list`, `update` and
    `delete` as coroutines, over one `Memories`.

    Build one with `await AsyncMemories.open(...)`, which opens the engine and closes it
    again, or with `AsyncMemories(memories)` over a `Memories` the host built and keeps.
    It is an async context manager. Each verb takes what the `Memories` verb of the same
    name takes, returns what it returns and raises what it raises; see `Memories` for
    what each does."""

    def __init__(self, memories: Memories, *, workers: int | None = None) -> None:
        """Over a `Memories` the host built; `aclose` then leaves it, and its engine,
        open. Does no I/O.

        `workers` is how many calls run at once, each in a thread of this object's own
        pool; calls beyond it wait their turn without blocking the loop. It defaults to
        the `max_size` of the engine's pool, which is right while this object is the
        pool's only user. Pass it, lower, when anything else uses that pool.

        Raises `ValueError` for a `workers` that is not a whole number of 1 or more."""
        count = _workers(workers)
        self._memories = memories
        self._workers: int = memories.engine.pool.max_size if count is None else count
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._workers, thread_name_prefix=THREAD_NAME_PREFIX)
        self._calls: set[concurrent.futures.Future[Any]] = set()
        self._calls_lock = threading.Lock()
        self._closed = False
        self._owns_memories = False

    @classmethod
    async def open(cls, config: EngineConfig | LoadedConfig | None = None, *,
                   dsn: str | None = None, pool: ConnectionPool | None = None,
                   max_size: int | None = None, min_size: int | None = None,
                   env: Mapping[str, str] | None = None,
                   embed_timeout: float = 15.0,
                   workers: int | None = None) -> AsyncMemories:
        """Open the memory API as `Memories.open` does, with the same arguments, in a
        thread of its own, so the connect and the schema check never block the loop.
        `aclose`, or leaving the `async with` block, closes what it opened.

        `workers` is as for `AsyncMemories(...)`, and defaults to the opened pool's
        `max_size`. With `pool`, a pool the host opened and shares with its own code, it
        must be given.

        Raises what `Memories.open` raises (`StartupError` for whatever stops the API
        from starting), and `ValueError` for `pool` without `workers`."""
        count = _workers(workers)
        if pool is not None and count is None:
            raise ValueError("AsyncMemories.open(pool=...) needs workers: the host's own "
                             "code shares that pool, so say how many of its connections "
                             "the memory API may hold at once")
        opening = functools.partial(
            Memories.open, config, dsn=dsn, pool=pool, max_size=max_size,
            min_size=min_size, env=env, embed_timeout=embed_timeout)
        memories = await _in_thread(opening, name=f"{THREAD_NAME_PREFIX}-open",
                                    abandon=_close_quietly)
        try:
            made = cls(memories, workers=count)
        except BaseException:
            await _in_thread(memories.close, name=f"{THREAD_NAME_PREFIX}-close")
            raise
        made._owns_memories = True
        return made

    @property
    def sync(self) -> Memories:
        """The `Memories` the verbs run, for sync code of the same host."""
        return self._memories

    async def aclose(self) -> None:
        """Stop taking calls, wait for the calls already submitted (a running call whose
        awaiting task was cancelled among them), close the engine if `open` opened it,
        then let the idle threads go. Nothing here blocks the loop. A verb called
        afterwards raises `Unavailable` at once. Calling it again does nothing.

        Cancelling the task that runs `aclose` cancels none of the calls it waits for;
        the threads are let go when they are done, and an engine `open` opened is then
        left open."""
        if self._closed:
            return
        self._closed = True
        try:
            with self._calls_lock:
                submitted = builtins.list(self._calls)
            if submitted:
                # `wait`, not `gather`: if this task is cancelled, the calls are not.
                await asyncio.wait([asyncio.wrap_future(call) for call in submitted])
            if self._owns_memories:
                await _in_thread(self._memories.close, name=f"{THREAD_NAME_PREFIX}-close")
        finally:
            self._executor.shutdown(wait=False)

    async def __aenter__(self) -> AsyncMemories:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def _run(self, fn: Callable[_P, _T], /, *args: _P.args,
                   **kwargs: _P.kwargs) -> _T:
        """`fn(*args, **kwargs)` in this object's worker pool, in a copy of the caller's
        context, awaited without blocking the loop. Not public: the verbs use it, and so
        may other code of the engine that has work to keep off the loop.

        Raises `Unavailable` at once, submitting nothing, once `aclose` has begun.
        Cancelling the awaiting task cancels the call if it is still queued; a running
        call runs to its end and `aclose` waits for it."""
        if self._closed:
            raise Unavailable("the memory API is closed")
        call = self._executor.submit(
            contextvars.copy_context().run, functools.partial(fn, *args, **kwargs))
        with self._calls_lock:
            self._calls.add(call)
        call.add_done_callback(self._forget)
        return await asyncio.wrap_future(call)

    def _forget(self, call: concurrent.futures.Future[Any]) -> None:
        with self._calls_lock:
            self._calls.discard(call)

    # ---- the verbs: each is the `Memories` verb of the same name ---------------------------

    async def add(self, content: str, *, key: str | None = None, title: str | None = None,
                  under: str = "", tags: Sequence[str] = (), summary: str | None = None,
                  uri: str | None = None, event_at: datetime | None = None) -> Memory:
        """`Memories.add`, off the loop."""
        return await self._run(self._memories.add, content, key=key, title=title,
                               under=under, tags=tags, summary=summary, uri=uri,
                               event_at=event_at)

    async def get(self, id: UUID | str, *, track_access: bool = True) -> Memory | None:
        """`Memories.get`, off the loop."""
        return await self._run(self._memories.get, id, track_access=track_access)

    async def search(self, query: str, *, under: str | None = None,
                     tags: Sequence[str] | None = None, kind: str | None = None,
                     source: str | None = None, since: datetime | None = None,
                     until: datetime | None = None, include_dead: bool = True,
                     limit: int = 20, track_access: bool = True) -> SearchResults:
        """`Memories.search`, off the loop."""
        return await self._run(self._memories.search, query, under=under, tags=tags,
                               kind=kind, source=source, since=since, until=until,
                               include_dead=include_dead, limit=limit,
                               track_access=track_access)

    async def list(self, *, under: str | None = None, tags: Sequence[str] | None = None,
                   kind: str | None = None, source: str | None = None,
                   limit: int = 50, cursor: str | None = None) -> Page:
        """`Memories.list`, off the loop."""
        return await self._run(self._memories.list, under=under, tags=tags, kind=kind,
                               source=source, limit=limit, cursor=cursor)

    async def update(self, id: UUID | str, *, title: str | None = None,
                     content: str | None = None, summary: str | None = None,
                     uri: str | None = None, tags: Sequence[str] | None = None) -> Memory:
        """`Memories.update`, off the loop."""
        return await self._run(self._memories.update, id, title=title, content=content,
                               summary=summary, uri=uri, tags=tags)

    async def delete(self, id: UUID | str) -> bool:
        """`Memories.delete`, off the loop."""
        return await self._run(self._memories.delete, id)
