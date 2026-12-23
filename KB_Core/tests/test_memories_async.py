"""`kb_core.memories.AsyncMemories`: the six verbs as coroutines, run off the event loop.

What is held here is what the async layer adds, and nothing the sync verbs already have
tests for: that no verb, nor opening, nor closing, blocks the loop; that no more calls run
at once than there are workers; that the loop's default executor is left alone; that a
caller's context variables (a tracing span among them) reach the worker; that errors come
back as the very objects the sync verb raised; how cancelling and closing behave; and that
the async signatures are the sync ones.

Every test that watches the loop is decided by conditions the test controls, never by how
long something took. A sync verb is replaced by a function that refuses to run on the
loop's thread, says it has started and then waits on a `threading.Event`; the test turns
the loop a fixed number of times (`await asyncio.sleep(0)`) while the call is held, checks
after every turn that the call is still held and the awaiting task not done, and only then
releases it. A verb that called the sync method inline would fail at once, on the loop's
thread. The 60-second limit only bounds a run that is already failing.

The tests without a database stand a small object in for `Memories`. The others use the
suite's test database; every note, key and name in them is invented, and embedding is off.
There is no pytest-asyncio: each test runs its coroutine with `asyncio.run`.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import inspect
import threading
from types import SimpleNamespace
from uuid import uuid4

import pytest

from kb_core import telemetry
from kb_core.engine import Engine
from kb_core.memories import (
    Conflict,
    InvalidRequest,
    Memories,
    MemoriesError,
    NotFound,
    StartupError,
    TooLarge,
    Unavailable,
    memory_id,
)
from kb_core.memories.aio import THREAD_NAME_PREFIX, AsyncMemories
from tests.conftest import TEST_DATABASE_URL
from tests.legacy_policy import LEGACY_POLICY

# Bounds only a run that is already failing: no assertion depends on elapsed time.
SAFETY = 60.0
# How many times the loop must turn while a call is held.
TURNS = 25
OFF = {"KB_EMBED_ENABLED": "0"}
VERBS = ("add", "get", "search", "list", "update", "delete")
ID = uuid4()

# For each verb, the arguments a host passes to the async form.
CALLS = {
    "add": (("Dana prefers morning meetings.",), {"key": "crm:42", "under": "crm",
                                                   "tags": ["crm"]}),
    "get": ((ID,), {"track_access": False}),
    "search": (("when does Dana meet?",), {"limit": 5, "track_access": False}),
    "list": ((), {"under": "crm", "limit": 7}),
    "update": ((ID,), {"title": "Dana: mornings"}),
    "delete": ((ID,), {}),
}


def run(scenario):
    """Run one test's coroutine on a new loop, bounded by `SAFETY`."""
    async def bounded():
        async with asyncio.timeout(SAFETY):
            return await scenario()
    return asyncio.run(bounded())


def _bound(verb: str, args: tuple, kwargs: dict) -> dict:
    """The arguments of a call of `Memories.<verb>`, defaults filled in, by name."""
    bound = inspect.signature(getattr(Memories, verb)).bind(None, *args, **kwargs)
    bound.apply_defaults()
    return {name: value for name, value in bound.arguments.items() if name != "self"}


class Held:
    """A sync function the test holds open. Called, it refuses to run on the loop's
    thread, records how and on which thread it was called, says it has started, and
    returns `value` (or what `then` returns for the same arguments) only once `release`
    is set. Build it inside the running loop."""

    def __init__(self, value: object = None, then=None) -> None:
        self.loop = asyncio.get_running_loop()
        self.loop_thread = threading.get_ident()
        self.started = asyncio.Event()
        self.release = threading.Event()
        self.value, self.then = value, then
        self.calls: list[tuple[tuple, dict]] = []
        self.threads: list[str] = []
        self.results: list[object] = []
        self.holding = False

    def __call__(self, *args, **kwargs):
        assert threading.get_ident() != self.loop_thread, "called on the event loop's thread"
        self.calls.append((args, kwargs))
        self.threads.append(threading.current_thread().name)
        self.holding = True
        self.loop.call_soon_threadsafe(self.started.set)
        try:
            assert self.release.wait(SAFETY), "never released"
        finally:
            self.holding = False
        result = self.value if self.then is None else self.then(*args, **kwargs)
        self.results.append(result)
        return result


async def turns_while_held(held: Held, *waiting: asyncio.Task) -> int:
    """Wait until `held` has started, then turn the loop `TURNS` times, checking after
    each turn that the call is still held and no task in `waiting` has finished. Returns
    the turns taken, which is `TURNS` only if the loop kept running the whole time.

    A task in `waiting` that ends before the call has started (because the call ran on
    the loop's thread and refused) is raised from here at once."""
    started = asyncio.create_task(held.started.wait())
    await asyncio.wait([started, *waiting], return_when=asyncio.FIRST_COMPLETED)
    if not started.done():
        started.cancel()
        for task in waiting:
            if task.done():
                task.result()
        raise AssertionError("a task ended before the held call started")
    taken = 0
    for _ in range(TURNS):
        await asyncio.sleep(0)
        assert held.holding, "the held call returned before it was released"
        assert not [task for task in waiting if task.done()], "finished while held"
        taken += 1
    return taken


class Stand:
    """Stands in for a `Memories`: an engine whose pool has `max_size` connections, a
    `close` that counts its calls, and whatever verbs a test sets on it."""

    def __init__(self, max_size: int = 4) -> None:
        self.engine = SimpleNamespace(pool=SimpleNamespace(max_size=max_size))
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


def _opening(stand: Stand, record: list | None = None):
    """A stand-in for `Memories.open` that answers `stand` and records its arguments."""
    def open_(*args, **kwargs):
        if record is not None:
            record.append((args, kwargs, threading.current_thread().name))
        return stand
    return open_


# ---- the event loop keeps turning -----------------------------------------------------------

@pytest.mark.parametrize("verb", VERBS)
def test_no_verb_blocks_the_event_loop(verb):
    args, kwargs = CALLS[verb]

    async def scenario():
        stand = Stand()
        held = Held(value=f"answer of {verb}")
        setattr(stand, verb, held)
        memories = AsyncMemories(stand, workers=2)
        calling = asyncio.create_task(getattr(memories, verb)(*args, **kwargs))
        taken = await turns_while_held(held, calling)
        held.release.set()
        result = await calling
        await memories.aclose()
        return taken, result, held

    taken, result, held = run(scenario)
    assert taken == TURNS
    assert result == f"answer of {verb}"
    # It was called once, in a thread of the object's own pool, with what the host passed.
    (called,) = held.calls
    assert _bound(verb, *called) == _bound(verb, args, kwargs)
    assert held.threads[0].startswith(f"{THREAD_NAME_PREFIX}_")


def test_open_and_aclose_do_not_block_either(monkeypatch):
    async def scenario():
        stand = Stand(max_size=3)
        held_open = Held(value=stand)
        monkeypatch.setattr(Memories, "open", held_open)
        opening = asyncio.create_task(AsyncMemories.open(max_size=3, env=OFF))
        opened_turns = await turns_while_held(held_open, opening)
        held_open.release.set()
        memories = await opening

        # Closing while a verb is still running: it waits for the call, and then for the
        # engine to close, and the loop turns through both.
        held_get = Held(value="got")
        stand.get = held_get
        getting = asyncio.create_task(memories.get(ID))
        await held_get.started.wait()
        closing = asyncio.create_task(memories.aclose())
        waiting_turns = await turns_while_held(held_get, closing)
        held_close = Held()
        stand.close = held_close
        held_get.release.set()
        assert await getting == "got"
        closing_turns = await turns_while_held(held_close, closing)
        held_close.release.set()
        await closing
        return opened_turns, waiting_turns, closing_turns, held_open, held_close

    opened_turns, waiting_turns, closing_turns, held_open, held_close = run(scenario)
    assert opened_turns == waiting_turns == closing_turns == TURNS
    (called,) = held_open.calls
    assert called == ((None,), {"dsn": None, "pool": None, "max_size": 3, "min_size": None,
                                "env": OFF, "embed_timeout": 15.0})
    # Each in a short-lived thread of its own, not the worker pool and not the loop's.
    assert held_open.threads == [f"{THREAD_NAME_PREFIX}-open"]
    assert held_close.threads == [f"{THREAD_NAME_PREFIX}-close"]


def test_no_more_calls_run_at_once_than_workers():
    def peak_of(memories_workers: int | None, max_size: int, calls: int, expected: int):
        state = SimpleNamespace(running=0, peak=0, threads=set(), seen=None)
        lock = threading.Lock()
        release = threading.Event()

        async def scenario():
            loop = asyncio.get_running_loop()
            full = asyncio.Event()

            def search(query, **kwargs):
                with lock:
                    state.running += 1
                    state.peak = max(state.peak, state.running)
                    state.threads.add(threading.get_ident())
                    if state.running == expected:
                        loop.call_soon_threadsafe(full.set)
                try:
                    assert release.wait(SAFETY), "never released"
                finally:
                    with lock:
                        state.running -= 1
                return f"found {query}"

            stand = Stand(max_size=max_size)
            stand.search = search
            memories = AsyncMemories(stand, workers=memories_workers)
            searches = [asyncio.create_task(memories.search(f"q{n}")) for n in range(calls)]
            await full.wait()
            for _ in range(TURNS):
                await asyncio.sleep(0)
            with lock:
                state.seen = state.running
            release.set()
            results = await asyncio.gather(*searches)
            await memories.aclose()
            return results

        results = run(scenario)
        assert results == [f"found q{n}" for n in range(calls)]
        return state

    # Twenty calls on two workers: two at a time, on two threads, and every one answered.
    state = peak_of(2, max_size=4, calls=20, expected=2)
    assert state.seen == state.peak == 2
    assert len(state.threads) <= 2
    # The default is the pool's size; an explicit number wins over it.
    state = peak_of(None, max_size=3, calls=9, expected=3)
    assert state.seen == state.peak == 3 and len(state.threads) <= 3
    state = peak_of(1, max_size=3, calls=4, expected=1)
    assert state.seen == state.peak == 1 and len(state.threads) == 1


def test_workers_defaults_to_the_pool_size(monkeypatch):
    """Read from the engine's pool when not given, also through `open`; refused when it
    is not a whole number of 1 or more."""
    async def scenario():
        own = AsyncMemories(Stand(max_size=3))
        record: list = []
        monkeypatch.setattr(Memories, "open", _opening(Stand(max_size=5), record))
        opened = await AsyncMemories.open(max_size=5)
        given = await AsyncMemories.open(max_size=5, workers=2)
        sizes = (own._workers, opened._workers, given._workers)
        for memories in (own, opened, given):
            await memories.aclose()
        for wrong in (0, -1, True, 1.5, "2"):
            with pytest.raises(ValueError, match="workers"):
                AsyncMemories(Stand(), workers=wrong)
            with pytest.raises(ValueError, match="workers"):
                await AsyncMemories.open(workers=wrong)
        return sizes, record

    sizes, record = run(scenario)
    assert sizes == (3, 5, 2)
    assert len(record) == 2                     # a refused `workers` opened nothing


def test_open_with_a_host_pool_needs_workers(monkeypatch):
    host_pool = object()

    async def scenario():
        record: list = []
        monkeypatch.setattr(Memories, "open", _opening(Stand(max_size=10), record))
        with pytest.raises(ValueError, match="workers"):
            await AsyncMemories.open(pool=host_pool)
        refused = list(record)
        memories = await AsyncMemories.open(pool=host_pool, workers=2)
        workers = memories._workers
        await memories.aclose()
        return refused, record, workers

    refused, record, workers = run(scenario)
    assert refused == []                        # nothing was opened for the refusal
    ((_, keywords, _),) = record
    assert keywords["pool"] is host_pool and workers == 2


def test_the_default_executor_is_left_alone(monkeypatch):
    submitted: list = []

    class Recording(concurrent.futures.ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            submitted.append(fn)
            return super().submit(fn, *args, **kwargs)

    async def scenario():
        asyncio.get_running_loop().set_default_executor(Recording(max_workers=1))
        stand = Stand(max_size=2)
        for verb in VERBS:
            setattr(stand, verb, lambda *args, verb=verb, **kwargs: verb)
        monkeypatch.setattr(Memories, "open", _opening(stand))
        memories = await AsyncMemories.open()
        answers = [await getattr(memories, verb)(*CALLS[verb][0], **CALLS[verb][1])
                   for verb in VERBS]
        await memories.aclose()
        return answers, stand

    answers, stand = run(scenario)
    assert answers == list(VERBS) and stand.closed == 1
    assert submitted == []


def test_context_variables_reach_the_worker(monkeypatch):
    request = contextvars.ContextVar("orchard_request")

    async def scenario():
        seen: dict = {}

        def opening(*args, **kwargs):
            seen["open"] = request.get(None)
            return stand

        def get(id, **kwargs):
            seen[str(id)] = request.get(None)
            request.set("changed in the worker")        # stays in the worker's copy
            return id

        stand = Stand()
        stand.get = get
        monkeypatch.setattr(Memories, "open", opening)
        request.set("request-1")
        memories = await AsyncMemories.open()

        async def one(n: int):
            request.set(f"request-{n}")
            await memories.get(f"id-{n}")
            return request.get()

        after = await asyncio.gather(*(one(n) for n in range(2, 6)))
        await memories.aclose()
        return seen, after, request.get()

    seen, after, own = run(scenario)
    assert seen == {"open": "request-1", **{f"id-{n}": f"request-{n}" for n in range(2, 6)}}
    assert after == [f"request-{n}" for n in range(2, 6)] and own == "request-1"


@pytest.mark.parametrize("verb, error", list(zip(VERBS, (
    InvalidRequest, NotFound, Unavailable, TooLarge, Conflict, MemoriesError))))
def test_errors_are_the_same_classes(verb, error):
    cause = KeyError("the engine's own error")
    raised = error("refused")

    def failing(*args, **kwargs):
        raise raised from cause

    async def scenario():
        stand = Stand()
        setattr(stand, verb, failing)
        memories = AsyncMemories(stand, workers=1)
        try:
            with pytest.raises(MemoriesError) as caught:
                await getattr(memories, verb)(*CALLS[verb][0], **CALLS[verb][1])
        finally:
            await memories.aclose()
        return caught.value

    came_back = run(scenario)
    assert came_back is raised and type(came_back) is error
    assert came_back.__cause__ is cause and came_back.code == error.code


# ---- closing and cancelling -----------------------------------------------------------------

def test_a_call_after_aclose_is_unavailable():
    called: list = []

    async def scenario():
        stand = Stand()
        for verb in VERBS:
            setattr(stand, verb, lambda *args, verb=verb, **kwargs: called.append(verb))
        memories = AsyncMemories(stand, workers=1)
        await memories.aclose()

        def no_submit(*args, **kwargs):
            raise AssertionError("submitted after aclose")

        memories._executor.submit = no_submit
        codes = []
        for verb in VERBS:
            with pytest.raises(Unavailable) as refused:
                await getattr(memories, verb)(*CALLS[verb][0], **CALLS[verb][1])
            codes.append(refused.value.code)
        await memories.aclose()                         # again: nothing happens
        return codes, stand

    codes, stand = run(scenario)
    assert codes == ["unavailable"] * len(VERBS)
    assert called == [] and stand.closed == 0           # a host's Memories is left open


def test_a_cancelled_queued_call_never_runs():
    entered: list = []

    async def scenario():
        stand = Stand()
        held = Held(value="first")
        stand.get = held
        stand.delete = lambda *args, **kwargs: entered.append(args)
        memories = AsyncMemories(stand, workers=1)
        first = asyncio.create_task(memories.get(ID))
        await held.started.wait()
        second = asyncio.create_task(memories.delete(ID))
        for _ in range(TURNS):
            await asyncio.sleep(0)
        queued = len(memories._calls)                   # both submitted, one running
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
        held.release.set()
        answer = await first
        await memories.aclose()
        return queued, answer

    queued, answer = run(scenario)
    assert queued == 2 and answer == "first"
    assert entered == []


def test_aclose_waits_for_a_running_call_and_closes_only_an_engine_it_opened(monkeypatch):
    async def scenario():
        # Over a host's Memories: a cancelled call that is running is waited for, and
        # nothing of the host's is closed.
        stand = Stand()
        held = Held(value="written")
        stand.add = held
        memories = AsyncMemories(stand, workers=2)
        adding = asyncio.create_task(memories.add("The ferry leaves at dawn.", key="ferry"))
        await held.started.wait()
        adding.cancel()
        with pytest.raises(asyncio.CancelledError):
            await adding
        assert held.holding                             # cancelling did not stop it
        closing = asyncio.create_task(memories.aclose())
        waited = await turns_while_held(held, closing)
        held.release.set()
        await closing
        hosts = (waited, held.results, stand.closed)

        # Opened by `open`: closed once, by the first aclose.
        owned = Stand()
        monkeypatch.setattr(Memories, "open", _opening(owned))
        async with await AsyncMemories.open() as opened:
            assert opened.sync is owned
        await opened.aclose()
        return hosts, owned.closed

    (waited, results, host_closed), owned_closed = run(scenario)
    assert waited == TURNS and results == ["written"] and host_closed == 0
    assert owned_closed == 1


def test_a_cancelled_open_closes_what_it_opened(monkeypatch):
    closed = threading.Event()

    async def scenario():
        stand = Stand()
        stand.close = closed.set
        held = Held(value=stand)
        monkeypatch.setattr(Memories, "open", held)
        opening = asyncio.create_task(AsyncMemories.open())
        await held.started.wait()
        opening.cancel()
        with pytest.raises(asyncio.CancelledError):
            await opening
        held.release.set()
        # Keep the loop alive until the abandoned open is closed: the worker hands its
        # result back with call_soon_threadsafe, and a loop that is already shutting
        # down (asyncio.run) may never run that callback.
        return await asyncio.to_thread(closed.wait, SAFETY)

    assert run(scenario), "what the abandoned open opened was never closed"


# ---- the same surface -----------------------------------------------------------------------

def test_the_async_verbs_mirror_the_sync_ones():
    """Each verb is a coroutine function with the sync verb's parameters, defaults and
    return annotation, as written; `open` has `Memories.open`'s and `workers`."""
    for verb in VERBS:
        sync, done = getattr(Memories, verb), getattr(AsyncMemories, verb)
        assert inspect.iscoroutinefunction(done) and not inspect.iscoroutinefunction(sync)
        assert inspect.signature(done) == inspect.signature(sync), verb
    sync_open = inspect.signature(Memories.open)
    async_open = inspect.signature(AsyncMemories.open)
    assert inspect.iscoroutinefunction(AsyncMemories.open)
    assert list(async_open.parameters) == [*sync_open.parameters, "workers"]
    for name, parameter in sync_open.parameters.items():
        assert async_open.parameters[name] == parameter, name
    workers = async_open.parameters["workers"]
    assert (workers.kind, workers.default, workers.annotation) == (
        inspect.Parameter.KEYWORD_ONLY, None, "int | None")
    assert (sync_open.return_annotation, async_open.return_annotation) == (
        "Memories", "AsyncMemories")
    # What a host calls on it, and nothing more.
    public = {name for name in vars(AsyncMemories) if not name.startswith("_")}
    assert public == {"open", "sync", "aclose", *VERBS}
    assert isinstance(inspect.getattr_static(AsyncMemories, "sync"), property)
    for name in ("aclose", "__aenter__", "__aexit__"):
        assert inspect.iscoroutinefunction(getattr(AsyncMemories, name)), name
    assert not [name for name in (*inspect.signature(AsyncMemories).parameters,
                                  *async_open.parameters) if "scope" in name.lower()]


# ---- against the test database --------------------------------------------------------------

def _memories(pool) -> Memories:
    return Memories(Engine.open(pool=pool, policy=LEGACY_POLICY, env=OFF))


def test_the_six_verbs_round_trip_through_open(kb):
    async def scenario():
        env = dict(OFF, KB_DATABASE_URL=TEST_DATABASE_URL)
        async with await AsyncMemories.open(env=env, max_size=2) as memories:
            assert memories._workers == 2
            added = await memories.add("The night ferry leaves the north quay at ten.",
                                       key="ferry:night", title="Night ferry",
                                       under="harbour", tags=["ferry"])
            got = await memories.get(added.id, track_access=False)
            found = await memories.search("ferry", track_access=False)
            page = await memories.list(under="harbour")
            changed = await memories.update(added.id, title="Late ferry")
            removed = await memories.delete(added.id)
            gone = await memories.get(added.id)
            engine = memories.sync.engine
        return added, got, found, page, changed, removed, gone, engine

    added, got, found, page, changed, removed, gone, engine = run(scenario)
    assert added.id == memory_id("ferry:night") and got == added
    assert [hit.memory.id for hit in found.hits] == [added.id]
    assert found.embedder == "off"
    assert [memory.id for memory in page.items] == [added.id] and page.next_cursor is None
    assert changed.title == "Late ferry"
    assert removed is True and gone is None
    assert engine.pool.closed                           # aclose closed what open opened


def test_open_refuses_a_stale_schema(stale_db):
    async def scenario():
        with pytest.raises(StartupError) as refused:
            await AsyncMemories.open(env=dict(OFF, KB_DATABASE_URL=stale_db.url))
        return refused.value

    refused = run(scenario)
    assert refused.code == "not_ready" and "kb migrate" in str(refused)
    for name in stale_db.missing:
        assert name in str(refused)


def test_a_cancelled_add_with_a_key_is_safe_to_retry(kb, pool, monkeypatch):
    note = {"key": "ferry:dawn", "title": "Dawn ferry", "under": "harbour"}
    text = "The first ferry leaves the north quay at dawn."

    async def scenario():
        memories = _memories(pool)
        held = Held(then=memories.add)
        monkeypatch.setattr(memories, "add", held)
        first = AsyncMemories(memories, workers=2)
        adding = asyncio.create_task(first.add(text, **note))
        await held.started.wait()
        adding.cancel()
        with pytest.raises(asyncio.CancelledError):
            await adding
        held.release.set()
        await first.aclose()                            # waits for the running add
        # The cancelled add was written all the same, as the guide says it may be.
        again = AsyncMemories(_memories(pool), workers=1)
        written = await again.get(memory_id(note["key"]), track_access=False)
        retried = await again.add(text, **note)
        await again.aclose()
        return held, written, retried

    held, written, retried = run(scenario)
    assert len(held.results) == 1
    assert written is not None and written.id == retried.id == memory_id(note["key"])
    with pool.connection() as conn:
        rows = conn.execute("SELECT count(*) AS n FROM nodes WHERE external_id = %s",
                            (note["key"],)).fetchone()["n"]
    assert rows == 1


def test_a_hosts_span_is_the_parent_of_the_search_span(kb, pool):
    """The span a host opened in its task is the parent of the engine's
    `kb.retrieval.search`, which runs in a worker thread: the caller's context travels
    with the call. Recorded by an in-memory exporter made here."""
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    meter_provider = MeterProvider(metric_readers=[InMemoryMetricReader()])

    async def scenario():
        async with AsyncMemories(_memories(pool), workers=2) as memories:
            await memories.add("The ferry timetable hangs in the harbour office.",
                               key="timetable")
            tracer = tracer_provider.get_tracer("orchard.host")
            with tracer.start_as_current_span("orchard.request") as host:
                found = await memories.search("timetable", track_access=False)
            return host.get_span_context(), found

    telemetry.disable()
    telemetry.enable(tracer_provider=tracer_provider, meter_provider=meter_provider)
    try:
        host, found = run(scenario)
    finally:
        telemetry.disable()
    assert len(found.hits) == 1
    (search,) = [span for span in exporter.get_finished_spans()
                 if span.name == telemetry.SPAN_RETRIEVAL_SEARCH]
    assert search.parent is not None
    assert (search.parent.trace_id, search.parent.span_id) == (host.trace_id, host.span_id)
