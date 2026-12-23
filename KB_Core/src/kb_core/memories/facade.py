"""`Memories`: adding, getting, searching, listing, updating and deleting memories.

    from ego_os import Memories

    with Memories.open() as memories:
        memories.add("Dana prefers morning meetings.", key="crm:42:meeting-pref")
        found = memories.search("when does Dana like to meet?")

A memory is a node of type `note`. This class is a thin caller of the engine's
`KnowledgeBase`: every verb is one or two calls of it, and what is written here is the
checking of arguments, the translation of errors and the building of the result types.
It holds no SQL, opens no pool and builds no `KnowledgeBase`; `Engine` does all three.

What each verb calls:

- `add`: `KnowledgeBase.add_note`, which holds the rules of a note a program writes.
- `get`: `KnowledgeBase.get`, then `record_access` when the access is tracked.
- `search`: the query embedder of `kb_core.memories.query.query_embedders` when the
  process has one, then `KnowledgeBase.search` with `type="note"`, then
  `search_confidence`. This is the search the MCP tool `search_memories` runs.
- `list`: `KnowledgeBase.list` with `type="note"`, by keyset, in sub-pages.
- `update`: `KnowledgeBase.get` to check the id names a memory, then `update`.
- `delete`: `KnowledgeBase.get`, then `delete(reconcile=False)`, then the entity sweep
  (`reconcile_instances`) inside a guard, so a memory that is gone is reported gone.

Every argument is checked before anything reaches the database or an embedder, and a
verb raises only the classes of `kb_core.memories.errors`. Nothing here prints: what
there is to say is a record of this module's logger.

The limits a caller can run into are the constants below. Those named in the stability
statement of `KB_SDK/README.md` are `SEARCH_LIMIT_MAX`, `LIST_LIMIT_MAX`,
`MAX_CONTENT_BYTES`, `LABEL_MAX_CHARS`, `UNDER_MAX_LABELS` and `KEY_MAX_CHARS`; the
others (the result budget, the snippet length, the sub-page size) may change.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import UUID, uuid4

import psycopg
from psycopg_pool import PoolClosed, PoolTimeout

from kb_core.config import ConfigError, EngineConfig, LoadedConfig
from kb_core.config.legacy import embedding_enabled
from kb_core.db import SchemaRefusal
from kb_core.domain import AGENT_SOURCE, Node, NodePatch
from kb_core.engine import Engine, pending_migration_names
from kb_core.identity import node_id
from kb_core.inference_routing import RoutingError
from kb_core.knowledge_base import PathConflict, search_confidence
from kb_core.memories.errors import (
    Conflict,
    InvalidRequest,
    MemoriesError,
    NotFound,
    StartupError,
    TooLarge,
    Unavailable,
)
from kb_core.memories.framing import unframe
from kb_core.memories.query import MAX_CONTENT_BYTES, NO_VECTORS, query_embedders
from kb_core.memories.types import Confidence, Hit, Memory, Page, SearchResults, UntrustedText
from kb_core.policy import PolicyError
from kb_core.validation import ValidationError

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

_log = logging.getLogger(__name__)

# ---- limits ---------------------------------------------------------------------------------

# `search(limit=...)`: 1 to this many hits. Lower than the MCP tool's bound because a
# hit here carries the whole memory.
SEARCH_LIMIT_MAX = 50
# `list(limit=...)`: 1 to this many memories a page.
LIST_LIMIT_MAX = 100
# One label of `under`: 1 to this many characters of [A-Za-z0-9_]. No Postgres release
# allows an ltree label less than this.
LABEL_MAX_CHARS = 255
# `under`: at most this many labels. The engine runs a statement per label of a parent
# path it has to walk.
UNDER_MAX_LABELS = 32
# `key`: 1 to this many characters.
KEY_MAX_CHARS = 512

# Not promised, and may change: how much content and summary text one result carries
# before the rest is left out (`SearchResults.truncated`, `Page.next_cursor`); how long a
# snippet is; how many rows one fetch of a listing asks for.
RESULT_BUDGET_BYTES = 8 * 1024 * 1024
SNIPPET_CHARS = 400
LIST_SUB_PAGE = 16

_LABEL = rf"[A-Za-z0-9_]{{1,{LABEL_MAX_CHARS}}}"
_UNDER = re.compile(rf"{_LABEL}(?:\.{_LABEL}){{0,{UNDER_MAX_LABELS - 1}}}")
_SNIPPET_MARKERS = ("<b>", "</b>")
_CURSOR_VERSION = 1
# The longest path a cursor may carry. A path the engine stored is far shorter.
_CURSOR_PATH_MAX = 65536


# ---- argument checks ------------------------------------------------------------------------

def _str(name: str, value: object, *, nul: bool = True) -> str:
    """`value`, which must be a `str`, and must hold no U+0000 unless `nul`: the engine
    replaces that character in the four fields it stores as prose, and every other
    string reaches the database driver as it is."""
    if not isinstance(value, str):
        raise InvalidRequest(f"{name} must be a string")
    if not nul and "\x00" in value:
        raise InvalidRequest(f"{name} must not contain the character U+0000")
    return value


def _opt(name: str, value: object, *, nul: bool = True) -> str | None:
    return None if value is None else _str(name, value, nul=nul)


def _key(key: object) -> str:
    key = _str("key", key, nul=False)
    if not 1 <= len(key) <= KEY_MAX_CHARS:
        raise InvalidRequest(f"key must be 1 to {KEY_MAX_CHARS} characters")
    return key


def _id(id: object) -> UUID:
    if isinstance(id, UUID):
        return id
    if isinstance(id, str):
        with suppress(ValueError):
            return UUID(id)
    raise InvalidRequest("id must be a UUID or the string form of one")


def _place(under: object) -> str:
    """`under` where a memory is filed: a path, or the empty string for the root."""
    under = _str("under", under)
    if under and _UNDER.fullmatch(under) is None:
        raise InvalidRequest(
            f"under must be a path of at most {UNDER_MAX_LABELS} labels joined by dots, "
            f"each 1 to {LABEL_MAX_CHARS} characters of A-Z, a-z, 0-9 and _")
    return under


def _subtree(under: object) -> str | None:
    """`under` where a verb filters by it: None, and the empty path, are no filter."""
    return None if under is None else (_place(under) or None)


def _labels(tags: object, *, nul: bool) -> list[str]:
    if isinstance(tags, (str, bytes)) or not isinstance(tags, Sequence):
        raise InvalidRequest("tags must be a sequence of strings, not one string")
    return [_str("a tag", tag, nul=nul) for tag in tags]


def _tag_filter(tags: object) -> list[str] | None:
    """`tags` where a verb filters by them: None, and no tag at all, are no filter."""
    return None if tags is None else (_labels(tags, nul=False) or None)


def _when(name: str, value: object) -> datetime | None:
    """A time as the engine compares it: one without a zone is read as UTC."""
    if value is None:
        return None
    if not isinstance(value, datetime):
        raise InvalidRequest(f"{name} must be a datetime")
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _limit(limit: object, most: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= most:
        raise InvalidRequest(f"limit must be a whole number from 1 to {most}")
    return limit


def _flag(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise InvalidRequest(f"{name} must be True or False")
    return value


def _body(name: str, value: object) -> str:
    """`content` or `summary` as it is stored: within the size a memory may have, and
    without the frames a rendering put around it."""
    text = _str(name, value)
    if len(text.encode("utf-8")) > MAX_CONTENT_BYTES:
        raise TooLarge(f"{name} is larger than {MAX_CONTENT_BYTES} bytes of UTF-8; "
                       "split it into several memories")
    return unframe(text)


def _opt_body(name: str, value: object) -> str | None:
    return None if value is None else _body(name, value)


def memory_id(key: str) -> UUID:
    """The id of the memory `add(..., key=key)` writes, with no database call. It is the
    id of that key at the unscoped root: the same for every caller of one database."""
    return node_id(AGENT_SOURCE, _key(key))


# ---- results --------------------------------------------------------------------------------

def _memory(node: Node) -> Memory:
    return Memory(
        id=node.id, key=node.external_id, source=node.source, path=node.path,
        title=node.title, content=UntrustedText(node.content),
        summary=None if node.summary is None else UntrustedText(node.summary),
        tags=tuple(node.tags), uri=node.uri, kind=node.doc_kind, event_at=node.event_at,
        # The clock a time window compares: SEARCH_FILTERS' COALESCE.
        at=node.event_at if node.event_at is not None else node.source_created_at,
        created_at=node.ingested_at, updated_at=node.updated_at,
        lifecycle=cast(Any, node.lifecycle), status=cast(Any, node.enrichment_status),
        embedded=node.embedded_hash is not None and node.embedded_hash == node.content_hash)


def _weight(node: Node) -> int:
    """What a memory counts toward the result budget: its content and summary, as UTF-8."""
    return len(node.content.encode("utf-8")) + len((node.summary or "").encode("utf-8"))


def _snippet(text: str | None) -> UntrustedText:
    """The database's headline, cut to `SNIPPET_CHARS`. A `<b>` or `</b>` the cut would
    split is dropped whole, so no half marker is left at the end."""
    text = text or ""
    if len(text) > SNIPPET_CHARS:
        for marker in _SNIPPET_MARKERS:
            for start in range(SNIPPET_CHARS - len(marker) + 1, SNIPPET_CHARS):
                if text.startswith(marker, start):
                    return UntrustedText(text[:start])
    return UntrustedText(text[:SNIPPET_CHARS])


def _filters_digest(under: str | None, tags: list[str] | None, kind: str | None,
                    source: str | None) -> str:
    """What ties a cursor to the listing it came from."""
    spelt = json.dumps([under, sorted(set(tags)) if tags else None, kind, source],
                       ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(spelt.encode("ascii")).hexdigest()[:32]


def _cursor(after: str, digest: str) -> str:
    spelt = json.dumps({"v": _CURSOR_VERSION, "after": after, "f": digest},
                       separators=(",", ":"))
    return base64.urlsafe_b64encode(spelt.encode("utf-8")).decode("ascii").rstrip("=")


def _after(cursor: object, digest: str) -> str | None:
    """The path a cursor says to continue after; None for no cursor."""
    if cursor is None:
        return None
    spelt = _str("cursor", cursor, nul=False)
    try:
        raw = base64.b64decode(spelt + "=" * (-len(spelt) % 4), altchars=b"-_",
                               validate=True)
        held = json.loads(raw.decode("utf-8"))
    except (ValueError, binascii.Error):
        held = None
    if (not isinstance(held, dict) or held.get("v") != _CURSOR_VERSION
            or not isinstance(held.get("after"), str) or not isinstance(held.get("f"), str)
            or not 0 < len(held["after"]) <= _CURSOR_PATH_MAX or "\x00" in held["after"]):
        raise InvalidRequest("cursor is not one a listing returned")
    if held["f"] != digest:
        raise InvalidRequest("cursor belongs to a listing with other filters; pass it "
                             "back with the filters of the call that returned it")
    return cast(str, held["after"])


# ---- start-up -------------------------------------------------------------------------------

def _pending_message(pending: list[str], schema: str) -> str:
    count = "1 migration" if len(pending) == 1 else f"{len(pending)} migrations"
    span = pending[0] if len(pending) == 1 else f"{pending[0]} to {pending[-1]}"
    return (f'the memory API does not start on a schema that is behind: the engine\'s '
            f'tables in schema "{schema}" lack {count} ({span}). Nothing was '
            "applied. Run kb migrate, or call Engine.migrate() on an engine you opened, "
            "and start again")


def _startup_error(exc: Exception) -> StartupError:
    """The one class a host catches for a memory API that cannot start; the caller chains
    `exc` as its cause. The engine's own refusals are written for an operator and carry no credential
    or address, so they are repeated; a driver's message can hold the address of the
    database, so only its class is said and the rest is in the chained cause."""
    if isinstance(exc, KeyError):
        reason = f"the variable {exc.args[0]} that holds the database URL is not set" \
            if exc.args and isinstance(exc.args[0], str) else "a setting it needs is missing"
    elif isinstance(exc, (ConfigError, SchemaRefusal, PolicyError, RoutingError)):
        reason = str(exc)
    elif isinstance(exc, (psycopg.Error, PoolTimeout, PoolClosed)):
        reason = f"the database could not be read ({type(exc).__name__})"
    else:
        reason = f"{type(exc).__name__}; see the chained cause"
    return StartupError(f"the memory API cannot start: {reason}")


class Memories:
    """Memories of one database, over one `Engine`: `add`, `get`, `search`, `list`,
    `update` and `delete`.

    Build one with `Memories.open(...)`, which opens the engine and closes it again, or
    with `Memories(engine)` over an engine the host opened and keeps. It is a context
    manager, and safe to share between threads. Neither way migrates: the schema is
    migrated when the host deploys (`kb migrate`, or `Engine.migrate()`), and a schema
    that is behind is refused here, once, with `StartupError`.

    A memory is a note. `under` and `Memory.path` are places relative to the caller's
    root, which in this version is the root of the database: `under` and a prefix in a
    key organise memories and isolate nothing. Any caller of one database can read and
    overwrite any memory in it.

    Every verb raises only `MemoriesError` and its subclasses, and checks its arguments
    before it touches the database."""

    def __init__(self, engine: Engine, *, embed_timeout: float = 15.0) -> None:
        """Over an engine the host opened; `close` then leaves that engine open.

        Reads which migrations the schema lacks, then the policy and the inference
        routing; contacts no embedder. `embed_timeout` is the limit on one query
        embedding, in seconds.

        Raises `StartupError` for a schema that lacks a migration (the message names
        them, and `kb migrate` and `Engine.migrate()`), and for a policy, a routing file
        or a database the engine cannot start with, with the engine's error chained."""
        self._engine = engine
        self._owns_engine = False
        try:
            pending = pending_migration_names(engine)
            if pending:
                raise StartupError(_pending_message(pending, engine.schema))
            self._kb = engine.kb
            _embedder, self._query_embedder = query_embedders(
                engine.env, self._kb, timeout=embed_timeout)
            enabled = embedding_enabled(engine.env)
        except StartupError:
            raise
        except Exception as exc:
            raise _startup_error(exc) from exc
        # What a search reports when it has no query embedder: "off" only when the
        # install has embedding switched off.
        self._no_embedder: Literal["unavailable", "off"] = (
            "unavailable" if enabled else "off")
        if enabled and self._query_embedder is None:
            _log.warning(
                "this process has no embedder: the install embeds with the local "
                "inference server and KB_INFERENCE_URL is not set here, so every search "
                'is by words only and reports embedder "unavailable"')

    @classmethod
    def open(cls, config: EngineConfig | LoadedConfig | None = None, *,
             dsn: str | None = None, pool: ConnectionPool | None = None,
             max_size: int | None = None, min_size: int | None = None,
             env: Mapping[str, str] | None = None,
             embed_timeout: float = 15.0) -> Memories:
        """Open an engine as `Engine.open` does, with the same arguments, and the memory
        API over it. `close`, or leaving the `with` block, closes that engine.

        With no argument the `kb.toml` that `KB_CONFIG` names is read when there is one,
        and otherwise the database is the one `KB_DATABASE_URL` names. `pool` adopts a
        pool the host opened, which is never closed here.

        Raises `StartupError` for whatever stops the engine or the memory API from
        starting, with the engine's error chained and nothing left open: a config that
        cannot be read, a database URL variable that is not set, a database that cannot
        be reached or that the engine refuses, a schema that lacks a migration, a policy
        or routing file it cannot start with. A wrong combination of arguments (`pool`
        with `max_size`) stays the `ValueError` `Engine.open` raises."""
        try:
            # The library's own way in: a host catches StartupError, where a command's
            # `main` would end the process (`open_or_exit`).
            engine = Engine.open(config, dsn=dsn, pool=pool, max_size=max_size,
                                 min_size=min_size, env=env)
        except ConfigError as exc:
            raise _startup_error(exc) from exc
        except ValueError:
            raise
        except Exception as exc:
            raise _startup_error(exc) from exc
        try:
            memories = cls(engine, embed_timeout=embed_timeout)
        except BaseException:
            with suppress(Exception):       # the start-up error stays the primary one
                engine.close()
            raise
        memories._owns_engine = True
        return memories

    @property
    def engine(self) -> Engine:
        """The engine this API runs over, for what the memory API does not cover."""
        return self._engine

    def close(self) -> None:
        """Close the engine if `open` opened it; an engine the host passed in is left
        open. Calling it again does nothing. A verb called afterwards on a closed engine
        raises `Unavailable`."""
        if self._owns_engine:
            self._engine.close()

    def __enter__(self) -> Memories:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- errors -----------------------------------------------------------------------------

    @contextmanager
    def _engine_call(self, verb: str) -> Iterator[None]:
        """What an engine call inside a verb may raise, as this API's classes. Only the
        failures that mean the same wherever they are raised are translated here; the
        ones that depend on the call (`LookupError` from an update, a foreign key from a
        delete) are translated where that call is made. Anything else is a fault of
        this code or the engine's: it is logged with its traceback and raised as
        `MemoriesError`, never as a class that says the caller was wrong."""
        try:
            yield
        except MemoriesError:
            raise
        except ValidationError as exc:
            raise InvalidRequest(str(exc)) from exc
        except PathConflict as exc:
            raise Conflict(str(exc)) from exc
        except (PoolTimeout, PoolClosed, psycopg.OperationalError) as exc:
            raise Unavailable("the database could not be reached in time, or the pool "
                              "is closed") from exc
        except psycopg.DataError as exc:
            # The checks above should let nothing through that the database refuses as
            # data; this is the backstop, and a line so that the gap is found.
            _log.warning("%s: the database refused a value the argument checks let "
                         "through (%s)", verb, type(exc).__name__)
            raise InvalidRequest("a value was refused by the database") from exc
        except Exception as exc:
            _log.error("%s failed: %s", verb, type(exc).__name__, exc_info=True)
            raise MemoriesError(f"{verb} failed; the cause is chained and logged") from exc

    # ---- the verbs --------------------------------------------------------------------------

    def add(self, content: str, *, key: str | None = None, title: str | None = None,
            under: str = "", tags: Sequence[str] = (), summary: str | None = None,
            uri: str | None = None, event_at: datetime | None = None) -> Memory:
        """Add a memory, or with `key` replace the one that key names.

        Without `key` every call creates a memory. With one, the id is `memory_id(key)`
        and the call replaces that memory whole: `title`, `summary`, `uri`, `tags` and
        the place are set to what this call passes, and one left out is cleared. Sending
        the same arguments twice writes once, so a host that may retry passes a key.
        Keys are database-wide: two callers that pass one key write one memory.

        `under` is the folder path to file it in (`"crm.contacts"`), created as needed;
        the root when empty. It must lead through folders: a place under a note or
        under `entities` is refused. A keyed call with another `under` moves the memory,
        unless nodes are filed beneath it (`Conflict`). `event_at` is when the content
        happened; without it a time window compares the time of the first write.

        The memory is written as an agent note, so it is queued for the background
        passes like one an MCP agent adds. Nothing is embedded here: the returned memory
        has `status == "pending"` and `embedded == False`, is found by words at once,
        and by meaning once the ingest daemon has embedded it.

        Frames a rendering put around `content` or `summary` are taken off before they
        are stored.

        Raises `InvalidRequest` for a wrong argument or blank content, `TooLarge` for
        `content` or `summary` over 1 MiB of UTF-8, `Conflict` for a place that is held
        or a move that would leave nodes behind."""
        text = _body("content", content)
        key = str(uuid4()) if key is None else _key(key)
        title = _opt("title", title)
        place = _place(under)
        labels = _labels(tags, nul=True)
        short = _opt_body("summary", summary)
        uri = _opt("uri", uri, nul=False)
        happened = _when("event_at", event_at)
        with self._engine_call("add"):
            node = self._kb.add_note(key=key, content=text, title=title, under=place,
                                     tags=labels, summary=short, uri=uri,
                                     event_at=happened)
        return _memory(node)

    def get(self, id: UUID | str, *, track_access: bool = True) -> Memory | None:
        """The memory with this id, or None when there is none. An id that names a
        folder or an entity is answered None: only notes are memories.

        By default the read is recorded as an access, which feeds the recency factor of
        keyword ranking, as the MCP tools record it. `track_access=False` records
        nothing, and the call then writes nothing."""
        nid = _id(id)
        track_access = _flag("track_access", track_access)
        with self._engine_call("get"):
            node = self._kb.get(nid)
            if node is None or node.type != "note":
                return None
            if track_access:
                self._kb.record_access([nid])
        return _memory(node)

    def search(self, query: str, *, under: str | None = None,
               tags: Sequence[str] | None = None, kind: str | None = None,
               source: str | None = None, since: datetime | None = None,
               until: datetime | None = None, include_dead: bool = True,
               limit: int = 20, track_access: bool = True) -> SearchResults:
        """Search memories by words and, when this process has an embedder, by meaning.

        It always returns the closest memories, also when nothing matches: read
        `confidence.level` beside `hits` ("none" means nothing matched).

        `under` keeps to one subtree, `tags` to memories that carry all of them, `kind`
        to one document kind, `source` to one source. `since` and `until` bound
        `Memory.at`, half-open (`since <= at < until`); a time without a zone is UTC.
        `include_dead=False` leaves out memories that were retired. `limit` is 1 to 50.

        The query is embedded with the install's embedder, and that call is counted in
        the install's usage like every other embedding. With `[embedding] enabled =
        false` nothing is embedded (`embedder == "off"`); when this process has no
        embedder address, or the embedder fails or is not the database's own, the search
        runs by words and says `embedder == "unavailable"`. Neither is an error.

        Hits carry the whole memory. They are kept in rank order until their content
        and summaries pass a size budget, never fewer than one; `truncated` says when
        some were left out.

        By default every hit is recorded as an access, as the MCP tools record it.
        `track_access=False` records none: the search then writes nothing to the
        memories, and the only write that can remain is the usage record of the query
        embedding.

        Raises `InvalidRequest` for a blank query or a wrong argument."""
        query = _str("query", query, nul=False)
        if not query.strip():
            raise InvalidRequest("query must not be blank")
        place = _subtree(under)
        labels = _tag_filter(tags)
        kind = _opt("kind", kind, nul=False)
        source = _opt("source", source, nul=False)
        start, end = _when("since", since), _when("until", until)
        include_dead = _flag("include_dead", include_dead)
        track_access = _flag("track_access", track_access)
        count = _limit(limit, SEARCH_LIMIT_MAX)
        embedder: Literal["ok", "unavailable", "off"]
        with self._engine_call("search"):
            if self._query_embedder is None:
                vectors, embedder = NO_VECTORS, self._no_embedder
            else:
                # The shared recipe: a failure, or an embedder that is not the
                # database's own, gives no vector, and the search runs by words.
                vectors = self._query_embedder(query, False)
                embedder = "ok" if vectors.retrieval is not None else "unavailable"
            found = self._kb.search(
                query, under=place, source=source, type="note", tags=labels, kind=kind,
                since=start, until=end, embedding=vectors.retrieval,
                include_dead=include_dead, limit=count, track_access=track_access)
            # A filter that selected the rows makes cosine the wrong yardstick: the MCP
            # tool's rule, judged with the thresholds of the embedder that made the vector.
            judged = search_confidence(
                found, scoped=any(x is not None for x in (place, kind, labels, start, end)),
                thresholds=vectors.thresholds)
        hits: list[Hit] = []
        carried = 0
        for result in found:
            hits.append(Hit(memory=_memory(result.node), snippet=_snippet(result.snippet),
                            similarity=result.similarity, rank=float(result.rank)))
            carried += _weight(result.node)
            if carried > RESULT_BUDGET_BYTES:
                break
        return SearchResults(
            hits=tuple(hits),
            confidence=Confidence(level=judged["level"],
                                  best_similarity=judged["best_similarity"]),
            embedder=embedder, truncated=len(hits) < len(found))

    def list(self, *, under: str | None = None, tags: Sequence[str] | None = None,
             kind: str | None = None, source: str | None = None,
             limit: int = 50, cursor: str | None = None) -> Page:
        """One page of memories in path order, and the cursor for the next.

        The filters are those of `search`. `limit` is 1 to 100. `cursor` is the
        `next_cursor` of the page before, passed back unchanged with the same filters;
        with other filters it is refused. Follow `next_cursor` until it is None. A page
        ends early when its content and summaries pass a size budget, so it may hold
        fewer memories than `limit`, and the last page may be empty.

        A listing is not a snapshot and not an export: a memory added behind the cursor
        is not seen, and one that moves between two pages can be seen twice. It records
        no access and writes nothing.

        Raises `InvalidRequest` for a wrong argument or a cursor that is not this
        listing's."""
        place = _subtree(under)
        labels = _tag_filter(tags)
        kind = _opt("kind", kind, nul=False)
        source = _opt("source", source, nul=False)
        count = _limit(limit, LIST_LIMIT_MAX)
        digest = _filters_digest(place, labels, kind, source)
        after = _after(cursor, digest)
        items: list[Memory] = []
        carried = 0
        more = True
        with self._engine_call("list"):
            while more and len(items) < count and carried <= RESULT_BUDGET_BYTES:
                asked = min(LIST_SUB_PAGE, count - len(items))
                rows = self._kb.list(under=place, source=source, type="note", tags=labels,
                                     kind=kind, limit=asked, with_content=True, after=after)
                taken = 0
                for node in rows:
                    items.append(_memory(node))
                    carried += _weight(node)
                    after = node.path
                    taken += 1
                    if carried > RESULT_BUDGET_BYTES:
                        break
                # The listing is known to have ended only when a fetch came back short
                # and every row of it was taken.
                more = not (len(rows) < asked and taken == len(rows))
        return Page(items=tuple(items),
                    next_cursor=_cursor(after, digest) if more and after is not None else None)

    def update(self, id: UUID | str, *, title: str | None = None,
               content: str | None = None, summary: str | None = None,
               uri: str | None = None, tags: Sequence[str] | None = None) -> Memory:
        """Change fields of a memory and return it as it now is.

        A field left as None is kept. An empty string empties `title`, `summary` or
        `uri`, and an empty sequence empties `tags`. `content` cannot be emptied. With
        nothing to change, nothing is written. It never moves a memory. A memory that
        came from a pull source can be changed here, and its next sync writes it again.

        Frames a rendering put around `content` or `summary` are taken off first.

        Raises `NotFound` when no memory has that id (a folder or an entity is not
        one), `InvalidRequest` for a wrong argument or blank content, `TooLarge` for
        `content` or `summary` over 1 MiB of UTF-8."""
        nid = _id(id)
        title = _opt("title", title)
        text = _opt_body("content", content)
        short = _opt_body("summary", summary)
        uri = _opt("uri", uri, nul=False)
        labels = None if tags is None else _labels(tags, nul=True)
        with self._engine_call("update"):
            node = self._kb.get(nid)
            if node is None or node.type != "note":
                raise NotFound(f"no memory has the id {nid}")
            if all(x is None for x in (title, text, short, uri, labels)):
                return _memory(node)
            try:
                node = self._kb.update(nid, NodePatch(title=title, content=text,
                                                      summary=short, uri=uri, tags=labels))
            except LookupError as exc:
                # The engine's own "node not found", and nothing else: a KeyError is a
                # LookupError too, and is a fault, not an absence.
                if type(exc) is not LookupError:
                    raise
                raise NotFound(f"no memory has the id {nid}") from exc
        return _memory(node)

    def delete(self, id: UUID | str) -> bool:
        """Delete a memory: True when it was removed, False when there was none (a
        folder or an entity is not one).

        The folders above it stay, as do the log rows of its deletion. Entities that
        only this memory supported are collected right after; if that sweep fails the
        memory is gone all the same, so the answer is True, one WARNING is logged, and
        the engine's own schedule collects them later. A memory from a pull source is
        written again by its next sync.

        Raises `Conflict` when other nodes are filed beneath the memory; nothing is
        removed."""
        nid = _id(id)
        with self._engine_call("delete"):
            node = self._kb.get(nid)
            if node is None or node.type != "note":
                return False
            try:
                removed = self._kb.delete(nid, reconcile=False)
            except psycopg.errors.ForeignKeyViolation as exc:
                raise Conflict("the memory has nodes filed beneath it and was not "
                               "deleted") from exc
        if not removed:
            return False
        try:
            self._kb.reconcile_instances()
        except Exception as exc:
            _log.warning("delete: the memory %s is deleted, and the sweep for entities "
                         "it alone supported failed (%s); the engine's own schedule "
                         "collects them later", nid, type(exc).__name__)
        return True
