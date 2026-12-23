"""What the memory API returns: `Memory`, `Hit`, `SearchResults`, `Confidence` and `Page`.

One rule covers the text in them: **attributes are raw, renderings are framed.**

- A field holds exactly what is stored. `memory.content` compares equal to what was
  added, and can be shown to a person or saved again.
- `UntrustedText` marks the fields that are prose from a memory (`Memory.content`,
  `Memory.summary`, `Hit.snippet`): text that may have come from an email, a webhook or a
  model. It is a `NewType` over `str`, so it documents and restricts nothing.
- `to_dict()` is the rendering for JSON and `for_model()` the rendering for a model's
  context. Both wrap every prose field as `<untrusted-ID>...</untrusted-ID>`, with one
  random lowercase-hex ID per rendering (its length is not promised) that no text of the
  rendering holds, so stored text cannot end its own frame. `to_dict(frames=False)` gives
  the same data raw.

Every type is frozen and takes keywords only, so a field can be added without breaking a
caller; a host reads these and never builds one. Sequences are tuples.

Standard library and `kb_core.memories.framing` only.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, NewType
from uuid import UUID

from kb_core.memories.framing import UNTRUSTED_NOTE, Frame

# The type of every prose field. Documentation only: it is a `str` in every other way.
UntrustedText = NewType("UntrustedText", str)

# The prose fields a `to_dict` rendering frames, as its `untrusted` block names them.
_MEMORY_PROSE = ("content", "summary")
_HIT_PROSE = (*_MEMORY_PROSE, "snippet")


def _raw(text: str | None) -> str | None:
    return text


def _framer(frames: bool, texts: Iterable[str | None]) -> tuple[Callable[[Any], Any], str | None]:
    """How one rendering writes its prose, and the id it names: a frame that no text of
    the rendering can close, or the text as it is."""
    if not frames:
        return _raw, None
    frame = Frame.for_texts(texts)
    return frame, frame.boundary


def _iso(moment: datetime | None) -> str | None:
    return None if moment is None else moment.isoformat()


def _for_model(memories: Iterable[Memory], head: Iterable[str]) -> str:
    """The text a model is handed: the note that says what a frame is, the lines of
    `head`, then each memory as its position and id on one line and one frame holding
    its title and content. Nothing stored stands outside a frame."""
    bodies = [(memory.id, f"{memory.title}\n\n{memory.content}" if memory.title
               else str(memory.content)) for memory in memories]
    frame = Frame.for_texts(body for _id, body in bodies)
    lines = [UNTRUSTED_NOTE, "", *head]
    for position, (id, body) in enumerate(bodies, start=1):
        lines += ["", f"[{position}] memory {id}", str(frame(body))]
    return "\n".join(lines) + "\n"


@dataclass(frozen=True, slots=True, kw_only=True)
class Memory:
    """One memory, as read.

    `path` is its place: an ltree path relative to the caller's root, which in this
    version is the root of the database. `key` is the key it was added under, and
    `source` is "agent" for a memory this API or an agent wrote.

    `at` is the time `since` and `until` compare in a search: `event_at`, or the time of
    the first write when there is none. None means the memory matches no time window.

    `status` says whether the background passes have finished with it; `embedded` says
    whether a vector of its current text is stored, which is what finding it by meaning
    needs. The two are different questions: an install with no embedder reaches
    `status == "done"` with `embedded` False."""

    id: UUID
    key: str
    source: str
    path: str
    title: str | None
    content: UntrustedText
    summary: UntrustedText | None
    tags: tuple[str, ...]
    uri: str | None
    kind: str | None
    event_at: datetime | None
    at: datetime | None
    created_at: datetime
    updated_at: datetime
    lifecycle: Literal["active", "noise", "dead"]
    status: Literal["none", "pending", "processing", "done", "failed"]
    embedded: bool

    def _fields(self, write: Callable[[Any], Any]) -> dict[str, Any]:
        return {
            "id": str(self.id), "key": self.key, "source": self.source, "path": self.path,
            "title": self.title, "content": write(self.content),
            "summary": write(self.summary), "tags": list(self.tags), "uri": self.uri,
            "kind": self.kind, "event_at": _iso(self.event_at), "at": _iso(self.at),
            "created_at": _iso(self.created_at), "updated_at": _iso(self.updated_at),
            "lifecycle": self.lifecycle, "status": self.status, "embedded": self.embedded,
        }

    def to_dict(self, *, frames: bool = True) -> dict[str, Any]:
        """JSON-ready data: `{"memory": {...}, "untrusted": {"frame": ID, "fields":
        ["content", "summary"]}}`, with those fields framed. An empty or missing value is
        not wrapped. `frames=False` gives the text raw and `"frame": None`. `title`,
        `path`, `key`, `tags` and `uri` are never framed: they are short labels a caller
        passes back, and they are data from the same sources all the same."""
        write, boundary = _framer(frames, (self.content, self.summary))
        return {"memory": self._fields(write),
                "untrusted": {"frame": boundary, "fields": list(_MEMORY_PROSE)}}

    def for_model(self) -> str:
        """The text to put in a model's context. It starts with `UNTRUSTED_NOTE`; the
        title and the content are inside one frame, and only a position and the id stand
        outside it. The layout may change."""
        return _for_model([self], ())


@dataclass(frozen=True, slots=True, kw_only=True)
class Hit:
    """One search result.

    `snippet` is stored text with `<b>` and `</b>` put around the matched words by the
    database, cut to a few hundred characters. It is not HTML-safe: escape the whole
    string, then restore those two markers. `similarity` is the cosine of the vector
    arm, None for a hit found by words alone. `rank` orders one result set and means
    nothing across two."""

    memory: Memory
    snippet: UntrustedText
    similarity: float | None
    rank: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Confidence:
    """How good a result set is as a whole, which a rank cannot say.

    `none`: nothing matched. `weak`: related at best. `strong`: a real match by meaning.
    `keyword`: found by words, with no vector to judge by. `scoped`: a filter selected
    the rows (`under`, `kind`, `tags`, `since`, `until`), so similarity is the wrong
    yardstick. `uncalibrated`: the embedder has no measured thresholds, so
    `best_similarity` is reported and not judged."""

    level: Literal["strong", "weak", "keyword", "none", "scoped", "uncalibrated"]
    best_similarity: float | None


@dataclass(frozen=True, slots=True, kw_only=True)
class SearchResults:
    """What a search found: the hits in rank order, and what to make of them.

    Read `confidence` beside `hits`: a search returns the closest memories even when
    nothing matches, and only `confidence.level` says so. That is why this is not a
    list. `embedder` is "ok" when the query was embedded, "off" when the install has
    embedding switched off, and "unavailable" otherwise (this process has no embedder
    address, or the embedder failed or was refused): the search then ran by words.
    `truncated` is True when hits were left out to keep the result within the size
    budget."""

    hits: tuple[Hit, ...]
    confidence: Confidence
    embedder: Literal["ok", "unavailable", "off"]
    truncated: bool

    def to_dict(self, *, frames: bool = True) -> dict[str, Any]:
        """JSON-ready data: `{"hits": [{"memory": {...}, "snippet", "similarity",
        "rank"}], "confidence": {...}, "embedder", "truncated", "untrusted": {"frame":
        ID, "fields": ["content", "summary", "snippet"]}}`. Every hit shares the one
        frame ID. `frames=False` gives the text raw and `"frame": None`."""
        write, boundary = _framer(frames, (
            text for hit in self.hits
            for text in (hit.memory.content, hit.memory.summary, hit.snippet)))
        return {
            "hits": [{"memory": hit.memory._fields(write), "snippet": write(hit.snippet),
                      "similarity": hit.similarity, "rank": hit.rank}
                     for hit in self.hits],
            "confidence": {"level": self.confidence.level,
                           "best_similarity": self.confidence.best_similarity},
            "embedder": self.embedder,
            "truncated": self.truncated,
            "untrusted": {"frame": boundary, "fields": list(_HIT_PROSE)},
        }

    def for_model(self) -> str:
        """The text to put in a model's context. It starts with `UNTRUSTED_NOTE`, then
        says the confidence level and how many memories follow; each memory's title and
        content are inside a frame, every frame of the rendering has the same ID, and
        only positions and ids stand outside. The layout may change."""
        count = len(self.hits)
        found = "no memory" if not count else "1 memory" if count == 1 else f"{count} memories"
        return _for_model((hit.memory for hit in self.hits),
                          (f"confidence: {self.confidence.level}", f"found: {found}"))


@dataclass(frozen=True, slots=True, kw_only=True)
class Page:
    """One page of a listing. `next_cursor` is what to pass as `cursor` for the next
    page, with the same filters; None on the last page. A page may hold fewer items than
    the limit asked for, and the last one may be empty."""

    items: tuple[Memory, ...]
    next_cursor: str | None

    def to_dict(self, *, frames: bool = True) -> dict[str, Any]:
        """JSON-ready data: `{"items": [{...}], "next_cursor", "untrusted": {"frame":
        ID, "fields": ["content", "summary"]}}`. Every item shares the one frame ID.
        `frames=False` gives the text raw and `"frame": None`."""
        write, boundary = _framer(frames, (
            text for memory in self.items for text in (memory.content, memory.summary)))
        return {"items": [memory._fields(write) for memory in self.items],
                "next_cursor": self.next_cursor,
                "untrusted": {"frame": boundary, "fields": list(_MEMORY_PROSE)}}
