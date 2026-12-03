"""Shared helpers for the tests of notes an agent writes, and of notes edited mid-run.

Not a test module: plain builders and stand-ins that several test files import, so the
notes, passes and valid replies they use cannot drift apart.

- `ingested_note` and `agent_note` write one note, of the invented source `notes` (any
  ingested source) or of the source an agent's writes carry (`agent`).
- `shipped_passes` builds the five enrichment passes with the shipped reply schemas and
  short user templates, each system prompt a single word a stand-in client can key on.
- `GOOD_BY_PASS` holds one valid reply per pass name (what a fake agent answers an
  `llm_jobs` row with, by its task), and `GOOD` the same replies by system prompt.
- `stored` reads the enrichment columns of one row, including those a `Node` is not read
  with (the class and kind cursors, the attempted class hash, the gate clock).
- `BySystem` answers each call by its system prompt and records the order it was asked in.
- `FakeEmbeddingClient` returns one zero vector per text and records each call.
"""
import json
from pathlib import Path

from kb_core.domain import Node, NodeRecord
from kb_core.ingest.llm import LLMPass

SCHEMAS = Path(__file__).resolve().parent.parent / "schemas"


def _note(kb, source: str, ext: str, content: str, **over) -> Node:
    fields = {"source": source, "external_id": ext, "type": "note", "content": content,
              "slug": ext, "title": "T"}
    fields.update(over)
    return kb.upsert(NodeRecord(**fields))


def ingested_note(kb, ext: str = "n1", content: str = "Acme shipped the Orchard release",
                  **over) -> Node:
    """A note of the invented source `notes`, standing for any ingested source."""
    return _note(kb, "notes", ext, content, **over)


def agent_note(kb, ext: str = "a1", content: str = "Acme shipped the Orchard release",
               **over) -> Node:
    """A note with the source an agent's writes carry (`add_memory`, the dashboard)."""
    return _note(kb, "agent", ext, content, **over)


def _shipped(name: str) -> dict:
    return json.loads((SCHEMAS / f"{name}.json").read_text(encoding="utf-8"))


def shipped_passes(phase: str = "enrich") -> "list[LLMPass]":
    """The five passes in their shipped order, each with its shipped reply schema."""
    return [
        LLMPass("entity_gate", "gate", "GATE {content}", target="entity_gate",
                schema=_shipped("entity_gate"), phase=phase),
        LLMPass("discover_classes", "discover", "DISCOVER {entity_classes}",
                target="entity_classes", schema=_shipped("entity_classes"), phase=phase),
        LLMPass("classify_memory", "classify", "CLASSIFY {entity_classes}",
                target="classify", schema=_shipped("classify"), phase=phase),
        LLMPass("extract_entities", "extract", "EXTRACT {content}", target="entities",
                schema=_shipped("entities"), phase=phase),
        LLMPass("doc_kind", "kind", "KIND {content}", target="doc_kind",
                schema=_shipped("doc_kind"), phase=phase),
    ]


GOOD_BY_PASS: "dict[str, str]" = {
    "entity_gate": '{"noise": false, "stale": false, "reason": "a real note"}',
    "discover_classes": '{"classes": [{"name": "aaa topic", "status": "existing"}]}',
    "classify_memory": '{"classes": ["alpha"]}',
    "extract_entities": ('{"entities": [{"name": "Acme", "types": ["company"], '
                         '"confidence": 0.9}]}'),
    "doc_kind": '{"kind": "memo"}',
}

# Built from the passes, so a pass whose system prompt changes keeps its reply.
GOOD: "dict[str, str]" = {p.system: GOOD_BY_PASS[p.name] for p in shipped_passes()}


def stored(pool, id) -> dict:
    """The enrichment columns of one row, read by SQL (a `Node` lacks several of them)."""
    with pool.connection() as conn:
        return conn.execute(
            "SELECT enrichment_status, enriched_at, enriched_hash, content_hash, "
            "embedded_hash, doc_kind, analyzed_class_hash, attempted_class_hash, "
            "analyzed_kind_hash, last_gate_analyzed_at, last_analyzed_at "
            "FROM nodes WHERE id = %s", (id,)).fetchone()


class BySystem:
    """A model client that answers each call by its system prompt (`GOOD` by default)
    and records the system prompts it was asked with, in order."""
    provider = "claude-cli"
    model = "m1"

    def __init__(self, replies: "dict[str, str] | None" = None):
        self.replies = dict(GOOD if replies is None else replies)
        self.systems: "list[str]" = []

    def complete(self, system_prompt, user_prompt, *, schema=None):
        self.systems.append(system_prompt)
        return self.replies[system_prompt]


class FakeEmbeddingClient:
    """Records each call and returns one 1024-wide zero vector per text."""

    def __init__(self, dim: int = 1024):
        self.calls: "list[list[str]]" = []
        self._dim = dim

    def embed(self, texts):
        self.calls.append(list(texts))
        return [[0.0] * self._dim for _ in texts]
