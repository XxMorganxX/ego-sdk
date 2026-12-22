"""What the fake completion endpoint answers: one reply for each shape the engine asks for.

A completion call carries no name for the pass it serves. What it does carry is the JSON
schema of the reply it wants, appended to the system prompt, so the reply is chosen by
that schema. `REPLIES` is the one table: each schema the engine sends, beside a reply that
conforms to it. The schemas are the engine's own objects and files, read where the engine
reads them, so a schema that changes stops matching here and the test that holds the
table to the engine says which.

The replies describe the invented support desk of `tests.hosts`. They are the same for
every note: a note is kept, is a support ticket and mentions Orchard Pay, an
organization. Two tickets saying so is enough for the engine to make it an entity.
"""
import json

from kb_core import concept_judge, describe, lobes, meaning_judge, merge_judge
from kb_core.defaults import shipped

# The sentence `kb_core.ingest.claude_cli_client.system_with_schema` puts before the schema.
_BEFORE_THE_SCHEMA = "no prose, no markdown fences:\n"

# The reply for each schema file of the enrichment passes shipped with the engine.
PASS_REPLIES: "dict[str, dict]" = {
    "entity_gate.json": {"noise": False, "stale": False, "reason": "a support ticket"},
    "entity_classes.json": {"classes": []},
    "classify.json": {"classes": []},
    "entities.json": {"entities": [
        {"name": "Orchard Pay", "types": ["organization"], "confidence": 0.9}]},
    "doc_kind.json": {"kind": "support ticket"},
}

# The reply for each schema the engine holds in code: the judges and the labellers.
_CODE_REPLIES: "list[tuple[dict, dict]]" = [
    (meaning_judge.MEANING_SCHEMA, {"keep": True, "reason": "a product name"}),
    (merge_judge.JUDGE_SCHEMA, {"same": False, "reason": "two different things"}),
    (describe.DESCRIBE_SCHEMA, {"description": "The payments product the desk supports."}),
    (concept_judge.CONCEPT_SCHEMA, {"coherent": True, "name": "Orchard Pay support",
                                    "kind": "topic",
                                    "description": "Support tickets about Orchard Pay."}),
    (lobes.LOBE_SCHEMA, {"name": "Support", "description": "The support desk's work."}),
]


def _pass_schema(name: str) -> dict:
    path = shipped(f"schemas/{name}")
    if path is None:
        raise LookupError(f"the engine ships no schemas/{name}")
    return json.loads(path.read_text(encoding="utf-8"))


def replies() -> "list[tuple[dict, dict]]":
    """The table: (schema, reply) for every shape, the shipped passes' first."""
    return ([(_pass_schema(name), reply) for name, reply in PASS_REPLIES.items()]
            + _CODE_REPLIES)


def schema_of(system_prompt: str) -> "dict | None":
    """The reply schema a system prompt ends with, or None when it asks for none."""
    _, found, tail = system_prompt.rpartition(_BEFORE_THE_SCHEMA)
    if not found:
        return None
    try:
        schema = json.loads(tail)
    except ValueError:
        return None
    return schema if isinstance(schema, dict) else None


def reply_for(system_prompt: str) -> "str | None":
    """The text to answer a completion whose system prompt is `system_prompt`: the JSON
    reply for its schema, or None when the schema is one the table does not hold. A call
    that asks for no schema is answered with a plain word."""
    schema = schema_of(system_prompt)
    if schema is None:
        return "ok"
    for known, reply in replies():
        if known == schema:
            return json.dumps(reply)
    return None
