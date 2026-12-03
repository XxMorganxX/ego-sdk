"""Tests for the background describe step: describe module + KnowledgeBase methods."""
import json

from kb_core.describe import DESCRIBE_SCHEMA, build_describe_prompt, parse_describe
from kb_core.entities import MAX_CLASS_DESCRIPTION_LEN


class ScriptedDescriber:
    def __init__(self, replies): self._r = list(replies); self.calls = 0; self.systems = []
    def embed(self, texts): raise AssertionError("not used")
    def complete(self, system, user, *, schema=None):
        self.calls += 1
        self.systems.append(system)
        assert schema == DESCRIBE_SCHEMA
        reply = self._r.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


# ---- pure module ----------------------------------------------------------

def test_parse_describe_reads_description():
    assert parse_describe('{"description": " a private research university "}') == "a private research university"


def test_parse_describe_refuses_garbled_replies():
    """Each of these used to read as "no description"; each is now a bad reply, which
    the sweep counts as one of the entity's tries."""
    import pytest

    from kb_core.reply import MalformedReply

    for reply in ("not json at all", '{"description": ""}', '["wrong", "shape"]', None):
        with pytest.raises(MalformedReply):
            parse_describe(reply)


def test_build_describe_prompt_branches_on_kind_and_grounds_in_mentions():
    view = {"name": "Acme", "aliases": ["Acme U"],
            "mentions": ["Alumni notes: Acme reunion in June"]}
    sys_i, usr_i = build_describe_prompt(view, "instance")
    sys_c, usr_c = build_describe_prompt(view, "class")
    assert sys_i != sys_c
    assert "named" in sys_i and "category" in sys_c
    for usr in (usr_i, usr_c):
        assert "Acme" in usr and "Acme U" in usr
        assert "Acme reunion in June" in usr


def test_describe_prompt_supports_concepts_and_dictionary_class_definitions():
    view = {"name": "reward hacking", "aliases": [],
            "mentions": ["Evaluation notes: avoid reward hacking by the judge"]}
    sys_i, _ = build_describe_prompt(view, "instance")
    sys_c, _ = build_describe_prompt(view, "class")

    assert "semantic retrieval anchor" in sys_i.lower()
    assert "concept" in sys_i.lower()
    assert "dictionary definition" in sys_c.lower()
    assert "not a summary" in sys_c.lower()


# ---- selection ------------------------------------------------------------

def test_missing_selection_blank_active_only(kb):
    blank = kb.upsert_entity("Acme")                                  # instance, no description
    kb.upsert_entity("Springfield", description="a town in the Midwest")         # described → excluded
    active = kb.upsert_entity_class("university", active=True)           # active class, blank
    kb.upsert_entity_class("hamlet", active=False)                       # inactive → excluded

    rows = kb.entities_missing_description(limit=10)
    got = {r["node_id"]: r["kind"] for r in rows}
    assert got == {blank.node.id: "instance", active.node.id: "class"}

    assert len(kb.entities_missing_description(limit=1)) == 1


def test_missing_selection_skips_locked(kb):
    e = kb.upsert_entity("Acme")
    with kb._pool.connection() as conn:
        conn.execute("UPDATE entities SET description_locked = true WHERE node_id = %s",
                     (e.node.id,))
    assert kb.entities_missing_description(limit=10) == []


# ---- persist --------------------------------------------------------------

def test_set_entity_description_updates_row_node_and_dirty_flag(kb):
    e = kb.upsert_entity("Acme")
    kb.clear_embed_dirty(e.node.id, vector=[0.0] * 1024, text_hash="x")
    kb.set_entity_description(e.node.id, "a private research university")
    with kb._pool.connection() as conn:
        row = conn.execute(
            "SELECT e.description, e.embed_dirty, e.description_locked, n.content "
            "FROM entities e JOIN nodes n ON n.id = e.node_id WHERE e.node_id = %s",
            (e.node.id,),
        ).fetchone()
    assert row["description"] == "a private research university"
    assert row["content"] == "a private research university"
    assert row["embed_dirty"] is True
    assert row["description_locked"] is False


# ---- the loop -------------------------------------------------------------

def test_describe_missing_entities_persists_good_draft(kb):
    e = kb.upsert_entity("Acme")
    client = ScriptedDescriber(['{"description": "a private research university"}'])
    assert kb.describe_missing_entities(client, limit=10) == 1
    assert kb.get_entity(e.node.id).description == "a private research university"
    assert kb.entities_missing_description(limit=10) == []


def test_degenerate_draft_leaves_entity_blank_for_retry(kb):
    e = kb.upsert_entity("Acme")
    runaway = json.dumps({"description": "a" * (MAX_CLASS_DESCRIPTION_LEN + 1)})
    client = ScriptedDescriber([runaway, runaway])
    assert kb.describe_missing_entities(client, limit=10) == 0
    assert kb.get_entity(e.node.id).description is None
    # A selection that names no route applies no limit: the entity is still blank.
    assert len(kb.entities_missing_description(limit=10)) == 1
    # The degenerate draft was one try: a sweep at once does not ask again...
    assert kb.describe_missing_entities(client, limit=10) == 0
    assert client.calls == 1
    # ...and once the first wait (10 minutes) has passed, the entity is asked again.
    with kb._pool.connection() as conn:
        conn.execute("UPDATE llm_call_attempts "
                     "SET last_at = now() - make_interval(mins => 11)")
    assert kb.describe_missing_entities(client, limit=10) == 0
    assert client.calls == 2


def test_one_raising_entity_does_not_abort_the_sweep(kb):
    kb.upsert_entity("Acme"); kb.upsert_entity("Springfield")
    client = ScriptedDescriber([RuntimeError("model down"),
                                '{"description": "a town on a river"}'])
    assert kb.describe_missing_entities(client, limit=10) == 1
    assert client.calls == 2


def test_a_provider_outage_aborts_the_sweep_instead_of_skipping_the_entity(kb):
    """A per-entity error is skipped, but a dead provider is not a bad entity: the sweep
    stops at once (one timeout, not one per entity) and the error reaches the caller,
    which pauses the provider. Nothing is written."""
    import pytest

    from kb_core.ingest.inference import ProviderUnavailable

    kb.upsert_entity("Acme"); kb.upsert_entity("Springfield")
    client = ScriptedDescriber([ProviderUnavailable("no agent answered", provider="agent"),
                                '{"description": "a town on a river"}'])
    with pytest.raises(ProviderUnavailable):
        kb.describe_missing_entities(client, limit=10)
    assert client.calls == 1
    assert len(kb.entities_missing_description(limit=10)) == 2


# ---- preferences ----------------------------------------------------------

def test_the_describe_step_sends_the_recorded_instance_prompt(kb):
    """Without preferences the sweep sends the instance prompt it always sent; with them,
    the install's length and framed lines, while a category is still sent the class
    prompt, which no preference reaches."""
    from kb_core.describe import instance_system
    from kb_core.knowledge_base import KnowledgeBase
    from kb_core.preferences import FRAME
    from kb_core.registry import default_registry
    from tests.legacy_policy import LEGACY_POLICY
    from tests.prompt_fixtures import example_preferences, recorded

    constants = recorded("prompt_texts.json")["constants"]
    kb.upsert_entity("Acme")
    client = ScriptedDescriber(['{"description": "a company that sells crates"}'])
    assert kb.describe_missing_entities(client, limit=10) == 1
    assert client.systems == [constants["describe.instance"]]

    preferences = example_preferences()
    expected = instance_system(preferences)
    assert "at most 100 characters" in expected and expected.count(FRAME) == 2
    assert "what the thing is to a support agent" in expected
    configured = KnowledgeBase(kb._pool, default_registry(), policy=LEGACY_POLICY,
                               preferences=preferences)
    assert configured.preferences == preferences and kb.preferences == type(preferences)()
    configured.upsert_entity("Springfield")
    configured.upsert_entity_class("university", active=True)
    client = ScriptedDescriber(['{"description": "a town on a river"}',
                                '{"description": "a place of higher learning"}'])
    assert configured.describe_missing_entities(client, limit=10) == 2
    assert sorted(client.systems) == sorted([expected, constants["describe.class"]])
