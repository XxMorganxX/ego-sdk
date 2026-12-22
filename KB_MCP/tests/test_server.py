import asyncio
import re
from pathlib import Path

import pytest

from kb_core.domain import NodeRecord
from kb_mcp.server import build_server, unframe
from tests.conftest import TEST_DATABASE_URL


def _rec_server():
    return NodeRecord(source="agent", external_id="srv-imp", type="note",
                      content="importance via tool", slug="srv_imp")


def test_tools_registered(kb):
    server = build_server(kb)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {
        "add_memory", "search_memories", "search_graph", "get_memory",
        "list_memories", "move_memory", "update_memory", "delete_memory",
        "sync_source", "set_importance", "expand", "list_concepts", "concept",
        "find_entity", "get_entity", "entity_activity", "list_doc_kinds",
        "list_merge_suggestions", "approve_merge", "reject_merge",
        "search_skills", "get_skill", "get_skill_file", "upsert_skill", "delete_skill",
        "search_agents", "get_agent", "upsert_agent", "delete_agent",
        "review_skill", "review_agent", "list_pending_reviews",
    }
    # The tool names are public: the stability statement lists them, and the list is the
    # server's. A tree that carries this package without the SDK's README has no
    # statement to hold. The SDK's contract test (KB_SDK/tests/test_public_surface.py)
    # pins the same names and requires a changelog entry when one is added, removed or
    # renamed, so a change here is a change there in the same commit.
    readme = Path(__file__).resolve().parents[2] / "KB_SDK" / "README.md"
    if readme.is_file():
        listed = re.findall(r"^<!-- mcp-tools:start -->\n(.*?)^<!-- mcp-tools:end -->$",
                            readme.read_text(encoding="utf-8"), flags=re.DOTALL | re.MULTILINE)
        assert len(listed) == 1, "KB_SDK/README.md: expected one mcp-tools list"
        stated = re.findall(r"`([^`]+)`", listed[0])
        assert sorted(stated) == sorted(names), (
            "the MCP tool names in KB_SDK/README.md ('Public API and stability') are not "
            "the ones the server registers")


def test_find_entity_and_get_entity_answer_who_is_x(kb):
    """The 'who is Sam Rivera?' path: name -> entity hit with description -> full record."""
    server = build_server(kb)
    ent = kb.upsert_entity("Sam Rivera", categories=["person"],
                           aliases=["Sam R"])
    kb.set_entity_description(ent.node.id, "Orchard Labs data engineer.")
    _contents, structured = asyncio.run(
        server.call_tool("find_entity", {"name": "sam rivera"}))
    hit = structured["result"][0]
    assert hit["name"] == "Sam Rivera"
    assert unframe(hit["description"]) == "Orchard Labs data engineer."
    assert "person" in hit["classes"]

    _contents, out = asyncio.run(server.call_tool("get_entity", {"id": hit["id"]}))
    out = out["result"]
    assert out["name"] == "Sam Rivera" and out["aliases"] == ["Sam R"]


def test_search_memories_hybrid_via_injected_embedder(kb):
    """A semantic hit surfaces through the tool when an embedder is wired in, and
    an embedder returning None (inference down) degrades to FTS-only, not an error."""
    vec = [0.0] * 1024
    vec[9] = 1.0
    mem = kb.upsert(NodeRecord(source="agent", external_id="hs1", type="note",
                               content="pgvector rebuild after postgres upgrade",
                               slug="hs1"))
    kb.set_embedding(mem.id, vec, embedded_hash="h")
    server = build_server(kb, embedder=lambda q: vec)
    out = asyncio.run(server.call_tool(
        "search_memories", {"query": "embedding extension broken"}))[1]
    assert out["results"][0]["id"] == str(mem.id)
    assert out["results"][0]["similarity"] > 0.99
    # An exact-vector hit must read as an unambiguous match, not just a top rank.
    assert out["confidence"]["level"] == "strong"
    assert out["embedder"] == "ok"
    # Rows carry no note body; the length is advertised so the agent can choose.
    assert "content" not in out["results"][0]
    assert out["results"][0]["content_chars"] == len(
        "pgvector rebuild after postgres upgrade")
    down = build_server(kb, embedder=lambda q: None)
    out = asyncio.run(down.call_tool(
        "search_memories", {"query": "embedding extension broken"}))[1]
    assert out["results"] == []         # no lexical match, embedder absent -> FTS-only
    assert out["confidence"]["level"] == "none"
    assert out["embedder"] == "unavailable"


def test_entity_activity_tool_returns_timeline(kb):
    """The 'what has X been up to' path: find_entity -> entity_activity."""
    from datetime import datetime, timezone
    server = build_server(kb)
    ent = kb.upsert_entity("Supabase")
    mem = kb.upsert(NodeRecord(source="agent", external_id="ea1", type="note",
                               content="deployed supabase auth", slug="ea1",
                               title="Deploy note",
                               event_at=datetime(2026, 5, 31, tzinfo=timezone.utc)))
    kb.link_entity(mem.id, ent.node.id, "mentions", weight=1.5)
    _contents, structured = asyncio.run(server.call_tool(
        "entity_activity", {"entity_id": str(ent.node.id), "since": "2026-05-01"}))
    row = structured["results"][0]
    assert row["happened_at"].startswith("2026-05-31")
    assert row["time_basis"] == "event"
    assert row["link_type"] == "mentions" and row["weight"] == 1.5
    assert "excerpt" in row and "content" not in row   # timeline rows stay lean
    # the clock contract is stated up front, not left for the caller to derive
    assert (structured["n"], structured["dated"], structured["undated"]) == (1, 1, 0)
    # until is half-open: a window ending on the event day excludes it
    _c, empty = asyncio.run(server.call_tool(
        "entity_activity", {"entity_id": str(ent.node.id), "until": "2026-05-31"}))
    assert empty["results"] == []


def _seed_concept(kb):
    mem = kb.upsert(NodeRecord(source="agent", external_id="lc1", type="note",
                               content="report builder tuning", slug="lc1",
                               title="Harness note"))
    run = kb.begin_concept_run({})
    kb.apply_concept_run(run, [
        {"key": "c0", "prev_id": None, "parent_key": None, "level": 0,
         "name": "Report Builder", "kind": "project", "description": "reporting work",
         "members": [(str(mem.id), "memory", 1.0)], "embedding": None}], [])
    kb.finish_concept_run(run, status="done", stats={})
    return next(c for c in kb.active_concepts() if c["name"] == "Report Builder")


def test_list_concepts_tool_answers_what_are_my_goals(kb):
    server = build_server(kb)
    c = _seed_concept(kb)
    # list[dict]-annotated tools return (contents, structured) on this MCP version.
    _contents, structured = asyncio.run(
        server.call_tool("list_concepts", {"window_days": 7}))
    mine = next(r for r in structured["result"] if r["name"] == "Report Builder")
    assert mine["kind"] == "project"
    assert mine["activity"]["changed"] == 1          # the seeded memory is fresh
    assert mine["goal"]["current"] is True           # fresh activity -> a current goal
    assert mine["goal"]["priority"] > 0
    assert mine["goal"]["trend"] == "rising"
    assert "members" not in mine                     # list stays light
    assert "lobe_affinity" not in mine               # lobe ids mean nothing to a caller


def test_list_concepts_tool_defaults_window_from_the_policy(kb):
    """No window_days -> the tool must still resolve one from the policy (goal_window_days
    14, the `kb` fixture's Policy() default) rather than silently dropping the goal/activity
    block, which concepts_view's own no-args default (None = skip the facet) would do."""
    server = build_server(kb)
    _seed_concept(kb)
    _contents, structured = asyncio.run(server.call_tool("list_concepts", {}))
    mine = next(r for r in structured["result"] if r["name"] == "Report Builder")
    assert "goal" in mine and "activity" in mine
    assert mine["goal"]["current"] is True           # fresh activity -> a current goal


def test_concept_tool_returns_members_and_records_retrieval(kb):
    import json
    server = build_server(kb)
    c = _seed_concept(kb)
    raw = asyncio.run(server.call_tool("concept", {"concept_id": str(c["id"])}))
    out = json.loads(raw[0].text)
    assert out["name"] == "Report Builder"
    assert [m["label"] for m in out["members"]] == ["Harness note"]
    # the drill-in bumped its members' access -> retrieval recency is now non-null
    assert kb.concept_priority()[str(c["id"])]["last_retrieved_at"] is not None


def test_expand_tool_pivots_from_an_entity(kb):
    """Thin-wrapper check only — ranking/scoring behavior is pinned in KB_Core's
    test_expand.py. Here: the tool resolves the id space and returns the envelope."""
    import json
    from kb_core.entities import MENTIONS

    server = build_server(kb)
    mem = kb.upsert(NodeRecord(source="agent", external_id="ex1", type="note",
                               content="sam rivera deploys", slug="ex1", title="Deploy"))
    ent = kb.upsert_entity("Sam Rivera", categories=["person"])
    kb.link_entity(mem.id, ent.node.id, MENTIONS, weight=0.9)
    raw = asyncio.run(server.call_tool("expand", {"id": str(ent.node.id)}))
    out = json.loads(raw[0].text)
    assert out["kind"] == "entity" and out["label"] == "Sam Rivera"
    assert [m["label"] for m in out["groups"]["memories"]] == ["Deploy"]


def test_expand_tool_entity_kind_reaches_below_top_k(kb):
    """MCP-level regression for the entity_kind fix: entity_kind must reach entities below
    the unfiltered top-k, not just filter whatever survived it. KB_Core's
    test_entity_kind_read.py pins the KnowledgeBase-level behavior in depth; this
    only confirms the tool wrapper passes entity_kind through and the filter
    still finds the below-top-k persons end-to-end."""
    import json
    from kb_core.entities import MENTIONS

    server = build_server(kb)
    mem = kb.upsert(NodeRecord(source="agent", external_id="ex-ek1", type="note",
                               content="team sync", slug="ex-ek1", title="Sync"))
    kb.upsert_entity_class("person", active=True)
    kb.upsert_entity_class("tool", active=True)
    pivot = kb.upsert_entity("PivotTool", categories=["tool"])
    tools = [kb.upsert_entity(f"Tool{i}", categories=["tool"]) for i in range(5)]
    persons = [kb.upsert_entity(f"Person{i}", categories=["person"]) for i in range(2)]
    kb.derive_instance_kinds()
    kb.link_entity(mem.id, pivot.node.id, MENTIONS, weight=0.9)
    for t in tools:
        kb.link_entity(mem.id, t.node.id, MENTIONS, weight=0.9)
    for p in persons:
        kb.link_entity(mem.id, p.node.id, MENTIONS, weight=0.1)

    raw = asyncio.run(server.call_tool("expand", {"id": str(pivot.node.id), "k": 3}))
    out = json.loads(raw[0].text)
    co = out["groups"]["co_entities"]
    assert len(co) == 3 and all(r["entity_kind"] != "person" for r in co)

    raw = asyncio.run(server.call_tool(
        "expand", {"id": str(pivot.node.id), "k": 3, "entity_kind": "person"}))
    out = json.loads(raw[0].text)
    ids = {r["id"] for r in out["groups"]["co_entities"]}
    assert {str(p.node.id) for p in persons} <= ids


# The fields a memory comes back with from the write tools, as they were before a note an
# agent writes was queued for enrichment: queueing added none and removed none.
_MEMORY_KEYS = {"id", "path", "slug", "type", "title", "content", "summary", "uri", "tags",
                "source", "doc_kind", "event_at", "parent_id", "importance",
                "importance_modifiers", "access_count", "entity_eligible",
                "entity_skip_reason", "dead_at", "dead_reason", "lifecycle"}


def test_add_memory_and_update_memory_queue_the_note_and_move_memory_does_not(kb):
    """A note written or edited through the MCP tools is queued for enrichment by the write
    itself; a tags-only edit and a move queue nothing, and every result keeps its fields."""
    import json
    from uuid import UUID

    server = build_server(kb)

    def call(name, arguments):
        # The write tools return their dictionary as one JSON text block, as `expand`
        # and `concept` do above (no structured half to index).
        raw = asyncio.run(server.call_tool(name, arguments))
        return json.loads(raw[0].text)

    def settle():
        for node in kb.claim_enrichment(10):
            kb.mark_enriched(node.id)

    out = call("add_memory", {"title": "Release", "parent_path": "inbox",
                              "content": "Acme shipped the Orchard release"})
    assert set(out) == _MEMORY_KEYS
    nid = UUID(out["id"])
    assert kb.get(nid).enrichment_status == "pending"
    settle()
    out = call("update_memory", {"id": str(nid), "content": "Acme moved the Orchard release"})
    assert set(out) == _MEMORY_KEYS
    assert kb.get(nid).enrichment_status == "pending"
    settle()
    out = call("update_memory", {"id": str(nid), "tags": ["release"]})
    assert set(out) == _MEMORY_KEYS
    assert kb.get(nid).enrichment_status == "done"
    out = call("move_memory", {"id": str(nid), "new_parent_path": "projects"})
    assert set(out) == _MEMORY_KEYS
    assert kb.get(nid).enrichment_status == "done"


def test_set_importance_tool(kb):
    server = build_server(kb)
    node = kb.upsert(_rec_server())
    asyncio.run(server.call_tool("set_importance", {"id": str(node.id), "value": 1.0}))
    assert kb.get(node.id).importance == 2.0


def test_sync_source_tool_ingests_vault(tmp_path, kb, pool):
    from kb_connectors.obsidian.adapter import ObsidianAdapter
    vault = tmp_path / "v"
    vault.mkdir()
    (vault / "note.md").write_text("hello world", encoding="utf-8")
    server = build_server(kb, pool=pool, adapters={"obsidian": ObsidianAdapter(vault)})
    asyncio.run(server.call_tool("sync_source", {"source": "obsidian"}))
    assert kb.get_by_path("note") is not None


def test_merge_tools_registered(kb):
    """Three merge tools appear in the tool registry."""
    server = build_server(kb)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert "list_merge_suggestions" in names
    assert "approve_merge" in names
    assert "reject_merge" in names


def test_reject_merge_tool_side_effect(kb):
    """reject_merge tombstones the candidate so list_merge_suggestions returns []."""
    a = kb.upsert_entity("Acme")
    b = kb.upsert_entity("Acme University")
    left_id, right_id = sorted([a.node.id, b.node.id], key=str)
    cid = kb.stage_merge_candidate(
        left_id, right_id, "instance", 0.1, "same uni", b.node.id
    )
    assert cid != 0, "candidate should have been staged"

    server = build_server(kb)
    asyncio.run(server.call_tool("reject_merge", {"candidate_id": cid, "reason": "no"}))
    assert kb.list_merge_suggestions() == []


def test_approve_merge_tool_side_effect(kb):
    """approve_merge folds source into target; source entity no longer exists."""
    a = kb.upsert_entity("Acme Uni")
    b = kb.upsert_entity("Acme University Full")
    left_id, right_id = sorted([a.node.id, b.node.id], key=str)
    cid = kb.stage_merge_candidate(
        left_id, right_id, "instance", 0.1, "same uni", b.node.id
    )
    assert cid != 0, "candidate should have been staged"
    source_id = left_id if b.node.id == right_id else right_id

    server = build_server(kb)
    result = asyncio.run(server.call_tool("approve_merge", {"candidate_id": cid}))
    # After merge the source entity node should be gone (merged into target)
    assert kb.get(source_id) is None


def test_add_memory_tool_persists(kb):
    server = build_server(kb)
    asyncio.run(server.call_tool(
        "add_memory",
        {"content": "tree structured memory", "title": "First", "parent_path": "projects"},
    ))
    results = kb.search("tree", under="projects")
    assert len(results) == 1
    assert results[0].node.title == "First"


def test_list_merge_suggestions_tool_returns_serializable(kb):
    """list_merge_suggestions must return JSON-safe dicts (no raw UUID objects).

    call_tool returns a list of TextContent objects; each .text is JSON.  We
    parse that JSON and assert every UUID field is a plain string so it can be
    forwarded over the MCP wire without a custom serializer.
    """
    import json
    a = kb.upsert_entity("Acme")
    b = kb.upsert_entity("Acme University")
    left_id, right_id = sorted([a.node.id, b.node.id], key=str)
    cid = kb.stage_merge_candidate(left_id, right_id, "instance", 0.1, "same uni", b.node.id)
    assert cid != 0, "candidate should have been staged"

    server = build_server(kb)
    # call_tool returns list[TextContent]; each item's .text is JSON-encoded suggestion
    raw_contents = asyncio.run(server.call_tool("list_merge_suggestions", {}))

    # Parse every TextContent block back to a Python dict
    suggestions = [json.loads(tc.text) for tc in raw_contents]

    # Find the candidate we staged
    matches = [s for s in suggestions if s["id"] == cid]
    assert len(matches) == 1, f"staged candidate {cid} not found in {suggestions}"
    suggestion = matches[0]

    # left/right ids must be plain strings (UUID stringified), not UUID objects
    assert isinstance(suggestion["left"]["id"], str), "left.id must be a string"
    assert isinstance(suggestion["right"]["id"], str), "right.id must be a string"
    # suggested_target_id must be a string or None (not a raw UUID)
    assert suggestion["suggested_target_id"] is None or isinstance(
        suggestion["suggested_target_id"], str
    ), "suggested_target_id must be a string or None"
    # Confirm the name fields are also present
    assert "name" in suggestion["left"]
    assert "name" in suggestion["right"]


def test_doc_kind_rollup_and_filters(kb):
    from kb_core.domain import NodePatch
    server = build_server(kb)
    for i in range(3):
        n = kb.upsert(NodeRecord(source="agent", external_id=f"mk{i}", type="note",
                                 content="standup sync notes", slug=f"mk{i}"))
        kb.update(n.id, NodePatch(doc_kind="meeting notes"))
    other = kb.upsert(NodeRecord(source="agent", external_id="mko", type="note",
                                 content="standup roadmap plan", slug="mko"))
    kb.update(other.id, NodePatch(doc_kind="implementation plan"))

    _c, out = asyncio.run(server.call_tool("list_doc_kinds", {}))
    assert out["result"] == [
        {"kind": "meeting notes", "count": 3, "established": True}]
    _c, out = asyncio.run(server.call_tool("list_doc_kinds", {"all": True}))
    assert {k["kind"] for k in out["result"]} == {"meeting notes",
                                                  "implementation plan"}

    _c, res = asyncio.run(server.call_tool("list_memories",
                                           {"kind": "meeting notes"}))
    assert len(res["result"]) == 3
    assert {m["doc_kind"] for m in res["result"]} == {"meeting notes"}

    res = asyncio.run(server.call_tool(
        "search_memories", {"query": "standup", "kind": "implementation plan"}))[1]
    assert [m["id"] for m in res["results"]] == [str(other.id)]


# ---- async transport -------------------------------------------------------
# FastMCP calls a SYNC tool body inline on the event loop -- there is no
# threadpool on that path (mcp 1.27.2, FuncMetadata.call_fn_with_arg_validation: `if fn_is_async:
# return await fn(...) else: return fn(...)`). Measured with a 1.0 s body and a
# 20 ms heartbeat: 0 heartbeat ticks fired during the sync call, 47 during the
# offloaded one. So the loop is not slowed by a sync tool, it is stopped, and a
# multi-second cluster-crawl would stop it for that whole duration.
#
# These four tests guard three separate properties, because breaking any one of
# them is silent: (1) nothing is registered sync, (2) the wrapper is transparent
# to everything FastMCP introspects -- asserted twice, once by comparison against
# the unwrapped function and once as a hard pin, so the failure is legible even
# when the comparison mechanism is what broke -- and (3) the body genuinely
# leaves the loop.


def test_every_registered_tool_is_async(kb):
    """A sync tool owns the event loop for its whole duration. There must not be
    one -- not "not many", none. `tool()` in build_server is what makes this
    structurally true; this test is what keeps it true when the next tool is
    added by someone who reaches for @mcp.tool() out of habit."""
    server = build_server(kb)
    blocking = [t.name for t in server._tool_manager.list_tools() if not t.is_async]
    assert blocking == []


def test_the_thread_offload_preserves_every_tools_generated_schema(kb):
    """THE high-risk claim. FastMCP builds a tool's JSON input schema from
    inspect.signature(fn) (Tool.from_function in mcp's tools/base.py) and its
    description from fn.__doc__ (same function). functools.wraps sets __wrapped__, which is what makes
    inspect.signature see THROUGH the coroutine wrapper to the real parameters.
    Without it every tool's schema silently collapses to (*args, **kwargs) and
    every agent client breaks while the server still starts, still lists 32
    tools, and still passes a smoke test.

    inspect.unwrap(t.fn) recovers the original sync function, so this compares
    the schema an agent actually receives against the schema the unwrapped
    function would have produced -- for all 32 tools, not a sample."""
    import inspect

    from mcp.server.fastmcp.tools.base import Tool

    server = build_server(kb)
    for t in server._tool_manager.list_tools():
        original = inspect.unwrap(t.fn)
        # If the wrapper is missing or opaque, unwrap returns t.fn itself.
        assert original is not t.fn, f"{t.name} is not wrapped"
        rebuilt = Tool.from_function(original)
        assert t.name == rebuilt.name
        assert t.parameters == rebuilt.parameters, f"{t.name} input schema changed"
        assert t.description == rebuilt.description, f"{t.name} description changed"
        assert t.output_schema == rebuilt.output_schema, f"{t.name} output schema changed"


def test_search_memories_schema_survives_the_wrapper_field_for_field(kb):
    """A hard pin, deliberately NOT expressed as "equal to the unwrapped one".
    The test above proves equality through inspect.unwrap; if the wrapper ever
    stops being transparent, that test's failure message is about unwrapping.
    This one says, in plain terms, what an agent client sees -- so the failure
    reads `assert [] == ['include_dead', ...]` and the diagnosis is immediate.

    search_memories is the pin because its `dict[str, Any]` return annotation is
    load-bearing (see the comment on search_memories in server.py): a bare `dict` makes FastMCP emit NO
    structuredContent. Verified against mcp 1.27.2 -- `dict` yields
    output_schema None, `dict[str, Any]` yields a DictOutput object schema."""
    server = build_server(kb)
    sm = next(t for t in server._tool_manager.list_tools()
              if t.name == "search_memories")
    assert sorted(sm.parameters["properties"]) == [
        "include_dead", "kind", "limit", "query", "since", "source", "tags",
        "type", "under", "until"]
    assert sm.parameters["required"] == ["query"]
    assert sm.parameters["properties"]["limit"]["default"] == 20
    assert sm.description.startswith("Hybrid memory search")
    # dict[str, Any] -> structuredContent. None here means the annotation was
    # "simplified" to `dict` and every client now has to re-parse the text block.
    assert sm.output_schema is not None
    assert sm.output_schema["type"] == "object"


def test_a_tool_body_runs_in_a_worker_thread_not_on_the_event_loop(kb):
    """Proves the offload is real, using a REAL tool body rather than a synthetic
    one: `embedder` is called on the first line of search_memories, so the thread
    it observes is the thread that tool body ran on."""
    import threading

    seen = {}

    def embedder(text):
        seen["worker"] = threading.get_ident()
        return None            # embedder down -> FTS-only, which is fine here

    server = build_server(kb, embedder=embedder)

    async def drive():
        seen["loop"] = threading.get_ident()
        return await server.call_tool("search_memories", {"query": "alpha"})

    asyncio.run(drive())
    assert "worker" in seen, "the embedder never ran -- the body did not execute"
    assert seen["worker"] != seen["loop"]


# ---- sync_source under offloaded tool bodies -------------------------------


def test_concurrent_sync_source_calls_do_not_cross_attribute_errors(tmp_path, kb, pool):
    """main() builds ONE ObsidianAdapter per source and build_server closes
    over that `adapters` dict, so two sync_source calls for the same source share
    one adapter instance. Before tool bodies were offloaded, FastMCP ran every sync
    tool body INLINE on the event loop, so two sync_source calls could never overlap
    in-process -- _offload runs them in two worker threads instead, making the overlap
    real for the first time.

    ObsidianAdapter.fetch() does `self.errors = []` then appends during
    iteration; SyncService.sync reads `adapter.errors` only after the generator
    is exhausted. Two interleaved fetches against the SAME adapter instance stomp
    each other's list and cross-attribute error counts. Reproduced here with the
    REAL ObsidianAdapter over a real temp vault of 40 unparseable notes -- not a
    fake, because the race lives in fetch()'s own list-reset-then-append shape,
    and a synthetic double is exactly the kind of thing that could accidentally
    serialise the two branches and hide the bug. Measured without the fix: 80
    and 79 errors reported where each call should see exactly 40."""
    import json

    from kb_connectors.obsidian.adapter import ObsidianAdapter

    vault = tmp_path / "v"
    vault.mkdir()
    n = 40
    for i in range(n):
        (vault / f"bad_{i:03d}.md").write_text(
            "---\ntitle: [unterminated\n---\nbody", encoding="utf-8")

    adapter = ObsidianAdapter(vault)
    server = build_server(kb, pool=pool, adapters={"obsidian": adapter})

    async def two_concurrent_calls():
        return await asyncio.gather(
            server.call_tool("sync_source", {"source": "obsidian"}),
            server.call_tool("sync_source", {"source": "obsidian"}),
        )

    results = asyncio.run(two_concurrent_calls())
    # sync_source's `-> dict` return annotation is bare, so (per
    # test_search_memories_schema_survives_the_wrapper_field_for_field's
    # docstring on dict vs dict[str, Any]) FastMCP emits NO structuredContent:
    # call_tool returns list[TextContent], each .text JSON-encoded -- the same
    # shape test_list_merge_suggestions_tool_returns_serializable parses.
    counts = [len(json.loads(r[0].text)["errors"]) for r in results]
    assert counts == [n, n], (
        f"expected each concurrent call to report its own {n} errors, got {counts}"
    )


def test_main_opens_the_pool_with_the_documented_default_ceiling(monkeypatch):
    """main()'s KB_MCP_POOL_MAX wiring needs its own coverage -- reverting
    `open_pool(..., max_size=...)` to `open_pool(KB_DATABASE_URL)` (dropping
    max_size entirely) left the full suite green, silently dropping the deployed
    server to max_size=4 while the docstring, the 17-line comment and the env
    var all claim 8. Mirrors KB_Core/tests/test_consolidate_daemon.py's pattern:
    monkeypatch every I/O-touching name main() calls and assert on what it was
    called WITH, never touching a real database or starting a real server."""
    import kb_mcp.server as server_mod
    from kb_core import engine as E

    seen = {}

    def fake_open_pool(dsn, **kwargs):
        seen["dsn"] = dsn
        seen["max_size"] = kwargs.get("max_size")
        return object()

    class _FakeServer:
        def run(self, transport=None):
            seen["ran_transport"] = transport

    monkeypatch.setenv("KB_DATABASE_URL", "postgresql://unused")
    monkeypatch.delenv("KB_MCP_POOL_MAX", raising=False)
    monkeypatch.delenv("KB_OBSIDIAN_VAULT", raising=False)
    monkeypatch.delenv("KB_INFERENCE_URL", raising=False)
    monkeypatch.setattr(E, "open_pool", fake_open_pool)
    monkeypatch.setattr(E, "migrate_pool", lambda pool: None)
    monkeypatch.setattr(E, "KnowledgeBase", lambda pool, registry: object())
    monkeypatch.setattr(server_mod, "build_server", lambda *a, **kw: _FakeServer())

    server_mod.main()

    assert seen["dsn"] == "postgresql://unused"
    assert seen["max_size"] == 8
    assert "ran_transport" in seen


def test_main_honours_an_explicit_kb_mcp_pool_max_override(monkeypatch):
    """The other half of the pool-ceiling wiring: a non-default KB_MCP_POOL_MAX must reach
    open_pool unchanged, not just the documented default of 8."""
    import kb_mcp.server as server_mod
    from kb_core import engine as E

    seen = {}

    def fake_open_pool(dsn, **kwargs):
        seen["max_size"] = kwargs.get("max_size")
        return object()

    class _FakeServer:
        def run(self, transport=None):
            pass

    monkeypatch.setenv("KB_DATABASE_URL", "postgresql://unused")
    monkeypatch.setenv("KB_MCP_POOL_MAX", "3")
    monkeypatch.delenv("KB_OBSIDIAN_VAULT", raising=False)
    monkeypatch.delenv("KB_INFERENCE_URL", raising=False)
    monkeypatch.setattr(E, "open_pool", fake_open_pool)
    monkeypatch.setattr(E, "migrate_pool", lambda pool: None)
    monkeypatch.setattr(E, "KnowledgeBase", lambda pool, registry: object())
    monkeypatch.setattr(server_mod, "build_server", lambda *a, **kw: _FakeServer())

    server_mod.main()

    assert seen["max_size"] == 3


def _wire_main(monkeypatch, seen):
    """Every I/O-touching name main() calls, faked; `seen` records what each was handed."""
    import kb_mcp.server as server_mod
    from kb_core import engine as E

    class _FakeServer:
        def run(self, transport=None):
            seen["ran_transport"] = transport

    def fake_open_pool(dsn, **kwargs):
        seen["open_pool_calls"] = seen.get("open_pool_calls", 0) + 1
        return object()

    def fake_build_server(*a, **kw):
        seen["host"], seen["port"] = kw["host"], kw["port"]
        seen["adapters"] = kw.get("adapters")
        return _FakeServer()

    monkeypatch.setattr(E, "open_pool", fake_open_pool)
    monkeypatch.setattr(E, "migrate_pool", lambda pool: None)
    monkeypatch.setattr(E, "KnowledgeBase", lambda pool, registry, **_kw: object())
    monkeypatch.setattr(server_mod, "build_server", fake_build_server)
    monkeypatch.setenv("KB_DATABASE_URL", "postgresql://unused")
    for var in ("KB_MCP_TRANSPORT", "KB_MCP_HOST", "KB_MCP_PORT", "KB_MCP_AUTH",
                "KB_MCP_PUBLIC_HOSTNAME", "KB_TENANT", "KB_OBSIDIAN_VAULT", "KB_INFERENCE_URL",
                "KB_SOURCES_CONFIG"):
        monkeypatch.delenv(var, raising=False)
    return server_mod


def test_main_takes_transport_host_and_port_from_kb_toml(monkeypatch, tmp_path):
    """The local listener's transport, host and port come from the [mcp] table of the
    kb.toml the process was told to read, and a variable that is set still wins over it."""
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nschema = "public"\n'
                 '[mcp]\ntransport = "http"\nhost = "localhost"\nport = 3999\n')
    seen = {}
    server_mod = _wire_main(monkeypatch, seen)
    monkeypatch.setenv("KB_CONFIG", str(p))

    server_mod.main()

    assert (seen["host"], seen["port"], seen["ran_transport"]) == (
        "localhost", 3999, "streamable-http")

    monkeypatch.setenv("KB_MCP_PORT", "3100")           # the variable still wins
    server_mod.main()

    assert seen["port"] == 3100


def test_main_builds_no_adapter_of_its_own(monkeypatch, tmp_path, capsys):
    """Under a kb.toml that declares the vault as the source `notes`, main() hands the
    server no adapter: the tool's sources are the config's, built by the owner's engine.
    The notice about ignored inputs no longer has an exception to make."""
    from kb_core import engine as E

    vault = tmp_path / "v"
    vault.mkdir()
    (vault / "note.md").write_text("hello world", encoding="utf-8")
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nschema = "public"\n[[source]]\nname = "notes"\n'
                 'connector = "kb_connectors.obsidian:ObsidianAdapter"\n'
                 f'[source.options]\nvault = "{vault}"\nlayer = "Notes"\n')
    seen = {}
    server_mod = _wire_main(monkeypatch, seen)
    monkeypatch.setenv("KB_CONFIG", str(p))
    monkeypatch.setenv("KB_OBSIDIAN_VAULT", str(vault))
    monkeypatch.setenv("KB_OBSIDIAN_LAYER", "Journal")
    monkeypatch.setenv("KB_OBSIDIAN_STAMP", "0")
    monkeypatch.setattr(E, "_REPORTED", set())      # a notice prints once per process

    server_mod.main()

    assert seen["adapters"] is None
    notice = capsys.readouterr().err
    assert notice.startswith("[kb] config: kb.toml declares [[source]] entries")
    assert "except by" not in notice and "sync_source" not in notice


# Two versions no engine ships: what the database is said to lack in the tests below.
_LACKING = ["0098_example_one", "0099_example_two"]


def test_main_under_manual_refuses_a_stale_schema_on_stderr_and_serves_nothing(
        monkeypatch, tmp_path, capsys, pool):
    """`[database] migrate = "manual"` and a schema that lacks two migrations: one line on
    stderr that names them and the command to run, exit status 1, nothing applied, no
    server built. Stdout carries the protocol under stdio and gets nothing.

    The pool is a real one on the test database, which is current; what it lacks is
    answered in place of the engine's one query."""
    from kb_core import db
    from kb_core import engine as E
    from kb_core.db import MigrationsPending

    seen = {}
    server_mod = _wire_main(monkeypatch, seen)
    opened = []

    def open_real(dsn, **kwargs):
        opened.append(db.open_pool(dsn, **kwargs))
        return opened[-1]

    monkeypatch.setattr(E, "open_pool", open_real)
    monkeypatch.setenv("KB_DATABASE_URL", TEST_DATABASE_URL)
    monkeypatch.setattr(E, "pending_migrations", lambda conn, *, schema: list(_LACKING))
    monkeypatch.setattr(E, "migrate_pool", lambda *a, **k: pytest.fail("migrated"))
    monkeypatch.setattr(server_mod, "build_server",
                        lambda *a, **k: pytest.fail("built the server"))
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nschema = "public"\nmigrate = "manual"\n')
    monkeypatch.setenv("KB_CONFIG", str(p))

    with pytest.raises(SystemExit) as stop:
        server_mod.main()

    assert stop.value.code == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.splitlines() == ["[kb-mcp] " + str(MigrationsPending(_LACKING, "public"))]
    assert "run kb migrate" in err and "postgresql://" not in err
    assert len(opened) == 1 and opened[0].closed        # the engine closed what it opened


# The variable a host's own kb.toml reads the database URL from, as `kb init
# --database-url-env` writes it. Not the engine's.
_HOST_URL_VARIABLE = "ORCHARD_KB_DATABASE_URL"
_HOST_KB_TOML = (f'[database]\nurl = {{ env = "{_HOST_URL_VARIABLE}" }}\n'
                 'schema = "public"\nmigrate = "manual"\n')


def test_main_opens_the_database_the_kb_toml_names_when_the_engines_variable_is_unset(
        monkeypatch, tmp_path, capsys, pool):
    """`kb-mcp` started with KB_CONFIG alone, by a process manager and not by `kb serve`
    or `kb mcp`, which hand the URL over in the engine's variable. The kb.toml names a
    variable of the host's own, and that is the database opened and checked: the stale
    schema is refused under `manual`. The owner's database is not looked for at the
    address the tenant registry builds from other variables, which is the local machine."""
    from kb_core import db
    from kb_core import engine as E
    from kb_core.db import MigrationsPending

    seen = {}
    server_mod = _wire_main(monkeypatch, seen)
    opened = []

    def open_real(dsn, **kwargs):
        opened.append((dsn, db.open_pool(dsn, **kwargs)))
        return opened[-1][1]

    monkeypatch.setattr(E, "open_pool", open_real)
    monkeypatch.delenv("KB_DATABASE_URL")
    monkeypatch.setenv(_HOST_URL_VARIABLE, TEST_DATABASE_URL)
    # The address built without a URL is on this port of the local machine: a fallback
    # to it would fail here instead of reaching whatever server a developer runs.
    monkeypatch.setenv("DB_HOST_PORT", "1")
    monkeypatch.setattr(E, "pending_migrations", lambda conn, *, schema: list(_LACKING))
    monkeypatch.setattr(E, "migrate_pool", lambda *a, **k: pytest.fail("migrated"))
    monkeypatch.setattr(server_mod, "build_server",
                        lambda *a, **k: pytest.fail("built the server"))
    p = tmp_path / "kb.toml"
    p.write_text(_HOST_KB_TOML)
    monkeypatch.setenv("KB_CONFIG", str(p))

    with pytest.raises(SystemExit) as stop:
        server_mod.main()

    assert stop.value.code == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.splitlines() == ["[kb-mcp] " + str(MigrationsPending(_LACKING, "public"))]
    assert [dsn for dsn, _ in opened] == [TEST_DATABASE_URL] and opened[0][1].closed


def test_main_refuses_when_the_variable_the_kb_toml_names_is_not_set(
        monkeypatch, tmp_path, capsys):
    """Neither the engine's variable nor the one the kb.toml names is set. One line on
    stderr that names the variable to set, exit status 1, and no pool opened: the server
    does not go looking for a database on the local machine."""
    from kb_core import engine as E

    seen = {}
    server_mod = _wire_main(monkeypatch, seen)
    monkeypatch.setattr(E, "open_pool", lambda *a, **k: pytest.fail("opened a pool"))
    monkeypatch.delenv("KB_DATABASE_URL")
    monkeypatch.delenv(_HOST_URL_VARIABLE, raising=False)
    monkeypatch.setenv("DB_HOST_PORT", "1")
    p = tmp_path / "kb.toml"
    p.write_text(_HOST_KB_TOML)
    monkeypatch.setenv("KB_CONFIG", str(p))

    with pytest.raises(SystemExit) as stop:
        server_mod.main()

    assert stop.value.code == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.splitlines() == [
        f"[kb-mcp] the kb.toml this process reads takes the database URL from "
        f"{_HOST_URL_VARIABLE}, which is not set; set it (the owner's database is never "
        "looked for at an address built from other variables)"]


def test_main_under_manual_serves_a_current_schema(monkeypatch, tmp_path, pool):
    from kb_core import db
    from kb_core import engine as E

    seen = {}
    server_mod = _wire_main(monkeypatch, seen)
    opened = []

    def open_real(dsn, **kwargs):
        opened.append(db.open_pool(dsn, **kwargs))
        return opened[-1]

    monkeypatch.setattr(E, "open_pool", open_real)
    monkeypatch.setenv("KB_DATABASE_URL", TEST_DATABASE_URL)
    monkeypatch.setattr(E, "migrate_pool", lambda *a, **k: pytest.fail("migrated"))
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nschema = "public"\nmigrate = "manual"\n')
    monkeypatch.setenv("KB_CONFIG", str(p))
    try:
        server_mod.main()
        assert seen["ran_transport"] == "stdio"
    finally:
        for one in opened:
            one.close()


@pytest.mark.parametrize("config", [None, '[database]\nschema = "public"\n',
                                    '[database]\nschema = "public"\nmigrate = "auto"\n'],
                         ids=["no-kb-toml", "left-out", "auto"])
def test_main_without_manual_migrates_as_it_always_did(monkeypatch, tmp_path, config):
    """With no kb.toml, a kb.toml that leaves the key out, or `auto`: the migrate step is
    the call it was, with the pool alone, and nothing asks what is pending."""
    from kb_core import engine as E

    seen = {}
    server_mod = _wire_main(monkeypatch, seen)
    migrated = []
    monkeypatch.setattr(E, "migrate_pool", lambda *a, **k: migrated.append((a, k)))
    monkeypatch.setattr(E, "pending_migrations",
                        lambda *a, **k: pytest.fail("looked for pending migrations"))
    monkeypatch.delenv("KB_CONFIG", raising=False)
    if config is not None:
        p = tmp_path / "kb.toml"
        p.write_text(config)
        monkeypatch.setenv("KB_CONFIG", str(p))

    server_mod.main()

    assert seen["open_pool_calls"] == 1 and seen["ran_transport"] == "stdio"
    assert len(migrated) == 1 and len(migrated[0][0]) == 1 and migrated[0][1] == {}


def test_main_without_a_kb_toml_builds_no_adapter_either(monkeypatch, tmp_path):
    seen = {}
    server_mod = _wire_main(monkeypatch, seen)
    monkeypatch.delenv("KB_CONFIG", raising=False)
    monkeypatch.setenv("KB_OBSIDIAN_VAULT", str(tmp_path))
    server_mod.main()
    assert seen["adapters"] is None


def test_main_without_a_kb_toml_keeps_the_documented_defaults(monkeypatch):
    """An install that named no kb.toml starts exactly as it always has: stdio, and the
    loopback host and port 3000 handed to the server it builds."""
    seen = {}
    server_mod = _wire_main(monkeypatch, seen)
    monkeypatch.delenv("KB_CONFIG", raising=False)

    server_mod.main()

    assert (seen["host"], seen["port"], seen["ran_transport"]) == ("127.0.0.1", 3000, "stdio")


def test_main_refuses_a_broken_kb_toml_before_touching_the_database(monkeypatch, tmp_path):
    """A kb.toml with a key the [mcp] table does not have stops the process at config
    load, with no pool opened."""
    from kb_core.config import ConfigError

    p = tmp_path / "kb.toml"
    p.write_text("[mcp]\ncolour = 1\n")
    seen = {}
    server_mod = _wire_main(monkeypatch, seen)
    monkeypatch.setenv("KB_CONFIG", str(p))

    with pytest.raises(ConfigError):
        server_mod.main()

    assert seen.get("open_pool_calls", 0) == 0


def test_main_refuses_a_broken_routing_file_before_touching_the_database(monkeypatch, tmp_path):
    """The routing file is read when the query embedder is built, and that happens before
    the pool: a file no daemon would start with stops kb-mcp with nothing opened and
    nothing migrated."""
    from kb_core.inference_routing import RoutingError

    routing = tmp_path / "inference.toml"
    routing.write_text('[task.embed]\nprovider = "nowhere"\n')
    seen = {}
    server_mod = _wire_main(monkeypatch, seen)
    monkeypatch.delenv("KB_CONFIG", raising=False)
    monkeypatch.setenv("KB_INFERENCE_ROUTING", str(routing))

    with pytest.raises(RoutingError):
        server_mod.main()

    assert seen.get("open_pool_calls", 0) == 0


def test_main_refuses_a_remote_embedder_with_no_key_before_touching_the_database(
        monkeypatch, tmp_path):
    """A remote embedder whose key variable is unset is refused at the same point."""
    from kb_core.inference_routing import RoutingError

    from tests.fake_embeddings import remote_routing

    seen = {}
    server_mod = _wire_main(monkeypatch, seen)
    monkeypatch.delenv("KB_CONFIG", raising=False)
    monkeypatch.delenv("KB_EMBED_API_KEY", raising=False)
    monkeypatch.setenv("KB_INFERENCE_ROUTING",
                       remote_routing(tmp_path, "https://example.com/v1"))

    with pytest.raises(RoutingError, match="KB_EMBED_API_KEY"):
        server_mod.main()

    assert seen.get("open_pool_calls", 0) == 0


def test_main_refuses_a_non_loopback_host_from_kb_toml_without_auth(monkeypatch, tmp_path):
    """The unauthenticated listener never binds off loopback, whichever way the host was
    given: a kb.toml host is refused by the same rule as KB_MCP_HOST, before a pool opens."""
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nschema = "public"\n[mcp]\ntransport = "http"\nhost = "0.0.0.0"\n')
    seen = {}
    server_mod = _wire_main(monkeypatch, seen)
    monkeypatch.setenv("KB_CONFIG", str(p))

    with pytest.raises(SystemExit, match="refusing to bind the unauthenticated"):
        server_mod.main()

    assert seen.get("open_pool_calls", 0) == 0
    assert "ran_transport" not in seen


def test_readme_tool_count_matches_the_registry(kb):
    """A count in prose next to a registry that grows is a drift machine -- nothing
    fails, because nothing reads it; this is the smallest thing that makes it not one.

    KB_MCP/README.md states the count, and test_server.py's exact-equality set is
    the source of truth, so this test and that set are the only two places a new
    tool has to be recorded."""
    import re
    from pathlib import Path

    doc_path = Path(__file__).resolve().parents[1] / "README.md"
    doc = doc_path.read_text()
    claimed = re.search(r"registers (\d+) tools", doc)
    assert claimed, "README.md must state the tool count as 'registers N tools'"
    server = build_server(kb)
    assert int(claimed.group(1)) == len(server._tool_manager.list_tools())


def test_the_real_claude_cannot_be_run_from_a_test(claude_tripwire):
    """The suite's tripwire (tests/conftest.py) is what the bare name `claude` resolves to
    in every test, ahead of whatever is installed on the machine. Asked with `which`, never
    by running it: running it is what the tripwire fails a test for."""
    import os
    import shutil

    assert os.environ["PATH"].split(os.pathsep)[0] == str(claude_tripwire.parent)
    assert shutil.which("claude") == str(claude_tripwire)
    # Nor by another name: the variable that names the command is not inherited from
    # the shell that started the suite, so the bare name above is what is looked for.
    assert "KB_CLAUDE_CLI_BIN" not in os.environ
