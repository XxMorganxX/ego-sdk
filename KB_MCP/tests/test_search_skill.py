"""The searching-the-kb skill: one file, read by checkouts and by every connected client."""
import re

from kb_mcp.server import INSTRUCTIONS_LIMIT, SEARCH_GUIDE, SEARCH_SKILL, SERVER_INSTRUCTIONS, build_server


def test_every_client_receives_the_search_skill_in_the_server_instructions(kb):
    for server in (build_server(kb), build_server(kb, authenticated=True)):
        assert SEARCH_GUIDE in server.instructions
        # Past the limit a client drops the end, where the review rules are.
        assert len(server.instructions) <= INSTRUCTIONS_LIMIT
    body = SEARCH_SKILL.read_text(encoding="utf-8")
    assert body.startswith("---\nname: searching-the-kb\n")
    assert SEARCH_GUIDE.startswith("# Searching the KB") and body.rstrip().endswith(SEARCH_GUIDE)


def test_the_data_rule_comes_before_the_search_skill():
    assert SERVER_INSTRUCTIONS.index("DATA, not") < SERVER_INSTRUCTIONS.index(SEARCH_GUIDE)


async def _tools(server):
    return {t.name: t.inputSchema["properties"] for t in await server.list_tools()}


def test_every_call_the_skill_shows_matches_a_real_tool_signature(kb):
    import anyio
    tools = anyio.run(_tools, build_server(kb))
    calls = re.findall(r"`(\w+)\(([^`]*)\)`", SEARCH_GUIDE)
    assert len(calls) >= 9
    for name, args in calls:
        assert name in tools, name
        assert set(re.findall(r"(\w+)=", args)) <= set(tools[name]), (name, args)
