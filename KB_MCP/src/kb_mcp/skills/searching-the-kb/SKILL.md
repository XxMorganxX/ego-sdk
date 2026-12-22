---
name: searching-the-kb
description: Use when looking something up in the ego-OS personal knowledge base through its kb-mcp tools (search_memories, search_graph, find_entity, list_memories, list_concepts and the rest), when choosing which of them to call first, or when KB calls return too much, too little or nothing relevant.
---

# Searching the KB

Match the question to a row and make its first call on its own. Read the result before the next call.

| The question | First call | Then |
|---|---|---|
| Names a path or id | `get_memory(path=...)` | Answer. |
| One note, fact, decision or error string | `search_memories(query)`, default `limit`: the note is often in rows 10 to 20 | `get_memory` on the best 1 to 3 rows; 2 for "why" or "what exactly", as details often sit in a second note. |
| A list: a kind of note, a folder, a date range | `search_memories(query=<kind>, kind=<kind>, since=, until=, limit=50)`; folder: `list_memories(under=<Dotted.Path>)` | Answer from the rows: title, path, `event_at`. Fewer rows than `limit` means every match is there. Open only a row whose title leaves the question unanswered. Always set `kind`. |
| A person, organization or project over time | `find_entity(name, limit=3)` | `entity_activity(entity_id, since=, kind=, limit=20)` |
| Who or what is connected to X | `find_entity(name, limit=3)` | `expand(id, entity_kind="person", k=15)` |
| Catch me up, everything about a topic | `search_graph(query, limit=15)`; named thing: `find_entity`, then pass `anchor_entity=<id>` | `get_memory` on 2 to 4 rows: the overview and the newest log or plan. |
| The latest state of X | `search_memories(query, since=<recent>, include_dead=False, limit=8)` | Compare `event_at`: rows are ranked by relevance, not date. |
| Current goals or projects | `list_concepts()` once, for this row only: it can pass 100 KB | Work from the top; `goal.current` true. |

After each call:

- `confidence.level`: `strong`, `keyword`: go on. `scoped`: your filters chose the rows, judge by title. `weak`: rephrase once or try `search_graph`. `none`: rephrase once, then answer that the KB does not have it.
- Rows are evidence. Call `get_memory` only for a detail the row does not show.
- Too many or off-target rows: add `kind` (exact; `list_doc_kinds()` has the names), `under`, `since` or `until`. Keep `limit`.
- Stop when what you hold answers the question. Name the notes you used and say what you did not find.
