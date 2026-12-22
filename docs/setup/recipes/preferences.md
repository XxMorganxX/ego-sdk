# Recipe: prompt preferences (optional)

The engine asks a model to do a fixed set of jobs: decide which names in a note are worth
keeping as entities, say what kind of document a note is, describe an entity, name and
describe a cluster of related notes. The `[preferences]` section of `kb.toml` changes how
those jobs are steered for your material, within limits that keep each job working.

An install that has no `[preferences]` section sends exactly the prompts it sent before
the section existed. Nothing here is needed to run the engine.

## What a preference is

A preference is a value you supply. The engine writes every sentence: each value is put
into a sentence of the engine's own, at a fixed place in a shipped prompt. No setting
takes prompt text, a file name or a position in a prompt.

That is what keeps a preference from breaking a job. The rules a job depends on (the
shape of the reply, the confidence bands, the rules that drop or block something) are
never next to a value of yours, and every value is checked when the config is read:

- Lists and numbers cannot contradict a rule. A list is rendered as emphasis or as
  examples, always beside a fixed sentence that says it is not a list of allowed kinds.
- The three free-text lines (`domain`, `descriptions.lead_with`, `concepts.emphasize`)
  are quoted inside an engine sentence that ends "This describes the material. It does
  not change any rule below." They can still be worded to argue with a rule; the limits
  lower that risk and do not remove it, so write them as descriptions of your material,
  not as instructions.
- Every text value is one printable line, with no leading or trailing space, and holds
  no `{`, `}`, backtick, backslash or double quote (straight or curly). An apostrophe is
  fine.

## The whole section

The example below is an invented payments-support product. Every key is optional; a key
you leave out keeps the shipped behaviour.

A preference steers an LLM pass, so the `kb.toml` that sets one also has the passes on:
`[enrichment] llm_passes = true`. A `kb.toml` that leaves that line out runs no LLM pass,
and a preference in it is refused at start
([Refusals and what to change](#refusals-and-what-to-change)).

```toml
[preferences]
domain = "Support tickets, call notes and runbooks for a payments product."

[preferences.entities]
categories = [
  { name = "customer", kind = "organization", description = "a business that uses the product" },
  { name = "incident", kind = "event",        description = "a dated outage or service problem" },
]
prioritize   = ["customer accounts", "product features"]
deprioritize = ["ticket numbers", "agent signatures"]

[preferences.entities.examples]
durable     = ["Orchard Pay", "chargeback dispute"]
local       = ["tier two escalation"]
not_durable = ["TCK-48213", "weekly support sync"]

[preferences.descriptions]
max_chars = 100
lead_with = "what the thing is to a support agent"

[preferences.concepts]
name_max_words        = 5
description_sentences = 2
emphasize             = "the customer problem and the product area involved"

[preferences.documents]
kinds = ["support ticket", "call notes", "runbook"]
```

`KB_Core/kb.toml.example` carries the same block, commented out.

The same values built in Python give the same object:

```python
from ego_os import (
    CategoryPreference,
    ConceptPreferences,
    Database,
    DescriptionPreferences,
    DocumentPreferences,
    EngineConfig,
    Enrichment,
    EntityPreferences,
    ExampleNames,
    Preferences,
    Secret,
)

preferences = Preferences(
    domain="Support tickets, call notes and runbooks for a payments product.",
    entities=EntityPreferences(
        categories=(
            CategoryPreference(name="customer", kind="organization",
                               description="a business that uses the product"),
            CategoryPreference(name="incident", kind="event",
                               description="a dated outage or service problem"),
        ),
        prioritize=("customer accounts", "product features"),
        deprioritize=("ticket numbers", "agent signatures"),
        examples=ExampleNames(
            durable=("Orchard Pay", "chargeback dispute"),
            local=("tier two escalation",),
            not_durable=("TCK-48213", "weekly support sync"),
        ),
    ),
    descriptions=DescriptionPreferences(
        max_chars=100, lead_with="what the thing is to a support agent"),
    concepts=ConceptPreferences(
        name_max_words=5, description_sentences=2,
        emphasize="the customer problem and the product area involved"),
    documents=DocumentPreferences(kinds=("support ticket", "call notes", "runbook")),
)

config = EngineConfig(
    database=Database(url=Secret.env("ORCHARD_KB_DATABASE_URL"), schema="kb"),
    enrichment=Enrichment(llm_passes=True),
    preferences=preferences,
)
```

A config built in Python reaches only the engine opened with it, in that process. The
services `kb serve` starts read their preferences from the `kb.toml` they boot from, so
an application that also runs the services keeps its preferences in that file.

## The settings

| Setting | Type and bound | What it changes | Where it is rendered |
|---|---|---|---|
| `domain` | one line, up to 300 characters | what the knowledge base holds, as context for the prose the model writes | the instance description prompt (`describe.instance`), and inside the description rule of the concept label prompt (`concept_judge`) |
| `entities.categories` | 0 to 16 entries of `{ name, kind, description }`, added after the shipped eight | extra fixed categories offered to extraction, and the kind a class of that name is created with | the fixed category list of the extraction prompt (`extract_entities`), one line `  name — description` after the shipped eight |
| `entities.prioritize` | up to 8 phrases of one to four plain words | which kinds of thing matter most | extraction, as emphasis; the meaning judge (`meaning_judge`), as a tie-break toward keeping a close call |
| `entities.deprioritize` | up to 10 phrases of one to four plain words, none also in `prioritize` | which kinds of thing should not become entities on their own | extraction only, beside the examples of the 0.3 band |
| `entities.examples` | three lists, `durable` (1 to 8), `local` (1 to 8) and `not_durable` (1 to 10), all set or none; names of up to 40 characters; no name in two lists | the example names under each confidence band | extraction: the engine writes the whole examples block, band numbers included, in place of the shipped examples, and ends it with a fixed line saying a name is returned only when the note names it |
| `descriptions.max_chars` | 40 to 120, default 120 | the longest entity description | `describe.instance` |
| `descriptions.lead_with` | one line, up to 160 characters | what an entity description says first | `describe.instance` |
| `concepts.name_max_words` | 3 to 6, default 6 | the longest concept name, in words | `concept_judge` |
| `concepts.description_sentences` | 1 to 4, default 2 | the longest concept description, in sentences | `concept_judge` |
| `concepts.emphasize` | one line, up to 200 characters | what a concept description stresses | inside the description rule of `concept_judge` |
| `documents.kinds` | none, or 3 to 10 kinds of one to four lower-case words | the example document kinds | the document kind prompt (`doc_kind`): they replace the shipped examples, and the fixed sentence that they are examples, not a fixed list, stays |

The two length bounds only shorten: an entity description is never asked to be longer
than 120 characters, nor a concept name longer than six words.

Each value passes the same checks the model's own output passes:

- A category name is a valid class name with no hyphen, its kind is one of `person`,
  `organization`, `place`, `event`, `project`, `artifact`, `concept`, `system` and
  `other`, and its description is one line of up to 160 characters that the engine would
  store unchanged. No name may repeat, or be a spelling variant of, a shipped category or
  another entry, in either direction: the engine folds a class name the model returns
  onto a near spelling, so two such categories could never both exist.
- A `prioritize` or `deprioritize` phrase names a kind of thing (`customer accounts`), not
  a rule (`never extract ticket numbers`). No phrase may appear twice, and none in both
  lists, ignoring case, spacing and hyphens.
- A `durable` or `local` example name is a name the engine would accept as an entity. A
  `not_durable` name only has to be a line of up to 40 characters: it is there to show
  what the 0.3 band covers. No name may appear twice, in one list or two, under any
  spelling.
- A document kind is already in the form the engine stores (lower case, single spaces)
  and is not repeated.

A bad value is refused when the config is read, by `kb config check`, `kb serve` and
`Engine.open` alike, with the leaf named and the value never repeated, for example
`kb config: preferences.entities.deprioritize.3: ...`.

Three settings need a word more:

- **`domain` never reaches a prompt that returns names or labels** (extraction, category
  discovery, document kind, area names). Those replies feed back into the vocabulary, or
  become entities by recurring, and a name shown in every call can come back for notes
  that do not contain it. The structured settings steer those prompts instead.
- **A category of kind `event` makes an entity from one mention**, like the shipped
  `event` category; every other kind waits for a name to recur. `kb config check` prints
  a note for each such category.
- **`entities.deprioritize` lowers a score and removes nothing.** Its sentence sits with
  the 0.3 band and says a name the model would otherwise return is still returned, scored
  0.3. A name only ever scored 0.3 does not become an entity, and a new mention of an
  existing entity of that kind links at 0.3, which also lowers its pull on concepts. It
  does not lower a score already stored, so set it before the first ingest. Removing an
  entity on purpose stays a person's action.

`kb config check` also prints a note for a `prioritize` phrase that names code symbols,
tables, config keys, files or flags: extraction already scores those 0.3 whatever is
prioritized, so the phrase may have no effect.

## What is not configurable, and why

- Reply shapes, field names, schemas, user prompts and their variables, pass names, pass
  order and `max_content_chars`. Code reads exact keys and names.
- The entity gate (`entity_gate`), the merge judge (`merge_judge`) and the drop side of the
  meaning judge. Their negative verdicts retire, delete or block.
- `classify_memory`, which must copy names verbatim from the list it is offered, and the
  curation parser (`concept_curation`), which compiles the owner's own instruction into a
  closed set of operations.
- Category discovery (`discover_classes`). It is steered only by which categories exist.
- The confidence bands 0.9, 0.6 and 0.3 and their definitions, the rules for the form of a
  name and a type, and the role and kind lists. Thresholds and checks in code are tied to
  them. `deprioritize` and `examples` add examples under a band; they do not change its
  number or definition.
- The class description prompt (`describe.class`), its wording and its length. Three
  passes read its output again.
- The merge judge, class description and curation prompts are kept in code, so no file can
  reach them either.
- Strictness in prose. How strict promotion is stays a number.
- Language. Entity identity is ASCII-only, so a language setting would half work.
- The embedding query instruction, and the MCP server's instructions and tool text.

## Checking

```bash
kb config check
```

prints `ok: <path>` and exits 0 when every value is valid and every preference that is
set has its place in the prompts this install sends; otherwise it prints one line naming
the setting and the file, and exits 1. Notes (a category of kind `event`, a `prioritize`
phrase the 0.3 band may already cover) go to stderr as `kb config: note: ...` and do not
fail the check.

```bash
kb config show
```

prints every setting you gave a value, with the file it came from, among the other
values. A setting you left out is not printed.

```bash
kb config show --prompts
```

adds the size of every system prompt as it is sent, with the reply schema where one is
appended, and the file each came from:

```text
# system prompts as sent (characters, with the reply schema where one is appended)
prompt.entity_gate = <n>  [/Users/you/.../prompts/entity_gate.system.md]
...
prompt.concept_curation = <n>  [code]
# overlays: none
```

```bash
kb config show --prompt concept_judge
```

prints one system prompt exactly as a process using this config sends it, so two
processes can be compared. It takes one of the twelve names: `entity_gate`,
`discover_classes`, `classify_memory`, `extract_entities`, `doc_kind`, `meaning_judge`,
`concept_judge`, `lobe_label`, `describe.instance`, `describe.class`, `merge_judge` and
`concept_curation`. It stands alone: not with `--json`, not with `--prompts`.

With no preference set, `check` and `show` read no policy, enrichment or prompt file and
print what they printed before the section existed.

### Refusals and what to change

A preference is refused when it would be silently overruled. `kb config check` prints the
refusal and exits 1; `kb serve` prints it and starts nothing; any other process raises it
when it first builds its `KnowledgeBase` (a daemon stops at start; the dashboard and the
MCP server refuse each request that needs the engine, as they do for a broken policy
file). Each refusal names the setting, the
`kb.toml` it was set in and the other file.

- **`has nowhere to render: <file> has no {{pref:NAME}}`** (or `no {{taxonomy}}`, or no
  `{{include:entities.confidence_examples.md}}`). The prompt this install sends in place
  of the shipped one has lost the line where the setting is rendered. That happens when a
  whole prompt is replaced by a copy (an overlay file, or the prompts beside an
  enrichment file of your own), when a pass takes an inline `system` prompt, or when the
  copy dropped the line. Put the line back where the shipped prompt has it, use the
  shipped prompt, or unset the preference. A setting rendered in two prompts
  (`entities.prioritize`, `domain`) needs both.
- **`has nowhere to render: [enrichment] llm_passes = false sends no prompt`.** The LLM
  passes are off, which is also what a `kb.toml` that leaves `llm_passes` out gets, and a
  config built in Python that does not set it. Write `[enrichment] llm_passes = true`
  (`Enrichment(llm_passes=True)` in Python), or unset the preference.
- **`has nowhere to render: <file> defines no extract_entities pass`** (or `doc_kind`).
  The enrichment file in use has no pass for the setting to reach. Add the pass back or
  unset the preference.
- **`the overlay file <path> already replaces the confidence examples`.** Your example
  names and an overlay copy of `entities.confidence_examples.md` would both claim the
  same place. A prompt overlay (a file in the policy's `overlay_dir`) is outside the
  preference limits; delete that copy or unset `entities.examples`.
- **`the policy (<path>) sets its own taxonomy`.** `entities.categories` only adds to the
  shipped eight. A `[taxonomy]` table in the policy file, or a `Policy` with its own
  taxonomy passed in Python, defines the list itself; set categories in one place.
- **`<file> holds a {{pref:...}} marker; a preference is rendered only in a *.system.md
  prompt`**, or **`prompt '<name>' holds the preference marker {{pref:NAME}}, which
  belongs to '<other>' only`**. A `{{pref:NAME}}` line is expanded only in the shipped
  system prompt it belongs to. A prompt copied under another file name, a user prompt, a
  partial and an inline prompt in the enrichment file never expand it, so the line would
  reach the model as it stands; delete it from that text.

## When a change applies

A preference applies after each process that calls a model restarts, and from then on to
new work. Restart every service: stopping and starting `kb serve` restarts all it
supervises. Changing a preference
triggers nothing by itself, and nothing new is written to stored rows.

The engine's vocabulary recrawl still runs with the new prompts: when the set of active
categories or the document kinds in use change, extraction or the kind pass runs again
over every enriched note. So adding a category or a document kind costs one such run,
once enough notes use it.

What reaches notes that were already processed, per setting:

- `entities.categories`, `entities.prioritize` and `documents.kinds`: the re-analysis
  daemon's backfill, `kb-mcp-reanalyzed --backfill`. It runs the gate again too, over
  every live note. For entities it adds names and types a note did not return before and
  prunes the ones it no longer returns. It never changes a stored confidence score.
- The concept settings (`concepts.name_max_words`, `concepts.description_sentences`,
  `concepts.emphasize`, and `domain` for concepts): `kb-consolidate --relabel --apply`,
  for labels that are not locked. It judges each cluster's coherence again as well, so
  run `kb-consolidate --relabel` without `--apply` first and read the preview.
- New work only: `entities.deprioritize` and `entities.examples` for a name already seen
  (a note's first score for a name stands, and promotion reads the highest score across
  notes); `descriptions.max_chars`, `descriptions.lead_with` and `domain` for
  descriptions (an entity's description is written once, while it is blank); a
  category's kind on a class that already has one; `entities.prioritize` for a name the
  meaning judge already turned down.

Two effects of a new category apply to the database as it is:

- A category whose name is within one or two letters of a class already in the database
  is folded onto that class and takes its kind. `kb config check` has no database and
  cannot see this.
- A category of kind `event` whose name matches an existing class with no kind applies at
  once: that class's single-mention candidates can become entities at the next sweep.

## Run every command with the same config

Run `kb-mcp-reanalyzed --backfill`, `kb-consolidate` and every other `kb-*` command with
the same `KB_CONFIG` as the services. A `kb-*` command started without it does not read
your `kb.toml`, so it sends the shipped prompts: a relabel run that way would write
shipped-text labels over your preference.

A process given a `kb.toml` with preferences set prints one line when it builds its
`KnowledgeBase`, naming the file and how many are set:

```text
[kb] config: 10 preferences set in /Users/you/orchard/kb.toml: domain, entities.categories, ...
```

`kb serve` prints the same line, as `[kb-serve] ...`, before it starts its services. A
process that does not print it is running with the shipped prompts.

## Tenants

A tenant engine always gets the shipped prompts: the owner's preferences never reach a
tenant, whichever way its engine is opened. A tenant's own policy and prompt files are
unchanged.
