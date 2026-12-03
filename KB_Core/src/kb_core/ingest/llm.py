"""Config-driven, multi-pass LLM enrichment.

The pipeline of LLM passes is defined in `enrichment.toml` — an ordered list of [[pass]]
entries, each one stateless call with its own editable system prompt and user prompt
template. A pass's user template can reference {title}, {content}, {path}, {location} (the
path as a readable breadcrumb), {source}, and the output of any earlier pass by its name
(e.g. {summary}). An optional `target` writes a
pass's output to a node field. The LLMEnricher implements the Enricher protocol, so the
existing EnrichmentWorker runs it over `pending` nodes off the hot path.
"""

import json
import os
import tomllib
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from kb_core.config.preferences import Preferences
from kb_core.defaults import locate, shipped
from kb_core.doc_kind import normalize_doc_kind
from kb_core.domain import AGENT_SOURCE, Node, NodePatch
from kb_core.entities import (
    BELONGS_TO, ENTITY_CLASS, ROLES, UNTYPED_CATEGORY, is_valid_class_name,
    is_valid_instance_name, normalize_entity_name,
)
from kb_core.ingest.inference import InferenceClient, client_identity
from kb_core.paths import humanize_path
from kb_core.policy import DEFAULT_POLICY, Policy
from kb_core.preferences import refuse_markers
from kb_core.prompts import PromptResolver
from kb_core.reply import MalformedReply, check_reads, check_shape, parse_reply, watch

if TYPE_CHECKING:
    from uuid import UUID

    from kb_core.knowledge_base import KnowledgeBase

# What the code reads from a pass's reply, by the pass's target (kb_core.reply): the keys
# `enrich` uses, which the declared schema files' own `required` lists do not decide (they
# ask for keys the code defaults, such as a class's `status`, and are sent to the model).
# The key read inside a list's items is required too: an item without its `name` is
# nothing the pass can stage, and a list of such items would otherwise reach the write as
# a list of nothing (an extraction reply whose items all lack a name would prune every
# instance candidate of the note, a discovery one would clear the note's votes).
_NAMED_ITEM: dict = {"type": "object", "properties": {"name": {"type": "string"}},
                     "required": ["name"]}

TARGET_READS: dict[str, dict] = {
    "entity_gate": {
        "type": "object",
        "properties": {"noise": {"type": "boolean"}, "stale": {"type": "boolean"}},
        "required": ["noise", "stale"],
    },
    "entity_classes": {
        "type": "object",
        "properties": {"classes": {"type": "array", "items": _NAMED_ITEM}},
        "required": ["classes"],
    },
    "classify": {
        "type": "object",
        "properties": {"classes": {"type": "array"}},
        "required": ["classes"],
    },
    "entities": {
        "type": "object",
        "properties": {"entities": {"type": "array", "items": _NAMED_ITEM}},
        "required": ["entities"],
    },
    "doc_kind": {
        "type": "object",
        "properties": {"kind": {"type": "string"}},
        "required": ["kind"],
    },
}

@dataclass
class LLMPass:
    name: str
    system: str
    user: str
    target: str | None = None       # 'summary' | 'tags' | 'entities' | None (feeds later passes)
    schema: dict | None = None      # JSON Schema enforcing the reply's structure (optional)
    phase: str = "enrich"           # 'enrich' (first-time) | 'recrawl' (re-analysis)
    max_content_chars: int | None = None   # cap on {content} for THIS pass (see excerpt)
    # Where the system prompt came from, which the check that a set preference has
    # somewhere to render reads and its messages name. Neither field is compared: two
    # passes that send the same text are the same pass wherever it was read.
    #   sites:  what resolving it expanded ("pref:<marker>", "include:<file>",
    #           "taxonomy"), as PromptResolver.sites records them; empty for a prompt
    #           that is not a file under prompts/.
    #   origin: the file it was read from (the overlay copy, the copy beside the
    #           enrichment file or the shipped one), or the enrichment file for an
    #           inline prompt.
    sites: frozenset[str] = field(default=frozenset(), compare=False)
    origin: str = field(default="", compare=False)


def _date_str(dt) -> str:
    """A datetime as a plain ISO date for the gate prompt's temporal reasoning; '' if absent."""
    return dt.date().isoformat() if dt is not None else ""


def excerpt(content: str, max_chars: int) -> str:
    """`content` cut to about `max_chars`: the head (two thirds) and the tail (one third),
    with a marker saying how much was left out. Content within the cap is returned as is.

    For passes that judge the note as a whole (what kind of document it is, whether it
    still matters, which broad types it involves), where the middle of a long note adds
    tokens and no signal. The tail is kept because logs and running notes put their newest
    entries last, and the gate judges staleness. Passes that must see every sentence (the
    entity extraction) set no cap."""
    if len(content) <= max_chars:
        return content
    head = max_chars * 2 // 3
    tail = max_chars - head
    cut = len(content) - head - tail
    return f"{content[:head]}\n\n[… {cut} characters omitted …]\n\n{content[-tail:]}"


def render_template(template: str, context: dict) -> str:
    """Substitute {key} tokens for known keys; unknown {tokens} are left untouched.

    A plain replace (not str.format) so stray braces in note content can't break it.
    """
    out = template
    for key, value in context.items():
        out = out.replace("{" + key + "}", str(value))
    return out


def load_passes(env: dict | None = None, policy: "Policy | None" = None,
                preferences: "Preferences | None" = None) -> "list[LLMPass]":
    """Read the enrichment pipeline from enrichment.toml. The file is found in this order:
    KB_ENRICHMENT_CONFIG when it is set; ./enrichment.toml; the copy packaged in an
    installed wheel; the copy at the root of a checkout. Returns [] if the file is absent
    (enrichment then no-ops), which includes a KB_ENRICHMENT_CONFIG that names a missing
    file: a set variable never falls through to a shipped copy.

    Prompts and schemas live in their own files (resolved relative to the config, wherever
    the order above found it), so they are edited directly, not embedded in the TOML:
      system_file / user_file -> a prompt file (else inline `system` / `user`)
      schema_file             -> a JSON-Schema file, loaded into `LLMPass.schema`
    A file the config names and does not have beside it is read from the engine's own
    shipped copy (kb_core.defaults.shipped), so an enrichment file kept elsewhere can
    name a shipped pass without copying its prompts and schema. A file found in neither
    place is the same error it always was.
    A prompt under prompts/ is read through PromptResolver: the policy's
    overlay dir shadows it by name, and its {{include:…}} / {{taxonomy}} markers expand
    here, once. `policy` defaults to the shipped DEFAULT_POLICY (no overlay); daemons pass
    kb.policy.

    `preferences` are the install's `[preferences]`, rendered at the `{{pref:…}}` markers
    of a system prompt under prompts/; missing means nothing is set, and every marker
    renders the shipped words. Daemons pass kb.preferences, so the passes and the
    KnowledgeBase of one process agree. A marker anywhere it is never rendered (an inline
    `system` or `user` string, a prompt file read from outside prompts/) is refused with
    the pass and the file named, rather than sent to the model as it stands.
    """
    env = os.environ if env is None else env
    policy = policy or DEFAULT_POLICY
    path = locate("enrichment.toml", env, "KB_ENRICHMENT_CONFIG")
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        return []
    base = Path(path).resolve().parent
    resolver = PromptResolver(policy, base / "prompts", preferences)

    def _beside(file_ref: str) -> Path:
        # Beside the config first; the engine's shipped copy only when the config has
        # none; and the path beside the config again when neither exists, so the error
        # names the place the install would put the file.
        beside = base / file_ref
        if not beside.is_file():
            return shipped(file_ref) or beside
        return beside

    def _text(pass_name: str, inline: str | None, file_ref: str | None,
              role: str) -> tuple[str, frozenset[str], str]:
        # A referenced file wins; otherwise the inline string; stripped either way.
        # Returns the text, what resolving it expanded, and the file it came from.
        if file_ref:
            head, _, name = file_ref.partition("/")
            if head == "prompts" and name and "/" not in name:
                if role == "user":
                    # A user template never renders a preference, even when it is a
                    # *.system.md file the resolver would expand as a system prompt.
                    # Its partials are refused below depth 0 by the resolver itself.
                    own = resolver.path_for(name)
                    if own.is_file():
                        refuse_markers(own.read_text(encoding="utf-8"),
                                       f"pass {pass_name!r} ({own})")
                text = resolver.load(name)
                return text, resolver.sites(name), str(resolver.path_for(name))
            source = _beside(file_ref)
            text = source.read_text(encoding="utf-8")
            refuse_markers(text, f"pass {pass_name!r} ({source})")
            return text.strip(), frozenset(), str(source)
        text = inline or ""
        refuse_markers(text, f"pass {pass_name!r} (inline in {path})")
        return text.strip(), frozenset(), str(path)

    passes: list[LLMPass] = []
    for p in data.get("pass", []):
        schema = None
        if p.get("schema_file"):
            schema_path = _beside(p["schema_file"])
            with open(schema_path, encoding="utf-8") as sf:
                schema = json.load(sf)
            # Every reply is checked against its shape (kb_core.reply), so a shape that
            # uses a keyword the check cannot read is refused here, at load, rather than
            # declaring a constraint no reply is ever held to.
            check_shape(schema, name=f"pass {p['name']!r} ({schema_path})")
            # A shape whose types exclude what `enrich` reads for the pass's target (bare
            # strings where it reads objects with a name) would load and then fail every
            # reply: refused here too, with the place named.
            reads = TARGET_READS.get(p.get("target"))
            if reads is not None:
                check_reads(schema, reads, name=f"pass {p['name']!r} ({schema_path})")
        system, sites, origin = _text(p["name"], p.get("system"), p.get("system_file"),
                                      "system")
        user, _, _ = _text(p["name"], p.get("user"), p.get("user_file"), "user")
        passes.append(LLMPass(
            name=p["name"],
            system=system,
            user=user,
            target=p.get("target"), schema=schema,
            phase=p.get("phase", "enrich"),
            max_content_chars=p.get("max_content_chars"),
            sites=sites, origin=origin,
        ))
    return passes


def passes_for_phase(passes: "list[LLMPass]", phase: str) -> "list[LLMPass]":
    """The subset of passes that run in a given phase ('enrich' or 'recrawl'), order kept."""
    return [p for p in passes if p.phase == phase]


def clients_for_passes(router, passes: "list[LLMPass]") -> "dict[str, InferenceClient]":
    """Resolve every configured pass through the InferenceRouter (inference.toml).

    Full coverage by construction: a [[pass]] whose name is not a registered inference
    task raises RoutingError here at daemon start, forcing the TASKS row + toml block +
    llm-inference-map update in the same change that adds the pass.
    """
    return {p.name: router.client_for(p.name) for p in passes}


# Pass targets that make a memory influence the entity system (vote, create, link). The
# 'entity_gate' pass can suppress all of these for a noise memory; they're skipped when the
# node is ineligible. The gate pass MUST run before them (it's ordered first in enrichment.toml).
_ENTITY_TARGETS = {"entities", "entity_classes", "classify"}

# NOTE: there is deliberately no confidence floor here any more. Previously anything at or
# below the rubric's bottom band was dropped before staging, which made that band unobservable —
# it held zero rows, so nobody could tell whether the model used it correctly. Measured against
# the promotion judge's own verdicts, extraction confidence scored at or below chance
# and judged-bad anchors averaged HIGHER confidence than judged-good ones, because the old rubric
# graded "is it written in the text?" — a near-constant, since you can only extract what is there.
# The rubric now grades anchor DURABILITY (see prompts/entities.system.md) and the bottom band is
# staged rather than deleted: it is damped in concept clustering (concepts.mention_edge_weight)
# and barred from creating new entities (knowledge_base.promotable_entities). An anchor the model
# itself flags as implementation-only is the most useful thing this pass produces; discarding it
# threw that away and left the expensive meaning judge to rediscover it.

# A discover reply proposes multiple concept candidates, but only the high-signal ones —
# 3-4 max (see prompts/discover_classes.system.md). The schema enforces this for engines
# that honor structured output; this is the defense-in-depth cap so a non-enforcing engine
# or the fence-fallback parse can't stage a runaway list.
MAX_DISCOVER_CANDIDATES = 4


class LLMEnricher:
    """Runs the configured LLM passes over a node and writes the resulting derived fields."""
    name = "llm"

    def __init__(self, client: InferenceClient, passes: "list[LLMPass]", *,
                 max_classes: int | None = None,
                 clients_by_pass: "dict[str, InferenceClient] | None" = None) -> None:
        self._client = client
        self._clients_by_pass = dict(clients_by_pass or {})
        self._passes = passes
        self._max_classes = max_classes   # cap on offered categories (None -> KB default)

    def routes(self) -> "set[str]":
        """The routes (`provider:model`) of every configured pass's client: what the
        enrichment worker counts a note's tries over, so the passes of one run share one
        budget whatever model each rides. A client with no identity contributes none."""
        out: "set[str]" = set()
        for p in self._passes:
            ident = client_identity(self._clients_by_pass.get(p.name, self._client))
            if ident:
                out.add(ident)
        return out

    def enrich(self, node: Node, kb: "KnowledgeBase", *,
               only: "set[str] | None" = None) -> "dict | None":
        # The passes this run will actually execute, in declaration order. Recrawl passes
        # `only` to run just the pass whose dependency moved.
        effective = [p for p in self._passes if only is None or p.name in only]
        if not effective:
            return None
        # A note an agent wrote holds what its writer chose to keep, so the triage gate is
        # never asked about it: no model marks it noise or retires it. The gate is the only
        # writer of the noise flag (`_gate`), so a flag an earlier version's gate left on such
        # a note is a verdict this rule takes back: cleared once here, before the first pass,
        # in a lane run and a re-analysis run alike. A retired note stays retired (only a
        # person revives one), and a human exclusion still holds below.
        agent_written = node.source == AGENT_SOURCE
        if agent_written and not node.entity_eligible:
            kb.set_entity_eligible(node.id, True)
        # Computed from the EFFECTIVE passes, not every configured one: the per-memory
        # refresh must clear exactly what this run re-stages, or a subset run wipes a
        # contribution it will not rebuild.
        regen_classes = any(p.target in ("entity_classes", "classify") for p in effective)
        # NOTE: refresh_entity_contribution's `instances` parameter is currently a no-op
        # (instance reconciliation is owned by _stage_entities / prune_memory_instances) —
        # kept here so the call stays correct the moment that changes back.
        regen_instances = any(p.target == "entities" for p in effective)
        # Replace, don't stack: a run that regenerates classes clears this memory's prior
        # unpromoted class votes and its belongs_to links, so re-analysis cannot accumulate
        # drift across crawls. Each half is cleared beside the first valid reply that
        # replaces it (votes with a pass that stages votes, links with the classification
        # pass), never before a reply is in hand, so a reply that cannot be used deletes
        # nothing. A run that holds no pass of the other kind would never clear the other
        # half, so there the first valid reply clears both, as the run always has.
        has_stager = any(p.schema is not None and p.target in ("entity_classes", "entities")
                         for p in effective)
        has_linker = any(p.schema is not None and p.target == "classify" for p in effective)
        owed_votes = owed_links = regen_classes
        instances_refreshed = False
        context = {"title": node.title or "", "content": node.content,
                   "path": node.path, "source": node.source,
                   "location": humanize_path(node.path),
                   # Temporal signal for the gate's staleness judgment.
                   "created": _date_str(node.source_created_at or node.ingested_at),
                   "updated": _date_str(node.source_updated_at or node.updated_at),
                   "today": date.today().isoformat(),
                   # The instances this memory already produced, so the extract pass MAINTAINS
                   # them (keep/re-type/drop) instead of re-extracting blind. Empty at first
                   # enrich -> the prompt then just extracts fresh.
                   "existing_instances": kb.memory_instance_summary(node.id)}
        patch: dict = {}
        used: "set[str]" = set()   # provider:model identities of passes that actually ran
        executed: "list[str]" = []
        # Whether this memory may participate in the entity system. We start from its persisted
        # state (noise OR dead excludes it), so an already-excluded node stays excluded even on a
        # run with no gate pass; the 'entity_gate' pass (ordered before the entity passes) can
        # flip it for this run.
        # Human exclusion (this node or an ancestor folder) suppresses ALL entity work: the gate
        # pass too, so its verdict can't flip `eligible` back on. summary/tags still run normally.
        # An agent's note counts as eligible whatever its stored flag said: the flag was
        # cleared above, and the `node` in hand was read before that.
        excluded = kb.analysis_excluded(node)
        eligible = ((node.entity_eligible or agent_written) and node.dead_at is None
                    and not excluded)
        # Whether the run has reached its first entity pass: the point where the note's own
        # votes and links used to be deleted, and from which the class list leaves out the
        # ones still owed a clear.
        entity_reached = False
        for i, p in enumerate(effective):
            if (excluded or agent_written) and p.target == "entity_gate":
                continue                       # excluded or an agent's: no noise/stale triage
            if p.target in _ENTITY_TARGETS and not eligible:
                continue                       # noise/excluded: cast no votes, create/link nothing
            if p.target in _ENTITY_TARGETS:
                entity_reached = True
            # Refresh the category list each pass, so a later (classify) pass sees the
            # categories an earlier (discover) pass just created.
            context["entity_classes"] = self._class_list(
                kb,
                without_votes_of=node.id if entity_reached and owed_votes else None,
                without_links_of=node.id if entity_reached and owed_links else None)
            if p.target == "doc_kind":
                # Refreshed per pass like entity_classes: a recrawl batch's earlier
                # memories should influence the labels offered to later ones.
                context["doc_kinds"] = self._kind_list(kb)
            pass_client = self._clients_by_pass.get(p.name, self._client)
            pass_context = context
            if p.max_content_chars:
                pass_context = {**context,
                                "content": excerpt(node.content, p.max_content_chars)}
            checked = p.schema is not None
            parsed = None
            try:
                # The call and the check of its reply, together: a bad reply is stamped
                # with the pass and the route and counted on the route's streak. A pass
                # with no shape is not checked, so its clean reply says nothing about the
                # route (kb_core.reply.watch).
                with watch(pass_client, p.name, checked=checked):
                    reply = pass_client.complete(
                        p.system, render_template(p.user, pass_context),
                        schema=p.schema).strip()
                    if checked:
                        parsed = parse_reply(reply, p.schema,
                                             reads=TARGET_READS.get(p.target))
            except MalformedReply as exc:
                # This pass writes nothing. What valid earlier passes built is kept, the
                # reply is recorded once here (whichever worker called), and the error
                # goes on to the caller, which decides about the note.
                ident = client_identity(pass_client)
                if ident:
                    used.add(ident)
                # `not_reached`: the passes after this one, which this run never asked.
                # The worker makes the ones with a re-analysis cursor due again when it
                # ends the note on its last try.
                exc.report = {"passes": list(executed),
                              "not_reached": [q.name for q in effective[i + 1:]]}
                if used:
                    exc.report["providers"] = sorted(used)
                kb.record_bad_reply(exc, subject=str(node.id), node_id=node.id)
                if patch:
                    kb.update(node.id, NodePatch(**patch))
                raise
            executed.append(p.name)
            ident = client_identity(pass_client)
            if ident:
                used.add(ident)
            context[p.name] = reply                       # available to later passes
            if checked:
                if p.target in ("entity_classes", "entities") and owed_votes:
                    if owed_links and not has_linker:
                        kb.refresh_entity_contribution(
                            node.id, classes=True, instances=regen_instances)
                        owed_votes = owed_links = False
                    else:
                        kb.clear_class_votes(node.id)
                        owed_votes = False
                elif p.target == "classify" and owed_links:
                    if owed_votes and not has_stager:
                        kb.refresh_entity_contribution(
                            node.id, classes=True, instances=regen_instances)
                        owed_votes = owed_links = False
                    else:
                        kb.clear_class_links(node.id)
                        owed_links = False
                if p.target == "entities" and not regen_classes and not instances_refreshed:
                    # Nothing of the classes is regenerated: the instance half of the
                    # refresh (a no-op today), once, with the valid extraction reply.
                    kb.refresh_entity_contribution(node.id, classes=False, instances=True)
                    instances_refreshed = True
            if p.target == "summary":
                patch["summary"] = reply
            elif p.target == "tags":
                # A checked reply is a JSON value: a list is the tags. The comma-separated
                # reading is for a pass with no shape only.
                if checked:
                    if isinstance(parsed, list):
                        patch["tags"] = parsed
                else:
                    patch["tags"] = [t.strip() for t in reply.split(",") if t.strip()]
            elif p.target == "doc_kind":
                kind = normalize_doc_kind(parsed.get("kind")
                                          if isinstance(parsed, dict) else None)
                # Idempotence: recrawl re-asks every cycle, so a repeat classification that
                # agrees with the memory's current kind must NOT count as a write -- no
                # updated_at churn, no spurious NOTIFY, staleness-gate semantics preserved.
                if kind is not None and kind != node.doc_kind:
                    patch["doc_kind"] = kind
            elif p.target == "entity_gate":
                eligible = self._gate(kb, node, parsed)
            elif p.target == "entities":
                self._stage_entities(kb, node, parsed)
            elif p.target == "entity_classes":
                self._upsert_classes(kb, node, parsed)
            elif p.target == "classify":
                self._classify(kb, node, parsed)
        if patch:
            kb.update(node.id, NodePatch(**patch))
        # An empty list is still meaningful: the requested passes existed but were skipped by
        # the gate. The enrichment worker must not stamp a dependency cursor for them.
        report: dict = {"passes": executed}
        if used:
            report["providers"] = sorted(used)
        return report

    @staticmethod
    def _gate(kb: "KnowledgeBase", node: Node, parsed) -> bool:
        """Triage gate: persist the model's verdict and return whether this memory may participate
        in the entity system this run (entity passes are skipped when it may not). Two verdicts:

          - NOISE — content with no extractable meaning (mashed characters, accidental input,
            empty filler). The memory is excluded AND any influence it already cast is retracted
            (set_entity_eligible). NOT a richness test: a brief but genuine note (a one-line to-do,
            a name, a single fact) is low-signal yet not noise, so it stays eligible.
          - STALE — content no longer chronologically relevant (a passed event, an overdue one-off,
            an outdated status). The memory is RETIRED (mark_dead): frozen, influence KEPT, never
            recrawled — until a human revives it.

        An explicit 'neither' verdict auto-recovers a memory from a prior NOISE flag (its content
        now reads as meaningful); a dead memory is NOT auto-revived — staleness is a deliberate
        retirement a human undoes. A pass with a shape never reaches this with a garbled
        verdict: `enrich` refuses a reply without both flags as booleans (MalformedReply) before
        it gets here. For a direct caller or a pass with no shape, a missing verdict (no flags)
        leaves the memory exactly as-is. Writes only on an actual transition, so re-analysis of
        a settled node is cheap.
        Never reached for a note an agent wrote (source `AGENT_SOURCE`): `enrich` skips the
        gate pass for one, so the verdicts written here land on notes of every other source
        only.
        Expects {"noise": bool, "stale": bool, "reason"?}."""
        if not isinstance(parsed, dict) or ("noise" not in parsed and "stale" not in parsed):
            return node.entity_eligible and node.dead_at is None   # no verdict -> leave as-is
        reason = parsed.get("reason")
        if parsed.get("noise") is True:
            if node.entity_eligible:                               # transition -> exclude + retract
                kb.set_entity_eligible(node.id, False, reason=reason)
            return False
        if parsed.get("stale") is True:
            if node.dead_at is None:                               # transition -> retire (freeze)
                kb.mark_dead(node.id, reason=reason)
            return False
        if not node.entity_eligible:                              # explicit 'ok' -> un-noise
            kb.set_entity_eligible(node.id, True)
        return node.dead_at is None        # a (still) dead node remains excluded; revive is manual

    def _class_list(self, kb: "KnowledgeBase", *, without_votes_of: "UUID | None" = None,
                    without_links_of: "UUID | None" = None) -> str:
        """The 'these are the categories we have' block injected as {entity_classes} — the top
        categories (capped by max_classes), strongest first. Active categories carry their
        description (grounding what belongs in each); the strongest not-yet-active candidates are
        listed name-only, so the model reuses an emerging name rather than minting a duplicate.
        `without_votes_of` / `without_links_of` leave out a note's own votes and links that
        the run has not yet cleared (KnowledgeBase.entity_classes_for_prompt)."""
        pairs = kb.entity_classes_for_prompt(limit=self._max_classes,
                                             without_votes_of=without_votes_of,
                                             without_links_of=without_links_of)
        if not pairs:
            return "(none yet)"
        return "\n".join(f"- {name} — {desc}" if desc else f"- {name}"
                         for name, desc in pairs)

    @staticmethod
    def _kind_list(kb: "KnowledgeBase") -> str:
        """The 'kinds already in use' block injected as {doc_kinds} — support-ranked so
        the model reuses an emerging label instead of minting a near-duplicate."""
        kinds = kb.doc_kinds_for_prompt()
        if not kinds:
            return "(none yet)"
        return "\n".join(f"- {k}" for k in kinds)

    @staticmethod
    def _upsert_classes(kb: "KnowledgeBase", node: Node, parsed) -> None:
        """Discover pass: for each concept the memory implies, ensure an (initially INACTIVE)
        class placeholder and stage one per-memory vote toward activation. A class is only
        flipped active once it recurs across enough distinct memories — until then it isn't
        offered as a concept, so a one-off/hallucinated name never sticks. Names that fail
        `is_valid_class_name` (placeholder/meta artifacts like NEW_CATEGORY_NAME, which a
        weak model emits *consistently* and would otherwise clear the recurrence gate) are
        dropped here, before they ever cast a vote. A well-formed name is then folded onto an
        existing class when it's a spelling variant (`resolve_class_name`), so a
        typo votes for the real category instead of minting a fragment. Idempotent (the model
        is told the active list so it reuses names instead of duplicating). Caps at
        MAX_DISCOVER_CANDIDATES to enforce the high-signal, 3-4 max policy (schema enforces for
        structured-output engines; this is the defense-in-depth code-level cap for
        non-enforcing engines).
        Expects {"classes": [{"name", "status": "new"|"existing", "kind"?}, …]}."""
        if not isinstance(parsed, dict):
            return
        for item in parsed.get("classes", [])[:MAX_DISCOVER_CANDIDATES]:
            if isinstance(item, dict):
                name, desc, kind = item.get("name"), item.get("description"), item.get("kind")
            else:
                name, desc, kind = item, None, None
            if name and is_valid_class_name(name):
                name = kb.resolve_class_name(name)
                kb.upsert_entity_class(name, active=False, description=desc, kind=kind)
                kb.stage_entity_candidate(node.id, ENTITY_CLASS, name)        # one vote

    @staticmethod
    def _classify(kb: "KnowledgeBase", node: Node, parsed) -> None:
        """Classify pass: group the memory under each active concept it was assigned to, via
        a belongs_to edge. Inactive (not-yet-recurring) classes are skipped — their voters get
        belongs_to backfilled when the class activates. Expects {"classes": ["name", …]}."""
        if not isinstance(parsed, dict):
            return
        for name in parsed.get("classes", []):
            cls = kb.get_entity_class(name) if isinstance(name, str) else None
            if cls is not None and cls.active:
                kb.link_entity(node.id, cls.node.id, BELONGS_TO)

    @staticmethod
    def _stage_entities(kb: "KnowledgeBase", node: Node, parsed) -> None:
        """Extract/maintain pass: stage each named thing under the type(s) the model names (open
        vocabulary — a coined type need not already be active), then reconcile — prune the memory's
        instance votes the extraction did NOT return. Upserts are idempotent, so an unchanged vote
        keeps its promoted state and mentions (no churn); only the delta (added / re-typed / dropped)
        mutates. Expects {"entities": [{"types": [...], "name", "confidence", "occurred_at"?,
        "role"?}, …]} (legacy single "category"/"type" accepted). `occurred_at` and
        `role` are tolerant, best-effort fields — parsed leniently and dropped to None
        on anything malformed, never rejecting the whole anchor."""
        if not isinstance(parsed, dict):
            return
        kept: "set[tuple[str, str]]" = set()
        for item in parsed.get("entities", []):
            name = item.get("name")
            confidence = item.get("confidence")
            types = item.get("types")
            if types is None:
                single = item.get("category") or item.get("type")
                types = [single] if single else []
            if not isinstance(types, list):
                types = []
            occurred_at = _parse_occurred_at(item.get("occurred_at"))
            role = item.get("role")
            if role not in ROLES:
                role = None
            if not (name and is_valid_instance_name(name)):
                continue
            # Open vocabulary: keep any well-formed type the model names. is_valid_class_name still
            # drops artifacts (SCREAMING_SNAKE, "n/a", slashes/underscores, hyphen-glued run-on
            # sentences, repetition spirals), but a real category no longer has to already be
            # active to survive. A well-formed name is then folded onto an existing class when
            # it's a spelling variant (resolve_class_name).
            fit = [kb.resolve_class_name(t) for t in types
                   if isinstance(t, str) and is_valid_class_name(t)]
            targets = fit if fit else [UNTYPED_CATEGORY]
            for t in targets:
                kb.stage_entity_candidate(node.id, t, name, confidence=confidence,
                                          occurred_at=occurred_at, role=role)
                kept.add((normalize_entity_name(t), normalize_entity_name(name)))
            # Each coined type also votes for itself as a class (the same two calls the discover
            # pass makes), so it accumulates recurrence and can activate via reconcile_classes —
            # otherwise it would create an instance link but stay a permanently-inactive category.
            for t in fit:
                kb.upsert_entity_class(t, active=False)
                kb.stage_entity_candidate(node.id, ENTITY_CLASS, t)
        kb.prune_memory_instances(node.id, kept)


def _parse_occurred_at(value) -> datetime | None:
    """Tolerant ISO date/datetime parse of the model's occurred_at; None on anything odd."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
