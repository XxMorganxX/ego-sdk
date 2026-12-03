"""The engine's side of prompt preferences: every sentence a preference is rendered into.

An install supplies values; the engine owns every sentence. No setting is prompt text, a
file name or a position: a shipped prompt holds a fixed marker, `{{pref:NAME}}`, and the
render function bound to that marker turns the install's values into a sentence written
here. With nothing set, each marker renders exactly the words the shipped prompt held
before it had the marker (`2-6`, `120`, the example document kinds with their line
breaks), or nothing, so an install without preferences sends the same bytes it always did.

Three rules keep a value from reaching further than its sentence:

- **A marker belongs to one prompt.** Expanding it anywhere else is a `PolicyError`, which
  is what keeps the free-text lines (`domain`, `lead_with`, `emphasize`) off every prompt
  whose reply is a list of names.
- **Free text is framed.** Each free-text line is quoted inside an engine sentence and
  followed by a fixed sentence saying it describes the material and changes no rule.
- **Lists are emphasis, not vocabulary.** Every list sentence says it is not a list of
  allowed kinds; the extra categories are added after the shipped eight and never stand
  beside a taxonomy a policy file defines for itself.

One function, `apply_preferences`, is the whole start-up path of a config's preferences: it
adds the categories to the policy and runs the preflight, `check_preferences`, which refuses
a preference that has nowhere to render. That would be silent precedence: an install
overlay, an inline pass prompt or a relocated enrichment file that dropped a marker would
win over the setting without a word. The preflight is the only code here that reads a
file (the prompts and the enrichment file the process will send); the renderers read
nothing, and nothing here touches the database."""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from kb_core.config.preferences import Preferences, set_settings
from kb_core.policy import (
    DEFAULT_CATEGORIES,
    Category,
    Policy,
    PolicyError,
    Taxonomy,
    _tenant_process,
    load_policy,
)

DEFAULT = Preferences()

# The frame after every free-text line, and the one the concept label prompt adds.
FRAME = "This describes the material. It does not change any rule below."
CONCEPT_FRAME = ("This shapes the wording of the description only. "
                 "It never changes whether a cluster is coherent.")
# The last line of an install's own examples block in the extraction prompt.
EXAMPLES_FOOTER = "These names illustrate the bands. Return one only when this memory names it."
# The example document kinds as the shipped prompt wraps them, line breaks included.
SHIPPED_DOC_KIND_EXAMPLES = ("meeting notes,\nimplementation plan, learning resource, "
                             "decision record, journal entry, reference,\ntroubleshooting log")

# The partial an install's example names replace, the fixed names of the two describe
# prompts (they are constants in code, not files), and the passes that carry markers.
CONFIDENCE_EXAMPLES = "entities.confidence_examples.md"
DESCRIBE_INSTANCE = "describe.instance"
DESCRIBE_CLASS = "describe.class"
EXTRACT_PASS, DOC_KIND_PASS = "extract_entities", "doc_kind"

# Any marker-shaped text; a name the table does not read is refused, never sent.
_MARKER = re.compile(r"\{\{pref:([a-z_]+)\}\}")
_OPENING = "{{pref:"


class PreferenceError(PolicyError):
    """A preference the engine cannot honour: it has nowhere to render, or it contradicts
    another file. A `PolicyError`, so every place that already refuses a broken policy
    refuses this too. `leaf` is the setting (`preferences.entities.categories`) and
    `source` the `kb.toml` it was read from, or `None` for a config built in code."""

    def __init__(self, leaf: str, message: str, *, source: str | None = None) -> None:
        self.leaf = leaf
        self.source = source
        super().__init__(f"{leaf} (set in {source or 'code'}): {message}")


@dataclass(frozen=True)
class Marker:
    """One `{{pref:NAME}}` marker: the one prompt it may appear in, the settings it
    renders, and the function that writes its text (the shipped words when none is set)."""

    name: str
    prompt: str
    settings: tuple[str, ...]
    render: Callable[[Preferences], str]


def is_default(preferences: Preferences | None) -> bool:
    """True when nothing is set; `None` stands for nothing set."""
    return preferences is None or preferences == DEFAULT


# ---- the sentences ----------------------------------------------------------------------

def _listed(phrases: tuple[str, ...]) -> str:
    return ", ".join(phrases)


def _domain(preferences: Preferences) -> str | None:
    if preferences.domain is None:
        return None
    return f'The owner describes this knowledge base as "{preferences.domain}". {FRAME}'


def _entity_emphasis(preferences: Preferences) -> str:
    phrases = preferences.entities.prioritize
    if not phrases:
        return ""
    return (f"In this knowledge base these kinds of thing matter most: {_listed(phrases)}. "
            "Give them priority when you choose which anchors to extract. This is emphasis, "
            "not a list of allowed kinds: still extract every other anchor that meets the "
            "rules here.")


def _entity_low_band(preferences: Preferences) -> str:
    phrases = preferences.entities.deprioritize
    if not phrases:
        return ""
    return (f"In this knowledge base, names of these kinds also score 0.3: {_listed(phrases)}. "
            "This changes the score only: a name you would otherwise return is still "
            "returned, scored 0.3. This is not a list of allowed kinds, and nothing is left "
            "out because of it.")


def _meaning_tiebreak(preferences: Preferences) -> str:
    phrases = preferences.entities.prioritize
    if not phrases:
        return ""
    return ("Tie-break: in this knowledge base these kinds of thing matter most: "
            f"{_listed(phrases)}. When a candidate of one of these kinds is a close call under "
            "the rules above, answer keep=true. This never overrides a DROP rule above, and "
            "it is not a list of allowed kinds.")


def _concept_name_words(preferences: Preferences) -> str:
    return f"2-{preferences.concepts.name_max_words}"


def _concept_description_length(preferences: Preferences) -> str:
    n = preferences.concepts.description_sentences
    return "1 sentence" if n == 1 else f"1-{n} sentences"


def _concept_description_focus(preferences: Preferences) -> str:
    """Inside the description rule of the concept label prompt, after its own words, so it
    opens with a space; then the frame that keeps coherence out of the owner's reach."""
    domain = _domain(preferences)
    parts = [domain] if domain else []
    if preferences.concepts.emphasize is not None:
        parts.append(f'The owner asks the description to stress '
                     f'"{preferences.concepts.emphasize}". {FRAME}')
    if not parts:
        return ""
    return " " + " ".join([*parts, CONCEPT_FRAME])


def _doc_kind_examples(preferences: Preferences) -> str:
    kinds = preferences.documents.kinds
    return _listed(kinds) if kinds else SHIPPED_DOC_KIND_EXAMPLES


def _describe_length(preferences: Preferences) -> str:
    return str(preferences.descriptions.max_chars)


def _describe_focus(preferences: Preferences) -> str:
    """Before the instance describe instruction, so it ends with the space that separates
    it from the shipped text."""
    domain = _domain(preferences)
    parts = [domain] if domain else []
    if preferences.descriptions.lead_with is not None:
        parts.append(f'The owner asks each description to say first '
                     f'"{preferences.descriptions.lead_with}". {FRAME}')
    if not parts:
        return ""
    return " ".join(parts) + " "


MARKERS: Mapping[str, Marker] = MappingProxyType({m.name: m for m in (
    Marker("entity_emphasis", "entities.system.md", ("entities.prioritize",),
           _entity_emphasis),
    Marker("entity_low_band", "entities.system.md", ("entities.deprioritize",),
           _entity_low_band),
    Marker("meaning_tiebreak", "meaning_judge.system.md", ("entities.prioritize",),
           _meaning_tiebreak),
    Marker("concept_name_words", "concept_judge.system.md", ("concepts.name_max_words",),
           _concept_name_words),
    Marker("concept_description_length", "concept_judge.system.md",
           ("concepts.description_sentences",), _concept_description_length),
    Marker("concept_description_focus", "concept_judge.system.md",
           ("domain", "concepts.emphasize"), _concept_description_focus),
    Marker("doc_kind_examples", "doc_kind.system.md", ("documents.kinds",),
           _doc_kind_examples),
    Marker("describe_length", DESCRIBE_INSTANCE, ("descriptions.max_chars",),
           _describe_length),
    Marker("describe_focus", DESCRIBE_INSTANCE, ("domain", "descriptions.lead_with"),
           _describe_focus),
)})


# ---- expansion --------------------------------------------------------------------------

def expand_markers(text: str, preferences: Preferences | None, *,
                   prompt: str) -> tuple[str, frozenset[str]]:
    """Replace every `{{pref:NAME}}` in `text`, the system prompt named `prompt`, in one
    pass, and return the text with the names it expanded.

    One pass, so a rendered value is never read again as a marker (no value can hold a
    brace anyway). A name the table does not know, a marker that belongs to another prompt,
    or marker-shaped text the pattern cannot read is a `PolicyError`: an unexpanded marker
    would reach the model as it stands."""
    preferences = DEFAULT if preferences is None else preferences
    expanded: set[str] = set()

    def one(match: re.Match[str]) -> str:
        name = match.group(1)
        marker = MARKERS.get(name)
        if marker is None:
            raise PolicyError(
                f"prompt {prompt!r} holds an unknown preference marker {{{{pref:{name}}}}}")
        if marker.prompt != prompt:
            raise PolicyError(
                f"prompt {prompt!r} holds the preference marker {{{{pref:{name}}}}}, which "
                f"belongs to {marker.prompt!r} only")
        expanded.add(name)
        return marker.render(preferences)

    result = _MARKER.sub(one, text)
    if _OPENING in _MARKER.sub("", text):
        raise PolicyError(f"prompt {prompt!r} holds a {{{{pref:...}}}} marker whose name is "
                          "not lower-case letters and underscores")
    return result, frozenset(expanded)


def refuse_markers(text: str, where: str) -> None:
    """Refuse a marker in text that is never expanded: a user template, a partial, an
    inline prompt or a system prompt under another file name."""
    if _OPENING in text:
        raise PolicyError(f"{where} holds a {{{{pref:...}}}} marker; a preference is rendered "
                          "only in a *.system.md prompt")


def render_examples_block(preferences: Preferences) -> str | None:
    """The examples under the extraction prompt's confidence bands, or `None` when the
    install sets none and the shipped partial stays. The block is whole: one line per band
    and a fixed last line that says the names are illustrations, not things to return."""
    examples = preferences.entities.examples
    if not examples.durable:
        return None

    def band(score: str, names: tuple[str, ...]) -> str:
        return f"{score}  " + ", ".join(f"`{n}`" for n in names)

    return "\n".join((band("0.9", examples.durable), band("0.6", examples.local),
                      band("0.3", examples.not_durable), "", EXAMPLES_FOOTER))


# ---- the policy -------------------------------------------------------------------------

def effective_policy(policy: Policy, preferences: Preferences | None, *,
                     source: str | None = None) -> Policy:
    """`policy` with the install's extra categories added after the shipped eight.

    The same object when no category is set. Categories are only ever added to the
    shipped taxonomy: beside a taxonomy the policy defines for itself (other categories,
    none, or kind seeds) one of the two would silently win, so that is refused and the
    owner sets categories in one place."""
    categories = () if preferences is None else preferences.entities.categories
    if not categories:
        return policy
    if policy.taxonomy.categories != DEFAULT_CATEGORIES or policy.taxonomy.kind_seeds:
        raise PreferenceError(
            "preferences.entities.categories",
            f"the policy ({policy.source_path or 'passed in code'}) sets its own taxonomy; "
            "extra categories are added only to the shipped eight, so set categories in one "
            "place",
            source=source)
    extras = tuple(Category(c.name, c.kind, c.description) for c in categories)
    return replace(policy, taxonomy=Taxonomy(DEFAULT_CATEGORIES + extras,
                                             policy.taxonomy.kind_seeds))


def start_up_line(preferences: Preferences | None, source: str | None) -> str | None:
    """The one line a process prints about its preferences, or `None` when none is set."""
    names = () if preferences is None else set_settings(preferences)
    if not names:
        return None
    noun = "preference" if len(names) == 1 else "preferences"
    return f"{len(names)} {noun} set in {source or 'code'}: {', '.join(names)}"


# ---- the preflight ----------------------------------------------------------------------

# Where each setting renders, as the sites a load records ("pref:<marker>",
# "include:<file>", "taxonomy"). A site in a prompt the engine reads by name is checked in
# that prompt; a site in a pass is checked in the system prompt of every pass of that name,
# in both phases. `descriptions.*` has no entry: it renders in the describe constant, which
# is code and always holds its markers.
_PASS_SITES: Mapping[str, tuple[tuple[str, str], ...]] = MappingProxyType({
    "entities.categories": ((EXTRACT_PASS, "taxonomy"),),
    "entities.prioritize": ((EXTRACT_PASS, "pref:entity_emphasis"),),
    "entities.deprioritize": ((EXTRACT_PASS, "pref:entity_low_band"),),
    "entities.examples": ((EXTRACT_PASS, f"include:{CONFIDENCE_EXAMPLES}"),),
    "documents.kinds": ((DOC_KIND_PASS, "pref:doc_kind_examples"),),
})
_PROMPT_SITES: Mapping[str, tuple[tuple[str, str], ...]] = MappingProxyType({
    "domain": (("concept_judge.system.md", "pref:concept_description_focus"),),
    "entities.prioritize": (("meaning_judge.system.md", "pref:meaning_tiebreak"),),
    "concepts.name_max_words": (("concept_judge.system.md", "pref:concept_name_words"),),
    "concepts.description_sentences": (("concept_judge.system.md",
                                        "pref:concept_description_length"),),
    "concepts.emphasize": (("concept_judge.system.md", "pref:concept_description_focus"),),
})


# What an enrichment file that parses but is not the shape `load_passes` reads raises, besides
# an unreadable file: a missing key, a `[pass]` table where an array of tables belongs (its
# keys are iterated as strings), a number where a prompt string belongs.
_UNREADABLE_PASSES = (OSError, ValueError, KeyError, TypeError, AttributeError)


def _site_text(site: str) -> str:
    """A recorded site as the text a prompt holds for it."""
    kind, _, name = site.partition(":")
    if kind == "pref":
        return f"{{{{pref:{name}}}}}"
    if kind == "include":
        return f"{{{{include:{name}}}}}"
    return "{{taxonomy}}"


def check_preferences(env: Mapping[str, str], policy: Policy, preferences: Preferences, *,
                      source: str | None = None, prompts_dir: Path | None = None,
                      llm_passes: bool = True) -> None:
    """Refuse a set preference that has nowhere to render.

    `llm_passes` is the config's `[enrichment] llm_passes`. False, the install sends no
    prompt at all, so the first set preference is refused as having nowhere to render,
    and no enrichment or prompt file is read to find that out.

    Every site of every set setting must have been expanded in the prompts this install
    sends: the prompts the `KnowledgeBase` reads by name, resolved from `prompts_dir` (the
    directory beside the enrichment file when not given) through `policy`'s overlay, and
    the system prompts of the passes `load_passes(env, policy, preferences)` builds. Losing
    one site of two is refused as well: half a preference is a silent precedence too. An
    install's own example names also may not stand beside an overlay copy of the partial
    they replace, which would leave two sets of examples to choose between.

    The first failure raises `PreferenceError` naming the setting and the file that lacks
    its site. A `PolicyError` raised while a prompt resolves is raised as it is; an
    enrichment file or a prompt file that does not load (unreadable, not UTF-8, not the
    shape the passes are read in) is a `PreferenceError` on `preferences`. Reads only
    the files that a setting which is set needs; with nothing set it reads nothing."""
    from kb_core.defaults import locate
    from kb_core.ingest.llm import load_passes
    from kb_core.prompts import PromptResolver, prompts_base_dir

    resolver = PromptResolver(policy, prompts_dir or prompts_base_dir(env), preferences)
    passes = None

    def refuse(setting: str, message: str) -> PreferenceError:
        return PreferenceError(f"preferences.{setting}", message, source=source)

    if not llm_passes:
        for setting in set_settings(preferences):
            raise refuse(setting, "has nowhere to render: [enrichment] llm_passes = false "
                                  "sends no prompt")
        return
    for setting in set_settings(preferences):
        for pass_name, site in _PASS_SITES.get(setting, ()):
            if passes is None:
                try:
                    passes = load_passes(env, policy, preferences)
                except PolicyError:
                    raise
                except _UNREADABLE_PASSES as exc:
                    raise PreferenceError(
                        "preferences", "the enrichment passes do not load "
                        f"({type(exc).__name__}: {exc})", source=source) from exc
            named = [p for p in passes if p.name == pass_name]
            if not named:
                file = locate("enrichment.toml", env, "KB_ENRICHMENT_CONFIG")
                where = file if Path(file).is_file() else f"{file} (no such file)"
                raise refuse(setting, f"has nowhere to render: {where} defines no "
                                      f"{pass_name} pass")
            for found in named:
                if site not in found.sites:
                    # The examples replace their include only in the extraction prompt's
                    # own text; one written in another file or in a partial is no place.
                    where = (f" in {MARKERS['entity_emphasis'].prompt} itself, the one "
                             "place the install's examples replace it"
                             if site == f"include:{CONFIDENCE_EXAMPLES}" else "")
                    raise refuse(setting, f"has nowhere to render: {found.origin} (the "
                                          f"system prompt of the {pass_name} pass) has no "
                                          f"{_site_text(site)}{where}")
        for prompt, site in _PROMPT_SITES.get(setting, ()):
            try:
                sites = resolver.sites(prompt)
            except PolicyError:
                raise
            except (OSError, ValueError) as exc:
                # Unreadable or not UTF-8 (a UnicodeDecodeError is a ValueError).
                raise PreferenceError(
                    "preferences", f"prompt {prompt} does not load "
                    f"({type(exc).__name__}: {exc})", source=source) from exc
            if site not in sites:
                raise refuse(setting, f"has nowhere to render: {resolver.path_for(prompt)} "
                                      f"has no {_site_text(site)}")
        if setting == "entities.examples" and policy.prompts.overlay_dir:
            overlaid = Path(policy.prompts.overlay_dir) / CONFIDENCE_EXAMPLES
            if overlaid.is_file():
                raise refuse(setting, f"the overlay file {overlaid} already replaces the "
                                      "confidence examples; set them in one place")


def apply_preferences(env: Mapping[str, str], preferences: Preferences, *,
                      policy: Policy | None = None, source: str | None = None,
                      prompts_dir: Path | None = None, llm_passes: bool = True) -> Policy:
    """The whole start-up path of a config's preferences; returns the policy to run with.

    Loads the policy from `env` when none is given, adds the install's categories to it
    (`effective_policy`) and runs the preflight (`check_preferences`, which is handed
    `llm_passes`, the config's `[enrichment] llm_passes`). A tenant process
    skips the preflight: it never reads the owner's `kb.toml`, so the prompts it would
    check are the tenant's; the categories are still added. `Engine.kb` and
    `tenancy.open_owner_engine` (the owner's engine in a shared process, checked before
    its pool opens) call this, and so do `kb config check`, `kb serve` and the one-shot
    sync through `kb_core.config.cli.check_preferences_loaded`; nothing else does."""
    if policy is None:
        policy = load_policy(env)
    policy = effective_policy(policy, preferences, source=source)
    if _tenant_process(env) is None:
        check_preferences(env, policy, preferences, source=source, prompts_dir=prompts_dir,
                          llm_passes=llm_passes)
    return policy


# ---- what the config commands print -----------------------------------------------------

@dataclass(frozen=True)
class EffectivePrompt:
    """One system prompt as this install sends it: its text with every marker expanded,
    the reply schema the call passes with it (`None` for none), and where the text came
    from, a file path or `"code"` for a prompt the engine keeps as a constant."""

    name: str
    system: str
    schema: dict | None
    origin: str


def effective_prompts(env: Mapping[str, str], policy: Policy, preferences: Preferences | None,
                      *, prompts_dir: Path | None = None) -> dict[str, EffectivePrompt]:
    """Every system prompt this install sends, by name, resolved exactly as the engine
    resolves it: the same `load_passes` call the daemons make, the same resolver the
    `KnowledgeBase` reads by name, and the same describe constant.

    In order: each enrichment pass under its own name (a re-analysis pass that sends the
    same text with the same schema as the first-time pass of its name is that pass; one
    that differs is listed as `<name>@recrawl`), then the meaning judge, the concept label
    and the lobe label prompts, then the prompts kept in code (`describe.instance`,
    `describe.class`, `merge_judge`, `concept_curation`).

    `policy` is the one the engine would run with, categories already added. A prompt that
    does not resolve raises `PolicyError`; so does an enrichment file that does not load,
    so a command can report either in one line."""
    # Imported here: the modules that send these prompts import this one, and the schemas
    # live beside the code that sends each prompt.
    from kb_core.concept_curation import CURATION_SCHEMA, build_curation_prompt
    from kb_core.concept_judge import CONCEPT_SCHEMA
    from kb_core.concept_judge import SYSTEM_FILE as CONCEPT_FILE
    from kb_core.describe import DESCRIBE_SCHEMA, build_describe_prompt, instance_system
    from kb_core.entities import ENTITY_CLASS
    from kb_core.ingest.llm import load_passes
    from kb_core.lobes import LOBE_SCHEMA, LOBE_SYSTEM_FILE
    from kb_core.meaning_judge import MEANING_SCHEMA
    from kb_core.meaning_judge import SYSTEM_FILE as MEANING_FILE
    from kb_core.merge_judge import JUDGE_SCHEMA, build_judge_prompt
    from kb_core.prompts import PromptResolver, prompts_base_dir

    try:
        passes = load_passes(env, policy, preferences)
    except PolicyError:
        raise
    except _UNREADABLE_PASSES as exc:
        raise PolicyError(
            f"the enrichment passes do not load ({type(exc).__name__}: {exc})") from exc

    prompts: dict[str, EffectivePrompt] = {}
    # The first first-time pass of each name, which a re-analysis pass is compared with.
    first = {p.name: p for p in reversed(passes) if p.phase != "recrawl"}
    for found in passes:
        name = found.name
        if found.phase == "recrawl" and name in first:
            same = first[name]
            if (same.system, same.schema) == (found.system, found.schema):
                continue
            name = f"{name}@recrawl"
        prompts.setdefault(name, EffectivePrompt(name, found.system, found.schema,
                                                 found.origin))

    resolver = PromptResolver(policy, prompts_dir or prompts_base_dir(env), preferences)
    for name, file, schema in (("meaning_judge", MEANING_FILE, MEANING_SCHEMA),
                               ("concept_judge", CONCEPT_FILE, CONCEPT_SCHEMA),
                               ("lobe_label", LOBE_SYSTEM_FILE, LOBE_SCHEMA)):
        try:
            system = resolver.load(file)
        except PolicyError:
            raise
        except (OSError, ValueError) as exc:
            raise PolicyError(
                f"prompt {file} does not load ({type(exc).__name__}: {exc})") from exc
        prompts[name] = EffectivePrompt(name, system, schema, str(resolver.path_for(file)))

    # The constants as their callers send them. The builders take an entity, a roster or
    # an instruction for the user half only; the system half does not depend on them.
    view: dict = {"name": "", "aliases": [], "mentions": []}
    for name, system, schema in (
            (DESCRIBE_INSTANCE, instance_system(preferences), DESCRIBE_SCHEMA),
            (DESCRIBE_CLASS, build_describe_prompt(view, ENTITY_CLASS)[0], DESCRIBE_SCHEMA),
            ("merge_judge", build_judge_prompt(view, view)[0], JUDGE_SCHEMA),
            ("concept_curation", build_curation_prompt("", {})[0], CURATION_SCHEMA)):
        prompts[name] = EffectivePrompt(name, system, schema, "code")
    return prompts


# Words that name what the fixed 0.3 band of the extraction prompt already scores low.
_LOW_BAND_WORDS = frozenset(("function", "method", "variable", "parameter", "class",
                             "constant", "table", "column", "config", "key", "file", "flag",
                             "symbol"))


def _low_band_word(word: str) -> bool:
    """One of those words, or its plural (`keys`, `classes`)."""
    return (word in _LOW_BAND_WORDS
            or (word.endswith("es") and word[:-2] in _LOW_BAND_WORDS)
            or (word.endswith("s") and word[:-1] in _LOW_BAND_WORDS))


def preference_notices(preferences: Preferences) -> tuple[str, ...]:
    """Notes about preferences that are valid but may not do what their owner expects.

    One per added category of kind `event`: an event's instance is promoted on its first
    mention, as the shipped event category's are, where every other kind waits for the
    name to recur. One per `prioritize` phrase that uses a word naming code symbols,
    tables, config keys, files or flags: the extraction prompt scores those 0.3 whatever
    is prioritized, so emphasis cannot lift them. That note is conditional, because the
    same words are ordinary ones in many domains (key accounts, class schedules) and the
    phrase may mean exactly that. The notes read nothing and refuse nothing."""
    notes = [f"preferences.entities.categories: the category '{c.name}' has kind event, so "
             "one mention is enough to promote one of its instances, as for the shipped "
             "event category"
             for c in preferences.entities.categories if c.kind == "event"]
    for n, phrase in enumerate(preferences.entities.prioritize):
        if any(_low_band_word(word) for word in phrase.lower().split()):
            notes.append(f"preferences.entities.prioritize.{n}: if this phrase names "
                         "source-code symbols, database tables or columns, config keys, file "
                         "names or flags, it will have no effect: the fixed 0.3 band already "
                         "covers them")
    return tuple(notes)
