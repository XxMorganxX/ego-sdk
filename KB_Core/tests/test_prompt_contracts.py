"""Every sentence the engine's parsers rely on survives every preference at its bound.

A preference is rendered at a fixed marker in the engine's own sentence, and the prompts
around the markers carry the contract the replies are parsed against: the JSON shape, the
confidence bands, the rule that a type label is never coined. These tests render every
prompt with every setting at its smallest and its largest value, with the longest lists
and lines, and check that the contract is still there, that a value reaches only the
prompts its marker belongs to, and that a prompt no setting reaches is sent unchanged.
Pure: no database, no model."""
import re

import pytest

from kb_core import concept_curation, describe, merge_judge
from kb_core.config.preferences import Preferences
from kb_core.describe import instance_system
from kb_core.ingest.llm import load_passes
from kb_core.policy import DEFAULT_CATEGORIES, Policy, Prompts
from kb_core.preferences import (
    CONCEPT_FRAME,
    EXAMPLES_FOOTER,
    FRAME,
    MARKERS,
    effective_policy,
    render_examples_block,
)
from kb_core.prompts import PromptResolver
from tests.prompt_fixtures import (
    CLEANED_VARIABLES,
    ROOT,
    at_bound,
    example_preferences,
    recorded,
    resolved_constants,
    write_overlay,
)

ENRICHMENT = ROOT / "enrichment.toml"
PROMPTS = ROOT / "prompts"
JUDGES = {"meaning_judge": "meaning_judge.system.md",
          "concept_judge": "concept_judge.system.md",
          "lobe_label": "lobe_label.system.md"}


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch, tmp_path):
    for name in CLEANED_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def _passes(preferences: Preferences | None, policy: Policy | None = None) -> list:
    policy = effective_policy(policy or Policy(), preferences)
    return load_passes({"KB_ENRICHMENT_CONFIG": str(ENRICHMENT)}, policy, preferences)


def rendered(preferences: Preferences) -> dict[str, str]:
    """The system prompts as sent, by name, for an install with these preferences."""
    texts = {p.name: p.system for p in _passes(preferences) if p.phase == "enrich"}
    resolver = PromptResolver(effective_policy(Policy(), preferences), PROMPTS, preferences)
    texts.update({key: resolver.load(name) for key, name in JUDGES.items()})
    constants = resolved_constants()
    texts["describe.instance"] = instance_system(preferences)
    for key in ("describe.class", "merge_judge", "concept_curation"):
        texts[f"constant:{key}"] = constants[key]
    return texts


def _render(name: str, preferences: Preferences) -> str:
    return MARKERS[name].render(preferences)


@pytest.mark.parametrize("low", [True, False], ids=["low", "high"])
def test_every_contract_sentence_survives_every_setting_at_its_bound(low):
    preferences = at_bound(low=low)
    texts = rendered(preferences)
    for name, text in texts.items():
        assert "{{" not in text, name

    extract = texts["extract_entities"]
    categories = [*DEFAULT_CATEGORIES, *preferences.entities.categories]
    for sentence in (
        "Reply ONLY with JSON matching the schema",
        "`confidence` (one of 0.9, 0.6, 0.3)",
        "  0.9  DURABLE REFERENT",
        "  0.6  REAL BUT LOCAL",
        "  0.3  NOT A DURABLE ANCHOR",
        "A 0.3 anchor is kept, not discarded",
        "Do NOT coin, modify, pluralize, or concatenate any other type label in this pass.",
        "leave `types` empty",
        "Fixed broad categories:",
        "not a list of allowed",
        "is still returned, scored 0.3",
        EXAMPLES_FOOTER,
        *(f"  {c.name} — {c.description}" for c in categories),
    ):
        assert sentence in extract, sentence
    assert len(categories) == 24
    for marker in ("entity_emphasis", "entity_low_band"):
        assert extract.count(_render(marker, preferences)) == 1, marker

    meaning = texts["meaning_judge"]
    for sentence in ('Answer strictly as JSON {"keep": bool, "reason": one short sentence}.',
                     "DROP (keep=false)", "answer keep=false.",
                     "This never overrides a DROP rule above"):
        assert sentence in meaning, sentence
    assert meaning.count(_render("meaning_tiebreak", preferences)) == 1

    concept = texts["concept_judge"]
    for sentence in ('Answer strictly as JSON {"coherent": bool, "name": str, "kind": str, '
                     '"description": str}.',
                     "coherent=false for a mixed bag with no single theme.",
                     "kind: project (something being built or worked toward) | topic",
                     CONCEPT_FRAME):
        assert sentence in concept, sentence
    assert concept.count(FRAME) == 2
    assert ("name: 2-3 concrete words" if low else "name: 2-6 concrete words") in concept
    assert ("description: 1 sentence on what ties" if low
            else "description: 1-4 sentences on what ties") in concept

    kind = texts["doc_kind"]
    for sentence in ('Reply ONLY with JSON matching the schema: {"kind": "..."}.',
                     "These are examples, not a fixed list", "reply with an empty string",
                     ", ".join(preferences.documents.kinds)):
        assert sentence in kind, sentence
    # Not `meeting notes`: the prompt's own rule further down quotes it and keeps it.
    assert "troubleshooting log" not in kind and "learning resource" not in kind

    instance = texts["describe.instance"]
    assert 'Answer strictly as JSON {"description": "..."}.' in instance
    assert instance.count(FRAME) == 2
    limit = int(re.search(r"at most (\d+) characters", instance).group(1))
    assert limit == (40 if low else 120) and limit <= 120


def test_the_prompts_no_setting_reaches_are_unchanged_at_the_bound():
    texts = rendered(at_bound(low=False))
    plain = recorded("prompt_texts.json")
    passes = {p["name"]: p for p in plain["passes"]["plain"] if p["phase"] == "enrich"}
    for name in ("entity_gate", "discover_classes", "classify_memory"):
        assert texts[name] == passes[name]["system"], name
    assert texts["lobe_label"] == plain["files"]["plain"]["lobe_label.system.md"]
    for key in ("describe.class", "merge_judge", "concept_curation"):
        assert texts[f"constant:{key}"] == plain["constants"][key], key
    # No preference reaches a user template, in either phase.
    sent = _passes(at_bound(low=False))
    assert [p.user for p in sent] == [p["user"] for p in plain["passes"]["plain"]]


def test_the_free_text_lines_reach_only_the_two_prose_prompts():
    preferences = at_bound(low=False)
    reaches = {"describe.instance": {"domain", "lead_with"},
               "concept_judge": {"domain", "emphasize"}}
    lines = {"domain": preferences.domain,
             "lead_with": preferences.descriptions.lead_with,
             "emphasize": preferences.concepts.emphasize}
    for name, text in rendered(preferences).items():
        for setting, value in lines.items():
            expected = setting in reaches.get(name, set())
            assert (value in text) is expected, (name, setting)


def test_markers_sit_only_where_the_table_says():
    raw = {p.name: p.read_text(encoding="utf-8") for p in PROMPTS.glob("*.md")}
    holding = {name for name, text in raw.items() if "{{pref:" in text}
    assert holding == {"entities.system.md", "meaning_judge.system.md",
                       "concept_judge.system.md", "doc_kind.system.md"}
    raw["describe.instance"] = describe._SYSTEM_INSTANCE
    for name, marker in MARKERS.items():
        token = "{{pref:" + name + "}}"
        assert raw[marker.prompt].count(token) == 1, name
        assert sum(text.count(token) for text in raw.values()) == 1, name
    for constant in (describe._SYSTEM_CLASS, merge_judge._SYSTEM, concept_curation._SYSTEM):
        assert "{{pref:" not in constant


def test_set_examples_replace_the_partial_and_unset_ones_do_not(tmp_path):
    preferences = example_preferences()
    extract = next(p for p in _passes(preferences) if p.name == "extract_entities")
    assert render_examples_block(preferences) in extract.system
    assert "Orchard Labs" not in extract.system

    overlay = write_overlay(tmp_path / "overlay")
    policy = Policy(prompts=Prompts(overlay_dir=str(overlay)))
    plain = next(p for p in _passes(Preferences(), policy) if p.name == "extract_entities")
    assert "Hillside Orchard" in plain.system

    resolver = PromptResolver(effective_policy(Policy(), preferences), PROMPTS, preferences)
    assert "include:entities.confidence_examples.md" in resolver.sites("entities.system.md")


def test_the_resolver_records_what_it_expanded(tmp_path):
    entities = frozenset({
        "include:entities.concept_examples.md", "include:entities.symbol_examples.md",
        "include:entities.confidence_examples.md", "taxonomy",
        "pref:entity_emphasis", "pref:entity_low_band"})
    resolver = PromptResolver(Policy(), PROMPTS)
    assert resolver.sites("entities.system.md") == entities
    assert resolver.sites("concept_judge.system.md") == frozenset({
        "pref:concept_name_words", "pref:concept_description_length",
        "pref:concept_description_focus"})

    overlay = write_overlay(tmp_path / "overlay")
    policy = Policy(prompts=Prompts(overlay_dir=str(overlay)))
    assert PromptResolver(policy, PROMPTS).sites("concept_judge.system.md") == frozenset()

    extract = next(p for p in _passes(None) if p.name == "extract_entities")
    assert extract.sites == entities
    assert extract.origin == str(PROMPTS / "entities.system.md")

    (overlay / "entities.system.md").write_text(
        (PROMPTS / "entities.system.md").read_text(encoding="utf-8"), encoding="utf-8")
    overlaid = next(p for p in _passes(None, policy) if p.name == "extract_entities")
    assert overlaid.origin == str(overlay / "entities.system.md")
    assert overlaid.sites == entities

    config = tmp_path / "enrichment.toml"
    config.write_text('[[pass]]\nname = "summary"\nsystem = "Summarize."\nuser = "{content}"\n',
                      encoding="utf-8")
    (inline,) = load_passes({"KB_ENRICHMENT_CONFIG": str(config)})
    assert inline.sites == frozenset()
    assert inline.origin == str(config)
