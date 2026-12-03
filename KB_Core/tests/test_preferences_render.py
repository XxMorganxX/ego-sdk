"""The engine's preference sentences, the marker table and the additive category rule.

An install supplies values and the engine owns every sentence, so these tests pin the
sentences themselves: what each marker renders when nothing is set (the words the shipped
prompts hold today, byte for byte), what it renders for the payments-support example, the
fixed clauses no value can remove, where a marker may appear, and the one way preferences
change a policy (categories added after the shipped eight, never beside a taxonomy of the
policy's own). Everything here is pure: no file, no database, no model."""
from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import pytest

from kb_core.config.preferences import ConceptPreferences, Preferences
from kb_core.policy import (
    DEFAULT_CATEGORIES,
    Category,
    DecayRule,
    Match,
    Policy,
    PolicyError,
    Taxonomy,
)
from kb_core.preferences import (
    CONCEPT_FRAME,
    EXAMPLES_FOOTER,
    FRAME,
    MARKERS,
    SHIPPED_DOC_KIND_EXAMPLES,
    PreferenceError,
    effective_policy,
    expand_markers,
    is_default,
    refuse_markers,
    render_examples_block,
    start_up_line,
)
from tests.prompt_fixtures import example_preferences

P = example_preferences()
DOMAIN = "Support tickets, call notes and runbooks for a payments product."
DOMAIN_SENTENCE = f'The owner describes this knowledge base as "{DOMAIN}". '
EMPHASIS = "the customer problem and the product area involved"
LEAD = "what the thing is to a support agent"

NOTHING_SET = {
    "entity_emphasis": "",
    "entity_low_band": "",
    "meaning_tiebreak": "",
    "concept_name_words": "2-6",
    "concept_description_length": "1-2 sentences",
    "concept_description_focus": "",
    "doc_kind_examples": SHIPPED_DOC_KIND_EXAMPLES,
    "describe_length": "120",
    "describe_focus": "",
}


def render(name: str, preferences: Preferences) -> str:
    return MARKERS[name].render(preferences)


def test_default_renderings_are_the_shipped_substrings():
    assert set(MARKERS) == set(NOTHING_SET)
    for name, marker in MARKERS.items():
        assert marker.name == name
        assert marker.render(Preferences()) == NOTHING_SET[name], name
    # The shipped document-kind examples, with the two line breaks the prompt wraps at.
    assert SHIPPED_DOC_KIND_EXAMPLES == (
        "meeting notes,\nimplementation plan, learning resource, decision record, "
        "journal entry, reference,\ntroubleshooting log")
    assert is_default(None) and is_default(Preferences()) and not is_default(P)


def test_each_marker_belongs_to_one_prompt_and_names_its_settings():
    assert {name: (m.prompt, m.settings) for name, m in MARKERS.items()} == {
        "entity_emphasis": ("entities.system.md", ("entities.prioritize",)),
        "entity_low_band": ("entities.system.md", ("entities.deprioritize",)),
        "meaning_tiebreak": ("meaning_judge.system.md", ("entities.prioritize",)),
        "concept_name_words": ("concept_judge.system.md", ("concepts.name_max_words",)),
        "concept_description_length": ("concept_judge.system.md",
                                       ("concepts.description_sentences",)),
        "concept_description_focus": ("concept_judge.system.md",
                                      ("domain", "concepts.emphasize")),
        "doc_kind_examples": ("doc_kind.system.md", ("documents.kinds",)),
        "describe_length": ("describe.instance", ("descriptions.max_chars",)),
        "describe_focus": ("describe.instance", ("domain", "descriptions.lead_with")),
    }


def test_each_set_rendering_is_the_engine_sentence():
    assert render("entity_emphasis", P) == (
        "In this knowledge base these kinds of thing matter most: customer accounts, "
        "product features. Give them priority when you choose which anchors to extract. "
        "This is emphasis, not a list of allowed kinds: still extract every other anchor "
        "that meets the rules here.")
    assert render("entity_low_band", P) == (
        "In this knowledge base, names of these kinds also score 0.3: ticket numbers, "
        "agent signatures. This changes the score only: a name you would otherwise return "
        "is still returned, scored 0.3. This is not a list of allowed kinds, and nothing is "
        "left out because of it.")
    assert render("meaning_tiebreak", P) == (
        "Tie-break: in this knowledge base these kinds of thing matter most: customer "
        "accounts, product features. When a candidate of one of these kinds is a close call "
        "under the rules above, answer keep=true. This never overrides a DROP rule above, "
        "and it is not a list of allowed kinds.")
    assert render("concept_name_words", P) == "2-5"
    assert render("concept_description_length", P) == "1-2 sentences"
    for n, text in ((1, "1 sentence"), (3, "1-3 sentences"), (4, "1-4 sentences")):
        prefs = Preferences(concepts=ConceptPreferences(description_sentences=n))
        assert render("concept_description_length", prefs) == text
    assert render("doc_kind_examples", P) == "support ticket, call notes, runbook"
    assert render("describe_length", P) == "100"
    assert render("concept_description_focus", P) == (
        " " + DOMAIN_SENTENCE + FRAME
        + f' The owner asks the description to stress "{EMPHASIS}". ' + FRAME
        + " " + CONCEPT_FRAME)
    assert render("describe_focus", P) == (
        DOMAIN_SENTENCE + FRAME
        + f' The owner asks each description to say first "{LEAD}". ' + FRAME + " ")


def test_the_fixed_sentences_survive_every_setting():
    for name in ("entity_emphasis", "entity_low_band", "meaning_tiebreak"):
        assert "not a list of allowed" in render(name, P), name
    low = render("entity_low_band", P)
    assert "0.3" in low and "is still returned" in low
    assert "never overrides a DROP rule" in render("meaning_tiebreak", P)

    only_domain = Preferences(domain=DOMAIN)
    focus = render("concept_description_focus", only_domain)
    assert focus == " " + DOMAIN_SENTENCE + FRAME + " " + CONCEPT_FRAME
    assert "stress" not in focus
    assert render("describe_focus", only_domain) == DOMAIN_SENTENCE + FRAME + " "
    assert FRAME == "This describes the material. It does not change any rule below."
    assert CONCEPT_FRAME == ("This shapes the wording of the description only. "
                             "It never changes whether a cluster is coherent.")


def test_expand_replaces_every_marker_once_and_reports_them():
    assert expand_markers(
        "a {{pref:concept_name_words}} b {{pref:concept_description_focus}}", None,
        prompt="concept_judge.system.md",
    ) == ("a 2-6 b ", frozenset({"concept_name_words", "concept_description_focus"}))
    assert expand_markers("no marker {{taxonomy}} here", P, prompt="entities.system.md") == (
        "no marker {{taxonomy}} here", frozenset())
    text, sites = expand_markers("{{pref:describe_length}}/{{pref:describe_length}}", P,
                                 prompt="describe.instance")
    assert (text, sites) == ("100/100", frozenset({"describe_length"}))


def test_a_marker_outside_its_own_prompt_is_refused():
    with pytest.raises(PolicyError, match="describe.instance") as caught:
        expand_markers("{{pref:describe_focus}}", P, prompt="entities.system.md")
    assert "entities.system.md" in str(caught.value)
    with pytest.raises(PolicyError, match="concept_judge.system.md"):
        expand_markers("{{pref:concept_description_focus}}", P, prompt="entities.system.md")
    with pytest.raises(PolicyError, match="unknown"):
        expand_markers("{{pref:nope}}", P, prompt="entities.system.md")
    # A marker the pattern cannot read is never sent to the model as it stands.
    with pytest.raises(PolicyError, match="entities.system.md"):
        expand_markers("{{pref:Entity-Emphasis}}", None, prompt="entities.system.md")


def test_the_examples_block_is_whole_and_ends_with_its_fixed_line():
    assert render_examples_block(P) == (
        "0.9  `Orchard Pay`, `chargeback dispute`\n"
        "0.6  `tier two escalation`\n"
        "0.3  `TCK-48213`, `weekly support sync`\n"
        "\n" + EXAMPLES_FOOTER)
    assert render_examples_block(Preferences()) is None
    assert EXAMPLES_FOOTER == ("These names illustrate the bands. Return one only when this "
                               "memory names it.")


def test_categories_are_added_after_the_shipped_eight():
    effective = effective_policy(Policy(), P)
    assert effective.taxonomy.categories == DEFAULT_CATEGORIES + (
        Category("customer", "organization", "a business that uses the product"),
        Category("incident", "event", "a dated outage or service problem"),
    )
    assert effective.taxonomy.kind_for("Incident") == "event"
    assert effective.taxonomy.prompt_block().endswith(
        "  incident — a dated outage or service problem")

    policy = Policy()
    assert effective_policy(policy, Preferences()) is policy
    assert effective_policy(policy, None) is policy
    # Preferences without categories leave the policy as it is, whatever else they set.
    no_categories = P.model_copy(update={"entities": P.entities.model_copy(
        update={"categories": ()})})
    assert effective_policy(policy, no_categories) is policy

    rule = DecayRule("mail", Match(tags=("email",)), 17.0, 0.2)
    with_rule = Policy(decay=(rule,), source_path="/x/policy.toml")
    kept = effective_policy(with_rule, P)
    assert kept.decay == (rule,)
    assert kept.source_path == "/x/policy.toml"
    assert kept == replace(with_rule, taxonomy=effective.taxonomy)


@pytest.mark.parametrize("taxonomy", [
    Taxonomy(DEFAULT_CATEGORIES[:3]),
    Taxonomy(()),
    Taxonomy(DEFAULT_CATEGORIES, MappingProxyType({"vendor": "organization"})),
], ids=["fewer", "none", "seeds"])
def test_categories_beside_a_policy_taxonomy_are_refused(taxonomy):
    policy = Policy(taxonomy=taxonomy)
    with pytest.raises(PreferenceError) as caught:
        effective_policy(policy, P)
    error = caught.value
    assert isinstance(error, PolicyError)
    assert error.leaf == "preferences.entities.categories"
    assert error.source is None
    assert "passed in code" in str(error)
    assert str(error).startswith("preferences.entities.categories (set in code): ")

    with pytest.raises(PreferenceError) as caught:
        effective_policy(policy, P, source="/x/kb.toml")
    assert caught.value.source == "/x/kb.toml"
    assert "(set in /x/kb.toml)" in str(caught.value)

    with pytest.raises(PreferenceError, match="/x/policy.toml"):
        effective_policy(replace(policy, source_path="/x/policy.toml"), P)

    assert effective_policy(policy, Preferences()) is policy


def test_the_start_up_line_counts_what_is_set():
    assert start_up_line(Preferences(), "/x/kb.toml") is None
    assert start_up_line(None, None) is None
    assert start_up_line(P, "/x/kb.toml").startswith(
        "10 preferences set in /x/kb.toml: domain, entities.categories, ")
    assert start_up_line(Preferences(domain=DOMAIN), None) == "1 preference set in code: domain"


def test_refuse_markers_names_the_place():
    with pytest.raises(PolicyError, match="prompts/entities.user.md"):
        refuse_markers("x {{pref:entity_emphasis}}", "prompts/entities.user.md")
    assert refuse_markers("x {{taxonomy}} {{include:a.md}}", "prompts/entities.user.md") is None
