"""The `[preferences]` section: its models, the rule each value obeys, and its leaves.

A preference is a value the engine renders into a sentence of its own, so every value is
held to the guards the model's own output passes (a category name to the class-name guard,
an example name to the instance-name guard, a document kind to its normalized form) and to
one text rule that keeps a value from breaking the sentence around it. A value that fails
is refused when the config is read, by `load_config`, `check` and `Engine.open` alike, with
the leaf named and the value never repeated.

Every test starts with the variables that feed a config removed and in an empty working
directory, as the config command tests do."""
from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

import kb_core.engine
from kb_core.config import (
    SETTINGS,
    CategoryPreference,
    ConfigError,
    DescriptionPreferences,
    EngineConfig,
    Preferences,
    load_config,
    set_settings,
)
from kb_core.config.cli import main
from kb_core.engine import Engine
from kb_core.entities import class_name_typo_of, is_valid_class_name
from tests.prompt_fixtures import (
    CLEANED_VARIABLES,
    EXAMPLE_PREFERENCES_TOML,
    example_preferences,
    line,
)

L = line


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch, tmp_path):
    for name in CLEANED_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def _file(tmp_path, body: str):
    path = tmp_path / "kb.toml"
    path.write_text('[database]\nschema = "public"\n' + body, encoding="utf-8")
    return path


def _toml(value) -> str:
    """A TOML value. A JSON string is a valid TOML basic string, escapes included."""
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {_toml(v)}" for k, v in value.items()) + " }"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    return repr(value)


def _table(table: str, **values) -> str:
    return f"[{table}]\n" + "".join(f"{k} = {_toml(v)}\n" for k, v in values.items())


def _category(name: str, kind: str = "organization",
              description: str = "an invented category") -> dict:
    return {"name": name, "kind": kind, "description": description}


# Invented single words, none a spelling variant of another or of a shipped category.
CATEGORY_NAMES = ("customer incident refund invoice merchant terminal settlement chargeback "
                  "payout ledger gateway subscription dispute voucher tariff waiver").split()
PHRASES = ("customer accounts", "product features", "billing plans", "card networks",
           "merchant tiers", "payout schedules", "dispute stages", "fraud signals",
           "ticket numbers", "agent signatures", "queue names", "macro titles",
           "shift rotas", "status labels")
KINDS = ("support ticket", "call notes", "runbook", "incident review", "release note",
         "onboarding guide", "pricing sheet", "status report", "handover", "postmortem",
         "faq entry")


def _examples(durable: int, local: int, not_durable: int, width: int | None = None) -> dict:
    """Example names whose identity keys never collide: each is built from its own word."""
    def names(prefix: str, count: int) -> list[str]:
        words = [f"{prefix}{chr(ord('a') + i)}" for i in range(count)]
        return [L(width, w) if width else f"Orchard {w}" for w in words]
    return {"durable": names("hillside", durable), "local": names("rota", local),
            "not_durable": names("crate", not_durable)}


def _ents(**values) -> str:
    return _table("preferences.entities", **values)


INVALID: list[tuple[str, str]] = [
    # Text rules, on the one free-text line that is checked first.
    *((_table("preferences", domain=v), "preferences.domain") for v in (
        L(301), "two\nlines", " padded", "a {brace}", "a “curly” quote",
        "a \\ b", "a `tick`", "")),
    ('[preferences]\ntone = "warm"\n', "preferences.tone"),
    ('[preferences.entities]\nallow = ["x"]\n', "preferences.entities.allow"),
    # Categories.
    (_ents(categories=[_category(n) for n in CATEGORY_NAMES] + [_category("tollgate")]),
     "preferences.entities.categories"),
    (_ents(categories=[_category("customer"), _category("Customer")]),
     "preferences.entities.categories"),
    (_ents(categories=[_category("persn")]), "preferences.entities.categories"),
    (_ents(categories=[_category("artefac")]), "preferences.entities.categories"),
    (_ents(categories=[_category("person")]), "preferences.entities.categories"),
    (_ents(categories=[_category("walk-in")]), "preferences.entities.categories.0.name"),
    (_ents(categories=[_category("NEW_CATEGORY")]), "preferences.entities.categories.0.name"),
    (_ents(categories=[_category("customer", kind="thing")]),
     "preferences.entities.categories.0.kind"),
    (_ents(categories=[_category("customer", description=L(161))]),
     "preferences.entities.categories.0.description"),
    (_ents(categories=[_category("customer", description="ab" * 20)]),
     "preferences.entities.categories.0.description"),
    # Prioritize and deprioritize.
    (_ents(prioritize=list(PHRASES[:9])), "preferences.entities.prioritize"),
    (_ents(prioritize=["customer accounts", "Customer  Accounts"]),
     "preferences.entities.prioritize"),
    (_ents(prioritize=["one two three four five"]), "preferences.entities.prioritize.0"),
    (_ents(deprioritize=["queue names", "macro titles", "shift rotas", "ticket_numbers"]),
     "preferences.entities.deprioritize.3"),
    (_ents(deprioritize=["ticket\nnumbers"]), "preferences.entities.deprioritize.0"),
    (_ents(deprioritize=list(PHRASES[:11])), "preferences.entities.deprioritize"),
    (_ents(prioritize=["customer accounts"], deprioritize=["Customer Accounts"]),
     "preferences.entities.deprioritize"),
    # A hyphen separates words as a space does, in the phrase guard and here alike.
    (_ents(prioritize=["customer accounts", "customer-accounts"]),
     "preferences.entities.prioritize"),
    (_ents(deprioritize=["ticket numbers", "ticket-numbers"]),
     "preferences.entities.deprioritize"),
    (_ents(prioritize=["customer accounts"], deprioritize=["customer-accounts"]),
     "preferences.entities.deprioritize"),
    # Examples.
    (_table("preferences.entities.examples", durable=["Orchard Pay", "orchard pay"],
            local=["tier two escalation"], not_durable=["TCK-48213"]),
     "preferences.entities.examples"),
    (_table("preferences.entities.examples", durable=["Orchard Pay"]),
     "preferences.entities.examples"),
    (_table("preferences.entities.examples", durable=["Orchard Pay"],
            local=["tier two escalation"], not_durable=["orchard-pay"]),
     "preferences.entities.examples"),
    (_table("preferences.entities.examples", **_examples(9, 1, 1)),
     "preferences.entities.examples.durable"),
    (_table("preferences.entities.examples", **_examples(1, 1, 11)),
     "preferences.entities.examples.not_durable"),
    *((_table("preferences.entities.examples", durable=[v], local=["tier two escalation"],
              not_durable=["TCK-48213"]), "preferences.entities.examples.durable.0")
      for v in (L(41), "it")),
    *((_table("preferences.entities.examples", durable=["Orchard Pay"],
              local=["tier two escalation"], not_durable=[v]),
       "preferences.entities.examples.not_durable.0")
      for v in ("weekly\nsync", "weekly `sync`")),
    # Descriptions and concepts.
    *((_table("preferences.descriptions", max_chars=v), "preferences.descriptions.max_chars")
      for v in (39, 121, "100", 100.5)),
    (_table("preferences.descriptions", lead_with=L(161)), "preferences.descriptions.lead_with"),
    *((_table("preferences.concepts", name_max_words=v), "preferences.concepts.name_max_words")
      for v in (2, 7)),
    *((_table("preferences.concepts", description_sentences=v),
       "preferences.concepts.description_sentences") for v in (0, 5)),
    (_table("preferences.concepts", emphasize=L(201)), "preferences.concepts.emphasize"),
    # Document kinds.
    (_table("preferences.documents", kinds=list(KINDS[:2])), "preferences.documents.kinds"),
    (_table("preferences.documents", kinds=list(KINDS[:11])), "preferences.documents.kinds"),
    (_table("preferences.documents", kinds=["call notes", "call notes", "runbook"]),
     "preferences.documents.kinds"),
    *((_table("preferences.documents", kinds=[v, "call notes", "runbook"]),
       "preferences.documents.kinds.0")
      for v in ("Support Ticket", "one two three four five", "other")),
]


def test_the_example_is_the_same_object_from_a_file_and_from_python(tmp_path):
    loaded = load_config(_file(tmp_path, EXAMPLE_PREFERENCES_TOML), env={})
    assert loaded.config.preferences == example_preferences()
    assert example_preferences().entities.categories[1] == CategoryPreference(
        name="incident", kind="event", description="a dated outage or service problem")
    # The block writes description_sentences at its default, so it is not counted as set.
    assert set_settings(example_preferences()) == tuple(
        s for s in SETTINGS if s != "concepts.description_sentences")


def test_nothing_set_is_the_default():
    assert EngineConfig().preferences == Preferences()
    assert set_settings(Preferences()) == ()
    assert load_config(env={}).config.preferences == Preferences()
    assert Preferences(descriptions=DescriptionPreferences(max_chars=120)) == Preferences()
    assert SETTINGS == (
        "domain", "entities.categories", "entities.prioritize", "entities.deprioritize",
        "entities.examples", "descriptions.max_chars", "descriptions.lead_with",
        "concepts.name_max_words", "concepts.description_sentences", "concepts.emphasize",
        "documents.kinds")


def test_the_models_are_frozen_and_refuse_unknown_keys():
    with pytest.raises(ValidationError):
        Preferences().domain = "Orchard notes."
    for key in ("frozen", "extra", "populate_by_name", "hide_input_in_errors"):
        assert Preferences.model_config[key] == EngineConfig.model_config[key], key
    with pytest.raises(ValidationError):
        Preferences(tone="warm")


def test_the_guards_the_cases_rely_on_behave_as_stated():
    # The shipped `artifact` is a spelling variant of `artefac`, not the other way round,
    # so the pair rule has to look in both directions.
    assert class_name_typo_of("artefac", ["artifact"]) is None
    assert class_name_typo_of("artifact", ["artefac"]) == "artefac"
    # The class-name guard lets a line break through, so the text rule must run first.
    assert is_valid_class_name("ticket\nnumbers")


@pytest.mark.parametrize(("body", "leaf"), INVALID,
                         ids=[f"{leaf}-{i}" for i, (_, leaf) in enumerate(INVALID)])
def test_each_invalid_value_names_its_leaf(tmp_path, monkeypatch, capsys, body, leaf):
    path = _file(tmp_path, body)
    with pytest.raises(ConfigError) as caught:
        load_config(path, env={})
    assert caught.value.field == leaf

    assert main(["check", str(path)]) == 1
    assert capsys.readouterr().err.startswith(f"kb config: {leaf}: ")

    monkeypatch.setattr(kb_core.engine, "open_pool", pytest.fail)
    with pytest.raises(ConfigError) as opened:
        Engine.open(env={"KB_CONFIG": str(path), "KB_DATABASE_URL": "postgresql://unused"})
    assert opened.value.field == leaf


@pytest.mark.parametrize(("body", "rejected"), [
    (_ents(categories=[_category("persn")]), "persn"),
    (_table("preferences.entities.examples", durable=["Orchard Pay"],
            local=["tier two escalation"], not_durable=["orchard-pay"]), "orchard-pay"),
    (_table("preferences", domain=" padded"), " padded"),
], ids=["variant", "shared-key", "unstripped"])
def test_a_message_never_repeats_the_value(tmp_path, body, rejected):
    with pytest.raises(ConfigError) as caught:
        load_config(_file(tmp_path, body), env={})
    assert rejected not in str(caught.value)
    assert "Orchard Pay" not in str(caught.value)


@pytest.mark.parametrize("low", [True, False], ids=["smallest", "largest"])
def test_values_at_their_bounds_are_accepted(tmp_path, low):
    body = (
        _table("preferences", domain=L(300))
        + _ents(categories=[_category(n, description=L(160)) for n in CATEGORY_NAMES],
                prioritize=list(PHRASES[:8]), deprioritize=list(PHRASES[8:14]) + [
                    "rota owners", "escalation paths", "queue colours", "shift leads"])
        + _table("preferences.entities.examples", **_examples(8, 8, 10, width=40))
        + _table("preferences.descriptions", max_chars=40 if low else 120,
                 lead_with="what the thing is to an agent's shift")
        + _table("preferences.concepts", name_max_words=3 if low else 6,
                 description_sentences=1 if low else 4)
        + _table("preferences.documents", kinds=list(KINDS[:3] if low else KINDS[:10])))
    preferences = load_config(_file(tmp_path, body), env={}).config.preferences
    assert len(preferences.domain) == 300
    assert len(preferences.entities.categories) == 16
    assert len(preferences.entities.prioritize) == 8
    assert len(preferences.entities.deprioritize) == 10
    assert {len(n) for n in preferences.entities.examples.durable} == {40}
    assert len(preferences.entities.examples.not_durable) == 10
    assert len(preferences.documents.kinds) == (3 if low else 10)


PREFERENCE_LEAVES = [
    "preferences.domain", "preferences.entities.categories", "preferences.entities.prioritize",
    "preferences.entities.deprioritize", "preferences.entities.examples.durable",
    "preferences.entities.examples.local", "preferences.entities.examples.not_durable",
    "preferences.descriptions.max_chars", "preferences.descriptions.lead_with",
    "preferences.concepts.name_max_words", "preferences.concepts.description_sentences",
    "preferences.concepts.emphasize", "preferences.documents.kinds"]


def test_the_legacy_boot_marks_every_preference_leaf_default():
    provenance = load_config(env={}).provenance
    assert [leaf for leaf in provenance if leaf.startswith("preferences.")] == PREFERENCE_LEAVES
    assert {provenance[leaf] for leaf in PREFERENCE_LEAVES} == {"default"}
    overridden = load_config(env={}, overrides={"preferences": {"domain": "Orchard notes."}})
    assert overridden.provenance["preferences.domain"] == "code"
    assert overridden.config.preferences.domain == "Orchard notes."


def test_a_file_s_preferences_carry_the_file_as_provenance(tmp_path):
    path = _file(tmp_path, EXAMPLE_PREFERENCES_TOML)
    provenance = load_config(path, env={}).provenance
    label = f"file:{path.resolve()}"
    assert provenance["preferences.entities.categories"] == label
    assert provenance["preferences.descriptions.max_chars"] == label
    # Written in the block at its default value: the file is its provenance, `show` prints
    # it, and `set_settings` does not count it.
    assert provenance["preferences.concepts.description_sentences"] == label


def test_show_prints_a_preference_only_when_it_is_set(tmp_path, capsys):
    path = _file(tmp_path, '[preferences]\ndomain = "Orchard notes."\n')
    assert main(["show", str(path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert f'preferences.domain = "Orchard notes."  [file:{path.resolve()}]' in lines
    assert [x for x in lines if x.startswith("preferences.")] == [
        f'preferences.domain = "Orchard notes."  [file:{path.resolve()}]']

    assert main(["show", "--json", str(path)]) == 0
    values = json.loads(capsys.readouterr().out)["values"]
    assert [k for k in values if k.startswith("preferences.")] == ["preferences.domain"]
    assert values["preferences.domain"] == {
        "value": "Orchard notes.", "source": f"file:{path.resolve()}"}

    assert main(["show"]) == 0
    assert not [x for x in capsys.readouterr().out.splitlines()
                if x.startswith("preferences.")]


def test_show_prints_a_list_preference_as_plain_data(tmp_path, capsys):
    path = _file(tmp_path, EXAMPLE_PREFERENCES_TOML)
    assert main(["show", "--json", str(path)]) == 0
    values = json.loads(capsys.readouterr().out)["values"]
    assert values["preferences.entities.categories"]["value"][0] == {
        "name": "customer", "kind": "organization",
        "description": "a business that uses the product"}
    assert values["preferences.documents.kinds"]["value"] == [
        "support ticket", "call notes", "runbook"]
    assert values["preferences.concepts.description_sentences"]["value"] == 2
