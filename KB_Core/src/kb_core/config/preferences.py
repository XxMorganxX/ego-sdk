"""Prompt preferences: the typed, bounded `[preferences]` section of a `kb.toml`.

An install supplies values; the engine owns every sentence. Each value is rendered into an
engine-written sentence at a fixed place in a shipped prompt, so no setting here accepts
prompt text, a file name or a position. What keeps that safe is in this module: every
value is checked when the config is read, against the same guards the model's own output
passes, and a value that fails is refused with its leaf named
(`preferences.entities.deprioritize.3`), never at the first enrichment.

- **Any text** is one printable line with no space at either end, and holds none of the
  characters that could end the quotation it is rendered in or open a template marker:
  `{`, `}`, a backtick, a backslash, a straight or curly double quote. The apostrophe is
  allowed.
- **Category names** pass the class-name guard, have no hyphen, take a kind from the
  entity kinds, and are neither a repeat nor a spelling variant (in either direction) of
  a shipped category or another entry: the fold the engine applies to every type the
  model returns would otherwise merge them.
- **Phrases** (`prioritize`, `deprioritize`) pass the class-name guard: they name kinds of
  thing, not rules. They are compared ignoring case, spacing and hyphens, as that guard
  reads a hyphen as a word separator.
- **Example names** under the two durable bands pass the instance-name guard and have an
  identity key; no identity key appears twice, in one band or two.
- **Document kinds** are already in the form the kind pass stores.

Numbers only shorten what the engine asks for (a description of at most 120 characters, a
concept name of at most six words), never lengthen it.

The models have their own base rather than the config models' `_Section`, because that
module imports this one; a test holds the two settings equal. Like those models, nothing
here reads a file or the environment, and no message repeats the value it rejects."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Annotated

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    ValidationInfo,
    field_validator,
    model_validator,
)

from kb_core.doc_kind import normalize_doc_kind
from kb_core.entities import (
    KINDS,
    canonical_key,
    class_name_typo_of,
    clean_class_description,
    is_valid_class_name,
    is_valid_instance_name,
    normalize_entity_name,
)
from kb_core.policy import DEFAULT_CATEGORIES


class _Setting(BaseModel):
    """What every preferences model shares: the config models' own settings."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        populate_by_name=True,
        hide_input_in_errors=True,
    )


# ---- the text rule ----------------------------------------------------------------------

# Characters that could close the quotation a value is rendered in, start a template
# marker, or open a code span in the prompt around it.
_FORBIDDEN = frozenset('{}`\\"“”')


def _text(limit: int) -> Callable[[str], str]:
    """The rule every text value obeys, with its own length limit."""
    def check(value: str) -> str:
        if not value:
            raise ValueError("must not be empty")
        if value != value.strip():
            raise ValueError("must not start or end with a space")
        if not value.isprintable():
            raise ValueError("must be one line of printable text, with no line break or tab")
        if any(c in _FORBIDDEN for c in value):
            raise ValueError("must not hold a brace, a backtick, a backslash or a double "
                             "quote (straight or curly); an apostrophe is fine")
        if len(value) > limit:
            raise ValueError(f"must be at most {limit} characters")
        return value
    return check


def _between(low: int, high: int, why: str) -> Callable[[int], int]:
    def check(value: int) -> int:
        if not low <= value <= high:
            raise ValueError(f"must be a whole number from {low} to {high}{why}")
        return value
    return check


def _count(values: tuple, low: int, high: int, what: str) -> None:
    if not low <= len(values) <= high:
        span = f"at most {high}" if low == 0 else f"{low} to {high}"
        raise ValueError(f"takes {span} {what}")


def _no_repeats(values: Iterable[str], key: Callable[[str], str], what: str) -> None:
    """Refuse a list that holds the same entry twice, as `key` compares them."""
    seen: dict[str, int] = {}
    for index, value in enumerate(values):
        k = key(value)
        if k in seen:
            raise ValueError(f"entry {index} repeats entry {seen[k]} (entries are numbered "
                             f"from 0, compared {what})")
        seen[k] = index


def _phrase_key(phrase: str) -> str:
    """A phrase as the repeat and overlap checks compare it: the phrase guard reads a hyphen
    as a word separator, so `customer-accounts` is the same phrase as `customer accounts`."""
    return normalize_entity_name(phrase.replace("-", " "))


_PHRASE_KEY_WHAT = "ignoring case, spacing and hyphens"


# ---- item rules -------------------------------------------------------------------------

def _category_name(name: str) -> str:
    if "-" in name:
        raise ValueError("a category name has no hyphen")
    if not is_valid_class_name(name):
        raise ValueError("must be one to four plain words naming a kind of thing (letters, "
                         "spaces and apostrophes), as a category name is")
    return name


def _kind(kind: str) -> str:
    if kind not in KINDS:
        raise ValueError(f"must be one of the entity kinds: {', '.join(KINDS)}")
    return kind


def _category_description(description: str) -> str:
    if clean_class_description(description) != description:
        raise ValueError("reads as a runaway generation (a long run of very few distinct "
                         "characters); write one short line")
    return description


def _phrase(phrase: str) -> str:
    if not is_valid_class_name(phrase):
        raise ValueError("must be one to four plain words naming a kind of thing, not a "
                         "rule (letters, spaces, hyphens and apostrophes)")
    return phrase


def _instance_name(name: str) -> str:
    if not is_valid_instance_name(name) or not canonical_key(name):
        raise ValueError("must be a specific name the engine would keep as an entity (not "
                         "a file, a path, a code symbol, a pronoun or a placeholder)")
    return name


def _doc_kind(kind: str) -> str:
    if normalize_doc_kind(kind) != kind:
        raise ValueError("must be written as the document kind pass stores one: lower case, "
                         "single spaces, and not a placeholder such as other or unknown")
    if len(kind.split()) > 4:
        raise ValueError("must be one to four words")
    return kind


_CategoryName = Annotated[StrictStr, AfterValidator(_text(60)), AfterValidator(_category_name)]
_Kind = Annotated[StrictStr, AfterValidator(_text(40)), AfterValidator(_kind)]
_CategoryDescription = Annotated[
    StrictStr, AfterValidator(_text(160)), AfterValidator(_category_description)]
_Phrase = Annotated[StrictStr, AfterValidator(_text(60)), AfterValidator(_phrase)]
_DurableName = Annotated[StrictStr, AfterValidator(_text(40)), AfterValidator(_instance_name)]
_PlainName = Annotated[StrictStr, AfterValidator(_text(40))]
_DocKind = Annotated[StrictStr, AfterValidator(_text(40)), AfterValidator(_doc_kind)]
# The three free-text lines, each with its own length limit.
_Domain = Annotated[StrictStr, AfterValidator(_text(300))]
_LeadWith = Annotated[StrictStr, AfterValidator(_text(160))]
_Emphasis = Annotated[StrictStr, AfterValidator(_text(200))]


# ---- the models -------------------------------------------------------------------------

class CategoryPreference(_Setting):
    """One extra fixed category, offered to extraction after the shipped eight. `kind` is
    the kind a class of this name is created with."""

    name: _CategoryName
    kind: _Kind
    description: _CategoryDescription


class ExampleNames(_Setting):
    """The example names under each confidence band of the extraction prompt. All three
    lists are set, or none: the engine renders the whole block, every band included."""

    durable: tuple[_DurableName, ...] = ()
    local: tuple[_DurableName, ...] = ()
    not_durable: tuple[_PlainName, ...] = ()

    @field_validator("durable", "local")
    @classmethod
    def _at_most_eight(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        _count(names, 0, 8, "names")
        return names

    @field_validator("not_durable")
    @classmethod
    def _at_most_ten(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        _count(names, 0, 10, "names")
        return names

    @model_validator(mode="after")
    def _all_or_none_and_each_once(self) -> ExampleNames:
        lists = (self.durable, self.local, self.not_durable)
        if any(lists) and not all(lists):
            raise ValueError("set all three lists (durable, local, not_durable) or none of "
                             "them; the engine renders the whole examples block or leaves "
                             "the shipped one")
        # By identity key: one name under two bands would tell the model it scores both,
        # and one name twice in a band is a repeat, as it is in every other list here.
        seen: set[str] = set()
        for names in lists:
            for name in names:
                key = canonical_key(name)
                if key and key in seen:
                    raise ValueError("a name appears twice, in one band or two (durable, "
                                     "local, not_durable), compared by identity key; each "
                                     "name illustrates one band once")
                seen.add(key)
        return self


class EntityPreferences(_Setting):
    """What entity extraction is steered by: extra categories, which kinds of thing matter
    most or least, and the example names under the confidence bands."""

    categories: tuple[CategoryPreference, ...] = ()
    prioritize: tuple[_Phrase, ...] = ()
    deprioritize: tuple[_Phrase, ...] = ()
    examples: ExampleNames = Field(default_factory=ExampleNames)

    @field_validator("categories")
    @classmethod
    def _categories_stand_apart(
            cls, categories: tuple[CategoryPreference, ...]) -> tuple[CategoryPreference, ...]:
        """At most sixteen, and none folds onto a shipped category or an earlier entry. The
        fold is the one applied to every type the model returns, and it is checked in both
        directions: `artifact` is a spelling variant of `artefac` although `artefac` is not
        one of `artifact`."""
        _count(categories, 0, 16, "categories")
        shipped = [c.name for c in DEFAULT_CATEGORIES]
        for index, category in enumerate(categories):
            name = category.name
            for other in shipped:
                if class_name_typo_of(name, [other]) or class_name_typo_of(other, [name]):
                    raise ValueError(
                        f"entry {index} (numbered from 0) is the shipped category {other!r} "
                        "or a spelling variant of it; a shipped category is changed in the "
                        "policy file's [taxonomy], not here")
            for earlier in range(index):
                other = categories[earlier].name
                if class_name_typo_of(name, [other]) or class_name_typo_of(other, [name]):
                    raise ValueError(
                        f"entry {index} repeats entry {earlier}, or is a spelling variant of "
                        "it (entries are numbered from 0); each category needs a name of "
                        "its own")
        return categories

    @field_validator("prioritize")
    @classmethod
    def _prioritize_bounded(cls, phrases: tuple[str, ...]) -> tuple[str, ...]:
        _count(phrases, 0, 8, "phrases")
        _no_repeats(phrases, _phrase_key, _PHRASE_KEY_WHAT)
        return phrases

    @field_validator("deprioritize")
    @classmethod
    def _deprioritize_bounded(cls, phrases: tuple[str, ...],
                              info: ValidationInfo) -> tuple[str, ...]:
        _count(phrases, 0, 10, "phrases")
        _no_repeats(phrases, _phrase_key, _PHRASE_KEY_WHAT)
        # Absent when `prioritize` itself was refused; that error is the one reported.
        prioritized = {_phrase_key(p) for p in info.data.get("prioritize", ())}
        for index, phrase in enumerate(phrases):
            if _phrase_key(phrase) in prioritized:
                raise ValueError(f"entry {index} (numbered from 0) is also in prioritize; a "
                                 "kind of thing cannot both matter most and score low")
        return phrases


class DescriptionPreferences(_Setting):
    """The entity description the describe step writes. The limit only shortens."""

    max_chars: Annotated[
        StrictInt, AfterValidator(_between(40, 120, ", the shipped 120 or shorter"))] = 120
    lead_with: _LeadWith | None = None


class ConceptPreferences(_Setting):
    """The label of a concept cluster. The word limit only shortens."""

    name_max_words: Annotated[
        StrictInt, AfterValidator(_between(3, 6, ", the shipped 6 or fewer"))] = 6
    description_sentences: Annotated[StrictInt, AfterValidator(_between(1, 4, ""))] = 2
    emphasize: _Emphasis | None = None


class DocumentPreferences(_Setting):
    """Example document kinds. Set, they replace the shipped examples; the pass still says
    they are examples, not a fixed list."""

    kinds: tuple[_DocKind, ...] = ()

    @field_validator("kinds")
    @classmethod
    def _three_to_ten(cls, kinds: tuple[str, ...]) -> tuple[str, ...]:
        if kinds:
            _count(kinds, 3, 10, "kinds, or none")
        _no_repeats(kinds, str, "as written")
        return kinds


class Preferences(_Setting):
    """Every prompt preference of an install. `Preferences()` is "nothing set": every
    prompt resolves exactly as shipped."""

    domain: _Domain | None = None
    entities: EntityPreferences = Field(default_factory=EntityPreferences)
    descriptions: DescriptionPreferences = Field(default_factory=DescriptionPreferences)
    concepts: ConceptPreferences = Field(default_factory=ConceptPreferences)
    documents: DocumentPreferences = Field(default_factory=DocumentPreferences)


# The settings an install can set, in the order the guide lists them. `entities.examples`
# is one setting: its three lists are set together or not at all.
SETTINGS: tuple[str, ...] = (
    "domain",
    "entities.categories",
    "entities.prioritize",
    "entities.deprioritize",
    "entities.examples",
    "descriptions.max_chars",
    "descriptions.lead_with",
    "concepts.name_max_words",
    "concepts.description_sentences",
    "concepts.emphasize",
    "documents.kinds",
)

_DEFAULT = Preferences()


def _at(preferences: Preferences, setting: str) -> object:
    value: object = preferences
    for part in setting.split("."):
        value = getattr(value, part)
    return value


def set_settings(preferences: Preferences) -> tuple[str, ...]:
    """The settings whose value differs from the default, in `SETTINGS` order.

    By value, not by where it came from: a config built in Python has no provenance, and a
    value written at its default changes nothing the engine sends."""
    return tuple(s for s in SETTINGS if _at(preferences, s) != _at(_DEFAULT, s))
