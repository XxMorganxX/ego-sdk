"""What the prompt tests share: every prompt as the engine sends it, an overlay to resolve
it through, and the comparison against the texts recorded in `tests/golden/`.

The recorded texts are the proof that an install which sets nothing sends exactly what it
sent before a change to the prompts or to the code that resolves them. They are written
once, by running this module (`python -m tests.prompt_fixtures` from `KB_Core`), and never
rewritten: a test that compares against them and fails means the code changed what an
install sends, and the code is what gets fixed.

The overlay is Python text, not committed Markdown files, so no tool that treats a `.md`
file as a document ever sees a second copy of a prompt. It replaces each of the six
partials the shipped prompts include and one whole prompt, `concept_judge.system.md`, so
the same overlay exercises both ways an install replaces prompt text."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

from kb_core.concept_curation import build_curation_prompt
from kb_core.config.cli import main as config_main
from kb_core.config.legacy import LEGACY_SOURCE_VARIABLES
from kb_core.config.preferences import (
    CategoryPreference,
    ConceptPreferences,
    DescriptionPreferences,
    DocumentPreferences,
    EntityPreferences,
    ExampleNames,
    Preferences,
)
from kb_core.describe import build_describe_prompt
from kb_core.ingest.llm import load_passes
from kb_core.merge_judge import build_judge_prompt
from kb_core.policy import Policy, Prompts
from kb_core.prompts import PromptResolver
from tests.test_config_cli import OVERRIDING_VARIABLES, REPORTED_VARIABLES

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"
EXAMPLE = ROOT / "kb.toml.example"

# Every variable that can feed a config, a policy or an enrichment file. A test that
# resolves prompts or runs the config commands removes all of them first, so a
# developer's own shell cannot change what is compared.
CLEANED_VARIABLES: tuple[str, ...] = tuple(dict.fromkeys((
    "KB_CONFIG", "KB_TENANT", "KB_POLICY_CONFIG", "KB_ENRICHMENT_CONFIG",
    *LEGACY_SOURCE_VARIABLES, *OVERRIDING_VARIABLES, *REPORTED_VARIABLES)))

# (system prompt, the partial it includes): the paragraphs an overlay can replace without
# copying the prompt around them.
PARTIALS: tuple[tuple[str, str], ...] = (
    ("entities.system.md", "entities.concept_examples.md"),
    ("entities.system.md", "entities.symbol_examples.md"),
    ("entities.system.md", "entities.confidence_examples.md"),
    ("meaning_judge.system.md", "meaning_judge.examples.md"),
    ("discover_classes.system.md", "discover_classes.examples.md"),
    ("discover_classes.system.md", "discover_classes.type_examples.md"),
)

# An invented overlay about an orchard's notes. No text holds a marker of any kind, and
# none has leading or trailing whitespace; `write_overlay` adds the one final line break.
OVERLAY_FILES: dict[str, str] = {
    "entities.concept_examples.md": (
        "Examples include `harvest scheduling`, `crate tracking`, and `orchard irrigation`."),
    "entities.symbol_examples.md": (
        "For example, `crate_ledger` may be a named ledger worth keeping, while `sum_crates` "
        "as an internal function is not."),
    "entities.confidence_examples.md": (
        "0.9  `Hillside Orchard`, `harvest scheduling`\n"
        "0.6  `north block rota`\n"
        "0.3  `sum_crates`, `crates table`"),
    "meaning_judge.examples.md": (
        "'harvest scheduling' as a recurring planning theme is KEEP; 'sum_crates' as an "
        "internal function is DROP."),
    "discover_classes.examples.md": (
        "Never output a theme (`harvest scheduling`), a specific named thing "
        "(`Hillside Orchard`), or a narrow implementation detail (`crate id`).\n"
        "\n"
        "Use the broad parent when one fits: a picking day belongs under `event`; a packing "
        "shed under `place`."),
    "discover_classes.type_examples.md": "`person`, `organization`, `place`, and `event`",
    "concept_judge.system.md": (
        "You label clusters of an orchard's notes. Answer strictly as JSON "
        '{"coherent": bool, "name": str, "kind": str, "description": str}.\n'
        "coherent=false for a mixed bag with no single theme.\n"
        "name: two to five plain words.\n"
        "kind: project | topic | area | event | other.\n"
        "description: one sentence on what ties the notes together."),
}

# The entity every constant prompt is built for. Only the system half of each prompt is
# recorded, and it does not depend on the entity; the entity is here so the builders run.
VIEW: dict = {"name": "Orchard Pay", "aliases": [], "mentions": []}

# An invented install's `[preferences]` block: a payments product's support notes. Every
# setting is written, `concepts.description_sentences` at its default value.
EXAMPLE_PREFERENCES_TOML = '''\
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
'''


def example_preferences() -> Preferences:
    """`EXAMPLE_PREFERENCES_TOML`, built in Python."""
    return Preferences(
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


def line(n: int, word: str = "orchard") -> str:
    """An invented line of exactly `n` characters: `word` and a space, repeated and cut.

    A final space becomes `x`, because a preference must equal its own `strip()`. Texts a
    test tells apart are built from different words, so none is a substring of another."""
    text = ((word + " ") * (n // (len(word) + 1) + 1))[:n]
    return text[:-1] + "x" if text.endswith(" ") else text


# Sixteen invented category names that are none of the shipped eight and no spelling
# variant of one another; prioritize and deprioritize phrases; ten document kinds, none of
# them an example kind the shipped prompt lists.
BOUND_CATEGORY_NAMES: tuple[str, ...] = tuple(
    ("customer incident refund invoice merchant terminal settlement chargeback "
     "payout ledger gateway subscription dispute voucher tariff waiver").split())
BOUND_PRIORITIZE: tuple[str, ...] = (
    "customer accounts", "product features", "billing plans", "card networks",
    "merchant tiers", "payout schedules", "dispute stages", "fraud signals")
BOUND_DEPRIORITIZE: tuple[str, ...] = (
    "ticket numbers", "agent signatures", "queue names", "macro titles", "shift rotas",
    "status labels", "rota owners", "escalation paths", "queue colours", "shift leads")
BOUND_KINDS: tuple[str, ...] = (
    "support ticket", "call notes", "runbook", "incident review", "release note",
    "onboarding guide", "pricing sheet", "status report", "handover", "postmortem")


def at_bound(*, low: bool) -> Preferences:
    """Every setting at a bound: the longest lists and the longest lines, and the smallest
    numbers (`low=True`) or the largest. The four free-text lines are each built from a
    word of their own, so no one of them occurs inside another or inside a prompt."""
    def names(word: str, count: int) -> tuple[str, ...]:
        # One word per name, so no two names share an identity key.
        return tuple(line(40, f"{word}{chr(ord('a') + i)}") for i in range(count))

    return Preferences(
        domain=line(300, "ledger"),
        entities=EntityPreferences(
            categories=tuple(
                CategoryPreference(name=name, kind="event" if i == 1 else "organization",
                                   description=line(160, "orchard"))
                for i, name in enumerate(BOUND_CATEGORY_NAMES)),
            prioritize=BOUND_PRIORITIZE,
            deprioritize=BOUND_DEPRIORITIZE,
            examples=ExampleNames(durable=names("hillside", 8), local=names("rota", 8),
                                  not_durable=names("pallet", 10)),
        ),
        descriptions=DescriptionPreferences(max_chars=40 if low else 120,
                                            lead_with=line(160, "harvest")),
        concepts=ConceptPreferences(name_max_words=3 if low else 6,
                                    description_sentences=1 if low else 4,
                                    emphasize=line(200, "crate")),
        documents=DocumentPreferences(kinds=BOUND_KINDS),
    )


def write_overlay(directory: Path, only: Iterable[str] | None = None) -> Path:
    """Write the overlay (or the named files of it) into `directory` and return it."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in (OVERLAY_FILES if only is None else only):
        (directory / name).write_text(OVERLAY_FILES[name] + "\n", encoding="utf-8")
    return directory


def _policy(overlay: Path | None) -> Policy:
    return Policy() if overlay is None else Policy(prompts=Prompts(overlay_dir=str(overlay)))


def resolved_files(overlay: Path | None = None) -> dict[str, str]:
    """Every shipped prompt file, by name, as the resolver loads it.

    The names come from a `*.md` glob rather than a directory listing, so a stray file an
    editor leaves beside the prompts is not mistaken for one."""
    resolver = PromptResolver(_policy(overlay), ROOT / "prompts")
    names = sorted(p.name for p in (ROOT / "prompts").glob("*.md"))
    return {name: resolver.load(name) for name in names}


def resolved_passes(overlay: Path | None = None) -> list[dict]:
    """Every pass of the shipped enrichment file, in order, with the texts it sends."""
    env = {"KB_ENRICHMENT_CONFIG": str(ROOT / "enrichment.toml")}
    return [
        {"name": p.name, "phase": p.phase, "target": p.target,
         "max_content_chars": p.max_content_chars, "system": p.system, "user": p.user,
         "schema": p.schema}
        for p in load_passes(env, _policy(overlay))
    ]


def resolved_constants() -> dict[str, str]:
    """The system prompts the engine keeps in code, as a caller sends them."""
    return {
        "describe.instance": build_describe_prompt(VIEW, "instance")[0],
        "describe.class": build_describe_prompt(VIEW, "class")[0],
        "merge_judge": build_judge_prompt(VIEW, VIEW)[0],
        "concept_curation": build_curation_prompt("x", {})[0],
    }


def config_outputs() -> dict[str, str]:
    """What `check` and `show` print on stdout, for the legacy boot and for the committed
    `kb.toml.example`. The example's own path is replaced by `<EXAMPLE>`, so the record
    does not depend on where the checkout lives.

    The caller has already removed `CLEANED_VARIABLES` and changed to an empty
    directory: both commands read the process environment and the working directory."""
    example = str(EXAMPLE.resolve())
    runs = {
        "legacy.show": ["show"], "legacy.show.json": ["show", "--json"],
        "legacy.check": ["check"],
        "example.show": ["show", example], "example.show.json": ["show", "--json", example],
        "example.check": ["check", example],
    }
    out: dict[str, str] = {}
    for key, argv in runs.items():
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            config_main(argv)
        out[key] = buffer.getvalue().replace(example, "<EXAMPLE>")
    return out


def recorded(name: str) -> dict:
    """A recorded file of `tests/golden/`."""
    return json.loads((GOLDEN / name).read_text(encoding="utf-8"))


def differences(expected, actual, _at: str = "") -> list[str]:
    """The dotted keys at which two nested dicts or lists differ, `[]` when they are
    equal. A text that differs says where its first differing character is, so a
    failure points at the byte that moved rather than printing two long prompts."""
    def key(part) -> str:
        return f"{_at}.{part}" if _at else str(part)

    if isinstance(expected, dict) and isinstance(actual, dict):
        found: list[str] = []
        for k in sorted(set(expected) | set(actual), key=str):
            if k not in actual:
                found.append(f"{key(k)}: missing")
            elif k not in expected:
                found.append(f"{key(k)}: not expected")
            else:
                found.extend(differences(expected[k], actual[k], key(k)))
        return found
    if isinstance(expected, list) and isinstance(actual, list):
        found = [f"{key(i)}: missing" for i in range(len(actual), len(expected))]
        found += [f"{key(i)}: not expected" for i in range(len(expected), len(actual))]
        for i, (e, a) in enumerate(zip(expected, actual)):
            found.extend(differences(e, a, key(i)))
        return found
    if isinstance(expected, str) and isinstance(actual, str):
        if expected == actual:
            return []
        first = next((i for i, (e, a) in enumerate(zip(expected, actual)) if e != a),
                     min(len(expected), len(actual)))
        return [f"{_at}: first difference at character {first}"]
    return [] if expected == actual else [f"{_at}: differs"]


def _record() -> int:
    """Write the two recorded files, once. Refuses, writing nothing, if either exists."""
    targets = (GOLDEN / "prompt_texts.json", GOLDEN / "config_output.json")
    existing = [str(t) for t in targets if t.exists()]
    if existing:
        print(f"refusing: already recorded: {', '.join(existing)}", file=sys.stderr)
        return 1
    for name in CLEANED_VARIABLES:
        os.environ.pop(name, None)
    start = Path.cwd()
    with tempfile.TemporaryDirectory() as empty:
        os.chdir(empty)
        try:
            overlay = write_overlay(Path(empty) / "overlay")
            texts = {
                "files": {"plain": resolved_files(), "overlay": resolved_files(overlay)},
                "passes": {"plain": resolved_passes(), "overlay": resolved_passes(overlay)},
                "constants": resolved_constants(),
            }
            # The config commands run in a directory holding nothing, as the test's do.
            work = Path(empty) / "work"
            work.mkdir()
            os.chdir(work)
            outputs = config_outputs()
        finally:
            os.chdir(start)
    GOLDEN.mkdir(exist_ok=True)
    for target, data in zip(targets, (texts, outputs)):
        target.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
        print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_record())
