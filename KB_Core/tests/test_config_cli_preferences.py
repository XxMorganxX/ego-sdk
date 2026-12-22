"""What `kb config check` and `kb config show` say about an install's preferences.

`check` runs the same start-up path an engine runs when it builds its `KnowledgeBase`, so a
preference with nowhere to render is refused by the command before any service is started
with it. `show --prompts` prints the size of every system prompt as it is sent and the
overlay files in use, and `show --prompt NAME` prints one of those prompts, exactly the text
the engine resolves. With nothing set, neither command reads a policy, enrichment or prompt
file it did not read before.

Every test starts with the variables that feed a config removed and in an empty working
directory, as the config command tests do."""
from __future__ import annotations

import builtins
import json
import pathlib

import pytest

import kb_core.preferences as engine_preferences
from kb_core.concept_judge import CONCEPT_SCHEMA
from kb_core.config.cli import main
from kb_core.describe import instance_system
from kb_core.engine import Engine
from kb_core.ingest.claude_cli_client import ClaudeCliInferenceClient, system_with_schema
from kb_core.ingest.llm import load_passes
from tests.conftest import TEST_DATABASE_URL
from tests.prompt_fixtures import (
    CLEANED_VARIABLES,
    EXAMPLE,
    EXAMPLE_PREFERENCES_TOML,
    OVERLAY_FILES,
    example_preferences,
    recorded,
    write_overlay,
)
from tests.test_claude_cli_client import FakeRunner, _Proc
from tests.test_engine_preferences import (
    _case_overlaid_examples,
    _case_policy_taxonomy,
    _case_whole_file_overlay,
)

# The effective prompts, in the order `show --prompts` lists them: the passes of the
# shipped enrichment file, the prompts the engine reads by name, then those kept in code.
PROMPT_NAMES = ("entity_gate", "discover_classes", "classify_memory", "extract_entities",
                "doc_kind", "meaning_judge", "concept_judge", "lobe_label",
                "describe.instance", "describe.class", "merge_judge", "concept_curation")


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch, tmp_path):
    for name in CLEANED_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


# The hosts of these tests run the LLM passes, and a `kb.toml` has to say so: left out,
# the passes are off, and a preference then has nowhere to render.
_PASSES_ON = "[enrichment]\nllm_passes = true\n"


def _file(tmp_path, body: str, files: str = ""):
    """A `kb.toml` with the LLM passes on, unless `body` has an `[enrichment]` table of
    its own."""
    path = tmp_path / "kb.toml"
    switch = "" if "[enrichment]" in body else _PASSES_ON
    path.write_text('[database]\nschema = "public"\n' + files + switch + body,
                    encoding="utf-8")
    return path


def _policy_file(tmp_path, text: str) -> str:
    (tmp_path / "policy.toml").write_text(text, encoding="utf-8")
    return '[files]\npolicy = "policy.toml"\n'


def _notes(err: str) -> list[str]:
    return [line for line in err.splitlines() if line.startswith("kb config: note:")]


# ---- check ------------------------------------------------------------------------------

def test_check_passes_valid_preferences_and_prints_its_notes(tmp_path, capsys):
    path = _file(tmp_path, EXAMPLE_PREFERENCES_TOML)
    assert main(["check", str(path)]) == 0
    out, err = capsys.readouterr()
    assert out == f"ok: {path.resolve()}\n"
    notes = _notes(err)
    assert len(notes) == 1
    assert "'incident'" in notes[0] and "event" in notes[0]

    body = EXAMPLE_PREFERENCES_TOML.replace(
        'prioritize   = ["customer accounts", "product features"]',
        'prioritize   = ["config keys"]')
    assert body != EXAMPLE_PREFERENCES_TOML
    path = _file(tmp_path, body)
    assert main(["check", str(path)]) == 0
    notes = _notes(capsys.readouterr().err)
    assert len(notes) == 2
    assert notes[1].startswith("kb config: note: preferences.entities.prioritize.0: ")


@pytest.mark.parametrize("case", [
    _case_whole_file_overlay, _case_overlaid_examples, _case_policy_taxonomy,
], ids=lambda case: case.__name__.removeprefix("_case_"))
def test_check_refuses_a_preference_with_nowhere_to_render(tmp_path, capsys, case):
    spec = case(tmp_path)
    path = _file(tmp_path, spec["body"], spec.get("files", ""))
    assert main(["check", str(path)]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    lines = err.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith(f"kb config: {spec['leaf']} ")
    assert str(path.resolve()) in lines[0]
    assert spec["text"] in lines[0]


def test_check_refuses_a_preference_when_the_llm_passes_are_off(tmp_path, capsys):
    """With no LLM pass the install sends no prompt, so the start-up rule for a preference
    with nowhere to render refuses it, in one line naming the setting."""
    path = _file(tmp_path, "[enrichment]\nllm_passes = false\n"
                           '[preferences]\ndomain = "Orchard support notes."\n')
    assert main(["check", str(path)]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    lines = err.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("kb config: preferences.domain ")
    assert "has nowhere to render: [enrichment] llm_passes = false" in lines[0]
    assert str(path.resolve()) in lines[0]


def test_a_broken_policy_file_is_one_line_when_preferences_are_set(tmp_path, capsys):
    files = _policy_file(tmp_path, "[nope]\nx = 1\n")
    path = _file(tmp_path, '[preferences]\ndomain = "Orchard notes."\n', files)
    for argv in (["check", str(path)], ["show", str(path), "--prompts"]):
        assert main(argv) == 1
        out, err = capsys.readouterr()
        assert out == ""
        assert len([line for line in err.splitlines() if line.startswith("kb config:")]) == 1
        assert "Traceback" not in err
        assert "nope" in err


def test_a_missing_policy_file_is_blamed_on_the_kb_toml_that_names_it(tmp_path, capsys):
    """`[files] policy` reaches the policy loader as `KB_POLICY_CONFIG` in the engine's
    view of the environment, a variable this operator never set. The refusal names the
    setting and the file that holds it, as the engine's own does, with a preference set
    (`check`, `show --prompts`) and without one (`show --prompts`)."""
    path = _file(tmp_path, '[preferences]\ndomain = "Orchard notes."\n',
                 '[files]\npolicy = "absent-policy.toml"\n')
    (tmp_path / "plain").mkdir()
    plain = _file(tmp_path / "plain", "", '[files]\npolicy = "absent-policy.toml"\n')
    for argv in (["check", str(path)], ["show", str(path), "--prompts"],
                 ["show", str(plain), "--prompts"]):
        config = pathlib.Path(argv[1]).resolve()
        assert main(argv) == 1
        out, err = capsys.readouterr()
        assert out == ""
        (line,) = [line for line in err.splitlines() if line.startswith("kb config:")]
        assert "absent-policy.toml" in line
        assert f"(set by [files] policy in {config})" in line
        assert "KB_POLICY_CONFIG" not in err


def _broken_enrichment(tmp_path, text: str) -> str:
    (tmp_path / "enrichment.toml").write_text(text, encoding="utf-8")
    return f'[files]\nenrichment = "{tmp_path / "enrichment.toml"}"\n'


def _broken_overlay(tmp_path) -> str:
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "concept_judge.system.md").write_bytes(b"name: \xff\xfe words\n")
    return _policy_file(tmp_path, f'[prompts]\noverlay_dir = "{overlay}"\n')


@pytest.mark.parametrize("case", [
    ("pass_table", lambda tmp_path: _broken_enrichment(
        tmp_path, '[pass]\nname = "doc_kind"\n'),
     '[preferences.documents]\nkinds = ["runbook"]\n'),
    ("system_number", lambda tmp_path: _broken_enrichment(
        tmp_path, '[[pass]]\nname = "doc_kind"\nsystem = 5\nuser = "{content}"\n'),
     '[preferences.documents]\nkinds = ["runbook"]\n'),
    ("overlay_not_utf8", _broken_overlay,
     "[preferences.concepts]\nname_max_words = 4\n"),
], ids=lambda case: case[0])
def test_a_file_that_does_not_load_is_one_line_not_a_traceback(tmp_path, capsys, case):
    """An enrichment file or an overlay prompt the preflight cannot read is refused in one
    `kb config:` line, by `check` with the preference set and by `show --prompts` with or
    without it (with none set, `show --prompts` reads the same files and no preflight)."""
    _, files, body = case
    files = files(tmp_path)
    for preferences, command in ((body, ["check"]), (body, ["show", "--prompts"]),
                                 ("", ["show", "--prompts"])):
        argv = [*command, str(_file(tmp_path, preferences, files))]
        assert main(argv) == 1, argv
        out, err = capsys.readouterr()
        assert out == "", argv
        lines = err.splitlines()
        assert len(lines) == 1 and lines[0].startswith("kb config: "), (argv, err)


# ---- show -------------------------------------------------------------------------------

def test_the_prompt_flag_stands_alone(capsys):
    for extra in ("--json", "--prompts"):
        with pytest.raises(SystemExit) as stop:
            main(["show", "--prompt", "concept_judge", extra])
        assert stop.value.code == 2
        assert "usage:" in capsys.readouterr().err
    assert main(["show", "--json", "--prompts"]) == 0


def test_with_default_preferences_check_and_show_read_no_policy_enrichment_or_prompt_file(
        monkeypatch, capsys):
    read: list[str] = []

    def recording(real, *, method: bool):
        if method:
            def wrapper(self, *args, **kwargs):
                read.append(str(self))
                return real(self, *args, **kwargs)
        else:
            def wrapper(file, *args, **kwargs):
                read.append(str(file))
                return real(file, *args, **kwargs)
        return wrapper

    example = str(EXAMPLE.resolve())
    runs = (["check"], ["show"], ["show", "--json"],
            ["check", example], ["show", example], ["show", "--json", example])
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", recording(builtins.open, method=False))
        for name in ("open", "read_text", "read_bytes"):
            patch.setattr(pathlib.Path, name,
                          recording(getattr(pathlib.Path, name), method=True))
        patch.setattr(engine_preferences, "apply_preferences",
                      lambda *a, **k: pytest.fail("the preference path ran"))
        patch.setattr(engine_preferences, "load_policy",
                      lambda *a, **k: pytest.fail("a policy was loaded"))
        for argv in runs:
            assert main(argv) == 0, argv
    assert _notes(capsys.readouterr().err) == []
    assert [p for p in read if p.endswith(("policy.toml", "enrichment.toml", ".md"))] == []


def test_show_prompts_adds_sizes_and_overlays(tmp_path, capsys):
    assert main(["show"]) == 0
    plain = capsys.readouterr().out
    assert main(["show", "--prompts"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(plain.removesuffix("\n") + "\n")
    rest = out[len(plain):].splitlines()
    assert rest[0] == ("# system prompts as sent (characters, with the reply schema where "
                       "one is appended)")
    prompt_lines = rest[1:1 + len(PROMPT_NAMES)]
    assert [line.split(" = ")[0] for line in prompt_lines] == \
        [f"prompt.{name}" for name in PROMPT_NAMES]
    concept = recorded("prompt_texts.json")["files"]["plain"]["concept_judge.system.md"]
    concept_line = prompt_lines[PROMPT_NAMES.index("concept_judge")]
    assert concept_line.startswith(
        f"prompt.concept_judge = {len(system_with_schema(concept, CONCEPT_SCHEMA))}  [")
    assert prompt_lines[PROMPT_NAMES.index("merge_judge")].endswith("  [code]")
    assert rest[1 + len(PROMPT_NAMES):] == ["# overlays: none"]

    assert main(["show", "--json"]) == 0
    values = json.loads(capsys.readouterr().out)["values"]
    assert main(["show", "--json", "--prompts"]) == 0
    both = json.loads(capsys.readouterr().out)
    assert list(both["prompts"]) == list(PROMPT_NAMES)
    assert both["prompts"]["concept_judge"]["chars"] == \
        len(system_with_schema(concept, CONCEPT_SCHEMA))
    assert both["prompts"]["merge_judge"]["origin"] == "code"
    assert both["overlays"] == []
    assert both["values"] == values

    # A policy file naming the overlay, beside a kb.toml that names it.
    overlay = write_overlay(tmp_path / "overlay")
    path = _file(tmp_path, "", _policy_file(tmp_path, f'[prompts]\noverlay_dir = "{overlay}"\n'))
    assert main(["show", str(path), "--prompts"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "# overlays (outside the preference limits)" in lines
    overlays = [line for line in lines if line.startswith("overlay.")]
    assert overlays == [f"overlay.{name} = {json.dumps(str(overlay / name))}"
                        for name in sorted(OVERLAY_FILES)]
    assert any(line.startswith("prompt.concept_judge = ")
               and line.endswith(f"[{overlay / 'concept_judge.system.md'}]") for line in lines)



def test_show_prompts_lists_an_overlay_file_whose_name_is_no_prompt_name(tmp_path, capsys):
    """The engine reads an overlay file only by a prompt name, so a stray file there (a
    copy with a space in its name) changes nothing it sends; listing it is not a reason
    to refuse the install."""
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    stray = overlay / "entities.symbol_examples copy.md"
    stray.write_text("a copy\n", encoding="utf-8")
    path = _file(tmp_path, "", _policy_file(tmp_path, f'[prompts]\noverlay_dir = "{overlay}"\n'))
    assert main(["show", str(path), "--prompts"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if line.startswith("overlay.")] == \
        [f"overlay.{stray.name} = {json.dumps(str(stray))}"]


def test_show_prompt_prints_what_the_engine_resolves(tmp_path, pool, capsys):
    path = _file(tmp_path, EXAMPLE_PREFERENCES_TOML)
    engine = Engine.open(pool=pool, env={"KB_DATABASE_URL": TEST_DATABASE_URL,
                                         "KB_CONFIG": str(path)})
    kb = engine.kb
    passes = {p.name: p for p in load_passes(engine.env, kb.policy, kb.preferences)
              if p.phase == "enrich"}
    capsys.readouterr()

    expected = {
        "concept_judge": kb.prompt("concept_judge.system.md"),
        "extract_entities": passes["extract_entities"].system,
        "describe.instance": instance_system(example_preferences()),
    }
    for name, text in expected.items():
        assert main(["show", str(path), "--prompt", name]) == 0
        assert capsys.readouterr().out == text + "\n"

    assert main(["show", "--prompt", "concept_judge"]) == 0
    assert capsys.readouterr().out == \
        recorded("prompt_texts.json")["files"]["plain"]["concept_judge.system.md"] + "\n"

    assert main(["show", "--prompt", "nope"]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("kb config: unknown prompt 'nope'; the prompts are ")
    assert "concept_judge" in err


def test_a_refused_preference_prints_no_prompt(tmp_path, capsys):
    spec = _case_whole_file_overlay(tmp_path)
    path = _file(tmp_path, spec["body"], spec["files"])
    for argv in (["show", str(path), "--prompts"],
                 ["show", str(path), "--prompt", "concept_judge"]):
        assert main(argv) == 1
        out, err = capsys.readouterr()
        assert out == ""
        assert err.startswith(f"kb config: {spec['leaf']} ")


def test_the_schema_suffix_is_what_the_client_sends():
    runner = FakeRunner(_Proc(stdout="{}"))
    ClaudeCliInferenceClient(runner=runner).complete("S", "U", schema={"type": "object"})
    args = runner.calls[0]["args"]
    assert args[args.index("--system-prompt") + 1] == \
        system_with_schema("S", {"type": "object"})
    assert system_with_schema("S", {"type": "object"}) != "S"
    assert system_with_schema("S", None) == "S"


def test_the_notes_are_conditional_and_numbered():
    prefs = example_preferences()
    notes = engine_preferences.preference_notices(prefs)
    assert notes == (
        "preferences.entities.categories: the category 'incident' has kind event, so one "
        "mention is enough to promote one of its instances, as for the shipped event "
        "category",)
    from kb_core.config import EntityPreferences, Preferences
    phrased = Preferences(entities=EntityPreferences(
        prioritize=("customer accounts", "key accounts", "class schedules", "config keys")))
    assert [n.split(":")[0] for n in engine_preferences.preference_notices(phrased)] == [
        "preferences.entities.prioritize.1", "preferences.entities.prioritize.2",
        "preferences.entities.prioritize.3"]
    assert engine_preferences.preference_notices(Preferences()) == ()
