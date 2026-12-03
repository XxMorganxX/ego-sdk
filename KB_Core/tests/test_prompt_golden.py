"""An install that sets nothing sends what it always sent.

Every prompt file, every enrichment pass, the four system prompts kept in code and the
output of `kb config check` and `show` are compared with texts recorded in
`tests/golden/` before the prompts or the code that resolves them changed. Prompts are
compared plain and through an overlay that replaces the six included partials and one
whole prompt, so a change that moves an include, a marker or a blank line shows up either
way an install edits its prompts. A failure here is fixed in the code, never in the
recorded files. Pure: no database, no model."""
import pytest

from tests.prompt_fixtures import (
    CLEANED_VARIABLES,
    OVERLAY_FILES,
    PARTIALS,
    ROOT,
    config_outputs,
    differences,
    recorded,
    resolved_constants,
    resolved_files,
    resolved_passes,
    write_overlay,
)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch, tmp_path):
    for name in CLEANED_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("overlay", [False, True], ids=["plain", "overlay"])
def test_every_prompt_resolves_as_recorded(tmp_path, overlay):
    key = "overlay" if overlay else "plain"
    directory = write_overlay(tmp_path / "overlay") if overlay else None
    texts = recorded("prompt_texts.json")
    assert differences(texts["files"][key], resolved_files(directory)) == []
    assert differences(texts["passes"][key], resolved_passes(directory)) == []
    assert len(resolved_files()) == 23
    assert len(resolved_passes()) == 8


def test_the_four_constants_are_sent_as_recorded():
    assert resolved_constants() == recorded("prompt_texts.json")["constants"]


def test_the_overlay_replaces_six_partials_and_one_whole_prompt():
    assert set(OVERLAY_FILES) == {p for _, p in PARTIALS} | {"concept_judge.system.md"}
    assert len(PARTIALS) == 6
    files = recorded("prompt_texts.json")["files"]
    for name in OVERLAY_FILES:
        assert files["plain"][name] != files["overlay"][name], name
    assert files["overlay"]["concept_judge.system.md"] == OVERLAY_FILES["concept_judge.system.md"]


def test_the_six_partials_keep_their_names_and_include_sites():
    for system, partial in PARTIALS:
        assert (ROOT / "prompts" / partial).is_file(), partial
        raw = (ROOT / "prompts" / system).read_text(encoding="utf-8")
        assert raw.count("{{include:" + partial + "}}") == 1, (system, partial)


def test_the_config_commands_print_what_they_printed():
    assert config_outputs() == recorded("config_output.json")


def test_the_comparison_names_the_text_that_changed():
    assert differences({"a": {"b": "xyz"}}, {"a": {"b": "xYz"}}) == [
        "a.b: first difference at character 1"]
    assert differences({"a": [{"b": "xyz"}]}, {"a": [{"b": "xyz"}]}) == []
