"""The preferences guide is held to the code, so the two cannot drift apart.

The guide prints the whole `[preferences]` block a host copies into `kb.toml`. The first
test lifts it out of the Markdown as written and runs `kb config check` on it, so a block
the engine would refuse cannot stay in the guide; the second holds the commented block in
`kb.toml.example` to the same table. The others hold the guide to what a reader needs
from it: every setting, the commands that check a config and reach old data, every
prompt `kb config show --prompt` takes, and no way around the limits offered as one. The
last holds the pages that lead to the guide.

No database is used. A tree that carries no documentation (a package installed on its
own) skips every test here.
"""
from __future__ import annotations

import re
import tomllib

import pytest

from kb_core.config import SETTINGS, load_config
from kb_core.config.cli import main
from kb_core.policy import Policy
from kb_core.preferences import effective_prompts
from tests.prompt_fixtures import CLEANED_VARIABLES, ROOT, example_preferences

REPO = ROOT.parent
DOCS = REPO / "docs"
GUIDE = DOCS / "setup" / "recipes" / "preferences.md"

if not (DOCS / "setup").is_dir():
    pytest.skip("the setup guides are not part of this tree", allow_module_level=True)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch, tmp_path):
    for name in CLEANED_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def _guide() -> str:
    """The guide's text. Where `docs/setup` exists the guide belongs in it, so a missing
    file is an error and never a quiet skip."""
    return GUIDE.read_text(encoding="utf-8")


def _folded(text: str) -> str:
    """Runs of whitespace as one space, so a sentence is found wherever its lines break."""
    return " ".join(text.split())


def _fences(text: str) -> list[tuple[str, str]]:
    """Every fenced block as (language, body)."""
    return re.findall(r"^```(\w*)\n(.*?)^```", text, flags=re.DOTALL | re.MULTILINE)


def _guide_block() -> str:
    tomls = [body for language, body in _fences(_guide()) if language == "toml"]
    assert tomls, "the guide holds no toml block"
    return tomls[0]


def _prompt_names() -> list[str]:
    """The names `kb config show --prompt` takes, as the engine lists them for the
    shipped files."""
    env = {"KB_ENRICHMENT_CONFIG": str(ROOT / "enrichment.toml")}
    return list(effective_prompts(env, Policy(), None, prompts_dir=ROOT / "prompts"))


def test_the_guide_s_block_is_a_config_that_passes_check(tmp_path, capsys):
    """Beside the line the guide says a `kb.toml` with preferences needs: the LLM passes
    on. Without that line the same block is refused, and the guide lists the refusal."""
    path = tmp_path / "kb.toml"
    on = "[enrichment]\nllm_passes = true\n"
    assert "`[enrichment] llm_passes = true`" in _folded(_guide())
    path.write_text('[database]\nschema = "public"\n' + on + _guide_block(), encoding="utf-8")
    assert main(["check", str(path)]) == 0, capsys.readouterr().err
    assert load_config(path, env={}).config.preferences == example_preferences()

    path.write_text('[database]\nschema = "public"\n' + _guide_block(), encoding="utf-8")
    assert main(["check", str(path)]) == 1
    refusal = "has nowhere to render: [enrichment] llm_passes = false sends no prompt"
    assert refusal in capsys.readouterr().err
    assert f"**`{refusal}`.**" in _folded(_guide())


def test_the_guide_s_python_builds_the_same_preferences():
    """The guide imports from `ego_os`, which re-exports these models from `kb_core.config`;
    this package's tests run without `ego_os`, so the import is read from the source."""
    pythons = [body for language, body in _fences(_guide()) if language == "python"]
    assert len(pythons) == 1
    source = pythons[0].replace("from ego_os import", "from kb_core.config import", 1)
    namespace: dict = {}
    exec(compile(source, str(GUIDE), "exec"), namespace)
    assert namespace["preferences"] == example_preferences()
    assert namespace["config"].preferences == example_preferences()
    # Built in code the passes are off unless the config says so, and a preference then
    # has nowhere to render: the guide's config turns them on.
    assert namespace["config"].enrichment.llm_passes is True


def test_the_example_file_s_commented_block_is_the_same_block():
    lines = (ROOT / "kb.toml.example").read_text(encoding="utf-8").splitlines()
    start = lines.index("# [preferences]")
    uncommented = []
    for line in lines[start:]:
        assert line.startswith("#") or not line.strip(), line
        uncommented.append(line[2:] if line.startswith("# ") else line.lstrip("#"))
    assert tomllib.loads("\n".join(uncommented)) == tomllib.loads(_guide_block())


def test_the_guide_names_every_setting_and_every_command():
    text = _guide()
    assert [s for s in SETTINGS if f"`{s}`" not in text] == []
    needed = ("kb config check", "kb config show --prompts", "kb config show --prompt",
              "--backfill", "kb-consolidate --relabel", "KB_CONFIG", "restart")
    assert [n for n in needed if n not in text] == []
    names = _prompt_names()
    assert len(names) == 12
    assert [n for n in names if f"`{n}`" not in text] == []


def test_the_guide_does_not_offer_the_overlay():
    text = _guide()
    sentences = re.split(r"(?<=[.:;])\s+", _folded(text))
    naming = [s for s in sentences if "overlay_dir" in s or "prompts.local" in s]
    assert naming, "the guide never names the overlay directory"
    assert [s for s in naming if "outside" not in s] == []
    for _, body in _fences(text):
        assert not re.search(r"^\s*\[prompts\]", body, flags=re.MULTILINE), body


def test_the_pointers_lead_to_the_guide():
    link = re.compile(r"\]\([^)\s]*preferences\.md(#[^)]*)?\)")
    for page in (DOCS / "setup" / "README.md", DOCS / "README.md",
                 DOCS / "setup" / "sdk-quickstart.md", ROOT / "docs" / "policy-setup.md"):
        assert link.search(page.read_text(encoding="utf-8")), page

    policy_setup = (ROOT / "docs" / "policy-setup.md").read_text(encoding="utf-8")
    prompts_section = re.split(r"^### `\[prompts\]`.*\n", policy_setup,
                               maxsplit=1, flags=re.MULTILINE)
    assert len(prompts_section) == 2, "no [prompts] section in the policy guide"
    section = re.split(r"^#", prompts_section[1], maxsplit=1, flags=re.MULTILINE)[0]
    assert "outside the preference limits" in _folded(section)

    # The header is the comment the file opens with, up to its first line of anything else.
    header_lines = []
    for line in (ROOT / "enrichment.toml").read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        header_lines.append(line)
    header = "\n".join(header_lines)
    assert "edit the prompt files freely" not in header
    assert "{{pref:" in header

    changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    unreleased = re.split(r"^## ", changelog.split("## Unreleased\n", 1)[1],
                          maxsplit=1, flags=re.MULTILINE)[0]
    assert "`[preferences]`" in unreleased
