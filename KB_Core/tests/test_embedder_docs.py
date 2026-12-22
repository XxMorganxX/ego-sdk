"""The documentation of the embedder is held to the code, so the two cannot drift apart.

Until an install could choose its embedder, the guides, the shipped routing file and
several docstrings said that `embed` is locked to the local server and that
`kb-embed-backfill` re-embeds a database. Neither is true any more: `embed` may route to a
remote endpoint, chosen once per database, and `kb-embed-backfill` only fills vectors that
are missing. The first test scans every file that used to say otherwise for those
sentences. The others hold the remote-embedder recipe to what an operator needs from it:
what is sent, what a refusal means and what to do, and a provider block that the routing
loader accepts as written.

No database is used. A tree that carries no documentation (a package installed on its
own) skips the tests that read it.
"""

import re
from pathlib import Path

import pytest

from kb_core.inference_routing import (
    COMPLETION, TASKS, load_embedder_config, load_openai_endpoint, load_routing,
)

REPO = Path(__file__).resolve().parents[2]
GUIDE = REPO / "docs" / "setup" / "recipes" / "remote-embedder.md"

# Each phrase is written lower-cased, as the scan below folds the text it reads.
STALE = ("re-embed via kb-embed-backfill", "re-embed (`kb-embed-backfill`)",
         "must stay local", 'must stay provider = "local"', "must stay so", "must_be_local",
         "pinned local", "is validated local", "always uses the local server",
         "re-embed and the scan always run", "embedding-model constraint",
         "stay on local qwen")
CHECKED = ("README.md", "docs/operations.md", "docs/setup/README.md", "docs/llm-inference-map.md",
           "KB_MCP/README.md", "KB_Core/README.md", "KB_Core/inference.toml",
           "KB_Core/inference.tenant.toml", "KB_Core/.env.example", "KB_Core/kb.toml.example",
           "KB_Core/src/kb_core/inference_routing.py", "KB_Core/src/kb_core/entity_resolve.py",
           "KB_Core/src/kb_core/entity_resolve_daemon.py",
           "KB_Core/src/kb_core/ingest/daemon.py", "KB_Core/src/kb_core/ingest/inference.py",
           "KB_Core/src/kb_core/ingest/embedding.py", "KB_Core/src/kb_core/consolidate.py",
           "KB_Core/src/kb_core/consolidate_daemon.py", "KB_Core/src/kb_core/consolidate_cli.py",
           "KB_Core/src/kb_core/embed_backfill.py")


def _guide() -> str:
    """The recipe's text. A tree with no `docs/setup` carries no documentation at all and
    skips; where that directory exists the recipe belongs in it, so a missing file is an
    error and never a quiet skip."""
    if not GUIDE.parent.parent.is_dir():
        pytest.skip("the setup guide is not part of this tree")
    return GUIDE.read_text(encoding="utf-8")


def test_nothing_still_says_the_embedder_is_locked_or_that_backfill_re_embeds():
    for name in CHECKED:
        path = REPO / name
        if not path.is_file():
            continue
        # Lower-cased and with runs of whitespace folded: the shipped routing file said
        # "MUST stay local", and the operations guide broke its sentence across two lines.
        text = " ".join(path.read_text(encoding="utf-8").split()).lower()
        assert [phrase for phrase in STALE if phrase in text] == [], name


def test_the_guide_says_what_a_remote_embedder_means():
    text = _guide()
    for needed in ("sends", "KB_EMBED_API_KEY", "dimensions = 1024", "uncalibrated",
                   "is not supported", "restore the previous setting", "start a new database",
                   "only fills missing vectors", "KB_CONSOLIDATE_MIN_SIM",
                   "KB_ENTITY_MERGE_DISTANCE", "kb-embed-backfill", "before embedders were recorded"):
        assert needed in text, needed
    # The guide shows no key value at all: the key appears only as the name of its variable.
    assert "not-a-real-key" not in text
    hosts = set(re.findall(r"https?://([^/\s\"'`)]+)", text))
    assert hosts <= {"example.com", "127.0.0.1:8001"}


def test_the_recovery_after_a_refusal_is_the_backfill_that_takes_only_what_was_skipped():
    """A refused embedder costs the notes that arrive meanwhile their vector, and the
    guides send the operator to `kb-embed-backfill` to put it back. Run bare, that command
    embeds every node with no vector: folders, entity nodes and the notes of a source that
    is never enriched as well. So every place that gives the recovery gives it with
    `--enriched-only`, no guide shows the bare command as something to run, and the recipe
    says what the bare command would embed."""
    text = _guide()
    recovery = "kb-embed-backfill --enriched-only"
    assert f"uv run {recovery}\n" in text
    assert "uv run kb-embed-backfill\n" not in text
    folded = " ".join(text.split())
    for needed in ("folders", "entity nodes", "is_enrichable = false", "sends their text"):
        assert needed in folded, needed
    for name in ("docs/operations.md", "CHANGELOG.md",
                 "KB_Core/src/kb_core/ingest/embedding.py"):
        path = REPO / name
        if path.is_file():
            assert recovery in " ".join(path.read_text(encoding="utf-8").split()), name


def test_the_recipe_says_all_that_each_backfill_takes_and_what_it_leaves():
    """`--enriched-only` takes every note that finished enrichment without a vector, and
    that includes each note enriched while the embedding switch was off: with the switch
    still off, the whole enriched corpus. The bare command also takes the memories an agent
    wrote through `add_memory` that were stored before agent notes were queued and not
    edited since. Neither form replaces the stale vector of a note edited while the
    embedder was refused."""
    folded = " ".join(_guide().split())
    recovery = folded.split("## After a refusal", 1)[1].split("## ", 1)[0]
    assert "those notes and nothing else" not in recovery
    for needed in ("KB_EMBED_ENABLED=0", "enabled = false", "whole enriched corpus",
                   "keeps its previous vector"):
        assert needed in recovery, needed
    bare = folded.split("Run with no flag, `kb-embed-backfill`", 1)[1].split("## ", 1)[0]
    assert "add_memory" in bare


def test_the_guide_the_command_and_the_enricher_say_what_the_recipe_says():
    """The operations guide's Embedder section, the command's own docstring and help, and
    the enricher's docstring each give the backfill too: they say no less than the recipe.
    `--enriched-only` is not "only what a refusal skipped" (it also takes every note
    enriched while the switch was off), the bare command also takes the `add_memory` notes
    stored before agent notes were queued and not edited since, and an edited note keeps
    its previous vector, which neither form replaces."""
    import kb_core.embed_backfill as backfill_module
    from kb_core.ingest.embedding import EmbeddingEnricher

    def fold(text: str) -> str:
        return " ".join(text.split())

    texts = {"kb_core.embed_backfill": fold(backfill_module.__doc__),
             "kb-embed-backfill --help": fold(_help(backfill_module.main))}
    guide = REPO / "docs" / "operations.md"
    if guide.is_file():
        texts["docs/operations.md"] = fold(
            guide.read_text(encoding="utf-8").split("\n## Embedder\n", 1)[1].split("\n## ", 1)[0])
    for name, text in texts.items():
        for stale in ("nothing else", "nothing the daemons would not have embedded"):
            assert stale not in text, name
        for needed in ("add_memory", "KB_EMBED_ENABLED=0"):
            assert needed in text, (name, needed)
    for name in ("kb_core.embed_backfill", "docs/operations.md"):
        if name in texts:
            assert "keeps its previous vector" in texts[name], name
    assert "keeps its previous vector" in fold(EmbeddingEnricher.__doc__)


def test_the_command_and_the_guide_name_the_flag_that_queues_stored_agent_notes():
    """The agent notes stored before agent notes were queued wait until they are edited,
    and one flag queues them all. The command's help names it, and so does the guide's
    section on notes an agent writes, where an operator who updates looks for it."""
    import kb_core.embed_backfill as backfill_module

    assert "--queue-agent-notes" in _help(backfill_module.main)
    guide = REPO / "docs" / "operations.md"
    if not guide.is_file():
        pytest.skip("the operations guide is not part of this tree")
    section = guide.read_text(encoding="utf-8").split(
        "\n## Notes an agent writes\n", 1)[1].split("\n## ", 1)[0]
    assert "--queue-agent-notes" in section


def _help(main) -> str:
    """What `main(["--help"])` prints: argparse writes it and exits 0."""
    import contextlib
    import io

    out = io.StringIO()
    with contextlib.redirect_stdout(out), pytest.raises(SystemExit) as exit_:
        main(["--help"])
    assert exit_.value.code == 0
    return out.getvalue()


def test_the_documented_provider_block_loads(tmp_path):
    """The block an operator copies out of the guide is one the routing loader accepts,
    beside a `[task.*]` block for every other task."""
    block = re.search(r"```toml\n(\[task\.embed\].*?)```", _guide(), re.S).group(1)
    tasks = "".join(f'[task.{n}]\nprovider = "local"\n' for n in TASKS if n != "embed")
    path = tmp_path / "inference.toml"
    path.write_text(tasks + block)
    config = load_embedder_config({}, path=str(path))
    assert (config.provider, config.url) == ("openai-compatible", "https://example.com/v1")


def _holds_one_endpoint_for_everything(path) -> None:
    """The routing file at `path` sends every task to one `[provider.openai-compatible]`
    block that names one key variable, read as the loaders a daemon uses read it."""
    routes = load_routing({}, path=str(path))
    assert {route.provider for route in routes.values()} == {"openai-compatible"}
    completions = {name for name, spec in TASKS.items() if spec.kind == COMPLETION}
    assert {routes[name].model for name in completions} == {"example-chat"}
    assert routes["embed"].model == "example-embed"
    endpoint = load_openai_endpoint({}, str(path))
    assert (endpoint.url, endpoint.completion_model) == (
        "https://example.com/v1", "example-chat")
    assert endpoint.api_key.env_name == "KB_LLM_API_KEY"
    config = load_embedder_config({}, path=str(path))
    assert (config.provider, config.url, config.model, config.dimensions) == (
        "openai-compatible", "https://example.com/v1", "example-embed", 1024)
    assert config.api_key == endpoint.api_key


def test_the_documented_file_for_one_endpoint_loads_as_written(tmp_path):
    """The recipe's complete routing file (one endpoint and one key for the LLM passes and
    the embedder) is a whole file: it loads with nothing added to it."""
    blocks = re.findall(r"```toml\n(\[provider\.openai-compatible\].*?)```", _guide(), re.S)
    assert len(blocks) == 1
    assert "completion_model" in blocks[0]
    path = tmp_path / "inference.toml"
    path.write_text(blocks[0], encoding="utf-8")
    _holds_one_endpoint_for_everything(path)
    # It shows the key only as the name of its variable.
    assert re.findall(r"^api_key\s*=\s*(.*)$", blocks[0], re.M) == ['{ env = "KB_LLM_API_KEY" }']


def test_the_shipped_file_s_commented_example_for_one_endpoint_loads_as_written(tmp_path):
    """`KB_Core/inference.toml` carries the same file as a comment. Uncommented, it is a
    complete routing file, and it says what the recipe's file says."""
    shipped = REPO / "KB_Core" / "inference.toml"
    lines = shipped.read_text(encoding="utf-8").splitlines()
    starts = [n for n, line in enumerate(lines) if line == "# [provider.openai-compatible]"]
    assert len(starts) == 2, "the embed-only example, then the one for everything"
    block = []
    for line in lines[starts[1]:]:
        if not line.startswith("# "):
            break
        block.append(line[2:])
    path = tmp_path / "inference.toml"
    path.write_text("\n".join(block) + "\n", encoding="utf-8")
    _holds_one_endpoint_for_everything(path)

    import tomllib
    documented = re.search(r"```toml\n(\[provider\.openai-compatible\].*?)```", _guide(), re.S)
    assert tomllib.loads("\n".join(block)) == tomllib.loads(documented.group(1))
    # A comment stays a comment: the file itself still routes nothing to the endpoint.
    live = tomllib.loads(shipped.read_text(encoding="utf-8"))
    assert "openai-compatible" not in live["provider"]
    assert all(task["provider"] != "openai-compatible" for task in live["task"].values())


def test_the_operations_guide_and_the_template_point_at_the_guide():
    _guide()
    for name in ("docs/operations.md", "docs/README.md", "docs/setup/README.md",
                 "KB_Core/kb.toml.example", "KB_Core/inference.toml"):
        assert "recipes/remote-embedder.md" in (REPO / name).read_text(encoding="utf-8"), name


def test_the_operations_guide_links_its_own_embedder_section():
    path = REPO / "docs" / "operations.md"
    if not path.is_file():
        pytest.skip("the operations guide is not part of this tree")
    text = path.read_text(encoding="utf-8")
    assert "](#embedder)" in text and "\n## Embedder\n" in text
