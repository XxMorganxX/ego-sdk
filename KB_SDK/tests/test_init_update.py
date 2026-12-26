"""`kb init --update`: change an install's files and keep what a person wrote in them.

The edits themselves are held in `test_config_edit`. Here the command is run on files a
first `kb init` wrote, or on files with a person's tables and comments in them, and what
is looked at is which bytes changed. Like `test_init`, whose helpers these are, no test
connects to a database and none reaches an Ollama or a `claude` of this machine.
"""
import os
from pathlib import Path

import pytest

from ego_os import init
from ego_os.cli import main
from kb_core.config import load_config
from kb_core.inference_routing import load_embedder_config, load_routing
from tests.fake_embeddings import fake_embeddings
from tests.stub_claude import write_stub_claude
from tests.test_init import (
    _DSN,
    _KEY,
    _choice_flags,
    _claude_env,
    _config,
    _embed_flags,
    _left,
    _notes,
    _run,
    ollama,  # noqa: F401 - a fixture
)

pytestmark = pytest.mark.usefixtures("entry_point_logging")

_CLOSED = "http://127.0.0.1:1/v1"
_WARNED = ("refuses it, and no command embeds them again: it needs a new database (set "
           "KB_DATABASE_URL to one, then sync the sources again). kb doctor checks it")


def _update(directory: Path, *argv: str, **more) -> int:
    return _run(directory, "--update", *argv, **more)


def _bytes(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()}


def _install(directory: Path, *argv: str, capsys, **more) -> dict[str, bytes]:
    """A first `kb init`, its output dropped, and the bytes it wrote."""
    assert _run(directory, *argv, **more) == 0
    capsys.readouterr()
    return _bytes(directory)


# ---- the acceptance test ------------------------------------------------------------------

_MINE = """\
# Orchard's knowledge base. Ask Robin before changing the schema.
[mcp]
host = "127.0.0.1"
port = 3111   # 3000 is taken

[enrichment]
llm_passes = false

  [embedding]  # by meaning
enabled = true

[[source]]
name = "tickets"
connector = "kb_connectors.obsidian:ObsidianAdapter"
every = "15m"          # the tracker is slow
enrich = false
[source.options]
vault = "/srv/example/tickets"
layer = "Tickets"
stamp = false

[files]
inference = 'inference.toml'

[database]
schema = "orchard"
migrate = "manual"     # I run kb migrate myself
mode = "integrated"
url = { env = "ORCHARD_KB_DATABASE_URL" }

[[source]]
name = "recipes"
connector = "kb_connectors.obsidian:ObsidianAdapter"
[source.options]
vault = "/srv/example/recipes"
layer = "Recipes"
stamp = false
# the end, with no newline"""


def test_a_change_of_embedder_keeps_every_byte_a_person_wrote(tmp_path, capsys, ollama):  # noqa: F811
    """Two sources, an `[mcp]` table, comments, an order and settings of the person's own.
    Another model changes the routing file and not one byte of the `kb.toml`; switching the
    embedder off and on again changes one word of it."""
    _install(tmp_path, "--embed", "ollama", capsys=capsys)
    config = tmp_path / "kb.toml"
    config.write_text(_MINE, encoding="utf-8")
    config.chmod(0o640)

    assert _update(tmp_path, "--embed-model", "example-embed") == 0
    out, err = capsys.readouterr()
    assert config.read_text(encoding="utf-8") == _MINE
    assert load_embedder_config({}, path=str(tmp_path / "inference.toml")).model == "example-embed"
    assert out.splitlines()[:2] == ["kb.toml needs no change", "wrote inference.toml"]
    assert out.splitlines()[-1] == (
        "  claude mcp add --transport http kb http://127.0.0.1:3111/mcp")
    assert err == ("kb init: warning: the embedder is now example-embed. A database that "
                   "already holds vectors of another one " + _WARNED.replace(
                       "KB_DATABASE_URL", "ORCHARD_KB_DATABASE_URL") + "\n")

    assert _update(tmp_path, "--embed", "none") == 0
    assert config.read_text(encoding="utf-8") == _MINE.replace("enabled = true",
                                                               "enabled = false")
    assert capsys.readouterr().err == ""                    # nothing is embedded: no warning
    assert _update(tmp_path, "--embed", "ollama", "--database-url-env", "NEW_DATABASE_URL") == 0
    assert config.read_text(encoding="utf-8") == _MINE.replace("ORCHARD_KB_DATABASE_URL",
                                                               "NEW_DATABASE_URL")
    assert config.stat().st_mode & 0o777 == 0o640
    assert _left(tmp_path) == ["inference.toml", "kb.toml"]
    assert load_config(config, env={}).config.database.schema_name == "orchard"


# ---- what stops it --------------------------------------------------------------------------

def test_it_needs_a_file_to_update_and_does_not_go_with_force(tmp_path, capsys):
    assert _update(tmp_path, "--llm", "none") == 1
    assert capsys.readouterr() == ("", "kb init: there is no kb.toml to update; nothing was "
                                       "written (leave --update out to write one)\n")
    with pytest.raises(SystemExit) as stopped:
        _update(tmp_path, "--force")
    assert stopped.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err
    assert _left(tmp_path) == []


@pytest.mark.parametrize("text, said", [
    ("[database\n", "not valid TOML"),
    ("[databse]\n", "databse"),
    (f'[database]\nurl = "{_DSN}"\n', "database.url"),
    (f'[database]\nurl = {{ env = "{_DSN}" }}\n', "names no environment variable"),
])
def test_a_config_that_does_not_load_is_refused_and_no_url_is_repeated(tmp_path, capsys, text,
                                                                       said):
    (tmp_path / "kb.toml").write_text(text, encoding="utf-8")
    assert _update(tmp_path, "--embed", "ollama") == 1
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("kb init: ") and err.count("\n") == 1
    assert said in err and "nothing was written" in err and "fake-password" not in err
    assert _bytes(tmp_path) == {"kb.toml": text.encode()}


@pytest.mark.parametrize("text, argv, by_hand", [
    ("embedding = { enabled = false }\n", ("--embed", "ollama"),
     "under [embedding], set enabled = true"),
    ("enrichment.llm_passes = false\n", ("--llm", "anthropic"),
     "under [enrichment], set llm_passes = true"),
    ('[database.url]\nenv = "A"\n', ("--database-url-env", "B"),
     'under [database], set url = { env = "B" }'),
])
def test_a_layout_it_cannot_edit_is_refused_and_neither_file_is_written(tmp_path, capsys, text,
                                                                        argv, by_hand):
    (tmp_path / "kb.toml").write_text(text, encoding="utf-8")
    assert _update(tmp_path, *argv) == 1
    assert capsys.readouterr() == (
        "", "kb init: kb.toml is laid out in a way this command does not edit; nothing was "
            f"written (by hand: {by_hand})\n")
    assert _bytes(tmp_path) == {"kb.toml": text.encode()}


def test_an_endpoint_that_rejects_the_embed_leaves_both_files(tmp_path, capsys):
    before = _install(tmp_path, capsys=capsys)
    with fake_embeddings(status=401) as fake:
        assert _update(tmp_path, *_embed_flags(fake.openai_url),
                       env={"ORCHARD_EMBED_KEY": _KEY}) == 1
    err = capsys.readouterr().err
    assert "HTTP 401" in err and _KEY not in err
    assert _bytes(tmp_path) == before and _left(tmp_path) == ["kb.toml"]


def test_a_config_an_engine_would_refuse_is_not_written(tmp_path, capsys):
    before = _install(tmp_path, capsys=capsys)["kb.toml"] + (
        b'\n[[source]]\nname = "orders"\nconnector = "orchard_example.orders:Orders"\n')
    (tmp_path / "kb.toml").write_bytes(before)
    assert _update(tmp_path, "--embed", "ollama") == 1
    err = capsys.readouterr().err
    assert "the kb.toml with these changes is refused: source.orders.connector" in err
    assert ".kb-init-" not in err and _bytes(tmp_path) == {"kb.toml": before}


def test_a_move_that_fails_leaves_both_files_as_they_were(tmp_path, capsys, monkeypatch):
    """The routing file is moved first. When the `kb.toml` then cannot be, passes that are
    on would run on another provider, so the routing file is put back."""
    replace = Path.replace

    def failing(self, target):
        if self.name == "kb.toml":
            raise PermissionError(1, "Operation not permitted")
        return replace(self, target)

    before = _install(tmp_path, "--llm", "anthropic", capsys=capsys)
    (tmp_path / "inference.toml").chmod(0o640)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(Path, "replace", failing)
    flags = ("--llm", "none", *_embed_flags(_CLOSED))
    said = ("", "kb init: cannot replace kb.toml (Operation not permitted); nothing was "
                "written\n")
    for argv in (("--update", *flags), ("--force", *flags)):
        assert _run(tmp_path, *argv) == 1
        assert capsys.readouterr() == said
        assert _bytes(tmp_path) == before
        assert (tmp_path / "inference.toml").stat().st_mode & 0o777 == 0o640
    assert _run(empty, *flags) == 1
    assert capsys.readouterr() == said and _left(empty) == []
    assert _left(tmp_path) == ["empty", "inference.toml", "kb.toml"]


@pytest.mark.parametrize("name", ["kb.toml", "inference.toml"])
def test_a_file_changed_while_it_waits_for_the_embedder_is_not_overwritten(tmp_path, capsys,
                                                                           monkeypatch, name):
    with fake_embeddings() as fake:
        _install(tmp_path, *_embed_flags(fake.openai_url), capsys=capsys)
        probe = init._probe

        def slow(*args):
            with (tmp_path / name).open("a", encoding="utf-8") as f:
                f.write("# typed meanwhile\n")
            return probe(*args)

        monkeypatch.setattr(init, "_probe", slow)
        assert _update(tmp_path, "--embed-model", "another", "--notes",
                       str(_notes(tmp_path))) == 1
    assert capsys.readouterr() == (
        "", f"kb init: {name} changed while this ran; nothing was written (run it again)\n")
    assert (tmp_path / name).read_text().endswith("# typed meanwhile\n")
    assert "another" not in (tmp_path / "inference.toml").read_text()
    assert "source" not in _config(tmp_path)


# ---- options left out -----------------------------------------------------------------------

@pytest.mark.parametrize("llm", init.LLM_CHOICES)
@pytest.mark.parametrize("embed", init.EMBED_CHOICES)
def test_what_is_left_out_stays_and_the_same_again_changes_nothing(tmp_path, capsys, llm, embed):
    """After a first run with each pair of choices: no option, the first run's own options,
    and each choice alone all leave both files as they are, bytes and times."""
    stub = write_stub_claude(tmp_path / "claude", replies=False)
    env = _claude_env(stub)
    host = tmp_path / "host"
    host.mkdir()
    flags = _choice_flags(llm, embed)
    before = _install(host, *flags, capsys=capsys, env=env)
    times = {name: (host / name).stat().st_mtime_ns for name in before}
    for argv in ((), flags, ("--llm", llm), ("--embed", embed), ("--llm", llm, "--embed", embed)):
        ask_nothing = _update(host, *argv, env=env, ask=lambda question: pytest.fail(question))
        assert ask_nothing == 0, (argv, capsys.readouterr().err)
        out, err = capsys.readouterr()
        assert out.splitlines()[0] == "kb.toml needs no change" and "wrote" not in out
        assert err == "" and _bytes(host) == before, argv
    assert {name: (host / name).stat().st_mtime_ns for name in before} == times


@pytest.mark.parametrize("embed", init.EMBED_CHOICES)
@pytest.mark.parametrize("llm", init.LLM_CHOICES)
def test_any_choice_can_follow_any_other_and_writes_what_a_first_run_would(tmp_path, capsys, llm,
                                                                           embed):
    """From an endpoint for both, to each pair with its options: the routing file is the
    one a first run writes, and so are the switches. With none and none the routing file is
    left, unused, and says so."""
    env = _claude_env(write_stub_claude(tmp_path / "claude", replies=False))
    flags = _choice_flags(llm, embed)
    first, host = tmp_path / "first", tmp_path / "host"
    first.mkdir()
    host.mkdir()
    # `--key-env` is left out for a choice that has a key already, so it is given here.
    wanted = _install(first, *flags, capsys=capsys, env=env)
    before = _install(host, *_choice_flags("openai-compatible", "openai-compatible"),
                      capsys=capsys)
    assert _update(host, *flags, env=env) == 0
    out = capsys.readouterr().out
    if (llm, embed) == ("none", "none"):
        assert _bytes(host)["inference.toml"] == before["inference.toml"]
        assert ("inference.toml is left as it is: with both choices none, nothing uses it"
                in out.splitlines())
        assert _config(host) == {**_config(first), "files": {"inference": "inference.toml"}}
    else:
        assert _bytes(host) == wanted


def test_a_switch_set_by_hand_stays_when_its_choice_is_not_given(tmp_path, capsys):
    """`llm_passes = false` written into an install that has an LLM: a change of model
    keeps the passes off, and giving the choice again turns them on."""
    _install(tmp_path, *_choice_flags("openai-compatible", "none"), capsys=capsys)
    config = tmp_path / "kb.toml"
    config.write_text(config.read_text().replace("llm_passes = true", "llm_passes = false # off"))
    assert _update(tmp_path, "--llm-model", "another-chat") == 0
    assert "llm_passes = false # off" in config.read_text()
    assert _config(tmp_path, "inference.toml")["provider"]["openai-compatible"][
        "completion_model"] == "another-chat"
    assert _update(tmp_path, "--llm", "openai-compatible") == 0
    assert "llm_passes = true # off" in config.read_text()


@pytest.mark.parametrize("by_hand, argv, embedded_by", [
    # An endpoint switched off for now: its model is changed, and nothing is asked of it.
    (False, ("--embed-model", "another-embed"), "openai-compatible"),
    # The local inference server, which is no choice of this command.
    (True, ("--llm", "anthropic"), "local"),
])
def test_an_embedder_switched_by_hand_stays_too(tmp_path, capsys, by_hand, argv, embedded_by):
    flags = _embed_flags(_CLOSED) if embedded_by == "openai-compatible" else ()
    _install(tmp_path, *flags, capsys=capsys)
    config = tmp_path / "kb.toml"
    was, now = ("true", "false") if flags else ("false", "true")
    config.write_text(config.read_text().replace(f"enabled = {was}", f"enabled = {now}"))
    assert _update(tmp_path, *argv) == 0
    out, err = capsys.readouterr()
    assert err == "" and "not verified" not in out
    assert _config(tmp_path)["embedding"] == {"enabled": by_hand}
    assert load_embedder_config({}, path=str(tmp_path / "inference.toml")).provider == embedded_by


def test_the_options_of_an_endpoint_are_kept_one_by_one(tmp_path, capsys):
    """A new path on the same server keeps the models and the key's name; the embedder is
    then the same model, so there is no warning."""
    _install(tmp_path, *_choice_flags("openai-compatible", "openai-compatible"), capsys=capsys)
    before = _config(tmp_path, "inference.toml")["provider"]["openai-compatible"]
    url = before["url"].removesuffix("/v1") + "/gateway/v1"
    assert _update(tmp_path, "--url", url) == 0
    assert _config(tmp_path, "inference.toml")["provider"]["openai-compatible"] == {
        "url": url, "api_key": {"env": "ORCHARD_LLM_KEY"},
        "completion_model": "example-chat", "model": "example-embed", "dimensions": 1024}
    out, err = capsys.readouterr()
    assert err == "" and "is not kept" not in out


def test_a_key_is_not_sent_to_an_address_it_was_not_given_for(tmp_path, capsys):
    """Another server gets no key until `--key-env` names one for it, and a line says so.
    One that needs a key rejects the embed, and nothing is written."""
    env = {"ORCHARD_EMBED_KEY": _KEY, "KB_DATABASE_URL": _DSN}
    with fake_embeddings() as old, fake_embeddings() as new:
        _install(tmp_path, *_embed_flags(old.openai_url), capsys=capsys, env=env)
        assert old.requests[0]["headers"]["Authorization"] == f"Bearer {_KEY}"
        before = _bytes(tmp_path)
        new.status = 401
        assert _update(tmp_path, "--url", new.openai_url, env=env) == 1
        assert "check --url, --embed-model and --key-env" in capsys.readouterr().err
        assert _bytes(tmp_path) == before
        new.status = 200
        assert _update(tmp_path, "--url", new.openai_url, env=env) == 0
        assert len(new.requests) == 2
        assert not any("Authorization" in request["headers"] for request in new.requests)
        assert ("the key variable ORCHARD_EMBED_KEY belonged to the former address and is not "
                "kept: give --key-env ORCHARD_EMBED_KEY to send its key to this one"
                in capsys.readouterr().out.splitlines())
        assert "api_key" not in _config(tmp_path, "inference.toml")["provider"][
            "openai-compatible"]
        assert _update(tmp_path, "--key-env", "ORCHARD_EMBED_KEY", env=env) == 0
        assert new.requests[-1]["headers"]["Authorization"] == f"Bearer {_KEY}"
        assert "is not kept" not in capsys.readouterr().out


# ---- both switches off: the routing file is what was chosen before --------------------------

_PREVIOUS = {
    "an llm": ("--llm", "openai-compatible", "--llm-model", "old-chat", "--url", _CLOSED,
               "--key-env", "OLD_KEY"),
    "the anthropic api": ("--llm", "anthropic"),
    "ollama": ("--embed", "ollama"),
    "an endpoint": ("--embed", "openai-compatible", "--embed-model", "old-embed", "--url",
                    _CLOSED, "--key-env", "OLD_KEY"),
    "both": ("--llm", "openai-compatible", "--llm-model", "old-chat", "--embed",
             "openai-compatible", "--embed-model", "old-embed", "--url", "http://127.0.0.1:3/v1"),
}


@pytest.mark.parametrize("next_", [
    ("--embed", "ollama"), ("--llm", "anthropic"),
    ("--llm", "openai-compatible", "--llm-model", "chat", "--url", "http://127.0.0.1:2/v1",
     "--key-env", "NEW_KEY"),
    ("--llm", "openai-compatible", "--llm-model", "chat", "--url", "http://127.0.0.1:2/v1"),
    ("--notes", "Notes")], ids=["ollama", "anthropic", "an llm", "a keyless llm", "notes"])
@pytest.mark.parametrize("previous", _PREVIOUS)
def test_after_none_and_none_an_option_does_what_it_does_in_a_first_run(tmp_path, capsys,
                                                                        previous, next_):
    """The routing file a switched-off install still names decides nothing: no refusal over
    an endpoint that is not in use, no key of it, and no notes enriched by nothing."""
    first, host = tmp_path / "first", tmp_path / "host"
    for directory in (first, host):
        (directory / "Notes").mkdir(parents=True)
    wanted = _install(first, *next_, capsys=capsys)
    _install(host, *_PREVIOUS[previous], capsys=capsys)
    assert _update(host, "--llm", "none", "--embed", "none") == 0
    left = _bytes(host)["inference.toml"]
    capsys.readouterr()
    for _ in range(2):                                       # and the same again changes nothing
        assert _update(host, *next_) == 0, capsys.readouterr().err
        out = capsys.readouterr().out
        assert _bytes(host)["inference.toml"] == wanted.get("inference.toml", left)
        config = _config(host)
        config.pop("files")
        meant = _config(first)
        meant.pop("files", None)
        if "source" in meant:
            meant["source"][0]["options"]["vault"] = str(host / "Notes")
        assert config == meant
        if next_[0] == "--notes":
            assert "Markdown file" not in out and "ANTHROPIC_API_KEY" not in out
        assert "use the one endpoint" not in out


def test_a_choice_named_again_finds_its_options_where_they_were_left(tmp_path, capsys):
    _install(tmp_path, *_PREVIOUS["an llm"], capsys=capsys)
    before = _bytes(tmp_path)
    assert _update(tmp_path, "--llm", "none") == 0
    assert _update(tmp_path, "--llm", "openai-compatible") == 0
    assert _bytes(tmp_path) == before


@pytest.mark.parametrize("first, argv, said", [
    ((), ("--embed", "openai-compatible"), "--url is needed"),
    ((), ("--llm", "openai-compatible", "--url", _CLOSED), "--llm-model is needed"),
    (("--embed", "ollama"), ("--llm", "openai-compatible"), "--llm-model is needed"),
    ((), ("--embed-model", "example-embed"), "--embed-model belongs to"),
    (("--embed", "ollama"), ("--key-env", "ORCHARD_KEY"), "--key-env belongs to"),
    ((), ("--port", "3100"), "--port belongs to --notes"),
])
def test_what_cannot_be_kept_is_asked_for_by_its_option(tmp_path, capsys, first, argv, said):
    before = _install(tmp_path, *first, capsys=capsys)
    assert _update(tmp_path, *argv, ask=lambda question: pytest.fail(question)) == 2
    assert f"kb init: error: {said}" in capsys.readouterr().err
    assert _bytes(tmp_path) == before


# ---- ollama ------------------------------------------------------------------------------------

def test_a_file_of_the_preset_is_known_as_ollama(tmp_path, capsys, ollama):  # noqa: F811
    """At its own address, elsewhere, and with a model that has no instruction: what is
    left out stays, and another model of Ollama's needs no other option."""
    _install(tmp_path, "--embed", "ollama", capsys=capsys)
    with fake_embeddings() as elsewhere:
        assert _update(tmp_path, "--url", elsewhere.openai_url) == 0
        assert capsys.readouterr().err == ""
        assert _update(tmp_path, "--embed", "ollama") == 0
        assert "wrote" not in capsys.readouterr().out
        block = _config(tmp_path, "inference.toml")["provider"]["openai-compatible"]
        assert block["url"] == elsewhere.openai_url and "query_instruction" in block
        # The LLM passes join the Ollama that is in use.
        assert _update(tmp_path, "--llm", "openai-compatible", "--llm-model", "example-chat") == 0
        assert f"use the one endpoint, Ollama at {elsewhere.openai_url}" in capsys.readouterr().out
    assert _update(tmp_path, "--llm", "none", "--embed-model", "example-embed",
                   "--url", init.OLLAMA_URL) == 0
    out, err = capsys.readouterr()
    assert "search queries are embedded as typed" in out and _WARNED in err
    before = _bytes(tmp_path)
    assert _update(tmp_path, "--embed", "ollama") == 0 and _bytes(tmp_path) == before


def test_an_ollama_that_serves_both_can_be_moved(tmp_path, capsys, ollama):  # noqa: F811
    """There is one endpoint and it moves: no second is named, and the embedder is the same
    one, with its instruction."""
    both = ("--llm", "openai-compatible", "--embed", "ollama")
    _install(tmp_path, *both, "--llm-model", "example-chat", capsys=capsys)
    before = _config(tmp_path, "inference.toml")["provider"]["openai-compatible"]
    with fake_embeddings() as elsewhere, fake_embeddings() as third:
        for argv, url in (((), elsewhere.openai_url), (both, third.openai_url)):
            assert _update(tmp_path, *argv, "--url", url) == 0
            assert capsys.readouterr().err == ""
            assert _config(tmp_path, "inference.toml")["provider"]["openai-compatible"] == {
                **before, "url": url}


def test_ollama_beside_an_llm_at_another_endpoint_is_refused_with_the_ways_out(tmp_path, capsys,
                                                                               ollama):  # noqa: F811
    before = _install(tmp_path, "--llm", "openai-compatible", "--llm-model", "example-chat",
                      "--url", "https://example.com/v1", "--key-env", "ORCHARD_LLM_KEY",
                      capsys=capsys)
    assert _update(tmp_path, "--embed", "ollama") == 1
    err = capsys.readouterr().err
    assert "the LLM passes use the OpenAI-compatible endpoint at https://example.com/v1" in err
    assert _bytes(tmp_path) == before
    assert _update(tmp_path, "--embed", "ollama", "--llm", "openai-compatible") == 0
    block = _config(tmp_path, "inference.toml")["provider"]["openai-compatible"]
    assert (block["url"], block["completion_model"]) == (init.OLLAMA_URL, "example-chat")
    assert "api_key" not in block


def test_an_embedder_switched_on_is_asked_for_a_vector_and_no_other_change_is(tmp_path, capsys,
                                                                              ollama):  # noqa: F811
    _install(tmp_path, "--embed", "ollama", capsys=capsys)
    assert len(ollama.requests) == 1
    assert _update(tmp_path, "--notes", str(_notes(tmp_path))) == 0
    assert _update(tmp_path, "--embed", "none") == 0
    assert len(ollama.requests) == 1
    capsys.readouterr()
    assert _update(tmp_path, "--embed", "ollama") == 0
    out, err = capsys.readouterr()
    assert len(ollama.requests) == 2 and "not verified" not in out and err == ""


# ---- an inference.toml edited by hand -----------------------------------------------------------

def test_a_routing_file_edited_by_hand_stops_only_a_change_of_routing(tmp_path, capsys):
    _install(tmp_path, *_choice_flags("anthropic", "openai-compatible"), capsys=capsys)
    routing = tmp_path / "inference.toml"
    routing.write_text(routing.read_text() + "# mine\n")
    before = _bytes(tmp_path)

    for argv in (("--llm", "none"), ("--embed", "ollama"), ("--embed-model", "another")):
        assert _update(tmp_path, *argv) == 1
        assert capsys.readouterr() == (
            "", "kb init: inference.toml is not as kb init writes it (it was edited by hand, or "
                "written by another version), so it is not replaced; nothing was written (move "
                "it aside, then run this again with --llm and --embed and the options of each)\n")
        assert _bytes(tmp_path) == before

    for argv in (("--database-url-env", "ORCHARD_KB_DATABASE_URL"), ("--llm", "anthropic"),
                 ("--notes", str(_notes(tmp_path)))):
        assert _update(tmp_path, *argv) == 0
    assert _update(tmp_path, "--llm", "none", "--embed", "none") == 0
    assert _bytes(tmp_path)["inference.toml"] == before["inference.toml"]

    # The way out it names.
    routing.rename(tmp_path / "old.toml")
    capsys.readouterr()
    assert _update(tmp_path, "--llm", "anthropic") == 2
    assert ("--embed must be given: kb.toml names inference.toml, which is not there"
            in capsys.readouterr().err)
    assert _update(tmp_path, "--llm", "anthropic", "--embed", "none") == 0
    assert load_routing({}, path=str(routing))["extract_entities"].provider == "anthropic"


def test_a_routing_no_answers_describe_is_left_or_refused(tmp_path, capsys):
    """One task on another provider: there is no `--llm` this file was written for."""
    _install(tmp_path, *_choice_flags("anthropic", "none"), capsys=capsys)
    routing = tmp_path / "inference.toml"
    text = routing.read_text()
    routing.write_text(text.replace('provider = "anthropic"', 'provider = "claude-cli"', 1))
    before = _bytes(tmp_path)
    for argv in (("--llm", "anthropic"), ("--llm", "none", "--embed", "ollama")):
        assert _update(tmp_path, *argv) == 1
        assert "inference.toml is not as kb init writes it" in capsys.readouterr().err
    assert _bytes(tmp_path) == before
    notes = _notes(tmp_path)
    assert _update(tmp_path, "--notes", str(notes)) == 0
    assert _config(tmp_path)["source"][0]["enrich"] is True
    assert _bytes(tmp_path)["inference.toml"] == before["inference.toml"]


def test_a_routing_file_the_config_does_not_name_is_not_overwritten_unless_it_is_its_own(
        tmp_path, capsys):
    _install(tmp_path, capsys=capsys)
    (tmp_path / "inference.toml").write_text("# my own\n")
    before = _bytes(tmp_path)
    assert _update(tmp_path, "--embed", "ollama") == 1
    assert "inference.toml is not as kb init writes it" in capsys.readouterr().err
    assert _bytes(tmp_path) == before


def test_the_routing_file_is_the_one_the_config_names(tmp_path, capsys):
    """`[files] inference` leads elsewhere: that file is changed, there, with its mode, and
    none is written beside the config. A link is followed and kept."""
    _install(tmp_path, *_choice_flags("anthropic", "none"), capsys=capsys)
    elsewhere = tmp_path / "routing" / "real.toml"
    elsewhere.parent.mkdir()
    (tmp_path / "inference.toml").rename(elsewhere)
    elsewhere.chmod(0o600)
    (elsewhere.parent / "mine.toml").symlink_to(elsewhere)
    config = tmp_path / "kb.toml"
    config.write_text(config.read_text().replace("inference.toml", "routing/mine.toml"))
    before = config.read_bytes()
    assert _update(tmp_path, "--llm", "openai-compatible", "--url", _CLOSED, "--llm-model",
                   "example-chat") == 0
    assert capsys.readouterr().out.splitlines()[:2] == ["kb.toml needs no change",
                                                        "wrote routing/mine.toml"]
    assert config.read_bytes() == before and _left(tmp_path) == ["kb.toml", "routing"]
    assert _left(elsewhere.parent) == ["mine.toml", "real.toml"]
    assert (elsewhere.parent / "mine.toml").is_symlink()
    assert elsewhere.stat().st_mode & 0o777 == 0o600
    assert load_routing({}, path=str(elsewhere))["doc_kind"].provider == "openai-compatible"


def test_a_config_that_is_a_link_stays_one(tmp_path, capsys, ollama):  # noqa: F811
    real, work = tmp_path / "dotfiles", tmp_path / "work"
    real.mkdir()
    work.mkdir()
    _install(real, capsys=capsys)
    (work / "kb.toml").symlink_to(real / "kb.toml")
    assert _update(work, "--embed", "ollama") == 0
    assert (work / "kb.toml").is_symlink() and _left(work) == ["kb.toml"]
    # The loader reads `[files]` beside the file itself, so that is where it is written.
    assert _left(real) == ["inference.toml", "kb.toml"]
    loaded = load_config(work / "kb.toml", env={}).config
    assert loaded.embedding.enabled and os.path.exists(loaded.files.inference)


# ---- the notes and the listener -----------------------------------------------------------------

def test_notes_adds_the_source_and_the_table_a_first_run_would(tmp_path, capsys):
    notes = _notes(tmp_path)
    first, host = tmp_path / "first", tmp_path / "host"
    first.mkdir()
    host.mkdir()
    wanted = _install(first, "--notes", str(notes), "--port", "3100", capsys=capsys)
    _install(host, capsys=capsys)
    assert _update(host, "--notes", str(notes), "--port", "3100") == 0
    assert _bytes(host) == wanted
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "wrote kb.toml"
    assert out[-1] == "  claude mcp add --transport http kb http://127.0.0.1:3100/mcp"
    assert _update(host, "--notes", str(notes)) == 0          # the port that is there stays
    assert _bytes(host) == wanted


def test_notes_changes_the_folder_and_enrich_of_its_own_source_only(tmp_path, capsys, ollama):  # noqa: F811
    old, new = _notes(tmp_path), tmp_path / "Neue Notizen"
    new.mkdir()
    _install(tmp_path, "--notes", str(old), capsys=capsys)
    config = tmp_path / "kb.toml"
    before = config.read_text() + (
        '\n[[source]]\nname = "tickets"\nconnector = "kb_connectors.obsidian:ObsidianAdapter"\n'
        f'enrich = false\n[source.options]\nvault = "{old}"\nlayer = "Tickets"\nstamp = false\n')
    before = before.replace("every = \"tick\"", "every = \"5m\"  # often enough", 1)
    config.write_text(before)
    assert _update(tmp_path, "--notes", str(new), "--embed", "ollama", "--port", "3200") == 0
    own, other = before.split('\n[[source]]\nname = "tickets"')
    assert config.read_text() == (
        own.replace(f'vault = "{old}"', f'vault = "{new}"')
        .replace("enrich = false", "enrich = true").replace("port = 3000", "port = 3200")
        .replace("[embedding]\nenabled = false", "[embedding]\nenabled = true")
        + '\n[[source]]\nname = "tickets"' + other
        + '\n[files]\ninference = "inference.toml"\n')
    assert "not enriched" not in capsys.readouterr().out


def test_notes_finds_its_source_by_name_wherever_it_stands(tmp_path, capsys):
    """Another folder's source, written first: `notes` is added after it, and moved to
    another folder later, and the other keeps every byte."""
    old, new = _notes(tmp_path), tmp_path / "Neue Notizen"
    new.mkdir()
    tickets = (
        '\n[[source]]\nname = "tickets"\nconnector = "kb_connectors.obsidian:ObsidianAdapter"\n'
        f'enrich = true\n[source.options]\nvault = "{tmp_path}"\nlayer = "Tickets"\nstamp = false\n')
    before = _install(tmp_path, capsys=capsys)["kb.toml"].decode() + tickets
    config = tmp_path / "kb.toml"
    config.write_text(before)
    assert _update(tmp_path, "--notes", str(old)) == 0
    added = config.read_text()
    assert added.startswith(before)
    assert [(source["name"], source["options"]["vault"]) for source in _config(tmp_path)["source"]
            ] == [("tickets", str(tmp_path)), ("notes", str(old))]
    assert _update(tmp_path, "--notes", str(new)) == 0
    assert config.read_text() == added.replace(f'vault = "{old}"', f'vault = "{new}"')


def test_a_source_named_notes_with_another_connector_is_refused(tmp_path, capsys):
    before = _install(tmp_path, capsys=capsys)["kb.toml"] + (
        b'\n[[source]]\nname = "notes"\nconnector = "kb_connectors.git:GitAdapter"\n')
    (tmp_path / "kb.toml").write_bytes(before)
    assert _update(tmp_path, "--notes", str(_notes(tmp_path))) == 1
    assert ("the source named notes in kb.toml is read by another connector"
            in capsys.readouterr().err)
    assert (tmp_path / "kb.toml").read_bytes() == before


def test_a_notes_source_that_writes_into_the_notes_is_said_and_not_changed(tmp_path, capsys):
    notes = _notes(tmp_path)
    _install(tmp_path, "--notes", str(notes), capsys=capsys)
    config = tmp_path / "kb.toml"
    config.write_text(config.read_text().replace("stamp = false", "stamp = true"))
    assert _update(tmp_path, "--notes", str(notes)) == 0
    assert "the source named notes writes an id into each note" in capsys.readouterr().out
    assert _config(tmp_path)["source"][0]["options"]["stamp"] is True


def test_a_notes_source_that_is_switched_off_is_said_and_not_changed(tmp_path, capsys):
    notes = _notes(tmp_path)
    _install(tmp_path, "--notes", str(notes), capsys=capsys)
    config = tmp_path / "kb.toml"
    config.write_text(config.read_text().replace("enrich = false", "enrich = false\nenabled = false"))
    assert _update(tmp_path, "--notes", str(notes)) == 0
    assert "the source named notes is switched off: set enabled = true" in capsys.readouterr().out
    assert _config(tmp_path)["source"][0]["enabled"] is False


def test_an_llm_switched_on_over_the_notes_is_costed_without_naming_the_folder(tmp_path, capsys,
                                                                               ollama):  # noqa: F811
    """Once, when the passes come on, and only for a source they will read."""
    notes = _notes(tmp_path)
    _install(tmp_path, "--notes", str(notes), "--embed", "ollama", capsys=capsys)
    line = f"{notes} holds 3 Markdown files: each can cost up to 5 completion calls"
    assert _update(tmp_path, "--llm", "anthropic") == 0
    assert line in capsys.readouterr().out
    assert _update(tmp_path, "--llm", "anthropic") == 0
    assert "Markdown file" not in capsys.readouterr().out
    assert _update(tmp_path, "--llm", "none") == 0
    config = tmp_path / "kb.toml"
    config.write_text(config.read_text().replace("enrich = true", "enrich = false"))
    capsys.readouterr()
    assert _update(tmp_path, "--llm", "anthropic") == 0
    out = capsys.readouterr().out
    assert "Markdown file" not in out and "not enriched: notes" in out


def test_a_source_left_out_of_enrichment_is_named_when_a_model_is_switched_on(tmp_path, capsys,
                                                                              ollama):  # noqa: F811
    _install(tmp_path, "--notes", str(_notes(tmp_path)), capsys=capsys)
    assert _update(tmp_path, "--embed", "ollama") == 0
    line = ("not enriched: notes. A model reads a source's notes only with enrich = true "
            "under its [[source]]")
    assert line in capsys.readouterr().out.splitlines()
    assert _config(tmp_path)["source"][0]["enrich"] is False
    # Said when something is switched on, not at every run, and not of a disabled source.
    assert _update(tmp_path, "--embed", "ollama") == 0
    assert line not in capsys.readouterr().out
    config = tmp_path / "kb.toml"
    config.write_text(config.read_text().replace("enrich = false",
                                                 "enrich = false\nenabled = false"))
    assert _update(tmp_path, "--llm", "anthropic") == 0
    assert "not enriched" not in capsys.readouterr().out


# ---- your Claude Code login ---------------------------------------------------------------------

def test_the_command_the_signed_out_output_names_turns_the_passes_on(tmp_path, capsys):
    """Signed out, tables added since, signed in, and the command run as it was printed,
    from a config of another name: one word changes, and `claude` is asked once more."""
    stub = write_stub_claude(tmp_path / "claude", replies=False)
    stub.signed_out()
    host = tmp_path / "host"
    host.mkdir()
    env = _claude_env(stub)
    assert _run(host, "--llm", "claude-code", "--config", "orchard.toml", env=env) == 0
    (line,) = [line for line in capsys.readouterr().out.splitlines() if "--update" in line]
    printed = line[line.index("kb init"):line.index(",")].split()[2:]
    assert printed == ["--update", "--llm", "claude-code", "--config", "orchard.toml"]
    config, routing = host / "orchard.toml", host / "inference.toml"
    routing.write_text(routing.read_text() + "# mine\n")       # its routes do not change
    mine = (config.read_text() + '\n[mcp]\nport = 3111\n\n[[source]]\nname = "recipes"\n'
            'connector = "kb_connectors.obsidian:ObsidianAdapter"\n[source.options]\n'
            f'vault = "{host}"\nlayer = "Recipes"\n')
    config.write_text(mine)
    before = routing.read_bytes()

    stub.signed_in()
    assert _run(host, *printed, env=env) == 0
    out, err = capsys.readouterr()
    assert err == "" and "claude is signed in with your Claude Code login" in out
    assert config.read_text() == mine.replace("llm_passes = false", "llm_passes = true")
    assert routing.read_bytes() == before
    assert [call["mode"] for call in stub.calls()] == ["auth status"] * 2

    # Another change neither asks `claude` nor touches the switch, signed in or not.
    stub.signed_out()
    assert _run(host, "--update", "--config", "orchard.toml", "--database-url-env",
                "ORCHARD_KB_DATABASE_URL", env=env) == 0
    assert "claude is" not in capsys.readouterr().out
    assert _config(host, "orchard.toml")["enrichment"] == {"llm_passes": True}
    assert len(stub.calls()) == 2


def test_the_passes_switched_on_by_hand_without_a_routing_file(tmp_path, capsys, ollama):  # noqa: F811
    """The engine's own routing is in force: an embedder added to it writes a routing file
    that keeps the passes on the `claude` command."""
    _install(tmp_path, capsys=capsys)
    config = tmp_path / "kb.toml"
    config.write_text(config.read_text().replace("llm_passes = false", "llm_passes = true"))
    assert _update(tmp_path, "--embed", "ollama") == 0
    routes = load_routing({}, path=str(tmp_path / "inference.toml"))
    assert (routes["doc_kind"].provider, routes["embed"].provider) == ("claude-cli",
                                                                       "openai-compatible")
    assert _config(tmp_path)["enrichment"] == {"llm_passes": True}
    assert _config(tmp_path)["files"] == {"inference": "inference.toml"}
    assert main(["config", "check", str(config)]) == 0
