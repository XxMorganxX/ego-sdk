"""`kb init`: the config a new install starts from.

Every test runs the command in a directory of its own. Most call `ego_os.init.run` with
the arguments the real parser produced, an environment that is a plain dict, and, for the
questions, an `ask` that answers from a script; one runs the installed command line as a
process with no terminal. The endpoints are loopback fakes of this suite, the keys are
plainly fake, and no test connects to a database: the command never does.
"""
import hashlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import psycopg
import pytest

from ego_os import init
from ego_os.cli import _parser, main
from ego_os.serve import SERVICES, ServeRefusal, claude_cli_warnings, start_up_checks
from kb_core.config import load_config
from kb_core.embedding import QUERY_INSTRUCTION
from kb_core.ingest.llm import load_passes, passes_for_phase
from kb_core.inference_routing import (
    EMBED,
    TASKS,
    load_embedder_config,
    load_routing,
    render_routing,
)
from tests.fake_embeddings import fake_embeddings
from tests.processes import clean_env, free_port
from tests.stub_claude import (
    FAKE_API_KEY,
    FAKE_AUTH_TOKEN,
    FAKE_TOKEN,
    STUB_EMAIL,
    in_days,
    write_stub_claude,
)
from tests.test_public_surface import KB_COMMAND

_KEY = "fake-endpoint-key-for-tests-0000"
_DSN = "postgresql://kb:fake-password-for-tests@127.0.0.1:1/nowhere"
# The preset's own address, read before the suite's fixture aims it at a closed port.
_OLLAMA_URL = init.OLLAMA_URL
_HEADER = "# The config of this ego-OS install, written by `kb init`."

# These tests call the command's own function, below its `main()`. What the engine logs
# on the way is written to the two streams as `main()` has it written, so that every
# assertion here on what the command wrote, and on what it did not, sees those lines.
pytestmark = pytest.mark.usefixtures("entry_point_logging")


def _run(directory: Path, *argv: str, env: dict | None = None, ask=None) -> int:
    """`kb init ARGV` in `directory`, with the arguments parsed as the command parses
    them. `env` is the whole environment the command sees."""
    args = _parser().parse_args(["init", *argv])
    return init.run(args, {} if env is None else env, directory, ask)


def _config(directory: Path, name: str = "kb.toml") -> dict:
    return tomllib.loads((directory / name).read_text(encoding="utf-8"))


def _left(directory: Path) -> list[str]:
    """Everything in `directory`, hidden files included."""
    return sorted(p.name for p in directory.iterdir())


class Script:
    """An `ask` that answers from a list and keeps every question it was put."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.questions: list[str] = []

    def __call__(self, question: str) -> str:
        self.questions.append(question)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


# ---- what is written ----------------------------------------------------------------------

def test_with_nothing_chosen_it_writes_a_config_with_both_switches_off(tmp_path, capsys):
    """The default install: one file, naming the engine's own variable for the database
    URL, in a schema of the engine's own, with no embedder and no LLM pass, and no routing
    file. No terminal, so nothing is asked."""
    assert _run(tmp_path) == 0
    assert _left(tmp_path) == ["kb.toml"]
    assert _config(tmp_path) == {
        "database": {"url": {"env": "KB_DATABASE_URL"}, "schema": "kb", "mode": "managed"},
        "embedding": {"enabled": False},
        "enrichment": {"llm_passes": False},
    }
    text = (tmp_path / "kb.toml").read_text(encoding="utf-8")
    # A two-line header, and one line about sources; no source, no [mcp] and no stub.
    comments = [line for line in text.splitlines() if line.startswith("#")]
    assert len(comments) == 3 and comments[0].startswith(_HEADER)
    assert "[[source]] table" in comments[2]
    assert "\n[[source]]" not in text and "[mcp]" not in text and "port" not in text

    out, err = capsys.readouterr()
    assert err == ""
    assert out.splitlines() == [
        "wrote kb.toml",
        "not set now: KB_DATABASE_URL (the database URL); set it where the kb commands run",
        "next:", "  kb config check", "  kb serve"]


_ENDPOINT_FLAGS = {
    ("openai-compatible", "openai-compatible"):
        ("--llm-model", "example-chat", "--embed-model", "example-embed"),
    ("openai-compatible", "none"): ("--llm-model", "example-chat"),
    ("anthropic", "openai-compatible"): ("--embed-model", "example-embed"),
    ("claude-code", "openai-compatible"): ("--embed-model", "example-embed"),
    ("none", "openai-compatible"): ("--embed-model", "example-embed"),
    ("openai-compatible", "ollama"): ("--llm-model", "example-chat"),
}


def _choice_flags(llm: str, embed: str) -> list[str]:
    """`--llm` and `--embed` with every other option the pair needs. The endpoint is a
    port nothing listens on, with a key variable that is not set: nothing is asked of it.
    Ollama is given neither, and is at the closed port of the suite's own fixture."""
    flags = ["--llm", llm, "--embed", embed, *_ENDPOINT_FLAGS.get((llm, embed), ())]
    if "openai-compatible" in (llm, embed) and embed != "ollama":
        flags += ["--url", f"http://127.0.0.1:{free_port()}/v1", "--key-env",
                  "ORCHARD_LLM_KEY"]
    return flags


@pytest.mark.parametrize("llm", init.LLM_CHOICES)
@pytest.mark.parametrize("embed", init.EMBED_CHOICES)
def test_every_pair_of_choices_writes_files_a_start_accepts(tmp_path, capsys, llm, embed):
    """Each `--llm` with each `--embed`. The switches say what was chosen, a routing file
    is written for every pair but none and none and routes every task where the choice
    sends it, the text is the engine's own writer's, and with the named variables set the
    start-up checks of `kb serve` pass for every service the install would run."""
    flags = ["--database-url-env", "ORCHARD_KB_DATABASE_URL", *_choice_flags(llm, embed)]
    keyed, ollama = "--key-env" in flags, embed == "ollama"
    # The one choice that asks a command on the machine: a signed-in stand-in for
    # `claude` is the only thing on the PATH the command is given.
    given = {}
    if llm == "claude-code":
        given = {"PATH": str(write_stub_claude(tmp_path / "claude", replies=False).directory)}
        tmp_path = tmp_path / "host"
        tmp_path.mkdir()
    assert _run(tmp_path, *flags, env=given) == 0
    out, err = capsys.readouterr()
    # An Ollama that does not answer is a note; nothing else is asked, so nothing is said.
    assert err.count("\n") == ollama and err.startswith("kb init: note: " if ollama else "")

    passes, embeds = llm != "none", embed != "none"
    routed = (llm, embed) != ("none", "none")
    assert _left(tmp_path) == (["inference.toml", "kb.toml"] if routed else ["kb.toml"])
    wanted = {
        "database": {"url": {"env": "ORCHARD_KB_DATABASE_URL"}, "schema": "kb",
                     "mode": "managed"},
        "embedding": {"enabled": embeds},
        "enrichment": {"llm_passes": passes},
    }
    if routed:
        wanted["files"] = {"inference": "inference.toml"}
    assert _config(tmp_path) == wanted
    assert ("wrote inference.toml" in out.splitlines()) is routed

    if routed:
        routing = tmp_path / "inference.toml"
        completion = {"none": "claude-cli", "claude-code": "claude-cli"}.get(llm, llm)
        embedder = "openai-compatible" if embeds else "local"
        routes = load_routing({}, path=str(routing))
        assert {name: route.provider for name, route in routes.items()} == {
            name: embedder if spec.kind == EMBED else completion
            for name, spec in TASKS.items()}
        url = flags[flags.index("--url") + 1] if keyed else init.OLLAMA_URL
        assert routing.read_text(encoding="utf-8") == render_routing(
            completion=completion, embed=embedder, url=url,
            api_key_env="ORCHARD_LLM_KEY" if keyed else None,
            completion_model="example-chat" if llm == "openai-compatible" else None,
            embed_model="qwen3-embedding:0.6b" if ollama else "example-embed",
            query_instruction=QUERY_INSTRUCTION if ollama else None,
            passes_off=not passes) + "\n"
        assert ("not used while [enrichment] llm_passes" in routing.read_text()) is not passes

    # The named variables, and nothing else, are reported as not set.
    named = ["ORCHARD_KB_DATABASE_URL", *(["ORCHARD_LLM_KEY"] if keyed else []),
             *(["ANTHROPIC_API_KEY"] if llm == "anthropic" else [])]
    assert [line.split()[3] for line in out.splitlines()
            if line.startswith("not set now: ")] == named
    assert ("not verified: " in out) is embeds
    assert ("use the one endpoint" in out) is (llm == "openai-compatible" and embeds)

    # A host adds its own [mcp] table (the file has none); with the variables set, the
    # start is accepted, and without the database URL it is refused by name.
    with (tmp_path / "kb.toml").open("a", encoding="utf-8") as f:
        f.write(f"\n[mcp]\nport = {free_port()}\n")
    env = {"ORCHARD_KB_DATABASE_URL": _DSN, "ORCHARD_LLM_KEY": _KEY,
           "ANTHROPIC_API_KEY": "fake-anthropic-key-for-tests-0000",
           "KB_INFERENCE_URL": f"http://127.0.0.1:{free_port()}"}
    loaded = load_config(tmp_path / "kb.toml", env=env)
    services = list(SERVICES) if passes else ["ingest", "mcp"]
    assert start_up_checks(loaded, services, env) == _DSN
    with pytest.raises(ServeRefusal, match="ORCHARD_KB_DATABASE_URL"):
        start_up_checks(loaded, services, {k: v for k, v in env.items()
                                           if k != "ORCHARD_KB_DATABASE_URL"})


def test_the_choices_are_the_ones_the_command_line_takes():
    """One list of choices: the module's tuples are what the parser offers, in order, what
    the pinned synopsis spells, and the keys of the functions that write each."""
    options = KB_COMMAND["kb init"]["options"]
    assert "--llm {" + ",".join(init.LLM_CHOICES) + "}" in options
    assert "--embed {" + ",".join(init.EMBED_CHOICES) + "}" in options
    assert tuple(init._LLM) == init.LLM_CHOICES == (
        "openai-compatible", "anthropic", "claude-code", "none")
    assert tuple(init._EMBED) == init.EMBED_CHOICES == (
        "openai-compatible", "ollama", "none")
    # `none` is last and is what an unanswered choice takes.
    args = _parser().parse_args(["init"])
    assert (args.llm, args.embed) == (None, None)


def test_the_module_loads_no_engine_code_until_it_runs(tmp_path):
    """The parser imports this module for its choices on every `kb` invocation, so it
    must cost nothing: importing it loads no part of the engine."""
    done = subprocess.run(
        [sys.executable, "-c",
         "import sys, ego_os.init, ego_os.cli; ego_os.cli._parser(); "
         "print(sorted(m for m in sys.modules if m.split('.')[0] in "
         "('kb_core', 'kb_mcp', 'kb_retrieval', 'kb_connectors', 'pydantic')))"],
        env=clean_env(tmp_path / "home"), cwd=tmp_path, capture_output=True, text=True,
        timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


# ---- questions ----------------------------------------------------------------------------

def test_at_a_terminal_it_asks_only_for_what_no_option_gave(tmp_path, capsys):
    """Every answer from the terminal: the choices by number and by name, the endpoint's
    details after them, and each listed in the order of the tuples with `none` last."""
    ask = Script("ORCHARD_KB_DATABASE_URL", "1", "openai-compatible",
                 f"http://127.0.0.1:{free_port()}/v1", "ORCHARD_LLM_KEY", "example-chat",
                 "example-embed")
    assert _run(tmp_path, ask=ask) == 0
    assert ask.answers == [] and len(ask.questions) == 7
    database, llm, embed, url, key, llm_model, embed_model = ask.questions
    assert "[KB_DATABASE_URL]" in database and "never written" in database
    def listed(question: str) -> list[str]:
        """The names a question lists, in order: the lines that start with a number."""
        return [line.split()[1] for line in question.splitlines()
                if line.startswith("  ") and line.split()[0].rstrip(".").isdigit()]

    assert listed(llm) == list(init.LLM_CHOICES)
    assert listed(embed) == list(init.EMBED_CHOICES)
    # What the Claude Code choice is for is said where the choice is listed.
    assert f"  claude-code: {init.CLAUDE_CODE_BOUNDARY}" in llm.splitlines()
    assert llm.endswith("[none]: ") and embed.endswith("[none]: ")
    # One endpoint for both, and the command says so where it asks for the address.
    assert "one endpoint serves both" in url and "a routing file names one" in url
    assert "never the key" in key and "1024" in embed_model and "LLM passes" in llm_model
    config = _config(tmp_path)
    assert config["database"]["url"] == {"env": "ORCHARD_KB_DATABASE_URL"}
    assert config["embedding"] == {"enabled": True}
    assert config["enrichment"] == {"llm_passes": True}
    block = _config(tmp_path, "inference.toml")["provider"]["openai-compatible"]
    assert block["api_key"] == {"env": "ORCHARD_LLM_KEY"}
    assert (block["completion_model"], block["model"]) == ("example-chat", "example-embed")
    assert "use the one endpoint" in capsys.readouterr().out

    # An option that was given is not asked about, and an empty answer is the default.
    other = tmp_path / "other"
    other.mkdir()
    ask = Script("", "")
    assert _run(other, "--llm", "anthropic", ask=ask) == 0
    assert len(ask.questions) == 2 and "database URL" in ask.questions[0]
    assert "What embeds" in ask.questions[1]
    assert _config(other)["database"]["url"] == {"env": "KB_DATABASE_URL"}
    assert _config(other)["embedding"] == {"enabled": False}

    # With every answer given as an option, nothing is asked at all.
    third = tmp_path / "third"
    third.mkdir()
    ask = Script()
    assert _run(third, "--database-url-env", "ORCHARD_KB_DATABASE_URL", "--llm", "none",
                "--embed", "none", ask=ask) == 0
    assert ask.questions == []


def test_what_is_not_a_name_is_asked_for_again_and_never_repeated(tmp_path, capsys):
    """A key pasted where the name of its variable belongs is not taken, not written and
    not shown again: the question is put once more, and only a name ends it."""
    ask = Script(_DSN, "ORCHARD_KB_DATABASE_URL", "none", "openai-compatible",
                 f"http://127.0.0.1:{free_port()}/v1", _KEY, "ORCHARD_EMBED_KEY",
                 "example-embed")
    assert _run(tmp_path, ask=ask) == 0
    assert ask.answers == []
    again = [q for q in ask.questions if q.startswith("That is not the name of a variable")]
    assert len(again) == 2
    out, err = capsys.readouterr()
    written = "".join((tmp_path / name).read_text() for name in ("kb.toml", "inference.toml"))
    for text in (*ask.questions, out, err, written):
        assert _KEY not in text and _DSN not in text and "fake-password" not in text
    assert _config(tmp_path)["database"]["url"] == {"env": "ORCHARD_KB_DATABASE_URL"}
    assert _config(tmp_path, "inference.toml")["provider"]["openai-compatible"][
        "api_key"] == {"env": "ORCHARD_EMBED_KEY"}

    # An empty answer for the key's variable is an endpoint that needs no key.
    keyless = tmp_path / "keyless"
    keyless.mkdir()
    with fake_embeddings() as fake:
        ask = Script("", "none", "1", fake.openai_url, "", "example-embed")
        assert _run(keyless, ask=ask) == 0
        assert ask.answers == [] and len(fake.requests) == 1
    assert "api_key" not in _config(keyless, "inference.toml")["provider"]["openai-compatible"]
    capsys.readouterr()

    # Answers that never become usable end the command, as a usage error, with nothing
    # written and nothing repeated.
    stuck = tmp_path / "stuck"
    stuck.mkdir()
    ask = Script(_KEY, _KEY, _KEY, _KEY)
    assert _run(stuck, ask=ask) == 2
    assert len(ask.questions) == 3 and _left(stuck) == []
    assert _KEY not in capsys.readouterr().err

    ask = Script("", "the best one", "7", _KEY)
    assert _run(stuck, ask=ask) == 2
    assert all(_KEY not in q and "the best one" not in q for q in ask.questions)
    err = capsys.readouterr().err
    assert "choose with --llm" in err and _KEY not in err and _left(stuck) == []


def test_without_a_terminal_a_missing_answer_is_a_usage_error_naming_its_option(tmp_path,
                                                                                 capsys):
    """No terminal: a choice nobody made is `none`, and an answer the files cannot be
    written without is a usage error that names the option to give."""
    for flags, needed in (
            (("--llm", "openai-compatible"), "--url"),
            (("--llm", "openai-compatible", "--url", "https://example.com/v1"), "--llm-model"),
            (("--embed", "openai-compatible", "--url", "https://example.com/v1"),
             "--embed-model")):
        assert _run(tmp_path, *flags) == 2
        err = capsys.readouterr().err
        assert err.startswith("usage: kb init ")
        assert f"kb init: error: {needed} is needed" in err
        assert _left(tmp_path) == []


@pytest.mark.parametrize("flags, said", [
    (("--url", "https://example.com/v1"), "--url describes the OpenAI-compatible endpoint"),
    (("--llm", "anthropic", "--key-env", "ORCHARD_LLM_KEY"), "ANTHROPIC_API_KEY"),
    (("--llm", "anthropic", "--llm-model", "example-chat"),
     "--llm-model belongs to --llm openai-compatible"),
    (("--embed", "openai-compatible", "--url", "https://example.com/v1", "--embed-model",
      "example-embed", "--llm-model", "example-chat"),
     "--llm-model belongs to --llm openai-compatible"),
    (("--llm", "openai-compatible", "--url", "https://example.com/v1", "--llm-model",
      "example-chat", "--embed-model", "example-embed"),
     "--embed-model belongs to --embed openai-compatible"),
    (("--embed-dimensions", "1024"), "--embed-dimensions belongs to --embed openai-compatible"),
    (("--llm", "openai-compatible", "--url", "example.com/v1", "--llm-model", "m"),
     "--url must be an http:// or https:// address"),
    (("--llm", "openai-compatible", "--url", "ftp://example.com/v1", "--llm-model", "m"),
     "--url must be an http:// or https:// address"),
    (("--llm", "openai-compatible", "--url", "https://example.com/v1", "--llm-model", " "),
     "--llm-model is empty"),
    (("--config", "missing/kb.toml"), "the directory missing does not exist"),
    (("--config", "inference.toml"), "give the config another name"),
])
def test_an_option_that_cannot_mean_anything_is_a_usage_error(tmp_path, capsys, flags, said):
    """An option that belongs to a choice that was not made, an address that is not one,
    a directory that is not there: status 2, the usage line, and nothing written."""
    assert _run(tmp_path, *flags) == 2
    err = capsys.readouterr().err
    assert err.startswith("usage: kb init ") and "kb init: error: " in err
    assert said in err, err
    assert _left(tmp_path) == []


def test_a_value_given_where_a_name_belongs_is_refused_and_not_repeated(tmp_path, capsys):
    """A key, a database URL or an address with a password in it, given to an option that
    takes a name or an address, is a usage error whose text does not hold what was given.
    It is said first, also when a file is in the way."""
    (tmp_path / "kb.toml").write_text("# mine\n", encoding="utf-8")
    secret_url = f"https://user:{_KEY}@example.com/v1"
    for flags, said in (
            (("--key-env", _KEY), "--key-env takes the name of an environment variable"),
            (("--database-url-env", _DSN),
             "--database-url-env takes the name of an environment variable"),
            (("--database-url-env", "1ST_URL"), "--database-url-env takes the name"),
            (("--llm", "openai-compatible", "--llm-model", "m", "--url", secret_url),
             "--url takes no user name, password")):
        assert _run(tmp_path, *flags) == 2
        out, err = capsys.readouterr()
        assert said in err and out == ""
        assert _KEY not in err and "fake-password" not in err and "1ST_URL" not in err
    assert (tmp_path / "kb.toml").read_text(encoding="utf-8") == "# mine\n"
    assert _left(tmp_path) == ["kb.toml"]

    # The parser's own refusals are usage errors too.
    for argv in (["init", "--llm", "claude"], ["init", "--embed", "local"],
                 ["init", "--embed-dimensions", "wide"], ["init", "--dir", "."],
                 ["init", "--no-probe"], ["init", "extra"]):
        with pytest.raises(SystemExit) as stopped:
            main(argv)
        assert stopped.value.code == 2
        assert "usage: kb " in capsys.readouterr().err
    assert _left(tmp_path) == ["kb.toml"]


# ---- files that are already there -----------------------------------------------------------

def test_a_file_that_exists_is_kept_unless_force_is_given(tmp_path, capsys):
    """Either file in the way refuses the whole command with status 1 and leaves both as
    they were; `--force` replaces them."""
    endpoint = ("--embed", "openai-compatible", "--url", f"http://127.0.0.1:{free_port()}/v1",
                "--key-env", "ORCHARD_EMBED_KEY", "--embed-model", "example-embed")
    (tmp_path / "kb.toml").write_text("# mine\n", encoding="utf-8")
    assert _run(tmp_path) == 1
    out, err = capsys.readouterr()
    assert err == "kb init: kb.toml already exists; nothing was written (--force replaces it)\n"
    assert out == "" and (tmp_path / "kb.toml").read_text(encoding="utf-8") == "# mine\n"

    # An option for a person's own notes: `--update` is named first, since `--force` drops
    # what they added.
    for argv in (("--notes", str(tmp_path)), ("--embed", "ollama")):
        assert _run(tmp_path, *argv) == 1
        assert capsys.readouterr() == (
            "", "kb init: kb.toml already exists; nothing was written (--update changes it and "
                "keeps what you added; --force replaces it)\n")
    assert (tmp_path / "kb.toml").read_text(encoding="utf-8") == "# mine\n"

    # The routing file alone is in the way: the config is not written either.
    (tmp_path / "kb.toml").unlink()
    (tmp_path / "inference.toml").write_text("# my routing\n", encoding="utf-8")
    assert _run(tmp_path, *endpoint) == 1
    out, err = capsys.readouterr()
    assert err == ("kb init: inference.toml already exists; nothing was written "
                   "(--force replaces it)\n")
    assert out == "" and _left(tmp_path) == ["inference.toml"]
    assert (tmp_path / "inference.toml").read_text(encoding="utf-8") == "# my routing\n"

    # A config that uses no routing file does not touch the one that is there, and says so.
    assert _run(tmp_path) == 0
    out = capsys.readouterr().out
    assert "inference.toml was already there and is left as it is" in out
    assert (tmp_path / "inference.toml").read_text(encoding="utf-8") == "# my routing\n"
    assert "files" not in _config(tmp_path)

    assert _run(tmp_path, *endpoint) == 1
    capsys.readouterr()
    assert _run(tmp_path, *endpoint, "--force") == 0
    assert capsys.readouterr().out.splitlines()[:2] == ["wrote kb.toml", "wrote inference.toml"]
    assert _config(tmp_path)["embedding"] == {"enabled": True}
    assert load_embedder_config({}, path=str(tmp_path / "inference.toml")).model == "example-embed"
    assert _left(tmp_path) == ["inference.toml", "kb.toml"]


def test_config_names_the_file_to_write_and_kb_config_is_only_mentioned(tmp_path, capsys):
    """`--config` is where the config is written, with the routing file beside it, and the
    next commands carry it. `KB_CONFIG` is not read to decide anything: when it names
    another file, one line says the kb commands read that one."""
    (tmp_path / "conf").mkdir()
    flags = ("--config", "conf/orchard.toml", "--embed", "openai-compatible", "--url",
             f"http://127.0.0.1:{free_port()}/v1", "--key-env", "ORCHARD_EMBED_KEY",
             "--embed-model", "example-embed")
    assert _run(tmp_path, *flags) == 0
    assert _left(tmp_path) == ["conf"]
    assert _left(tmp_path / "conf") == ["inference.toml", "orchard.toml"]
    assert _config(tmp_path / "conf", "orchard.toml")["files"] == {"inference": "inference.toml"}
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == ["wrote conf/orchard.toml", "wrote conf/inference.toml"]
    assert lines[-3:] == ["next:", "  kb config check --config conf/orchard.toml",
                          "  kb serve --config conf/orchard.toml"]
    assert not any("KB_CONFIG" in line for line in lines)
    # The file it wrote is the one the loader reads its routing beside.
    loaded = load_config(tmp_path / "conf" / "orchard.toml", env={})
    assert loaded.config.files.inference is not None

    other = tmp_path / "elsewhere.toml"
    assert _run(tmp_path, env={"KB_CONFIG": str(other)}) == 0
    lines = capsys.readouterr().out.splitlines()
    assert (f"KB_CONFIG names another file ({other}): the kb commands read that one, not "
            "the file written here, unless --config is given") in lines
    assert lines[-2:] == ["  kb config check --config kb.toml", "  kb serve --config kb.toml"]
    assert not other.exists()

    # Naming the file that was written is nothing to mention.
    assert _run(tmp_path, "--force", env={"KB_CONFIG": str(tmp_path / "kb.toml")}) == 0
    lines = capsys.readouterr().out.splitlines()
    assert not any("KB_CONFIG" in line for line in lines)
    assert lines[-2:] == ["  kb config check", "  kb serve"]


# ---- the embedding model's width ------------------------------------------------------------

def _embed_flags(url: str, *more: str) -> tuple[str, ...]:
    return ("--embed", "openai-compatible", "--url", url, "--key-env", "ORCHARD_EMBED_KEY",
            "--embed-model", "example-embed", *more)


def test_a_stated_width_other_than_1024_is_refused_before_anything_is_asked(tmp_path, capsys):
    """`--embed-dimensions` is the model's width as the operator knows it. Any number but
    the width of the columns is refused in one line of its own, with status 1, and the
    endpoint is never asked; the right number changes nothing."""
    with fake_embeddings() as fake:
        env = {"ORCHARD_EMBED_KEY": _KEY}
        for width in ("768", "1536", "0"):
            assert _run(tmp_path, *_embed_flags(fake.openai_url, "--embed-dimensions", width),
                        env=env) == 1
            out, err = capsys.readouterr()
            assert out == "" and err.count("\n") == 1
            assert err.startswith("kb init: every vector column is 1024 wide")
            assert f"{width} values" in err and "nothing was written" in err
            assert _left(tmp_path) == [] and fake.requests == []

        assert _run(tmp_path, *_embed_flags(fake.openai_url, "--embed-dimensions", "1024"),
                    env=env) == 0
        assert len(fake.requests) == 1
        assert _config(tmp_path, "inference.toml")["provider"]["openai-compatible"][
            "dimensions"] == 1024


def test_a_vector_of_the_right_width_verifies_the_model(tmp_path, capsys):
    """The key variable is set, so the endpoint is asked for one vector of one fixed
    text, with the key, through the engine's client. 1024 values: the files are written
    and nothing is said about an unverified width. The key is in no file and no output."""
    with fake_embeddings() as fake:
        assert _run(tmp_path, *_embed_flags(fake.openai_url),
                    env={"ORCHARD_EMBED_KEY": _KEY, "KB_DATABASE_URL": _DSN}) == 0
        (request,) = fake.requests
    assert request["path"] == "/v1/embeddings"
    assert request["headers"]["Authorization"] == f"Bearer {_KEY}"
    assert request["body"]["model"] == "example-embed" and len(request["body"]["input"]) == 1
    out, err = capsys.readouterr()
    assert err == ""
    assert out.splitlines() == ["wrote kb.toml", "wrote inference.toml", "next:",
                                "  kb config check", "  kb serve"]
    written = (tmp_path / "kb.toml").read_text() + (tmp_path / "inference.toml").read_text()
    for text in (out, written):
        assert _KEY not in text and _DSN not in text and "fake-password" not in text

    # An endpoint that needs no key is asked too, and sent none.
    keyless = tmp_path / "keyless"
    keyless.mkdir()
    with fake_embeddings() as fake:
        assert _run(keyless, "--embed", "openai-compatible", "--url", fake.openai_url,
                    "--embed-model", "example-embed", env={}) == 0
        (request,) = fake.requests
    assert "Authorization" not in request["headers"]
    assert "not verified" not in capsys.readouterr().out
    assert "api_key" not in _config(keyless, "inference.toml")["provider"]["openai-compatible"]


@pytest.mark.parametrize("settings, said", [
    ({"dimensions": 768}, "answered a one-text embed with a vector of 768 values; every "
                          "stored vector has 1024"),
    ({"dimensions": 1536}, "a vector of 1536 values"),
    ({"status": 400}, "rejected a one-text embed (HTTP 400)"),
    ({"status": 401}, "rejected a one-text embed (HTTP 401)"),
    ({"status": 403}, "rejected a one-text embed (HTTP 403)"),
    ({"status": 404}, "rejected a one-text embed (HTTP 404)"),
])
def test_an_endpoint_that_rejects_the_embed_or_answers_another_width_writes_nothing(
        tmp_path, capsys, settings, said):
    """A model whose vectors are not 1024 wide, and an endpoint that turns the request
    down, would only fail at the first start: the command refuses with status 1 and one
    line that names the address and the width or the status, and leaves no file. What the
    endpoint said back, the key included, is not printed."""
    with fake_embeddings(echo_auth=True, **settings) as fake:
        assert _run(tmp_path, *_embed_flags(fake.openai_url),
                    env={"ORCHARD_EMBED_KEY": _KEY}) == 1
        assert len(fake.requests) == 1
        address = f"{fake.openai_url}/embeddings"
    out, err = capsys.readouterr()
    assert out == "" and err.count("\n") == 1
    assert err.startswith(f"kb init: {address} ") and said in err
    assert "nothing was written" in err and _KEY not in err
    assert _left(tmp_path) == []


def test_an_endpoint_that_gives_no_vector_is_a_note_and_the_width_is_not_verified(tmp_path,
                                                                                  capsys):
    """Nothing listening, and an endpoint that fails without rejecting: the files are
    written, one note says no vector came back, and one line says the width was not
    verified and that `kb serve` verifies it at start. The same line, and no request at
    all, when the key variable is not set."""
    unverified = ("not verified: the width of the vectors example-embed returns. Every "
                  "vector column is 1024 wide; kb serve verifies the model at start and "
                  "refuses another width")
    closed = tmp_path / "closed"
    closed.mkdir()
    assert _run(closed, *_embed_flags(f"http://127.0.0.1:{free_port()}/v1"),
                env={"ORCHARD_EMBED_KEY": _KEY}) == 0
    out, err = capsys.readouterr()
    assert err.count("\n") == 1
    assert err.startswith("kb init: note: the embedding endpoint gave no vector")
    assert unverified in out.splitlines() and _KEY not in out + err
    assert _left(closed) == ["inference.toml", "kb.toml"]

    failing = tmp_path / "failing"
    failing.mkdir()
    with fake_embeddings(status=500, echo_auth=True) as fake:
        assert _run(failing, *_embed_flags(fake.openai_url),
                    env={"ORCHARD_EMBED_KEY": _KEY}) == 0
        assert len(fake.requests) == 1
    out, err = capsys.readouterr()
    assert err.startswith("kb init: note: ") and unverified in out.splitlines()
    assert _KEY not in out + err and _left(failing) == ["inference.toml", "kb.toml"]

    unset = tmp_path / "unset"
    unset.mkdir()
    with fake_embeddings(dimensions=768) as fake:
        for env in ({}, {"ORCHARD_EMBED_KEY": "  "}):
            assert _run(unset, *_embed_flags(fake.openai_url), "--force", env=env) == 0
            out, err = capsys.readouterr()
            assert err == "" and unverified in out.splitlines()
            assert ("not set now: ORCHARD_EMBED_KEY (the key of the OpenAI-compatible "
                    "endpoint); set it where the kb commands run") in out.splitlines()
        assert fake.requests == []

    # An endpoint that only completes is never asked anything.
    chat = tmp_path / "chat"
    chat.mkdir()
    with fake_embeddings(status=401) as fake:
        assert _run(chat, "--llm", "openai-compatible", "--url", fake.openai_url, "--key-env",
                    "ORCHARD_LLM_KEY", "--llm-model", "example-chat",
                    env={"ORCHARD_LLM_KEY": _KEY}) == 0
        assert fake.requests == []
    out, err = capsys.readouterr()
    assert err == "" and "not verified" not in out and "not set now: ORCHARD_LLM_KEY" not in out


# ---- Ollama --------------------------------------------------------------------------------
#
# `--embed ollama` is a preset over the OpenAI-compatible endpoint. Its address is a
# constant, aimed at a closed port for every test (`tests/conftest.py`); a test that wants
# an answer aims it at the fake, or gives the fake as `--url`.

_OLLAMA_PLAIN = """\
[provider.openai-compatible]
url = "{url}"
model = "qwen3-embedding:0.6b"    # the embedding model
dimensions = 1024    # the width of every vector column
"""


@pytest.fixture
def ollama(monkeypatch):
    """A fake at the address the preset uses."""
    with fake_embeddings() as fake:
        monkeypatch.setattr(init, "OLLAMA_URL", fake.openai_url)
        yield fake


def _block(directory: Path) -> dict:
    return _config(directory, "inference.toml")["provider"]["openai-compatible"]


def test_ollama_needs_no_other_option(tmp_path, capsys, ollama):
    """`--embed ollama` alone: Ollama's own address, the model the engine's instruction
    was made for, its width and that instruction, and no key. One text is embedded there
    to verify the width, without a key."""
    assert (_OLLAMA_URL, init.OLLAMA_MODEL) == ("http://127.0.0.1:11434/v1",
                                                "qwen3-embedding:0.6b")
    assert _run(tmp_path, "--embed", "ollama", env={"KB_DATABASE_URL": _DSN}) == 0
    assert capsys.readouterr() == ("wrote kb.toml\nwrote inference.toml\n"
                                   "next:\n  kb config check\n  kb serve\n", "")
    (request,) = ollama.requests
    assert request["body"]["model"] == "qwen3-embedding:0.6b"
    assert "Authorization" not in request["headers"]

    assert _config(tmp_path)["embedding"] == {"enabled": True}
    assert _config(tmp_path)["enrichment"] == {"llm_passes": False}
    assert _OLLAMA_PLAIN.format(url=ollama.openai_url) in (
        tmp_path / "inference.toml").read_text(encoding="utf-8")
    assert _block(tmp_path) == {
        "url": ollama.openai_url, "model": "qwen3-embedding:0.6b", "dimensions": 1024,
        "query_instruction": QUERY_INSTRUCTION}
    # Search asks in the form the model was trained on, and calls no score strong or weak.
    embedder = load_embedder_config({}, path=str(tmp_path / "inference.toml"))
    assert embedder.query_instruction_version == "instructed-v1"
    assert embedder.thresholds is None


def test_at_a_terminal_ollama_is_asked_nothing_more(tmp_path, capsys, ollama):
    """Neither its address nor its model is asked for, nor a key. With the LLM passes on
    an OpenAI-compatible endpoint the one endpoint is Ollama, and the question for their
    model says so."""
    ask = Script("", "none", "ollama")
    assert _run(tmp_path, ask=ask) == 0
    assert len(ask.questions) == 3 and "  2. ollama " in ask.questions[2]

    ask = Script("", "openai-compatible", "2", "example-chat")
    assert _run(tmp_path, "--force", ask=ask) == 0
    assert ask.answers == [] and len(ask.questions) == 4
    assert f"Ollama at {ollama.openai_url}" in ask.questions[3]
    assert _block(tmp_path)["completion_model"] == "example-chat"


def test_the_one_command_setup_asks_nothing_at_a_terminal(tmp_path, capsys, ollama):
    """The quickstart's line, pasted with the next command under it: a question would take
    that command for its answer. An option still names another variable."""
    line = ("--notes", str(_notes(tmp_path)), "--llm", "none", "--embed", "ollama")
    ask = Script()
    assert _run(tmp_path, *line, ask=ask) == 0
    assert _run(tmp_path, "--force", *line[2:], ask=ask) == 0
    assert ask.questions == []
    assert _config(tmp_path)["database"]["url"] == {"env": "KB_DATABASE_URL"}
    assert _run(tmp_path, "--force", *line, "--database-url-env", "ORCHARD_KB_URL", ask=ask) == 0
    assert _config(tmp_path)["database"]["url"] == {"env": "ORCHARD_KB_URL"}


def test_an_address_and_a_model_replace_the_preset_s(tmp_path, capsys):
    with fake_embeddings() as fake:
        assert _run(tmp_path, "--embed", "ollama", "--url", fake.openai_url, "--embed-model",
                    "qwen3-embedding:4b", "--embed-dimensions", "1024") == 0
        assert [r["body"]["model"] for r in fake.requests] == ["qwen3-embedding:4b"]
    assert capsys.readouterr().err == ""
    assert (_block(tmp_path)["url"], _block(tmp_path)["model"]) == (
        fake.openai_url, "qwen3-embedding:4b")


@pytest.mark.parametrize("model, instructed", [
    ("qwen3-embedding", True), ("qwen3-embedding:8b", True),
    ("orchard/qwen3-embedding:0.6b", True),
    ("models.example.com:5000/orchard/qwen3-embedding", True),
    ("Qwen3-Embedding:0.6b", True), ("orchard/Qwen3-Embedding-0.6B:Q8_0", True),
    ("models.example.com/orchard/Qwen3-Embedding-0.6B-GGUF:Q8_0", True),
    ("example-embed", False), ("qwen3-embedding-tuned:1b", False), ("qwen3:0.6b", False),
    ("qwen3-embedding/example-embed", False)])
def test_the_instruction_is_written_for_its_own_family_of_models_only(tmp_path, capsys, ollama,
                                                                      model, instructed):
    """Another model gets no instruction made for this one, and one line says that its
    queries are embedded as typed."""
    assert _run(tmp_path, "--embed", "ollama", "--embed-model", model) == 0
    assert _block(tmp_path).get("query_instruction") == (
        QUERY_INSTRUCTION if instructed else None)
    said = [line for line in capsys.readouterr().out.splitlines() if "as typed" in line]
    assert len(said) == (not instructed) and all(model in line for line in said)

    # The same model named on the general endpoint is the host's to instruct.
    assert _run(tmp_path, "--force", "--embed", "openai-compatible", "--url",
                ollama.openai_url, "--embed-model", model) == 0
    assert "query_instruction" not in _block(tmp_path)
    assert "as typed" not in capsys.readouterr().out


def test_an_ollama_that_is_not_running_is_a_note_with_the_fix(tmp_path, capsys):
    """The files are right whether or not Ollama is up, so they are written; the note is
    one line that holds both commands, and the width is said not to be verified."""
    assert _run(tmp_path, "--embed", "ollama") == 0
    out, err = capsys.readouterr()
    assert err.count("\n") == 1
    assert err.startswith(f"kb init: note: Ollama at {init.OLLAMA_URL} gave no vector")
    assert "`ollama serve`" in err and "`ollama pull qwen3-embedding:0.6b`" in err
    assert "not verified: the width of the vectors qwen3-embedding:0.6b returns" in out
    assert _left(tmp_path) == ["inference.toml", "kb.toml"]


def test_a_model_ollama_does_not_have_is_a_note_with_the_command_that_pulls_it(
        tmp_path, capsys, ollama):
    """Ollama answers 404 for a model that is not pulled. For the preset that is one
    command away, so it stops nothing here."""
    ollama.status = 404
    assert _run(tmp_path, "--embed", "ollama", "--embed-model", "example-embed") == 0
    out, err = capsys.readouterr()
    assert err.count("\n") == 1
    assert err.startswith(f"kb init: note: Ollama at {ollama.openai_url} does not have the "
                          "model example-embed (HTTP 404)")
    assert "`ollama pull example-embed`" in err and "ollama serve" not in err
    assert "not verified: " in out and _left(tmp_path) == ["inference.toml", "kb.toml"]


@pytest.mark.parametrize("settings, said", [
    ({"dimensions": 768}, "a vector of 768 values"), ({"status": 400}, "(HTTP 400)"),
    ({"status": 401}, "(HTTP 401)"), ({"status": 403}, "(HTTP 403)")])
def test_every_other_refusal_of_an_embed_stops_the_preset_too(tmp_path, capsys, ollama,
                                                              settings, said):
    for name, value in settings.items():
        setattr(ollama, name, value)
    assert _run(tmp_path, "--embed", "ollama") == 1
    out, err = capsys.readouterr()
    assert out == "" and err.count("\n") == 1 and said in err
    assert "nothing was written (check --url and --embed-model)" in err
    assert _left(tmp_path) == []


def test_the_llm_passes_and_ollama_share_the_one_endpoint(tmp_path, capsys, ollama):
    """`--llm openai-compatible` with `--embed ollama` is Ollama for both, and the output
    says so. Its own address may be given; any other names a second endpoint, which a
    routing file cannot hold."""
    both = ("--llm", "openai-compatible", "--llm-model", "example-chat", "--embed", "ollama")
    for given in ((), ("--url", ollama.openai_url), ("--url", ollama.openai_url + "/")):
        assert _run(tmp_path, "--force", *both, *given) == 0
        assert (f"the LLM passes and the embedder use the one endpoint, Ollama at "
                f"{ollama.openai_url}") in capsys.readouterr().out
        assert _block(tmp_path)["url"] == ollama.openai_url
        assert _block(tmp_path)["completion_model"] == "example-chat"
        assert _block(tmp_path)["model"] == "qwen3-embedding:0.6b"

    other = tmp_path / "other"
    other.mkdir()
    asked = len(ollama.requests)
    assert _run(other, *both, "--url", "https://example.com/v1") == 1
    out, err = capsys.readouterr()
    assert out == "" and err.count("\n") == 1 and err.startswith("kb init: ")
    assert ollama.openai_url in err and "nothing was written" in err
    assert _left(other) == [] and len(ollama.requests) == asked


@pytest.mark.parametrize("llm", [(), ("--llm", "none"), ("--llm", "anthropic"),
                                 ("--llm", "claude-code"),
                                 ("--llm", "openai-compatible", "--llm-model", "example-chat")])
def test_ollama_takes_no_key(tmp_path, capsys, llm):
    """A key belongs to an endpoint that has one. With the passes on the same endpoint
    too: that endpoint is Ollama."""
    assert _run(tmp_path, *llm, "--embed", "ollama", "--key-env", "ORCHARD_LLM_KEY") == 2
    assert "kb init: error: --key-env belongs to openai-compatible" in capsys.readouterr().err
    assert _left(tmp_path) == []


@pytest.mark.parametrize("flags, said", [
    (("--llm-model", "example-chat"), "--llm-model belongs to --llm openai-compatible"),
    (("--llm", "openai-compatible"), "--llm-model is needed"),
    (("--embed-model", " "), "--embed-model is empty"),
    (("--url", "example.com/v1"), "--url must be an http:// or https:// address"),
    (("--url", "http://example.com:11434"), "--url must end in /v1"),
])
def test_an_option_the_preset_cannot_take_is_a_usage_error(tmp_path, capsys, flags, said):
    assert _run(tmp_path, "--embed", "ollama", *flags) == 2
    err = capsys.readouterr().err
    assert err.startswith("usage: kb init ") and said in err, err
    assert _left(tmp_path) == []


def test_a_stated_width_is_held_for_the_preset_too(tmp_path, capsys, ollama):
    assert _run(tmp_path, "--embed", "ollama", "--embed-dimensions", "768") == 1
    assert "every vector column is 1024 wide" in capsys.readouterr().err
    assert _left(tmp_path) == [] and ollama.requests == []


# ---- your Claude Code login ---------------------------------------------------------------
#
# `--llm claude-code` asks the `claude` command whether it is signed in. Every test hands
# the command an environment of its own whose PATH holds the stub of `tests.stub_claude`
# (or no `claude` at all); none reaches the `claude` on the suite's PATH, which is the
# tripwire.

_CREDENTIALS = (FAKE_TOKEN, FAKE_API_KEY, FAKE_AUTH_TOKEN)
_SIGN_IN_WAYS = [
    "two ways to sign in:",
    "  claude auth login",
    "  claude setup-token   (on a machine with a browser; then set CLAUDE_CODE_OAUTH_TOKEN "
    "in the environment of the user that runs kb serve)",
    "once signed in, turn the passes on: set llm_passes = true under [enrichment] in the "
    "kb.toml",
    "  (or run kb init --update --llm claude-code, which does it for you and keeps "
    "everything else in the file)",
]


def _claude_env(stub=None, **more: str) -> dict:
    path = "/usr/bin:/bin" if stub is None else f"{stub.directory}:/usr/bin:/bin"
    return {"PATH": path, **more}


def _completion_routes(directory: Path) -> set:
    routes = load_routing({}, path=str(directory / "inference.toml"))
    assert routes["embed"].provider == "local"
    return {(name, route.provider) for name, route in routes.items()
            if TASKS[name].kind != EMBED}


@pytest.mark.parametrize("method, expires, said", [
    ("claude.ai", None, "claude is signed in with your Claude Code login"),
    ("claude.ai", "in-20-days",
     "claude is signed in with your Claude Code login; the sign-in ends on "),
    ("oauth_token", None,
     "claude is signed in with a token from the environment (CLAUDE_CODE_OAUTH_TOKEN)"),
])
def test_claude_code_signed_in_turns_the_passes_on_and_routes_them_to_the_cli(
        tmp_path, capsys, method, expires, said):
    """Signed in, by a browser login or by a token: the routing sends the ten completion
    tasks to claude-cli, the passes are on, one line says which way, and the config is
    one `kb config check` accepts."""
    stub = write_stub_claude(tmp_path / "claude", replies=False)
    ends = in_days(20) if expires else None
    stub.signed_in(method=method, expires=ends)
    host = tmp_path / "host"
    host.mkdir()
    env = _claude_env(stub, CLAUDE_CODE_OAUTH_TOKEN=FAKE_TOKEN, ANTHROPIC_API_KEY=FAKE_API_KEY,
                      ANTHROPIC_AUTH_TOKEN=FAKE_AUTH_TOKEN)

    assert _run(host, "--llm", "claude-code", "--embed", "none", env=env) == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert out.splitlines() == [
        "wrote kb.toml",
        "wrote inference.toml",
        init.CLAUDE_CODE_BOUNDARY,
        said + (ends[:10] if ends else ""),
        f"the LLM passes are on and run through the claude command ({stub.path}), as the "
        "user that runs kb serve",
        "not set now: KB_DATABASE_URL (the database URL); set it where the kb commands run",
        "next:", "  kb config check", "  kb serve"]

    assert _config(host) == {
        "database": {"url": {"env": "KB_DATABASE_URL"}, "schema": "kb", "mode": "managed"},
        "embedding": {"enabled": False},
        "enrichment": {"llm_passes": True},
        "files": {"inference": "inference.toml"},
    }
    routes = _completion_routes(host)
    assert len(routes) == 10 and {provider for _, provider in routes} == {"claude-cli"}
    text = (host / "inference.toml").read_text(encoding="utf-8")
    assert text == render_routing(completion="claude-cli", embed="local") + "\n"
    assert "not used while [enrichment] llm_passes" not in text
    assert main(["config", "check", str(host / "kb.toml")]) == 0
    assert capsys.readouterr().out.startswith("ok: ")

    # The command was asked once, with the token and without either key, and for nothing
    # else; and nothing said or written holds a credential or the account's address.
    assert stub.calls() == [
        {"mode": "auth status", "token": "expected", "bare": False, "anthropic": []}]
    written = "".join(path.read_text() for path in host.iterdir())
    for secret in (*_CREDENTIALS, STUB_EMAIL):
        assert secret not in out + err + written


def test_claude_code_says_an_end_of_sign_in_within_a_day_as_the_commands_own(tmp_path, capsys):
    """A browser login whose end the command gives less than a day ahead. The passes go
    on, because the command says it is signed in, and the line says what the command
    gives without calling it the day the sign-in ends: a date that close has not been
    observed to be that."""
    stub = write_stub_claude(tmp_path / "claude", replies=False)
    ends = in_days(0.4)
    stub.signed_in(expires=ends)
    host = tmp_path / "host"
    host.mkdir()

    assert _run(host, "--llm", "claude-code", "--embed", "none", env=_claude_env(stub)) == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert ("claude is signed in with your Claude Code login; claude gives an end of "
            f"sign-in less than a day ahead, or past ({ends[:10]}): if that is the end of "
            "this sign-in, sign in again") in out.splitlines()
    assert "the sign-in ends on" not in out
    assert _config(host)["enrichment"] == {"llm_passes": True}


@pytest.mark.parametrize("state, said", [
    ("missing", "the claude command was not found on PATH (install Claude Code, or name the "
                "command with KB_CLAUDE_CLI_BIN)"),
    ("signed-out", "the claude command is signed out"),
    ("unreadable", "the claude command did not say whether it is signed in"),
])
def test_claude_code_without_a_sign_in_enables_nothing_and_says_how_to_sign_in(
        tmp_path, capsys, state, said):
    """Not found, signed out, or unreadable: both ways to sign in are printed, the files
    are written with the passes off and the completion routes marked as not in use, and
    the exit status is 0. Nothing is switched on that would fail."""
    stub = None
    if state != "missing":
        stub = write_stub_claude(tmp_path / "claude", replies=False)
        if state == "signed-out":
            stub.signed_out()
        else:
            stub.auth("Error: something broke\n", exit_status=1)
    host = tmp_path / "host"
    host.mkdir()

    assert _run(host, "--llm", "claude-code", env=_claude_env(stub)) == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert out.splitlines() == [
        "wrote kb.toml",
        "wrote inference.toml",
        init.CLAUDE_CODE_BOUNDARY,
        f"{said}: the LLM passes are written off ([enrichment] llm_passes = false), so "
        "nothing is switched on that would fail",
        *_SIGN_IN_WAYS,
        "not set now: KB_DATABASE_URL (the database URL); set it where the kb commands run",
        "next:", "  kb config check", "  kb serve"]

    config = _config(host)
    assert config["enrichment"] == {"llm_passes": False}
    assert config["embedding"] == {"enabled": False}
    assert config["files"] == {"inference": "inference.toml"}
    routes = _completion_routes(host)
    assert len(routes) == 10 and {provider for _, provider in routes} == {"claude-cli"}
    text = (host / "inference.toml").read_text(encoding="utf-8")
    assert text == render_routing(completion="claude-cli", embed="local",
                                  passes_off=True) + "\n"
    assert "not used while [enrichment] llm_passes" in text
    assert main(["config", "check", str(host / "kb.toml")]) == 0
    capsys.readouterr()

    # With the passes off a start runs the two services that make no model call, and the
    # start-up checks pass: nothing would fail.
    with (host / "kb.toml").open("a", encoding="utf-8") as f:
        f.write(f"\n[mcp]\nport = {free_port()}\n")
    env = {"KB_DATABASE_URL": _DSN, "KB_INFERENCE_URL": f"http://127.0.0.1:{free_port()}"}
    assert start_up_checks(load_config(host / "kb.toml", env=env), ["ingest", "mcp"],
                           env) == _DSN


def test_claude_code_once_signed_in_the_switch_alone_turns_the_passes_on(tmp_path, capsys):
    """The first way the signed-out output names: the
    host has added a source and an `[mcp]` table since, signs in, and sets the one key.
    The file still loads, both tables are there, and the start-up checks pass with the
    passes on and `claude` asked. The second way is held in `test_init_update`."""
    stub = write_stub_claude(tmp_path / "claude", replies=False)
    stub.signed_out()
    host = tmp_path / "host"
    host.mkdir()
    env = _claude_env(stub)
    assert _run(host, "--llm", "claude-code", env=env) == 0
    out = capsys.readouterr().out
    assert "set llm_passes = true under [enrichment] in the kb.toml" in out
    assert "run kb init --update --llm claude-code, which does it for you" in out

    config = host / "kb.toml"
    text = config.read_text(encoding="utf-8")
    assert text.count("llm_passes = false") == 1
    config.write_text(
        text.replace("llm_passes = false", "llm_passes = true")
        + f'\n[mcp]\nport = {free_port()}\n\n[[source]]\nname = "notes"\n'
          'connector = "kb_connectors.obsidian:ObsidianAdapter"\n'
          f'[source.options]\nvault = "{host}"\nlayer = "Notes"\nstamp = false\n',
        encoding="utf-8")
    stub.signed_in()

    run_env = {**env, "KB_DATABASE_URL": _DSN}
    loaded = load_config(config, env=run_env)
    assert loaded.config.enrichment.llm_passes is True
    assert [source.name for source in loaded.config.sources] == ["notes"]
    assert start_up_checks(loaded, list(SERVICES), run_env) == _DSN
    assert claude_cli_warnings(loaded, run_env) == []
    assert stub.calls()[-1]["mode"] == "auth status"


def test_claude_code_run_again_with_force_once_signed_in_turns_the_passes_on(tmp_path, capsys):
    stub = write_stub_claude(tmp_path / "claude", replies=False)
    stub.signed_out()
    host = tmp_path / "host"
    host.mkdir()
    env = _claude_env(stub)
    assert _run(host, "--llm", "claude-code", env=env) == 0
    assert _config(host)["enrichment"] == {"llm_passes": False}

    stub.signed_in()
    assert _run(host, "--llm", "claude-code", env=env) == 1          # the files are there
    assert "already exists" in capsys.readouterr().err
    assert _config(host)["enrichment"] == {"llm_passes": False}
    assert _run(host, "--llm", "claude-code", "--force", env=env) == 0
    assert _config(host)["enrichment"] == {"llm_passes": True}
    assert "not used while [enrichment] llm_passes" not in (
        host / "inference.toml").read_text(encoding="utf-8")
    # Asked once per run that got as far as the choice: a refused run asks nothing.
    assert [call["mode"] for call in stub.calls()] == ["auth status"] * 2


def test_claude_code_with_an_embedding_endpoint_shares_nothing_with_it(tmp_path, capsys):
    """The Claude Code choice beside an embedder: `--url` and `--key-env` are the
    embedder's, the completion tasks go to claude-cli, and `embed` to the endpoint."""
    stub = write_stub_claude(tmp_path / "claude", replies=False)
    host = tmp_path / "host"
    host.mkdir()
    assert _run(host, "--llm", "claude-code", "--embed", "openai-compatible", "--url",
                f"http://127.0.0.1:{free_port()}/v1", "--key-env", "ORCHARD_EMBED_KEY",
                "--embed-model", "example-embed", env=_claude_env(stub)) == 0
    out = capsys.readouterr().out
    assert "claude is signed in with your Claude Code login" in out
    assert "not set now: ORCHARD_EMBED_KEY" in out and "use the one endpoint" not in out
    routes = load_routing({}, path=str(host / "inference.toml"))
    assert {route.provider for name, route in routes.items()
            if TASKS[name].kind != EMBED} == {"claude-cli"}
    assert routes["embed"].provider == "openai-compatible"
    assert _config(host)["enrichment"] == {"llm_passes": True}
    assert _config(host)["embedding"] == {"enabled": True}
    assert load_embedder_config({}, path=str(host / "inference.toml")).api_key.env_name == (
        "ORCHARD_EMBED_KEY")


@pytest.mark.parametrize("flags, said", [
    (("--llm-model", "example-chat"), "--llm-model belongs to --llm openai-compatible"),
    (("--key-env", "ORCHARD_LLM_KEY"), "the claude command has no key to name"),
    (("--url", "https://example.com/v1"), "--url describes the OpenAI-compatible endpoint"),
])
def test_claude_code_takes_no_model_key_or_address_of_its_own(tmp_path, capsys, flags, said):
    """An option of another choice is a usage error, and the command is not even asked."""
    stub = write_stub_claude(tmp_path / "claude", replies=False)
    host = tmp_path / "host"
    host.mkdir()
    assert _run(host, "--llm", "claude-code", *flags, env=_claude_env(stub)) == 2
    assert said in capsys.readouterr().err
    assert _left(host) == [] and stub.calls() == []


def test_the_boundary_is_said_wherever_the_claude_code_choice_is_shown(tmp_path, capsys):
    """One sentence, in three places: the list of choices at a terminal, the help of
    `--llm`, and the output when the choice is made (the two tests above). And no question
    asks for a token: the choice needs no answer at all."""
    boundary = init.CLAUDE_CODE_BOUNDARY
    assert boundary == (
        "Your Claude Code login is for your own KB (your data, on a machine or container "
        "you run, for your own agents); a product or service that serves other people "
        "uses an API key (--llm anthropic or --llm openai-compatible).")

    with pytest.raises(SystemExit) as stopped:
        _parser().parse_args(["init", "--help"])
    assert stopped.value.code == 0
    shown = capsys.readouterr().out
    # The help is wrapped to the terminal, and a wrap may fall after a hyphen.
    assert "".join(boundary.split()) in "".join(shown.split())
    assert "--llm {openai-compatible,anthropic,claude-code,none}" in shown

    stub = write_stub_claude(tmp_path / "claude", replies=False)
    stub.signed_out()
    host = tmp_path / "host"
    host.mkdir()
    ask = Script("", "claude-code", "")
    assert _run(host, env=_claude_env(stub), ask=ask) == 0
    assert ask.answers == [] and len(ask.questions) == 3
    assert f"  claude-code: {boundary}" in ask.questions[1].splitlines()
    # Asked: the variable of the database URL, and the two choices. Never a token, never
    # a key, and nothing after the choice was made.
    assert "database URL" in ask.questions[0] and "What embeds" in ask.questions[2]
    for question in ask.questions:
        assert "token" not in question.lower() and "setup-token" not in question
    out = capsys.readouterr().out
    assert boundary in out.splitlines() and "two ways to sign in:" in out.splitlines()

    # By its number in the list, with the command signed in.
    stub.signed_in()
    other = tmp_path / "other"
    other.mkdir()
    ask = Script("", "3", "")
    assert _run(other, env=_claude_env(stub), ask=ask) == 0
    assert _config(other)["enrichment"] == {"llm_passes": True}
    assert len(ask.questions) == 3


def test_no_other_choice_runs_the_claude_command(tmp_path, capsys):
    stub = write_stub_claude(tmp_path / "claude", replies=False)
    for number, flags in enumerate((
            (), ("--llm", "none"), ("--llm", "anthropic"),
            ("--embed", "openai-compatible", "--url", f"http://127.0.0.1:{free_port()}/v1",
             "--key-env", "ORCHARD_EMBED_KEY", "--embed-model", "example-embed"))):
        host = tmp_path / f"host{number}"
        host.mkdir()
        assert _run(host, *flags, env=_claude_env(stub)) == 0
    assert stub.calls() == []
    out = capsys.readouterr().out
    assert init.CLAUDE_CODE_BOUNDARY not in out and "claude" not in out


def test_kb_init_never_writes_or_prints_a_claude_credential(tmp_path):
    """The credential sweep. The command line as a process, with fake values of the three
    credential variables in its environment and a home directory of its own: signed in by
    token, and signed out. No line it prints and no file under its directory or its home
    holds any of the values, or the address the command reported."""
    stub = write_stub_claude(tmp_path / "claude", replies=False)
    home = tmp_path / "home"
    env = clean_env(home, PATH=f"{stub.directory}:/usr/bin:/bin",
                    CLAUDE_CODE_OAUTH_TOKEN=FAKE_TOKEN, ANTHROPIC_API_KEY=FAKE_API_KEY,
                    ANTHROPIC_AUTH_TOKEN=FAKE_AUTH_TOKEN)
    printed = ""
    for name, sign in (("token", lambda: stub.signed_in(method="oauth_token")),
                       ("out", stub.signed_out)):
        sign()
        work = tmp_path / "work" / name
        work.mkdir(parents=True)
        done = subprocess.run(
            [sys.executable, "-m", "ego_os", "init", "--llm", "claude-code", "--embed",
             "none"], cwd=work, env=env, stdin=subprocess.DEVNULL, capture_output=True,
            text=True, timeout=120)
        assert (done.returncode, done.stderr) == (0, ""), done.stderr
        assert init.CLAUDE_CODE_BOUNDARY in done.stdout.splitlines()
        assert _left(work) == ["inference.toml", "kb.toml"]
        printed += done.stdout + done.stderr
    assert "claude is signed in with a token from the environment" in printed
    assert "two ways to sign in:" in printed

    # The stub got the token both times and neither key; it keeps a digest, not the value.
    assert stub.calls() == [
        {"mode": "auth status", "token": "expected", "bare": False, "anthropic": []}] * 2
    swept = 0
    for root in (tmp_path / "work", home, stub.directory):
        for path in root.rglob("*"):
            if path.is_file():
                swept += 1
                content = path.read_bytes().decode("utf-8", errors="replace")
                for secret in (*_CREDENTIALS, STUB_EMAIL):
                    if root == stub.directory and secret == STUB_EMAIL:
                        continue            # the stub's own report, never the SDK's
                    assert secret not in content, f"{path} holds a credential"
    assert swept >= 4
    for secret in (*_CREDENTIALS, STUB_EMAIL):
        assert secret not in printed


# ---- a folder of notes ------------------------------------------------------------------------

_PLAIN = """\
# The config of this ego-OS install, written by `kb init`. `kb config check`
# validates it, and `kb config show` prints every value and where it came from.

[database]
url = { env = "KB_DATABASE_URL" }
schema = "kb"
mode = "managed"

[embedding]
enabled = false

[enrichment]
llm_passes = false

# Each source is its own [[source]] table: add one for every connector.
"""


def _notes(directory: Path) -> Path:
    """A small folder of invented notes, with what the connector does not read beside
    them: a hidden folder, a file that is not Markdown and a link out of the folder."""
    notes = directory / "Notes"
    for name, text in {
            "Orchard.md": "# Orchard\n\nThe pear trees by the gate fruit in September.\n",
            "Kitchen/Bread.md": "---\ntitle: Bread\n---\nProve the dough overnight.\n",
            "Kitchen/Soup.md": "Leek and potato, no cream.\n",
            ".obsidian/workspace.md": "not a note\n",
            "Kitchen/list.txt": "not Markdown\n"}.items():
        path = notes / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    outside = directory / "outside.md"
    outside.write_text("not in the folder\n", encoding="utf-8")
    (notes / "Linked.md").symlink_to(outside)
    return notes


def _fingerprint(folder: Path) -> list[tuple]:
    """Every path below `folder`, and `folder` itself, with its modification time and, for
    a file, a digest of its bytes."""
    return [(str(path.relative_to(folder)), path.lstat().st_mtime_ns,
             hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None)
            for path in sorted([folder, *folder.rglob("*")])]


def test_without_notes_the_files_and_the_output_are_what_they_always_were(tmp_path, capsys):
    """The option adds to a run that gives it and changes no byte of one that does not."""
    assert _run(tmp_path) == 0
    assert (tmp_path / "kb.toml").read_bytes() == _PLAIN.encode()
    assert capsys.readouterr() == (
        "wrote kb.toml\n"
        "not set now: KB_DATABASE_URL (the database URL); set it where the kb commands run\n"
        "next:\n  kb config check\n  kb serve\n", "")

    with fake_embeddings() as fake:
        assert _run(tmp_path, "--force", *_embed_flags(fake.openai_url),
                    env={"ORCHARD_EMBED_KEY": _KEY, "KB_DATABASE_URL": _DSN}) == 0
    assert (tmp_path / "kb.toml").read_text(encoding="utf-8") == _PLAIN.replace(
        "enabled = false", "enabled = true").replace(
        "# Each source", '[files]\ninference = "inference.toml"\n\n# Each source')
    assert capsys.readouterr() == ("wrote kb.toml\nwrote inference.toml\n"
                                   "next:\n  kb config check\n  kb serve\n", "")


def test_notes_adds_the_source_and_the_listener_and_prints_the_agents_line(tmp_path, capsys):
    """`--notes` appends one source over the folder and an `[mcp]` table, both as the
    design words them, and the output ends with the command that connects an agent."""
    notes = _notes(tmp_path)
    assert _run(tmp_path, "--notes", str(notes), env={"KB_DATABASE_URL": _DSN}) == 0
    assert (tmp_path / "kb.toml").read_text(encoding="utf-8") == _PLAIN + f"""
[[source]]
name = "notes"
connector = "kb_connectors.obsidian:ObsidianAdapter"
every = "tick"
enrich = false
[source.options]
vault = "{notes}"
layer = "Notes"
stamp = false   # true writes an id into each note, so a moved note keeps its identity

[mcp]
host = "127.0.0.1"
port = 3000
"""
    out, err = capsys.readouterr()
    assert err == ""
    assert out.splitlines() == [
        "wrote kb.toml", "next:", "  kb config check", "  kb serve",
        "to connect Claude Code, in another terminal while kb serve runs:",
        "  claude mcp add --transport http kb http://127.0.0.1:3000/mcp"]


def test_port_is_the_listeners_in_the_file_and_in_the_agents_line(tmp_path, capsys):
    port = free_port()
    assert _run(tmp_path, "--notes", str(_notes(tmp_path)), "--port", str(port)) == 0
    assert _config(tmp_path)["mcp"] == {"host": "127.0.0.1", "port": port}
    assert capsys.readouterr().out.splitlines()[-1] == (
        f"  claude mcp add --transport http kb http://127.0.0.1:{port}/mcp")
    # What was written is what a start takes.
    env = {"KB_DATABASE_URL": _DSN}
    loaded = load_config(tmp_path / "kb.toml", env=env)
    assert start_up_checks(loaded, ["ingest", "mcp"], env) == _DSN


def test_port_belongs_to_notes_and_is_a_port(tmp_path, capsys):
    assert _run(tmp_path, "--port", "3100") == 2
    assert "kb init: error: --port belongs to --notes" in capsys.readouterr().err
    for port in ("0", "65536", "-1", "http"):
        with pytest.raises(SystemExit) as stopped:
            _run(tmp_path, "--notes", str(tmp_path), "--port", port)
        assert stopped.value.code == 2
        assert "--port: must be a port number, 1 to 65535" in capsys.readouterr().err
    assert _left(tmp_path) == []


@pytest.mark.parametrize("given, meant", [
    ("Notes", "{cwd}/Notes"), ("./Kitchen/../Notes/", "{cwd}/Notes"), ("~/Notes", "{home}/Notes"),
    ("Linked", "{cwd}/Linked")])
def test_the_folder_is_written_absolute_and_not_resolved(tmp_path, monkeypatch, given, meant):
    """Expanded, made absolute against the working directory and normalised; a link stays
    the path the person gave."""
    work, home = tmp_path / "work", tmp_path / "home"
    for directory in (work, home):
        (directory / "Notes").mkdir(parents=True)
    (work / "Linked").symlink_to(home / "Notes")
    monkeypatch.setenv("HOME", str(home))
    assert _run(work, "--notes", given) == 0
    assert _config(work)["source"][0]["options"]["vault"] == meant.format(cwd=work, home=home)


def test_a_folder_of_any_name_reads_back_as_it_was_given(tmp_path):
    notes = tmp_path / 'My "Notes" \\ Büro 🌳'
    notes.mkdir()
    assert _run(tmp_path, "--notes", str(notes)) == 0
    assert _config(tmp_path)["source"][0]["options"]["vault"] == str(notes)


def test_what_is_not_a_folder_is_refused_and_nothing_is_written(tmp_path, capsys):
    (tmp_path / "note.md").write_text("one note\n", encoding="utf-8")
    for given in ("absent", "note.md"):
        assert _run(tmp_path, "--notes", given) == 1
        assert capsys.readouterr() == (
            "", f"kb init: --notes: {given} is not a directory; nothing was written\n")
    # An unset variable in a script must not become the working directory.
    assert _run(tmp_path, "--notes", " ") == 2
    assert "kb init: error: --notes is empty" in capsys.readouterr().err
    assert _left(tmp_path) == ["note.md"]


def test_a_folder_that_cannot_be_listed_is_never_said_to_be_empty(tmp_path, capsys):
    """The folder itself is refused, whatever was chosen; one below it is left out of the
    count, and the line says so."""
    notes = _notes(tmp_path)
    try:
        notes.chmod(0)
        if os.access(notes, os.R_OK):
            pytest.skip("this user reads every folder")
        for flags in ((), ("--llm", "anthropic")):
            assert _run(tmp_path, *flags, "--notes", str(notes)) == 1
            out, err = capsys.readouterr()
            assert out == "" and err.startswith(
                f"kb init: --notes: {notes} cannot be listed (Permission denied); nothing was")
        assert not (tmp_path / "kb.toml").exists()
        notes.chmod(0o755)
        (notes / "Kitchen").chmod(0)
        assert _run(tmp_path, "--notes", str(notes), "--llm", "anthropic") == 0
        assert (f"{notes} holds 1 Markdown file (not counting 1 folder that cannot be listed): "
                "each can cost" in capsys.readouterr().out)
    finally:
        notes.chmod(0o755)
        (notes / "Kitchen").chmod(0o755)


@pytest.mark.parametrize("llm", init.LLM_CHOICES)
@pytest.mark.parametrize("embed", init.EMBED_CHOICES)
def test_notes_are_enriched_when_anything_was_chosen_and_an_llm_is_costed(tmp_path, capsys,
                                                                          llm, embed):
    """`enrich` follows the choice, for a `claude` that is not signed in too: there
    `llm_passes` holds the passes back. The number of notes is said when an LLM would read
    them, by the rule the connector walks by."""
    notes = _notes(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    flags = [*_choice_flags(llm, embed), "--notes", str(notes)]
    assert _run(tmp_path, *flags, env={"PATH": str(empty)}) == 0
    config = _config(tmp_path)
    assert config["source"][0]["enrich"] is ((llm, embed) != ("none", "none"))
    assert config["enrichment"]["llm_passes"] is (llm in ("openai-compatible", "anthropic"))

    out = capsys.readouterr().out.splitlines()
    costed = [line for line in out if "Markdown file" in line]
    assert costed == ([] if llm == "none" else [
        f"{notes} holds 3 Markdown files: each can cost up to 5 completion calls, plus "
        "follow-on calls (entities, concepts, re-analysis, retries)"])
    assert out[-1].startswith("  claude mcp add ")


def test_the_calls_a_note_costs_are_the_shipped_passes():
    """One completion call for each pass the shipped `enrichment.toml` runs over a new
    note; a pass added or dropped there changes what `kb init` says."""
    assert init.CALLS_PER_NOTE == len(passes_for_phase(load_passes({}), "enrich"))


def test_notes_are_never_asked_for(tmp_path):
    ask = Script("", "", "")
    assert _run(tmp_path, ask=ask) == 0
    assert len(ask.questions) == 3 and not any("notes" in q.lower() for q in ask.questions)
    assert "source" not in _config(tmp_path)


def test_a_first_sync_stores_every_note_and_changes_none(tmp_path, monkeypatch, capsys, database,
                                                         isolated_environ):
    """`kb init --notes`, then `kb sync notes`: every note is in the database under the
    layer, and the folder is the one it was, names, contents and times."""
    notes = _notes(tmp_path)
    before = _fingerprint(notes)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    isolated_environ["KB_DATABASE_URL"] = database
    assert main(["init", "--notes", str(notes)]) == 0
    capsys.readouterr()
    assert main(["sync", "notes"]) == 0
    assert "[notes] upserted=3 deleted=0 errors=0" in capsys.readouterr().out
    with psycopg.connect(database) as conn:
        stored = conn.execute("SELECT path::text, title FROM kb.nodes WHERE source = 'notes' "
                              "AND type = 'note' ORDER BY 1").fetchall()
    assert stored == [("Notes.Kitchen.Bread", "Bread"), ("Notes.Kitchen.Soup", "Soup"),
                      ("Notes.Orchard", "Orchard")]
    assert _fingerprint(notes) == before


# ---- the command line, as a process ---------------------------------------------------------

def test_the_command_runs_without_a_terminal_and_its_config_checks(tmp_path):
    """`kb init` as an operator's script runs it: no terminal, so no question, the
    quickstart's options, and a config the next command accepts. Nothing but the one file
    is left in the directory, and no variable had to be set."""
    work = tmp_path / "work"
    work.mkdir()
    env = clean_env(tmp_path / "home")
    done = subprocess.run(
        [sys.executable, "-m", "ego_os", "init", "--database-url-env",
         "ORCHARD_KB_DATABASE_URL", "--llm", "none", "--embed", "none"],
        cwd=work, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
        timeout=120)
    assert (done.returncode, done.stderr) == (0, "")
    assert done.stdout.splitlines() == [
        "wrote kb.toml",
        "not set now: ORCHARD_KB_DATABASE_URL (the database URL); set it where the kb "
        "commands run",
        "next:", "  kb config check", "  kb serve"]
    assert _left(work) == ["kb.toml"]

    checked = subprocess.run([sys.executable, "-m", "ego_os", "config", "check"], cwd=work,
                             env={**env, "ORCHARD_KB_DATABASE_URL": _DSN},
                             stdin=subprocess.DEVNULL, capture_output=True, text=True,
                             timeout=120)
    assert checked.returncode == 0, checked.stderr
    assert "fake-password" not in checked.stdout + checked.stderr

    # A second run refuses, and the file is the first run's.
    before = (work / "kb.toml").read_text(encoding="utf-8")
    again = subprocess.run([sys.executable, "-m", "ego_os", "init", "--llm", "anthropic"],
                           cwd=work, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, timeout=120)
    assert again.returncode == 1 and again.stdout == ""
    assert again.stderr == ("kb init: kb.toml already exists; nothing was written "
                            "(--force replaces it)\n")
    assert (work / "kb.toml").read_text(encoding="utf-8") == before


def test_at_a_real_terminal_the_command_asks_and_takes_what_is_typed(tmp_path):
    """The same command with a terminal on its standard input: it asks its three
    questions, takes a name, a number and an empty line, and writes what they say. This
    is the one test that goes through `terminal_ask`; the others hand `run` a script."""
    import pty
    import select
    import time

    work = tmp_path / "work"
    work.mkdir()
    # All three streams are the terminal, as they are for a person: the interpreter
    # writes a prompt wherever its line reader does, which need not be stdout.
    master, slave = pty.openpty()
    try:
        proc = subprocess.Popen([sys.executable, "-m", "ego_os", "init"], cwd=work,
                                env=clean_env(tmp_path / "home"), stdin=slave, stdout=slave,
                                stderr=slave, close_fds=True)
    finally:
        os.close(slave)
    seen = b""
    try:
        # The database variable by name, the Anthropic API by its number, no embedder.
        os.write(master, b"ORCHARD_KB_DATABASE_URL\n2\n\n")
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            ready, _, _ = select.select([master], [], [], 0.2)
            if ready:
                try:
                    chunk = os.read(master, 4096)
                except OSError:          # the terminal closed with the process
                    break
                if not chunk:
                    break
                seen += chunk
            elif proc.poll() is not None:
                break
        status = proc.wait(timeout=30)
    finally:
        os.close(master)
        if proc.poll() is None:
            proc.kill()
    shown = seen.decode(errors="replace")
    assert status == 0, shown
    assert "Traceback" not in shown and "kb init: " not in shown, shown
    for asked in ("holds the database URL", "What runs the LLM passes", "What embeds",
                  "wrote kb.toml", "wrote inference.toml", "not set now: ANTHROPIC_API_KEY"):
        assert asked in shown, shown
    config = _config(work)
    assert config["database"]["url"] == {"env": "ORCHARD_KB_DATABASE_URL"}
    assert (config["enrichment"], config["embedding"]) == ({"llm_passes": True},
                                                           {"enabled": False})
    routes = load_routing({}, path=str(work / "inference.toml"))
    assert routes["extract_entities"].provider == "anthropic"
    assert routes["embed"].provider == "local"
