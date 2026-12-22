"""The runnable example host, run the way its README says, by any interpreter.

    run_example(Path(sys.executable), database=..., work=...)

`KB_SDK/examples/orchard_desk` is an application a reader copies and runs. Its README
gives the steps, and this module takes them from the README and does them: the commands
of its shell blocks, in order, and the `[[source]]` table it has the reader add to the
`kb.toml` that `kb init` wrote. So the README cannot print a command this does not run,
and a command that stops working fails here. Nothing but the database is the test's own:
no model takes part, because the config the README's `kb init` writes has the LLM passes
and embedding off.

`python` is the interpreter of the environment under test, so the same steps run against
the environment the suite runs in and against one the wheels were installed into. The
example's files always come from this tree: they are in the repository and in no wheel.
Every assertion is in here; a caller only chooses the interpreter, the database and the
directory.
"""
from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import textwrap
import tomllib
from pathlib import Path

from tests.processes import clean_env

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "orchard_desk"
README = EXAMPLE / "README.md"

# The files of the example, from its directory. No config is among them: `kb init`
# writes it.
FILES = ("README.md", "host.py", "orchard_desk/__init__.py", "orchard_desk/tickets.py")

# The variable the README's config reads the database URL from.
DATABASE_VARIABLE = "ORCHARD_KB_DATABASE_URL"

# The shape of the README's shell lines, in order: what each one is, and the words it
# starts with. `run_example` knows how to do exactly these.
STEPS = (("copy", ["cp", "-R", "KB_SDK/examples/orchard_desk"]),
         ("enter", ["cd"]),
         ("init", ["kb", "init"]),
         ("path", ["export"]),
         ("check", ["kb", "config", "check"]),
         ("run", ["python", "host.py"]))

_TIMEOUT = 300


def readme_commands(text: str | None = None) -> list[list[str]]:
    """Every line of the README's `bash` blocks, as a shell splits it."""
    text = README.read_text(encoding="utf-8") if text is None else text
    blocks = re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL)
    return [shlex.split(line) for block in blocks
            for line in block.replace("\\\n", " ").splitlines() if line.strip()]


def readme_source_table(text: str | None = None) -> str:
    """The one `toml` block of the README, which the reader adds to `kb.toml`."""
    text = README.read_text(encoding="utf-8") if text is None else text
    (block,) = re.findall(r"```toml\n(.*?)```", text, flags=re.DOTALL)
    return textwrap.dedent(block)


def readme_first_line(text: str | None = None) -> str:
    """The line the README says a first run prints first: the one `text` block."""
    text = README.read_text(encoding="utf-8") if text is None else text
    (block,) = re.findall(r"```text\n(.*?)```", text, flags=re.DOTALL)
    (line,) = block.strip().splitlines()
    return line.strip()


def steps(text: str | None = None) -> dict[str, list[str]]:
    """The README's commands by what each is. Fails when the README gives a command this
    module does not know how to run, leaves one out, or gives them in another order."""
    commands = readme_commands(text)
    assert len(commands) == len(STEPS), commands
    assert [command[:len(words)] for command, (_, words) in zip(commands, STEPS)] \
        == [words for _, words in STEPS], commands
    return {name: command for command, (name, _) in zip(commands, STEPS)}


def readme_refusal(text: str | None = None) -> str:
    """The line the README says the host prints when the database variable is not set."""
    text = README.read_text(encoding="utf-8") if text is None else text
    (line,) = re.findall(r"`(host\.py: the variable [^`]*)`", text)
    return line


def _run(argv: list, *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run([str(part) for part in argv], cwd=cwd, env=env, text=True,
                          stdin=subprocess.DEVNULL, capture_output=True, timeout=_TIMEOUT)


def run_example(python: Path, *, database: str, work: Path) -> None:
    """Follow the example's README in `work`, with `python` as the environment's own
    interpreter and `database` as the URL the reader's variable holds, and fail unless the
    host does what the README says it does.

    `kb` is run as `python -m ego_os`, which is that command: like the installed script it
    does not have the working directory on its import path, so the connector is found
    only because of the `PYTHONPATH` line the README gives."""
    said = steps()
    kb = [python, "-m", "ego_os"]

    # "Copy the example out of the checkout": the copy is the directory the rest runs in.
    host = work / Path(said["copy"][-1]).name
    assert said["enter"] == ["cd", said["copy"][-1]], said
    shutil.copytree(EXAMPLE, host, ignore=shutil.ignore_patterns("__pycache__"))
    assert sorted(p.relative_to(host).as_posix() for p in host.rglob("*") if p.is_file()) \
        == sorted(FILES)

    # Nothing but what the README has the reader set: the variable the database step
    # sets, and later `PYTHONPATH`. Every address a default would reach leads nowhere.
    env = clean_env(work / "home", **{DATABASE_VARIABLE: database})

    done = _run([*kb, *said["init"][1:]], cwd=host, env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.splitlines()[0] == "wrote kb.toml", done.stdout
    config = host / "kb.toml"
    written = tomllib.loads(config.read_text(encoding="utf-8"))
    assert written["database"]["url"] == {"env": DATABASE_VARIABLE}
    assert (written["enrichment"], written["embedding"]) == (
        {"llm_passes": False}, {"enabled": False})
    assert not (host / "inference.toml").exists()

    # "Add this table at the end of `kb.toml`."
    config.write_text(config.read_text(encoding="utf-8") + "\n" + readme_source_table(),
                      encoding="utf-8")

    assert said["path"] == ["export", "PYTHONPATH=$PWD"], said["path"]
    env["PYTHONPATH"] = str(host)

    # A reader who skipped the database step is told which variable is missing, in the
    # one line the README quotes, and nothing is opened.
    without = {name: value for name, value in env.items() if name != DATABASE_VARIABLE}
    done = _run([python, *said["run"][1:]], cwd=host, env=without)
    assert (done.returncode, done.stdout) == (1, ""), done.stdout + done.stderr
    assert done.stderr.splitlines() == [readme_refusal()], done.stderr
    assert DATABASE_VARIABLE in readme_refusal()

    done = _run([*kb, *said["check"][1:]], cwd=host, env=env)
    assert (done.returncode, done.stdout) == (0, f"ok: {config.resolve()}\n"), \
        done.stdout + done.stderr

    # The host: it migrates the empty database, pulls the four tickets and finds one.
    done = _run([python, *said["run"][1:]], cwd=host, env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    first = readme_first_line()
    assert first.startswith("synced tickets: ") and "upserted=4, changed=4," in first, first
    assert done.stdout.splitlines()[0] == first, done.stdout + done.stderr
    found = done.stdout.split("\n", 1)[1]
    assert "Refund window" in found, done.stdout + done.stderr
    assert "thirty days after a sale" in found
    # The other tickets share no word with the query, and no model widened the search.
    for other in ("Card reader", "Payout schedule", "Receipt printer"):
        assert other not in found, other
    # The database URL is in the host's environment and in nothing it wrote.
    assert database not in done.stdout + done.stderr
    # "The lines on stderr are logs": the engine's policy line twice, once from the
    # handler the host gave the engine's logger and once from the server it started.
    assert done.stderr.splitlines().count("policy: shipped defaults (no policy.toml)") == 2, \
        done.stderr

    # Run again, as the README says: the same four tickets, and nothing rewritten.
    done = _run([python, *said["run"][1:]], cwd=host, env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.splitlines()[0] == first.replace("changed=4,", "changed=0,"), done.stdout
    assert "Refund window" in done.stdout

    # The steps added one file to the copy, and it holds no URL.
    assert sorted(p.relative_to(host).as_posix() for p in host.rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts) == sorted([*FILES, "kb.toml"])
    assert database not in config.read_text(encoding="utf-8")
