"""Installing `ego-os` the two ways a host does: from built wheels, and from a git URL.

Every other test in this package runs in the environment the suite itself runs in, where
the five packages are editable installs of a checkout. A file that is found only through
the source tree, or a sibling package that is resolved from somewhere else, cannot fail
there. So these tests build what a host would receive and run it where no checkout is:

- **The wheel environment.** Each of the five packages is built into a wheel, and a new
  virtual environment is given those five files and nothing else of ours. In it the `kb`
  command and the older commands exist, every default file is found by the loader that
  reads it, and the whole serve-and-attach scenario passes.
- **The git environment.** A repository is made from the files of the tree under test,
  and `ego-os` is installed from its URL the way the README says. All five packages must
  then come from that repository, at one commit, and none from a package index.
- **A project that adds it.** The quickstart's first command is `uv add` in the host's
  own project, which goes through uv's project resolver and its lockfile, not through
  `uv pip install`. A project of the test's own adds `ego-os` from the same repository;
  its lockfile must take all five packages from that one commit, and the `kb` it
  installs must run.

Building and installing take a while, so every test here carries the `install` marker
(`-m "not install"` leaves them out) and the environments are built once per run.

**Third-party versions are the locked ones.** Every environment here is given the
versions `KB_SDK/uv.lock` records as constraints (`uv export --locked`), so these tests
run on the versions the rest of the suite runs on, and a new release of somebody else's
package cannot turn them red in a tree that did not change. The five packages of this
repository are never constrained: where they come from is what is under test. A
pyproject edited without re-locking fails here, at the export, as it does in CI.

**What these tests leave outside their own directory.** `uv` builds the environments and
is required: the suite is only ever run through it. Its processes keep the environment
the suite was started in, because uv needs the package index and its cache, minus the
variables that would point it or anything it starts at an install or a database. That
cache is the developer's own (or CI's), and each run adds to it: the third-party wheels
it had to download, and, for the git environment, a copy of the test's repository with
the five wheels built from it. The repository is new on every run (its path and its
commit differ), so those entries are never reused, and they hold whatever the tree held,
files not yet committed included; `uv cache prune` removes them. A cache of the tests'
own would avoid that, at the price of downloading every third-party wheel on every run,
which is why it is not used. Every other process is given an environment built from
nothing (`tests.processes.clean_env`) and a working directory inside the test's own
directory.
"""
import email
import json
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlparse

import pytest

from kb_core import defaults
from kb_core.concept_judge import SYSTEM_FILE as CONCEPT_JUDGE_SYSTEM
from kb_core.db import MIGRATIONS_DIR
from kb_core.inference_routing import TASKS
from kb_core.meaning_judge import SYSTEM_FILE as MEANING_JUDGE_SYSTEM
from kb_core.policy import DEFAULT_POLICY
from kb_core.prompts import PromptResolver
from tests.end_to_end import run_scenario
from tests.hosts import write_config
from tests.processes import clean_env

pytestmark = pytest.mark.install

REPO = Path(__file__).resolve().parents[2]
CORE = REPO / "KB_Core"

# Each distribution and the directory it is built from. The order is the order they are
# built in; nothing depends on it, because a wheel build installs no dependency.
PACKAGES = {
    "ego-os-core": "KB_Core",
    "ego-os-connectors": "KB_Connectors",
    "ego-os-retrieval": "KB_Retrieval",
    "ego-os-mcp": "KB_MCP",
    "ego-os": "KB_SDK",
}
# The import package each distribution installs.
MODULES = ("kb_core", "kb_mcp", "kb_retrieval", "kb_connectors", "ego_os")
VERSION = "0.1.0"

# Names that are never part of what a host receives, for the tree that has no git to ask.
_NOT_SOURCE = {".venv", "__pycache__", ".pytest_cache"}


# ---- processes --------------------------------------------------------------------------

def _uv_environment() -> dict[str, str]:
    """The environment of a uv process: the suite's own, so uv finds its cache, the
    package index and `git`, without the variables that name the suite's virtual
    environment, an engine config or any database."""
    return {name: value for name, value in os.environ.items()
            if name not in ("VIRTUAL_ENV", "KB_CONFIG")
            and not (name.startswith("KB_") and "DATABASE" in name)}


def _uv(*arguments: str, cwd: Path) -> None:
    """Run uv, and fail with what it wrote when it does not succeed. A machine without uv
    fails here and is not skipped: an environment that was never built proves nothing."""
    uv = shutil.which("uv")
    if uv is None:
        pytest.fail("uv is not on PATH: the install tests build their environments with it")
    done = subprocess.run([uv, *arguments], cwd=cwd, env=_uv_environment(),
                          capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, f"uv {' '.join(arguments)}\n{done.stdout}\n{done.stderr}"


def _run(argv: list, *, cwd: Path, home: Path, **extra: str) -> subprocess.CompletedProcess:
    """Run a command of an installed environment in `cwd`, with an environment built from
    nothing whose home directory is `home`."""
    cwd.mkdir(parents=True, exist_ok=True)
    return subprocess.run([str(part) for part in argv], cwd=cwd, env=clean_env(home, **extra),
                          capture_output=True, text=True, timeout=300)


def _python(env: SimpleNamespace, code: str, work: Path, **extra: str):
    """Run `code` with the environment's own interpreter in a directory that holds
    nothing, so nothing is found through the working directory."""
    return _run([env.python, "-c", code], cwd=work / "empty", home=work / "home", **extra)


def _answer(done: subprocess.CompletedProcess) -> dict:
    """The one JSON object a script printed."""
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _under(path: str | Path, directory: Path) -> bool:
    """Whether `path` lies in `directory`. Both are resolved first: a test directory may
    sit behind a symlink, and an interpreter reports the path it was reached by."""
    return Path(path).resolve().is_relative_to(directory.resolve())


def _new_environment(root: Path, *requirements: str, constraints: Path) -> SimpleNamespace:
    """A virtual environment at `root`, on the interpreter this suite runs on, with
    `requirements` installed into it and every third-party package held to the version
    `constraints` gives it."""
    _uv("venv", str(root), "--python", sys.executable, cwd=root.parent)
    python = root / "bin" / "python"
    _uv("pip", "install", "--python", str(python), "--constraint", str(constraints),
        *requirements, cwd=root.parent)
    return SimpleNamespace(python=python, kb=root / "bin" / "kb", root=root)


# ---- the tree under test ----------------------------------------------------------------

def _tracked(directory: str) -> set[str]:
    """The names of the files directly inside `KB_Core/<directory>` that belong in a
    wheel: the ones git tracks. A wheel build fills a directory from disk and does not ask
    git, so the tracked set is what is expected of it. Where there is no git to ask (an
    unpacked source archive), what is on disk is all there is to compare with."""
    try:
        listed = subprocess.run(["git", "ls-files", "-z", "--", directory], cwd=CORE,
                                check=True, capture_output=True).stdout.decode()
    except (OSError, subprocess.CalledProcessError):
        listed = ""
    names = {Path(name).name for name in listed.split("\0") if name}
    if not names:
        names = {path.name for path in (CORE / directory).iterdir() if path.is_file()}
    return names


def _source_files() -> list[str]:
    """The files of the five package directories as the tree under test has them, relative
    to the repository root: what git tracks and what is new and not yet added, never a
    file git ignores (a virtual environment, a cache, a per-install file).

    The tree is read, not `HEAD`: the tests are about the code being worked on, and a CI
    checkout may hold no history to clone. Where git cannot be asked, the files on disk
    stand in, without the directories no source lives in."""
    directories = sorted(PACKAGES.values())
    try:
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
             *directories], cwd=REPO, check=True, capture_output=True).stdout.decode()
    except (OSError, subprocess.CalledProcessError):
        listed = ""
    names = [name for name in listed.split("\0") if name]
    if not names:
        names = [path.relative_to(REPO).as_posix()
                 for directory in directories for path in (REPO / directory).rglob("*")
                 if path.is_file() and not _NOT_SOURCE.intersection(path.parts)]
    # A file that was deleted and not yet committed is still listed; it is not in the tree.
    return [name for name in names if (REPO / name).is_file()]


def _git(repository: Path, home: Path, *arguments: str) -> str:
    """Run git in the test's own repository, with no configuration, hook or signing set
    up on this machine taking part: only the search path and a home directory of the
    test's own."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home),
           "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    done = subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com",
         "-c", "commit.gpgsign=false", *arguments],
        cwd=repository, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, f"git {' '.join(arguments)}\n{done.stdout}\n{done.stderr}"
    return done.stdout.strip()


# ---- fixtures ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def wheels(tmp_path_factory) -> Path:
    """The directory holding one wheel of each of the five packages, built from the tree
    under test by the build backend itself: no build isolation, so no network."""
    work = tmp_path_factory.mktemp("build")
    out = work / "wheels"
    for directory in PACKAGES.values():
        done = subprocess.run(
            [sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", str(out)],
            cwd=REPO / directory, env=clean_env(work / "home"), capture_output=True,
            text=True, timeout=300)
        assert done.returncode == 0, f"{directory}\n{done.stdout}\n{done.stderr}"
    return out


@pytest.fixture(scope="session")
def constraints(tmp_path_factory) -> Path:
    """A constraints file holding the version `KB_SDK/uv.lock` records for every
    third-party package, and no line for the five packages of this repository.

    `--locked` makes the export fail when the lockfile no longer matches the pyproject
    files, which is the rule the rest of the suite is run under."""
    path = tmp_path_factory.mktemp("constraints") / "constraints.txt"
    _uv("export", "--locked", "--no-dev", "--no-hashes", "--no-emit-local",
        "--output-file", str(path), cwd=REPO / "KB_SDK")
    pinned = [line.split("==")[0].strip() for line in path.read_text(encoding="utf-8").splitlines()
              if "==" in line and not line.lstrip().startswith("#")]
    assert pinned, "the export holds no pinned package"
    assert not set(pinned) & set(PACKAGES), pinned
    return path


@pytest.fixture(scope="session")
def wheel_env(wheels, constraints, tmp_path_factory) -> SimpleNamespace:
    """A new virtual environment holding the five wheels and what they depend on. The
    five are handed over as files, so none of their names is ever looked up on a package
    index: only the third-party dependencies are, at their locked versions."""
    root = tmp_path_factory.mktemp("from-wheels") / "venv"
    return _new_environment(root, *(str(wheel) for wheel in sorted(wheels.glob("*.whl"))),
                            constraints=constraints)


@pytest.fixture(scope="session")
def git_env(constraints, tmp_path_factory) -> SimpleNamespace:
    """A new virtual environment into which `ego-os` was installed from a git URL, and
    the repository it came from (`repository`, with the commit as `commit`).

    The repository is made here from the files of the tree under test and holds one
    commit. Only `ego-os` is asked for; where the four sibling packages come from is what
    the test using this looks at."""
    work = tmp_path_factory.mktemp("from-git")
    repository, home = work / "repository", work / "home"
    home.mkdir()
    for name in _source_files():
        target = repository / name
        target.parent.mkdir(parents=True, exist_ok=True)
        # A symlink is copied as the file it points at: the link's target may lie
        # outside the five directories.
        shutil.copy2(REPO / name, target)
    _git(repository, home, "init", "--quiet")
    # Forced, so that exactly the files copied are committed whatever an ignore file
    # among them says.
    _git(repository, home, "add", "--force", "--all")
    _git(repository, home, "commit", "--quiet", "--message", "the tree under test")
    commit = _git(repository, home, "rev-parse", "HEAD")

    requirement = f"ego-os @ git+{repository.resolve().as_uri()}#subdirectory=KB_SDK"
    env = _new_environment(work / "venv", requirement, constraints=constraints)
    env.repository, env.commit, env.requirement = repository, commit, requirement
    return env


# ---- the wheels -------------------------------------------------------------------------

def test_each_package_builds_a_wheel(wheels):
    built = sorted(path.name for path in wheels.iterdir())
    for distribution in PACKAGES:
        prefix = f"{distribution.replace('-', '_')}-{VERSION}-"
        assert len([name for name in built if name.startswith(prefix)]) == 1, built
    assert len(built) == len(PACKAGES), built

    (wheel,) = wheels.glob(f"ego_os-{VERSION}-*.whl")
    info = f"ego_os-{VERSION}.dist-info"
    with zipfile.ZipFile(wheel) as z:
        names = set(z.namelist())
        assert {"ego_os/__init__.py", "ego_os/cli.py", "ego_os/serve.py",
                "ego_os/attach.py"} <= names
        # The package holds the command and nothing of the engine: no test, no default
        # file, no copy of a sibling.
        assert all(name.startswith(("ego_os/", f"{info}/")) for name in names), sorted(names)
        entry_points = z.read(f"{info}/entry_points.txt").decode()
        assert "kb = ego_os.cli:main" in entry_points.splitlines()
        requires = email.message_from_string(
            z.read(f"{info}/METADATA").decode()).get_all("Requires-Dist")
    # Each sibling is a requirement by name alone: no version, no path, no URL, so it is
    # whoever installs the wheel that says where the sibling comes from.
    assert set(PACKAGES) - {"ego-os"} <= set(requires)


# ---- the wheel environment --------------------------------------------------------------

def test_a_wheel_environment_has_no_checkout_on_its_path(wheel_env, tmp_path):
    code = ("import json, os, sys\n"
            f"import {', '.join(MODULES)}\n"
            f"modules = ({', '.join(MODULES)})\n"
            "print(json.dumps({'files': {m.__name__: m.__file__ for m in modules},\n"
            "                  'path': [os.path.abspath(p) for p in sys.path]}))\n")
    seen = _answer(_python(wheel_env, code, tmp_path))

    assert set(seen["files"]) == set(MODULES)
    for module, file in seen["files"].items():
        assert _under(file, wheel_env.root), (module, file)
    # Nothing of the repository can be imported, by any name: not a package's sources and
    # not a test helper.
    assert seen["path"]
    assert not [entry for entry in seen["path"] if _under(entry, REPO)], seen["path"]


def test_a_wheel_environment_has_the_kb_command_and_the_existing_ones(wheel_env, tmp_path):
    version = _run([wheel_env.kb, "--version"], cwd=tmp_path / "empty", home=tmp_path / "home")
    assert version.returncode == 0, version.stderr
    assert version.stdout.strip() == f"ego-os {VERSION}"

    # Every command the packages declare, read from the files that declare them.
    scripts: dict[str, str] = {}
    for directory in ("KB_Core", "KB_MCP", "KB_SDK"):
        project = tomllib.loads((REPO / directory / "pyproject.toml").read_text(encoding="utf-8"))
        scripts.update(project["project"]["scripts"])
    assert {"kb", "kb-mcp", "kb-mcp-sync", "kb-mcp-ingestd", "kb-run"} <= set(scripts)
    for name in scripts:
        command = wheel_env.root / "bin" / name
        assert command.is_file() and os.access(command, os.X_OK), name

    # Each command's target is importable where no checkout is. Loading it imports the
    # module the command lives in and runs nothing.
    code = ("import json\n"
            "from importlib.metadata import entry_points\n"
            "loaded = {}\n"
            "for point in entry_points(group='console_scripts'):\n"
            f"    if point.name in {sorted(scripts)!r}:\n"
            "        point.load()\n"
            "        loaded[point.name] = point.value\n"
            "print(json.dumps(loaded))\n")
    assert _answer(_python(wheel_env, code, tmp_path)) == scripts

    # A host's config, checked by the installed command. The connector it names is the
    # host's own module, importable because the host's directory is on the path.
    host = tmp_path / "host"
    config = write_config(host)
    check = _run([wheel_env.kb, "config", "check", "kb.toml"], cwd=host,
                 home=tmp_path / "home", PYTHONPATH=str(host))
    assert check.returncode == 0, check.stderr
    assert check.stdout == f"ok: {config.resolve()}\n"


# Asks every loader of a default file what it found, in a process of the installed
# environment. Each loader reads the process's own environment, which names no file, so
# what answers is the copy inside the wheel.
_DEFAULTS_SCRIPT = f"""\
import json, os
from kb_core import defaults
from kb_core.db import MIGRATIONS_DIR
from kb_core.inference_routing import load_embedder_config, load_routing
from kb_core.ingest.llm import load_passes
from kb_core.prompts import prompts_base_dir, shipped_prompt

routes = load_routing()
packaged = defaults.packaged_dir()
checkout = defaults.checkout_dir()
passes = load_passes()
prompts = prompts_base_dir()
print(json.dumps({{
    "checkout": None if checkout is None else str(checkout),
    "packaged": None if packaged is None else str(packaged),
    "packaged_is_dir": packaged is not None and packaged.is_dir(),
    "packaged_names": sorted(os.listdir(packaged)),
    "tasks": sorted(routes),
    "passes": [[p.name, bool(p.system), isinstance(p.schema, dict)] for p in passes],
    "prompts": str(prompts),
    "prompt_names": sorted(os.listdir(prompts)),
    "schema_names": sorted(os.listdir(packaged / "schemas")),
    "meaning_judge": shipped_prompt({MEANING_JUDGE_SYSTEM!r}),
    "concept_judge": shipped_prompt({CONCEPT_JUDGE_SYSTEM!r}),
    "embedder": load_embedder_config().provider,
    "migrations": sorted(p.name for p in MIGRATIONS_DIR.glob("*.sql")),
}}))
"""


def test_a_wheel_environment_finds_every_default_file(wheel_env, tmp_path):
    seen = _answer(_python(wheel_env, _DEFAULTS_SCRIPT, tmp_path))

    # There is no checkout to fall back on, and the packaged copy holds what the
    # engine says it packages.
    assert seen["checkout"] is None
    assert seen["packaged_is_dir"] and _under(seen["packaged"], wheel_env.root)
    assert seen["packaged_names"] == sorted(defaults.PACKAGED)

    assert seen["tasks"] == sorted(TASKS)

    # The passes, as the checkout's own enrichment file declares them: each one loaded,
    # with its system prompt read and its schema parsed where it names one.
    declared = tomllib.loads((CORE / "enrichment.toml").read_text(encoding="utf-8"))["pass"]
    assert declared
    assert seen["passes"] == [
        [table["name"], bool(table.get("system") or table.get("system_file")),
         bool(table.get("schema_file"))] for table in declared]
    assert any(schema for _, _, schema in seen["passes"])

    # The prompts and schemas are read from beside the packaged enrichment file, and are
    # exactly the tracked ones.
    assert Path(seen["prompts"]) == Path(seen["packaged"]) / "prompts"
    assert seen["prompt_names"] == sorted(_tracked("prompts"))
    assert seen["schema_names"] == sorted(_tracked("schemas"))
    assert {MEANING_JUDGE_SYSTEM, CONCEPT_JUDGE_SYSTEM} <= set(seen["prompt_names"])

    # The two judges' prompts are found by callers that hold no enrichment pass, and
    # carry the text the checkout's files carry.
    here = PromptResolver(DEFAULT_POLICY, CORE / "prompts")
    assert seen["meaning_judge"] and seen["meaning_judge"] == here.load(MEANING_JUDGE_SYSTEM)
    assert seen["concept_judge"] and seen["concept_judge"] == here.load(CONCEPT_JUDGE_SYSTEM)

    assert seen["embedder"] == "local"

    # The migrations travel inside the package too.
    assert seen["migrations"] == sorted(
        path.name for path in MIGRATIONS_DIR.glob("*.sql")) and seen["migrations"]

    # The packaged copy is there, and this script has just found it. A variable that names
    # a file which does not exist must still be an error, never that copy.
    absent = tmp_path / "absent" / "inference.toml"
    named = _python(wheel_env, _DEFAULTS_SCRIPT, tmp_path, KB_INFERENCE_ROUTING=str(absent))
    assert named.returncode != 0
    assert "RoutingError" in named.stderr and str(absent) in named.stderr
    assert named.stdout == ""


def test_a_wheel_environment_gives_an_enrichment_file_of_the_hosts_the_packaged_prompts(
        wheel_env, tmp_path):
    """A host names an enrichment file of its own and copies nothing beside it. The
    prompts the engine reads from code, and a shipped pass the host's file names, are
    then the ones inside the wheel: there is no checkout to find them in."""
    host = tmp_path / "host"
    host.mkdir()
    declared = tomllib.loads((CORE / "enrichment.toml").read_text(encoding="utf-8"))["pass"]
    table = next(t for t in declared if t.get("schema_file") and t.get("system_file"))
    (host / "enrichment.toml").write_text(
        "[[pass]]\n" + "".join(f"{key} = {json.dumps(value)}\n" for key, value in table.items()),
        encoding="utf-8")
    code = ("import json\n"
            "from kb_core.ingest.llm import load_passes\n"
            "from kb_core.policy import DEFAULT_POLICY\n"
            "from kb_core.prompts import PromptResolver, prompts_base_dir\n"
            "resolver = PromptResolver(DEFAULT_POLICY, prompts_base_dir())\n"
            f"names = {[MEANING_JUDGE_SYSTEM, CONCEPT_JUDGE_SYSTEM]!r}\n"
            "(only,) = load_passes()\n"
            "print(json.dumps({'base': str(prompts_base_dir()),\n"
            "                  'paths': [str(resolver.path_for(n)) for n in names],\n"
            "                  'texts': [resolver.load(n) for n in names],\n"
            "                  'pass': [only.name, bool(only.system), bool(only.schema)]}))\n")
    seen = _answer(_python(wheel_env, code, tmp_path,
                           KB_ENRICHMENT_CONFIG=str(host / "enrichment.toml")))

    # Looked for beside the host's file first, where there is nothing.
    assert Path(seen["base"]) == (host / "prompts").resolve() and not (host / "prompts").exists()
    for path in seen["paths"]:
        assert _under(path, wheel_env.root) and "_defaults" in Path(path).parts, path
    here = PromptResolver(DEFAULT_POLICY, CORE / "prompts")
    assert seen["texts"] == [here.load(MEANING_JUDGE_SYSTEM), here.load(CONCEPT_JUDGE_SYSTEM)]
    assert seen["pass"] == [table["name"], True, True]


def test_the_wheel_environment_runs_the_end_to_end_scenario(wheel_env, database, tmp_path):
    """The scenario of `tests.end_to_end`, with the installed `kb` in place of the
    checkout's: serve, pull, push, embed, attach, search, stop."""
    run_scenario([str(wheel_env.kb)], database=database, work=tmp_path)


# ---- the git environment ----------------------------------------------------------------

def test_installing_from_a_git_url_takes_every_package_from_that_commit(git_env, tmp_path):
    version = _run([git_env.kb, "--version"], cwd=tmp_path / "empty", home=tmp_path / "home")
    assert version.returncode == 0, version.stderr
    assert version.stdout.strip() == f"ego-os {VERSION}"

    # Where the installer says each distribution came from, and what the engine finds
    # of its default files, asked in a directory that holds nothing.
    code = ("import json\n"
            "from importlib.metadata import distribution\n"
            "from kb_core import defaults\n"
            "from kb_core.inference_routing import load_routing\n"
            f"origins = {{name: json.loads(distribution(name).read_text('direct_url.json'))\n"
            f"           for name in {sorted(PACKAGES)!r}}}\n"
            "packaged = defaults.packaged_dir()\n"
            "print(json.dumps({'origins': origins, 'tasks': sorted(load_routing()),\n"
            "                  'packaged_is_dir': packaged is not None and packaged.is_dir(),\n"
            "                  'checkout': defaults.checkout_dir() is not None}))\n")
    seen = _answer(_python(git_env, code, tmp_path))

    assert set(seen["origins"]) == set(PACKAGES)
    for distribution, origin in seen["origins"].items():
        # From the test's repository, by git: not from an index, and not from the tree
        # the suite runs in.
        assert origin["vcs_info"]["vcs"] == "git", (distribution, origin)
        url = urlparse(origin["url"])
        assert url.scheme == "file", (distribution, origin)
        assert Path(unquote(url.path)).resolve() == git_env.repository.resolve()
        assert origin["subdirectory"] == PACKAGES[distribution], (distribution, origin)
        assert not origin.get("dir_info", {}).get("editable"), (distribution, origin)
    # One commit for all five, and it is the commit the test made.
    assert {origin["vcs_info"]["commit_id"]
            for origin in seen["origins"].values()} == {git_env.commit}

    # The packages were built, not linked: the default files are inside the install.
    assert seen["packaged_is_dir"] and not seen["checkout"]
    assert seen["tasks"] == sorted(TASKS)

    host = tmp_path / "host"
    config = write_config(host)
    check = _run([git_env.kb, "config", "check", "kb.toml"], cwd=host,
                 home=tmp_path / "home", PYTHONPATH=str(host))
    assert check.returncode == 0, check.stderr
    assert check.stdout == f"ok: {config.resolve()}\n"


# ---- a project that adds it -------------------------------------------------------------

def test_uv_add_locks_every_package_at_the_commit_and_installs_kb(git_env, constraints, tmp_path):
    """The command the quickstart gives first: `uv add "ego-os @ git+<repository>..."` in
    the host's own project. uv's project resolver has to follow the path that ties each
    sibling to `ego-os` inside the git dependency, exactly as `uv pip install` does, and
    write the result into the project's lockfile."""
    project = tmp_path / "orchard-desk"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "orchard-desk"\nversion = "0.1.0"\n'
        'requires-python = ">=3.11"\ndependencies = []\n', encoding="utf-8")

    _uv("add", "--python", sys.executable, "--constraints", str(constraints),
        git_env.requirement, cwd=project)

    declared = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    assert [d for d in declared["project"]["dependencies"] if d.startswith("ego-os")]

    # The lockfile names each of the five as a git source: this repository, the package's
    # own subdirectory, and the one commit. None is taken from a package index.
    locked = {package["name"]: package["source"] for package in tomllib.loads(
        (project / "uv.lock").read_text(encoding="utf-8"))["package"]}
    for distribution, directory in PACKAGES.items():
        source = locked[distribution]
        assert set(source) == {"git"}, (distribution, source)
        url = urlparse(source["git"])
        assert url.scheme == "file", (distribution, source)
        assert Path(unquote(url.path)).resolve() == git_env.repository.resolve()
        assert f"subdirectory={directory}" in url.query.split("&"), (distribution, source)
        assert url.fragment == git_env.commit, (distribution, source)

    # `uv add` also installed the project's environment, and the command is in it.
    version = _run([project / ".venv" / "bin" / "kb", "--version"], cwd=tmp_path / "empty",
                   home=tmp_path / "home")
    assert version.returncode == 0, version.stderr
    assert version.stdout.strip() == f"ego-os {VERSION}"
