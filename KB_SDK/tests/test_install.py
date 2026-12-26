"""Installing `ego-os` the two ways a host does: from built wheels, and from a git URL.

Every other test in this package runs in the environment the suite itself runs in, where
the five packages are editable installs of a checkout. A file that is found only through
the source tree, or a sibling package that is resolved from somewhere else, cannot fail
there. So these tests build what a host would receive and run it where no checkout is:

- **The wheel environment.** Each of the five packages is built into a wheel, and a new
  virtual environment is given those five files and nothing else of ours, with every
  extra of `ego-os` asked for: the full install. In it the `kb` command and the older
  commands exist, every default file is found by the loader that reads it, the whole
  serve-and-attach scenario passes, and the runnable example host of
  `KB_SDK/examples/orchard_desk` runs as its README says.
- **The bare environment.** The same wheels installed with no extra: the four files of
  the headless engine. It holds no clustering package, nothing that listens on HTTP, no
  MCP server and no distribution under the GPL; every module of it still imports; and
  each command that needs a missing extra stops with one line that names the extra, and
  never runs without the part.
- **The boundary.** Three lists near the top of this file say where the install without
  extras stands today, and each is held equal to what the wheels and that install really
  contain, so a list that is out of date fails in either direction. `NEEDS_EXTRA` names
  every module that imports a package only an extra brings; such a module binds a
  stand-in that gives the one-line error, never a quiet substitute. `KNOWN_APP_EDGES`
  names every import of an app-extension module from the rest of the code.
  `KNOWN_APP_SCRIPTS` and `KNOWN_APP_MODULES` name the app-extension commands and modules
  that the headless install still carries; no user interface and no `kb up` command is
  among them.
- **The git environment.** A repository is made from the files of the tree under test,
  and `ego-os` is installed from its URL the way the README says, with every extra. All
  five packages must then come from that repository, at one commit, and none from a
  package index.
- **A project that adds it.** The quickstart's first command is `uv add` in the host's
  own project, which goes through uv's project resolver and its lockfile, not through
  `uv pip install`. A project of the test's own adds `ego-os` from the same repository;
  its lockfile must take all five packages from that one commit, and the `kb` it
  installs must run.
- **The pip environment.** The same five wheel files, installed by pip with the command
  the README gives for the full install, with every extra, in an environment made by the
  interpreter's own `venv`. The five pin
  each other by version, which pip enforces, so the files must be one release; and the
  package index pip is pointed at is a recording stub of the test's own, which must be
  asked for none of the five names, because they are published nowhere.

The wheels are built by `KB_SDK/scripts/build_wheels.py`, the command the README
documents, so what is installed here is what that command makes.

Building and installing take a while, so every test here carries the `install` marker
(`-m "not install"` leaves them out) and the environments are built once per run.

**Third-party versions are the locked ones.** Every environment here is given the
versions `KB_SDK/uv.lock` records, for every extra, as constraints (`uv export --locked
--all-extras`), so these tests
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
import ast
import email
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import tomllib
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from urllib.parse import unquote, urlparse

import pytest

from kb_core import defaults, extras
from kb_core.concept_judge import SYSTEM_FILE as CONCEPT_JUDGE_SYSTEM
from kb_core.db import MIGRATIONS_DIR
from kb_core.inference_routing import TASKS
from kb_core.meaning_judge import SYSTEM_FILE as MEANING_JUDGE_SYSTEM
from kb_core.policy import DEFAULT_POLICY
from kb_core.prompts import PromptResolver
from tests.end_to_end import _until, run_scenario
from tests.example_host import run_example
from tests.fake_embeddings import fake_embeddings
from tests.hosts import write_config
from tests.processes import clean_env, free_port, running, stop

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
# The same, by distribution: where each wheel must carry its `py.typed` marker.
IMPORT_PACKAGE = {
    "ego-os-core": "kb_core",
    "ego-os-connectors": "kb_connectors",
    "ego-os-retrieval": "kb_retrieval",
    "ego-os-mcp": "kb_mcp",
    "ego-os": "ego_os",
}
# The one version of the five, read from where it is written: the pyproject of `ego-os`.
VERSION = tomllib.loads(
    (REPO / "KB_SDK" / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
BUILD_WHEELS = REPO / "KB_SDK" / "scripts" / "build_wheels.py"
# What an install without extras holds: `ego-os` and the three siblings it requires.
HEADLESS = ("ego-os", "ego-os-core", "ego-os-retrieval", "ego-os-connectors")
# The extras of `ego-os`, as a host writes them after the name: `graph,server`.
EXTRAS = ",".join(sorted(tomllib.loads(
    (REPO / "KB_SDK" / "pyproject.toml").read_text(encoding="utf-8")
)["project"]["optional-dependencies"]))
# The distributions only an extra brings. None of them is in an install without extras.
OPTIONAL = ("igraph", "leidenalg", "fastapi", "starlette", "uvicorn", "mcp", "ego-os-mcp",
            "opentelemetry-api")
# Distributions the engine used to require and no install of `ego-os` holds any more.
DROPPED = ("html2text",)

# The three modules whose code moved to the connectors package. Each refuses to import on
# purpose, in every install, with a line that says where its code went.
MOVED = {
    f"kb_core.adapters.{name}":
        f"ImportError: kb_core.adapters.{name} moved to kb_connectors.{name} "
        "(distribution ego-os-connectors); import it from there"
    for name in ("git", "obsidian", "vault")}

# Every module of the install without extras that imports a package only an extra brings,
# with the extras it needs. The list is exact: a test reads every import statement of the
# installed files, and fails for an import that is not listed here and for an entry no
# import backs any more. A listed module still imports without its extra. Where its import
# runs when the module is imported it binds a stand-in of `kb_core.extras`, which gives
# the one-line error when it is used.
NEEDS_EXTRA: dict[str, set[str]] = {
    "kb_core.concepts": {"graph"},
    "kb_core.lobes": {"graph"},
    "kb_core.ingest.receiver": {"server"},
    "kb_core.ingest.daemon": {"server"},
    "kb_core.gateway.app": {"server"},
    "dashboard.api.app": {"server"},
    # These two import the MCP server and the mcp library inside the functions that run
    # `kb mcp` and `kb mcp --attach`. The command looks for the packages first.
    "ego_os.cli": {"server"},
    "ego_os.attach": {"server"},
    # The one module that imports OpenTelemetry. Only `kb_core.telemetry.enable` imports
    # it, and a config that switches telemetry on without the extra is refused before
    # that (`require_supported`), so no command needs a row of COMMAND_NEEDS for it.
    "kb_core.telemetry_otel": {"telemetry"},
    # The HTTP API: the application, and the module `kb serve` runs as its `http`
    # service. Nothing else under `kb_core.httpapi` imports FastAPI, Starlette or uvicorn.
    "kb_core.httpapi.app": {"server"},
    "kb_core.httpapi.__main__": {"server"},
}

# Where a command of the table below is run: in an empty directory with nothing
# configured, in a host's directory with its config, or there with the push receiver
# or the HTTP API switched on in the config.
_NOWHERE, _HOST, _RECEIVER = "nowhere", "host", "host with the receiver on"
_HTTP = "host with the HTTP API on"
_PLACES = (_NOWHERE, _HOST, _RECEIVER, _HTTP)

# Every command that needs an extra, as it is typed: the extra, what the one line names as
# needing it, the modules of `NEEDS_EXTRA` whose optional import the command's check
# stands in front of, and where it is run. Each exits with status 1 and that one line in
# the install without extras. A test holds the table complete: every installed command
# whose module is in `NEEDS_EXTRA`, or checks for an extra before it starts, has a row.
COMMAND_NEEDS: dict[str, tuple[str, str, tuple[str, ...], str]] = {
    "kb-consolidate": ("graph", "kb-consolidate",
                       ("kb_core.concepts", "kb_core.lobes"), _NOWHERE),
    "kb-mcp-consolidated": ("graph", "kb-mcp-consolidated",
                            ("kb_core.concepts", "kb_core.lobes"), _NOWHERE),
    "kb-dashboard-api": ("server", "kb-dashboard-api", ("dashboard.api.app",), _NOWHERE),
    "kb-agent-gateway": ("server", "kb-agent-gateway", ("kb_core.gateway.app",), _NOWHERE),
    # The ingest daemon needs the extra only for the receiver: with the receiver off it
    # runs in the install without extras.
    "kb-mcp-ingestd": ("server", "the push receiver ([ingest.receiver] enabled = true)",
                       ("kb_core.ingest.daemon", "kb_core.ingest.receiver"), _RECEIVER),
    "kb mcp": ("server", "kb mcp", ("ego_os.cli",), _NOWHERE),
    "kb mcp --attach": ("server", "kb mcp --attach", ("ego_os.attach",), _NOWHERE),
    # `kb serve` runs every service unless told otherwise, and refuses for the first one
    # found short. It starts the services as commands of their own, so it stands in front
    # of no import itself.
    "kb serve": ("graph", "the consolidate service of kb serve", (), _HOST),
    "kb serve --only ingest,mcp": ("server", "the mcp service of kb serve", (), _HOST),
    "kb serve --only ingest": (
        "server", "the push receiver of kb serve ([ingest.receiver] enabled = true)", (),
        _RECEIVER),
    # The HTTP API is a service only where the config switches it on. Its module has no
    # command of its own: `python -m kb_core.httpapi` is held by a test below.
    "kb serve --only http": ("server", "the http service of kb serve", (), _HTTP),
}

# The two of those that need the extra for the push receiver, where nothing is configured.
# With no kb.toml the receiver is on unless KB_INGEST_RECEIVER switches it off, so an
# install without extras refuses there too, and what its line names as needing the extra
# is the receiver with that variable, never a config setting nobody wrote.
RECEIVER_ON_BY_DEFAULT: dict[str, str] = {
    "kb-mcp-ingestd": ("the push receiver (on by default without a kb.toml; "
                       "KB_INGEST_RECEIVER=0 switches it off)"),
    "kb serve --only ingest": "the push receiver of kb serve (on by default without a kb.toml)",
}

# The modules that belong to the app extension (the dashboard API, tenant hosting, the
# backup, the health check, the stack runner, the skill library, and the login check the
# dashboard API and the health check share) or to the repository's own publishing tools,
# by the name each one starts with. All of them are still inside the engine's wheel.
APP_PREFIXES = (
    "dashboard", "kb_core.gateway", "kb_core.tenants", "kb_core.tenancy",
    "kb_core.tenant_cli", "kb_core.backup", "kb_core.healthcheck", "kb_core.run_stack",
    "kb_core.skills", "kb_core.library_client", "kb_core.library_export",
    "kb_core.claude_auth", "kb_core.publish")

# Every import of an app-extension module by a module that is not one, by importer. These
# are known, and are to be cut when the app extension is split off into a package of its
# own; until then this list may not grow. A test holds it equal to what the five wheels
# contain, so a new import fails, and so does an entry that is no longer true.
KNOWN_APP_EDGES: dict[str, set[str]] = {
    "ego_os.serve": {"kb_core.run_stack"},
    "kb_core.analysis.daemon": {"kb_core.tenancy"},
    "kb_core.consolidate_daemon": {"kb_core.tenancy"},
    "kb_core.entity_resolve_daemon": {"kb_core.tenancy"},
    "kb_core.ingest.daemon": {"kb_core.tenancy"},
    "kb_core.defaults": {"kb_core.tenants"},
    "kb_core.knowledge_base": {"kb_core.skills", "kb_core.library_export"},
    "kb_core.reset_entities": {"kb_core.backup"},
    "kb_mcp.server": {"kb_core.tenancy", "kb_core.tenants"},
}

# The commands of the install without extras that belong to the headless engine: `kb`
# and the engine's own.
HEADLESS_SCRIPTS = {
    "kb", "kb-mcp-sync", "kb-mcp-ingestd", "kb-mcp-reanalyzed", "kb-mcp-entity-resolved",
    "kb-mcp-consolidated", "kb-consolidate", "kb-reset-entities", "kb-prune-instances",
    "kb-denoise-instances", "kb-embed-backfill", "kb-entity-hygiene", "kb-policy",
    "kb-turns-rebuild"}

# The commands of the install without extras that do not belong to a headless engine and
# are installed with it all the same. They belong to the app extension and leave the
# headless install in a later release; until then this list may not grow.
KNOWN_APP_SCRIPTS = {
    # The dashboard API, the stack runner, tenant hosting, the backup and the health check.
    "kb-dashboard-api", "kb-run", "kb-tenant", "kb-agent-gateway", "kb-backup",
    "kb-healthcheck",
    # The client of the skill and agent library.
    "kb-library",
    # The repository's publishing tools. They serve neither a host nor the app, and stay
    # in the wheel until it is settled how the engine is built without them.
    "kb-publish", "kb-check-publishable", "kb-import-pr",
}

# The same for modules: every installed module under `APP_PREFIXES`. They leave the
# headless install in a later release; until then this list may not grow.
KNOWN_APP_MODULES = {
    # The dashboard API.
    "dashboard", "dashboard.api", "dashboard.api.app", "dashboard.api.evals_reader",
    "dashboard.api.schemas",
    # Tenant hosting: the registry, the per-tenant daemons' set-up, its command and the
    # gateway the tenants' agents talk to.
    "kb_core.tenants", "kb_core.tenancy", "kb_core.tenant_cli", "kb_core.gateway",
    "kb_core.gateway.app", "kb_core.gateway.auth", "kb_core.gateway.limits",
    # The backup, the health check and the stack runner.
    "kb_core.backup", "kb_core.healthcheck", "kb_core.run_stack",
    # The skill and agent library, and the check of the model command's login that the
    # dashboard API and the health check share.
    "kb_core.skills", "kb_core.library_client", "kb_core.library_export",
    "kb_core.claude_auth",
    # The repository's publishing tools, which stay until it is settled how the engine
    # is built without them.
    "kb_core.publish", "kb_core.publish.accept", "kb_core.publish.check",
    "kb_core.publish.ci_attest", "kb_core.publish.cli", "kb_core.publish.deny",
    "kb_core.publish.export", "kb_core.publish.gate", "kb_core.publish.git_ops",
    "kb_core.publish.github", "kb_core.publish.hooks", "kb_core.publish.import_pr",
    "kb_core.publish.lock", "kb_core.publish.manifest", "kb_core.publish.state",
    "kb_core.publish.structural", "kb_core.publish.target", "kb_core.publish.verify",
}
# The one file among them that is not Python source.
KNOWN_APP_FILES = {"dashboard/README.md"}

# What a file of a user interface ends in, and the directories one is built in. No wheel
# holds either.
UI_SUFFIXES = {".html", ".js", ".mjs", ".css", ".map", ".svg", ".png", ".ico", ".woff",
               ".woff2"}
UI_DIRECTORIES = {"KB_Frontend", "dist", "node_modules"}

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


def _requirement_name(requirement: str) -> str:
    """The distribution a requirement names: what precedes its first version operator,
    marker or extra."""
    for index, character in enumerate(requirement):
        if character in "<>=!~ ;[":
            return requirement[:index]
    return requirement


def _requires(wheels: Path, distribution: str) -> list[str]:
    """Every `Requires-Dist` line of the wheel of `distribution` in `wheels`."""
    stem = f"{distribution.replace('-', '_')}-{VERSION}"
    (wheel,) = wheels.glob(f"{stem}-*.whl")
    with zipfile.ZipFile(wheel) as z:
        metadata = email.message_from_string(z.read(f"{stem}.dist-info/METADATA").decode())
    return metadata.get_all("Requires-Dist") or []


def _wheel(wheels: Path, distribution: str) -> Path:
    """The wheel file of `distribution` in `wheels`, by the one name it can have."""
    path = wheels / f"{distribution.replace('-', '_')}-{VERSION}-py3-none-any.whl"
    assert path.is_file(), sorted(p.name for p in wheels.iterdir())
    return path


def _full_install(wheels: Path) -> list[str]:
    """The README's recipe for everything: the wheel of `ego-os` by its file name with
    its extras, and the four sibling files. Every extra the package declares is asked
    for: the README's line names the two the commands need, and `telemetry` is asked for
    here too, so its packages are checked against the lock and its module imports."""
    return [f"{_wheel(wheels, 'ego-os')}[{EXTRAS}]",
            *(str(_wheel(wheels, name)) for name in sorted(PACKAGES) if name != "ego-os")]


def _headless_install(wheels: Path) -> list[str]:
    """The README's recipe for the headless engine: four files and no extra."""
    return [str(_wheel(wheels, name)) for name in HEADLESS]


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
    under test by the command the README documents. That script runs the build backend
    itself: no build isolation, so no network. It also refuses a tree whose five
    packages are not one version pinned to each other, so a set of wheels that reaches a
    test is one release."""
    work = tmp_path_factory.mktemp("build")
    out = work / "wheels"
    done = subprocess.run(
        [sys.executable, str(BUILD_WHEELS), "--out-dir", str(out)],
        cwd=work, env=clean_env(work / "home"), capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, f"{done.stdout}\n{done.stderr}"
    return out


@pytest.fixture(scope="session")
def constraints(tmp_path_factory) -> Path:
    """A constraints file holding the version `KB_SDK/uv.lock` records for every
    third-party package, and no line for the five packages of this repository.

    `--locked` makes the export fail when the lockfile no longer matches the pyproject
    files, which is the rule the rest of the suite is run under. `--all-extras` puts what
    the extras bring in the file too: without it an install that names an extra would
    take the newest release of each of those."""
    path = tmp_path_factory.mktemp("constraints") / "constraints.txt"
    _uv("export", "--locked", "--no-dev", "--all-extras", "--no-hashes", "--no-emit-local",
        "--output-file", str(path), cwd=REPO / "KB_SDK")
    pinned = [line.split("==")[0].strip() for line in path.read_text(encoding="utf-8").splitlines()
              if "==" in line and not line.lstrip().startswith("#")]
    assert pinned, "the export holds no pinned package"
    assert not set(pinned) & set(PACKAGES), pinned
    return path


@pytest.fixture(scope="session")
def wheel_env(wheels, constraints, tmp_path_factory) -> SimpleNamespace:
    """A new virtual environment holding the five wheels, every extra of `ego-os`, and
    what they depend on: the full install. The five are handed over as files, so none of
    their names is ever looked up on a package index: only the third-party dependencies
    are, at their locked versions."""
    root = tmp_path_factory.mktemp("from-wheels") / "venv"
    return _new_environment(root, *_full_install(wheels), constraints=constraints)


@pytest.fixture(scope="session")
def bare_env(wheels, constraints, tmp_path_factory) -> SimpleNamespace:
    """A new virtual environment holding what installing `ego-os` with no extra gives:
    the four wheel files of the headless engine and what they depend on. The wheel of
    `ego-os-mcp` is not handed over, so an install that asked for it would fail here
    and not fetch it."""
    root = tmp_path_factory.mktemp("from-wheels-bare") / "venv"
    return _new_environment(root, *_headless_install(wheels), constraints=constraints)


class _RecordingIndex(http.server.BaseHTTPRequestHandler):
    """A package index that holds nothing and remembers what it was asked for."""

    def do_GET(self):
        self.server.asked.append(self.path)
        self.send_error(404)

    def log_message(self, format, *args):
        """Nothing is written to the suite's output."""


@pytest.fixture(scope="session")
def pip_env(wheels, constraints, tmp_path_factory) -> SimpleNamespace:
    """A virtual environment made by the interpreter's own `venv`, into which pip
    installed the five wheel files with the command the README gives for the full
    install, with every extra. `asked` is every
    path pip requested from the package index while it did.

    The environment's pip is the one bundled with the interpreter, so its version cannot
    float. The third-party packages are put in first, by uv at their locked versions, so
    this test downloads nothing through pip. The index pip is pointed at is a stub
    started here: it answers every request with 404 and records it. It is named by the
    environment, never on the command line, so the command that runs is the documented
    one with nothing added."""
    work = tmp_path_factory.mktemp("from-wheels-with-pip")
    root, home = work / "venv", work / "home"
    made = subprocess.run([sys.executable, "-m", "venv", str(root)], cwd=work,
                          env=clean_env(home), capture_output=True, text=True, timeout=300)
    assert made.returncode == 0, f"{made.stdout}\n{made.stderr}"
    python = root / "bin" / "python"
    _uv("pip", "install", "--python", str(python), "--requirement", str(constraints), cwd=work)

    index = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RecordingIndex)
    index.asked = []
    thread = threading.Thread(target=index.serve_forever, daemon=True)
    thread.start()
    try:
        files = _full_install(wheels)
        done = subprocess.run(
            [str(python), "-m", "pip", "install", *files], cwd=work,
            env=clean_env(home,
                          PIP_INDEX_URL=f"http://127.0.0.1:{index.server_address[1]}/simple",
                          PIP_CONFIG_FILE=os.devnull, PIP_CACHE_DIR=str(work / "pip-cache"),
                          PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_RETRIES="0",
                          PIP_NO_INPUT="1"),
            capture_output=True, text=True, timeout=600)
    finally:
        index.shutdown()
        index.server_close()
        thread.join(timeout=10)
    assert done.returncode == 0, (f"pip install {' '.join(files)}\n{done.stdout}\n"
                                  f"{done.stderr}\nasked the index for: {index.asked}")
    return SimpleNamespace(python=python, kb=root / "bin" / "kb", root=root,
                           asked=list(index.asked), work=work)


@pytest.fixture(scope="session")
def git_env(constraints, tmp_path_factory) -> SimpleNamespace:
    """A new virtual environment into which `ego-os` was installed from a git URL, and
    the repository it came from (`repository`, with the commit as `commit`).

    The repository is made here from the files of the tree under test and holds one
    commit. Only `ego-os` is asked for, with every extra, as the README's recipe for the
    full install does with the extras it names; where the four sibling packages come from is what the test using
    this looks at."""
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

    requirement = (f"ego-os[{EXTRAS}] @ "
                   f"git+{repository.resolve().as_uri()}#subdirectory=KB_SDK")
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

    # Every wheel carries the marker that tells a type checker to read the installed
    # package's own annotations. Without it a host's checker treats the package as
    # untyped, however well the code is annotated.
    assert set(IMPORT_PACKAGE) == set(PACKAGES) and set(IMPORT_PACKAGE.values()) == set(MODULES)
    for distribution, package in IMPORT_PACKAGE.items():
        (wheel,) = wheels.glob(f"{distribution.replace('-', '_')}-{VERSION}-*.whl")
        with zipfile.ZipFile(wheel) as z:
            assert f"{package}/py.typed" in z.namelist(), distribution

    # Each wheel names every sibling it needs as `<name>==<version>`: no bare name, no
    # range, no path, no URL. An installer that is handed the files can then only take
    # them from one release, and one that is handed too few refuses. `ego-os` requires
    # three of its siblings outright; its extras ask the engine for the extra of the
    # same name, and the server extra adds the MCP server.
    pins = {distribution: sorted(
                requirement for requirement in _requires(wheels, distribution)
                if _requirement_name(requirement) in PACKAGES)
            for distribution in PACKAGES}
    assert pins == {
        "ego-os": sorted([
            *(f"{name}=={VERSION}" for name in HEADLESS if name != "ego-os"),
            f"ego-os-core[graph]=={VERSION}; extra == 'graph'",
            f"ego-os-core[server]=={VERSION}; extra == 'server'",
            f"ego-os-core[telemetry]=={VERSION}; extra == 'telemetry'",
            f"ego-os-mcp=={VERSION}; extra == 'server'"]),
        "ego-os-mcp": sorted(f"{name}=={VERSION}" for name in (
            "ego-os-core", "ego-os-retrieval", "ego-os-connectors")),
        "ego-os-retrieval": [f"ego-os-core=={VERSION}"],
        "ego-os-connectors": [f"ego-os-core=={VERSION}"],
        "ego-os-core": [],
    }
    # Nothing an extra brings is required outright, by the package a host installs or by
    # the three it always takes with it.
    for distribution in HEADLESS:
        outright = {_requirement_name(requirement)
                    for requirement in _requires(wheels, distribution)
                    if "extra ==" not in requirement}
        assert not outright & set(OPTIONAL), (distribution, sorted(outright & set(OPTIONAL)))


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


def test_the_wheel_environment_runs_the_example_host(wheel_env, database, tmp_path):
    """The example host of `KB_SDK/examples/orchard_desk`, run the way its README says by
    the interpreter of the wheel environment: what a reader who installed the packages
    and copied the example gets. The steps and the assertions are in
    `tests.example_host`; the example's files come from this tree, because no wheel
    carries them."""
    run_example(wheel_env.python, database=database, work=tmp_path)


# ---- the bare environment ---------------------------------------------------------------

# Which of the named distributions an environment holds, and how much it holds in all.
_HELD_SCRIPT = """\
import json, sys
from importlib.metadata import PackageNotFoundError, distribution, distributions
held = {}
for name in json.loads(sys.argv[1]):
    try:
        held[name] = distribution(name).version
    except PackageNotFoundError:
        held[name] = None
print(json.dumps({"held": held,
                  "count": len({d.metadata["Name"].lower() for d in distributions()})}))
"""


def _held(env: SimpleNamespace, names: tuple[str, ...], work: Path) -> dict:
    return _answer(_run([env.python, "-c", _HELD_SCRIPT, json.dumps(list(names))],
                        cwd=work / "empty", home=work / "home"))


def test_the_install_without_extras_holds_none_of_the_optional_packages(
        bare_env, wheel_env, tmp_path):
    """`ego-os` with no extra installs no clustering package, nothing that listens on
    HTTP, no MCP server and no OpenTelemetry package; the extras add all of them. What the engine no longer
    requires is in neither. This holds at the versions `uv.lock` pins (`constraints`): the
    declared range of `anthropic` reaches version 2, which requires `opentelemetry-api`, so an
    install resolved to the newest versions holds the API without the extra (`OPTIONAL` is
    asked at the locked versions on purpose). Asked of the installer's own records, not of what happens to
    import."""
    bare = _held(bare_env, (*PACKAGES, *OPTIONAL, *DROPPED), tmp_path)
    assert {name for name, version in bare["held"].items() if version} == set(HEADLESS)
    assert all(bare["held"][name] == VERSION for name in HEADLESS), bare["held"]
    assert [name for name in (*OPTIONAL, *DROPPED) if bare["held"][name] is not None] == []

    full = _held(wheel_env, (*PACKAGES, *OPTIONAL, *DROPPED), tmp_path)
    assert [name for name, version in full["held"].items()
            if version is None and name not in DROPPED] == []
    assert [name for name in DROPPED if full["held"][name] is not None] == []
    assert bare["count"] < full["count"], (bare["count"], full["count"])

    # The table every missing-extra check reads agrees with what the two installs hold:
    # each import name an extra brings is absent from the first and present in the second.
    brought = sorted(set().union(*extras.EXTRAS.values()))
    code = ("import json\nfrom importlib.util import find_spec\n"
            f"print(json.dumps([m for m in {brought!r} if find_spec(m)]))\n")
    assert _answer(_python(bare_env, code, tmp_path)) == []
    assert _answer(_python(wheel_env, code, tmp_path)) == brought


# ---- what an install holds, and what its modules import ---------------------------------

# What an environment holds, read from the installer's records with the environment's own
# interpreter: for each of the five packages that is installed, its files (by their path
# inside the install, with where each is on disk), its commands and its requirements; the
# version of every distribution; and the top-level names each distribution can be
# imported by.
_INVENTORY_SCRIPT = """\
import json, re, sys
from importlib.metadata import (
    PackageNotFoundError, distribution, distributions, packages_distributions)

def normal(name):
    return re.sub(r"[-_.]+", "-", name).lower()

ours = {}
for name in json.loads(sys.argv[1]):
    try:
        found = distribution(name)
    except PackageNotFoundError:
        continue
    ours[name] = {
        "files": {file.as_posix(): str(found.locate_file(file)) for file in found.files or ()
                  if not file.parts[0].endswith(".dist-info") and ".." not in file.parts
                  and "__pycache__" not in file.parts},
        "scripts": {point.name: point.value for point in found.entry_points
                    if point.group == "console_scripts"},
        "requires": found.requires or []}
imports = {}
for package, names in packages_distributions().items():
    for name in names:
        imports.setdefault(normal(name), set()).add(package)
print(json.dumps({
    "ours": ours,
    "versions": {normal(d.metadata["Name"]): d.version for d in distributions()},
    "imports": {name: sorted(packages) for name, packages in imports.items()}}))
"""


def _normal(name: str) -> str:
    """A distribution's name as installers compare it."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _inventory(env: SimpleNamespace, work: Path) -> dict:
    return _answer(_run([env.python, "-I", "-c", _INVENTORY_SCRIPT, json.dumps(list(PACKAGES))],
                        cwd=work / "empty", home=work / "home"))


@pytest.fixture(scope="session")
def bare_inventory(bare_env, tmp_path_factory) -> dict:
    """What the install without extras holds."""
    return _inventory(bare_env, tmp_path_factory.mktemp("bare-inventory"))


@pytest.fixture(scope="session")
def wheel_inventory(wheel_env, tmp_path_factory) -> dict:
    """What the full install holds."""
    return _inventory(wheel_env, tmp_path_factory.mktemp("full-inventory"))


@pytest.fixture(scope="session")
def optional_names(bare_inventory, wheel_inventory) -> set[str]:
    """The import names only an extra brings: every top-level name the full install can
    import and the install without extras cannot. Read from the two installs and written
    nowhere, so a package an extra starts to bring is optional here the day it arrives."""
    def importable(inventory: dict) -> set[str]:
        return {package for packages in inventory["imports"].values() for package in packages}

    names = importable(wheel_inventory) - importable(bare_inventory)
    assert names, "the full install can import nothing the install without extras cannot"
    return names


def _module_of(file: str) -> str | None:
    """The module a file of an install is, from its path inside the install; None for a
    file that is not Python source, and for the default files the engine packages as
    data."""
    path = PurePosixPath(file)
    if path.suffix != ".py" or "_defaults" in path.parts:
        return None
    return ".".join(path.parts[:-1] if path.name == "__init__.py"
                    else (*path.parts[:-1], path.stem))


def _modules(inventory: dict) -> dict[str, Path]:
    """Every module the packages of ours in `inventory` installed, with its source file.
    Listed from each distribution's own record of its files, so a new top-level package
    cannot be left out."""
    return {module: Path(path) for held in inventory["ours"].values()
            for file, path in held["files"].items() if (module := _module_of(file))}


def _imports(source: str, module: str, is_package: bool) -> list[tuple[str, bool]]:
    """Every module name the source of `module` imports, each with whether that import
    runs when the module itself is imported.

    All of them are found: at the top, inside a `try`, a class or an `if`, and inside a
    function, where the import runs only when the function is called. A relative import
    is resolved against `module`. `from a import b` gives both `a` and `a.b`, because `b`
    may be a module. `importlib.import_module("a")` and `__import__("a")` count when the
    name is written out. The one statement left out is an import under `if
    TYPE_CHECKING:`, which never runs."""
    package = module.split(".") if is_package else module.split(".")[:-1]
    found: list[tuple[str, bool]] = []

    def visit(node: ast.AST, at_import: bool) -> None:
        if isinstance(node, ast.Import):
            found.extend((alias.name, at_import) for alias in node.names)
            return
        if isinstance(node, ast.ImportFrom):
            base = package[:len(package) - node.level + 1] if node.level else []
            stem = ".".join([*base, *([node.module] if node.module else [])])
            found.append((stem, at_import))
            found.extend((f"{stem}.{alias.name}", at_import) for alias in node.names)
            return
        if isinstance(node, ast.Call):
            called = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            if (called in ("import_module", "__import__") and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and not node.args[0].value.startswith(".")):
                found.append((node.args[0].value, at_import))
        children: list[ast.AST] | None = None
        if isinstance(node, ast.If):
            test = node.test
            if getattr(test, "id", None) == "TYPE_CHECKING" or (
                    getattr(test, "attr", None) == "TYPE_CHECKING"):
                children = list(node.orelse)
        inside = at_import and not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                                     ast.Lambda))
        for child in (ast.iter_child_nodes(node) if children is None else children):
            visit(child, inside)

    visit(ast.parse(source), True)
    return found


def test_the_reader_of_optional_imports_sees_guarded_nested_and_relative_ones():
    """The reader the boundary tests rely on, on source written out here. It finds an
    import inside a `try`, a class, an `else` and a function, resolves a relative one,
    counts a module named to `import_module`, tells an import that runs when the module
    is imported from one inside a function, and leaves out only what is under `if
    TYPE_CHECKING:`."""
    source = (
        "import alpha.one\n"
        "from beta import two\n"
        "try:\n"
        "    import gamma\n"
        "except ImportError:\n"
        "    gamma = None\n"
        "class Holder:\n"
        "    from delta import three\n"
        "if TYPE_CHECKING:\n"
        "    import never\n"
        "else:\n"
        "    import epsilon\n"
        "if typing.TYPE_CHECKING:\n"
        "    from never_either import four\n"
        "def later():\n"
        "    import zeta\n"
        "    from ..uncle import five\n"
        "    importlib.import_module('eta.six')\n"
        "async def much_later():\n"
        "    with open(path):\n"
        "        __import__('theta')\n"
        "from . import near\n"
        "from .near import far\n")
    found = set(_imports(source, "pkg.sub.module", False))
    assert {name for name, runs in found if runs} == {
        "alpha.one", "beta", "beta.two", "gamma", "delta", "delta.three", "epsilon",
        "pkg.sub", "pkg.sub.near", "pkg.sub.near.far"}
    assert {name for name, runs in found if not runs} == {
        "zeta", "pkg.uncle", "pkg.uncle.five", "eta.six", "theta"}
    # In a package's own file a single dot is the package itself.
    assert _imports("from . import part\n", "pkg.sub", True) == [
        ("pkg.sub", True), ("pkg.sub.part", True)]


def _optional_imports(inventory: dict, optional: set[str]) -> dict[str, dict[str, bool]]:
    """Every module of ours in `inventory` that imports a name in `optional`, with each
    such name and whether one of its imports runs when the module is imported."""
    found: dict[str, dict[str, bool]] = {}
    for module, path in _modules(inventory).items():
        source = path.read_text(encoding="utf-8")
        for name, at_import in _imports(source, module, path.name == "__init__.py"):
            top = name.partition(".")[0]
            if top in optional:
                seen = found.setdefault(module, {})
                seen[top] = seen.get(top, False) or at_import
    return found


def _owner() -> dict[str, str]:
    """The extra that brings each optional import name, from the table every
    missing-extra check reads."""
    return {name: extra for extra, names in extras.EXTRAS.items() for name in names}


# Import one module in an interpreter of its own and say which stand-ins for a missing
# extra it holds, and what each gives when it is used: by an attribute, and by a call.
# The module is imported before anything else of ours, so nothing is loaded for it.
_PROBE = """\
import importlib, inspect, json, sys
module = importlib.import_module(sys.argv[1])
from kb_core import extras

held = []
for name, value in sorted(vars(module).items()):
    if not isinstance(value, extras.Absent):
        continue
    said = []
    for use in (lambda: value.anything, lambda: value()):
        try:
            use()
        except extras.MissingExtra as error:
            said.append(str(error))
        else:
            said.append(None)
    held.append({"name": name, "extra": value.extra, "feature": value.feature, "said": said,
                 "wrapped": hasattr(value, "__wrapped__")})
# What a documentation or test tool does to every module it finds.
inspect.getmembers(module)
print("\\n" + json.dumps(held))
"""


def _walk(env: SimpleNamespace, modules, work: Path) -> dict[str, dict]:
    """Import each of `modules` with the environment's interpreter, each in a process of
    its own: a module that imports cleanly only after another one has loaded what it
    needs would pass in a shared interpreter. For each, either `error` (the last line the
    failed import wrote) or `held` (its stand-ins, as `_PROBE` reports them). A few run
    at a time, each isolated from the working directory and the environment."""
    environment, empty = clean_env(work / "home"), work / "empty"
    empty.mkdir(parents=True, exist_ok=True)

    def load(module: str) -> tuple[str, dict]:
        done = subprocess.run([str(env.python), "-I", "-c", _PROBE, module], cwd=empty,
                              env=environment, capture_output=True, text=True, timeout=300)
        if done.returncode:
            return module, {"error": (done.stderr.strip().splitlines() or ["no output"])[-1]}
        return module, {"held": json.loads(done.stdout.strip().splitlines()[-1])}

    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(load, sorted(modules)))


@pytest.fixture(scope="session")
def bare_walk(bare_env, bare_inventory, tmp_path_factory) -> dict[str, dict]:
    """Every module of the install without extras, imported there."""
    return _walk(bare_env, _modules(bare_inventory), tmp_path_factory.mktemp("bare-walk"))


# ---- the boundary: optional packages ----------------------------------------------------

def test_the_extras_table_names_the_optional_imports_the_packages_declare(
        wheel_inventory, optional_names):
    """`kb_core.extras.EXTRAS`, the table every missing-extra check and message is built
    from, says what the packaging says: for each extra, the import names of the
    distributions that `ego-os` and the engine declare under it. Read from the installed
    metadata of the full install, so the error and the packaging cannot drift apart."""
    brought = {name for names in extras.EXTRAS.values() for name in names}
    assert brought <= optional_names, sorted(brought - optional_names)

    declared: dict[str, set[str]] = {}
    for package in ("ego-os", "ego-os-core"):
        for requirement in wheel_inventory["ours"][package]["requires"]:
            extra = re.search(r"""extra\s*==\s*['"]([^'"]+)['"]""", requirement)
            needed = _requirement_name(requirement)
            # `ego-os` reaches the engine's extra of the same name; what that brings is
            # read from the engine's own lines.
            if extra and needed != "ego-os-core":
                declared.setdefault(extra[1], set()).update(
                    wheel_inventory["imports"][_normal(needed)])
    assert declared == {extra: set(names) for extra, names in extras.EXTRAS.items()}


def test_every_optional_import_of_the_headless_install_is_listed(
        bare_inventory, optional_names):
    """Every import of an optional package in the install without extras is accounted
    for. The import statements of every installed file of the four packages are read, at
    any depth and inside a `try` or not, so a guard cannot hide one. An optional name
    that no extra owns may not be imported at all, and the modules that import the
    others are exactly `NEEDS_EXTRA`, with the extras each needs: a new one must be
    listed, and an entry nothing backs fails."""
    # The four packages and not the MCP server, which only the server extra brings.
    assert set(bare_inventory["ours"]) == set(HEADLESS)
    assert len(_modules(bare_inventory)) > 100

    owner = _owner()
    found = _optional_imports(bare_inventory, optional_names)
    unowned = sorted((module, name) for module, names in found.items()
                     for name in names if name not in owner)
    assert unowned == [], ("imports of a package the install without extras does not hold "
                           f"and no extra of kb_core.extras.EXTRAS brings: {unowned}")

    needs = {module: {owner[name] for name in names} for module, names in found.items()}
    unlisted = {module: sorted(needed) for module, needed in needs.items()
                if needed - NEEDS_EXTRA.get(module, set())}
    stale = {module: sorted(listed) for module, listed in NEEDS_EXTRA.items()
             if listed - needs.get(module, set())}
    assert unlisted == {}, ("modules that import an optional package and are not listed "
                            f"with that extra in NEEDS_EXTRA: {unlisted}")
    assert stale == {}, f"entries of NEEDS_EXTRA that no import backs: {stale}"
    assert needs == NEEDS_EXTRA


def test_the_install_without_extras_imports_every_module(bare_inventory, bare_walk):
    """Every module of the headless install imports where no extra is: an optional
    package is never required at import. A module that uses one binds a stand-in in its
    place (`kb_core.extras`), so its constants and the functions that need no extra keep
    working, and only the feature itself raises."""
    modules = set(bare_walk)
    assert modules == set(_modules(bare_inventory))
    # The walk found the packages it was meant to, the modules that use an optional
    # package among them.
    assert {module.split(".")[0] for module in modules} == {
        "kb_core", "dashboard", "kb_retrieval", "kb_connectors", "ego_os"}
    assert set(NEEDS_EXTRA) | {"kb_core.consolidate", "kb_core.consolidate_daemon",
                               "ego_os.serve", "ego_os.init", "kb_core.extras"} <= modules
    assert len(modules) > 100, len(modules)
    # The only modules that do not import are the three whose code moved to the
    # connectors package: each refuses on purpose, in an install with every extra too,
    # with a line that names where it went.
    failed = {module: seen["error"] for module, seen in bare_walk.items() if "error" in seen}
    assert failed == MOVED


def test_the_headless_install_gives_the_one_line_error_for_every_listed_module(
        bare_inventory, bare_walk, optional_names):
    """What a module of `NEEDS_EXTRA` is in the install without extras. Where its optional
    import runs when the module is imported, the module binds a stand-in of
    `kb_core.extras` for each extra it lacks, and using the stand-in, by an attribute or a
    call, raises `MissingExtra` with the one line. Any other fallback fails here: a name
    bound to None, or to a substitute that works quietly, leaves no stand-in. Where the
    import is only inside a function, a command of `COMMAND_NEEDS` stands in front of
    it."""
    # No module asked for a package that is not there. The import walk fails for these
    # too; this says which rule they broke.
    not_found = {module: seen["error"] for module, seen in bare_walk.items()
                 if "ModuleNotFoundError" in seen.get("error", "")}
    assert not_found == {}, f"modules that require an optional package at import: {not_found}"

    held = {module: {stand_in["extra"] for stand_in in seen["held"]}
            for module, seen in bare_walk.items() if seen.get("held")}
    # A stand-in is bound only where the list says the module needs that extra.
    unlisted = {module: sorted(bound) for module, bound in held.items()
                if bound - NEEDS_EXTRA.get(module, set())}
    assert unlisted == {}, f"modules that hold a stand-in and are not in NEEDS_EXTRA: {unlisted}"

    owner = _owner()
    found = _optional_imports(bare_inventory, optional_names)
    for module, names in sorted(found.items()):
        at_import = {owner[name] for name, runs in names.items() if runs and name in owner}
        unbound = sorted(at_import - held.get(module, set()))
        assert unbound == [], (
            f"{module} imports a package of the extra {unbound} when it is imported and "
            "binds no stand-in of kb_core.extras for it: the only fallback a guarded "
            "import may bind is kb_core.extras.stand_in(...)")
    assert held, "no module of the install without extras holds a stand-in"

    for module, seen in sorted(bare_walk.items()):
        for stand_in in seen.get("held", ()):
            line = extras.message(stand_in["extra"], stand_in["feature"])
            assert stand_in["said"] == [line, line], (module, stand_in)
            assert "\n" not in line and "pip install" not in line, line
            assert f"[{stand_in['extra']}]" in line and stand_in["feature"] in line, line
            assert f"'ego-os[{stand_in['extra']}]'" in line, line
            # To a tool that asks an object for the function it wraps, a stand-in is an
            # ordinary value.
            assert stand_in["wrapped"] is False, (module, stand_in)

    # An import inside a function leaves nothing to look at in the module, so each such
    # module is named by the command that checks for the extra before the function runs.
    guarded = {module for _, _, modules, _ in COMMAND_NEEDS.values() for module in modules}
    only_in_functions = {module for module, names in found.items() if not any(names.values())}
    assert only_in_functions and only_in_functions <= guarded, sorted(only_in_functions - guarded)


def test_the_full_install_imports_every_module_and_holds_no_stand_in(
        wheel_env, wheel_inventory, tmp_path):
    """With every extra every module of all five packages imports, the three that moved
    aside, and none holds a stand-in: the guards bind the real packages."""
    assert set(wheel_inventory["ours"]) == set(PACKAGES)
    walk = _walk(wheel_env, _modules(wheel_inventory), tmp_path)
    assert {module.split(".")[0] for module in walk} == {*MODULES, "dashboard"}
    assert {module: seen["error"] for module, seen in walk.items() if "error" in seen} == MOVED
    assert {module: seen["held"] for module, seen in walk.items() if seen.get("held")} == {}


def test_every_third_party_distribution_is_held_to_the_lock(
        bare_inventory, wheel_inventory, constraints):
    """Every distribution of somebody else's in the two wheel installs is at the version
    the constraints file gives it, which is the one `KB_SDK/uv.lock` records. A package
    an extra brings that the file did not name would be installed at its newest release,
    and these tests would then run on versions the rest of the suite never saw."""
    pinned: dict[str, str] = {}
    for line in constraints.read_text(encoding="utf-8").splitlines():
        pin = re.match(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;]+)", line)
        if pin:
            pinned[_normal(pin[1])] = pin[2]
    for inventory in (bare_inventory, wheel_inventory):
        theirs = {name: version for name, version in inventory["versions"].items()
                  if name not in PACKAGES}
        assert theirs, inventory["versions"]
        floating = {name: {"installed": version, "locked": pinned.get(name)}
                    for name, version in theirs.items() if pinned.get(name) != version}
        assert floating == {}, f"installed at a version the lock does not give: {floating}"
    # The second install is the larger one: what the extras bring was looked at too.
    assert set(bare_inventory["versions"]) < set(wheel_inventory["versions"])


def _one_line_refusal(done: subprocess.CompletedProcess, extra: str, feature: str) -> None:
    """The command stopped for a missing extra: status 1, and on stderr exactly one line
    that holds the line every missing extra gives. No traceback, and no install command:
    none of these packages is on an index, so a command that names one would be wrong."""
    assert done.returncode == 1, (done.returncode, done.stdout, done.stderr)
    assert done.stderr.endswith("\n") and done.stderr.count("\n") == 1, done.stderr
    assert extras.message(extra, feature) in done.stderr, done.stderr
    assert "Traceback" not in done.stderr and "pip install" not in done.stderr
    assert f"'ego-os[{extra}]'" in done.stderr


def _calls(source: str) -> set[str]:
    """The name of every function or method the source calls."""
    return {name for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
            and (name := getattr(node.func, "attr", None) or getattr(node.func, "id", None))}


def test_the_headless_install_names_every_command_that_needs_an_extra(bare_inventory):
    """`COMMAND_NEEDS` leaves no command out. Every installed command whose module is in
    `NEEDS_EXTRA`, or whose module stops for a missing extra before it starts
    (`require_or_exit`), has a row, and so have the three forms of `kb` that need one.
    A row whose command is no longer one of those fails as well."""
    scripts = {name: target.partition(":")[0] for held in bare_inventory["ours"].values()
               for name, target in held["scripts"].items()}
    sources = _modules(bare_inventory)
    stops = {module for module, path in sources.items()
             if "require_or_exit" in _calls(path.read_text(encoding="utf-8"))}
    assert {"kb_core.consolidate_cli", "kb_core.consolidate_daemon"} <= stops, sorted(stops)

    needing = {name for name, module in scripts.items()
               if module in NEEDS_EXTRA or module in stops}
    tabled = {line.split()[0] for line in COMMAND_NEEDS}
    assert needing - tabled == set(), f"commands that need an extra and have no row: {needing - tabled}"
    assert tabled - needing == set(), f"rows for a command that needs no extra: {tabled - needing}"
    assert {"kb mcp", "kb mcp --attach", "kb serve"} <= set(COMMAND_NEEDS)

    for line, (extra, feature, modules, where) in COMMAND_NEEDS.items():
        assert extra in extras.EXTRAS and feature and where in _PLACES, line
        for module in modules:
            assert extra in NEEDS_EXTRA.get(module, set()), (line, module)


def test_a_feature_that_needs_a_missing_extra_says_so_in_one_line(bare_env, tmp_path):
    """In the install without extras each command of `COMMAND_NEEDS` refuses to start,
    before it opens a database: it never runs without the part, and never leaves it out
    quietly. What needs no extra keeps working."""
    home, empty = tmp_path / "home", tmp_path / "empty"
    scripts = bare_env.root / "bin"

    # A host's directory with its config, and a second one whose config switches the
    # push receiver on. The database address reaches nothing: no command gets that far.
    places: dict[str, tuple[Path, dict[str, str]]] = {_NOWHERE: (empty, {})}
    more = {_RECEIVER: "\n[ingest.receiver]\nenabled = true\n",
            _HTTP: "\n[http]\nenabled = true\n"}
    for where, name in ((_HOST, "host"), (_RECEIVER, "host-with-receiver"),
                        (_HTTP, "host-with-http")):
        host = tmp_path / name
        write_config(host)
        if where in more:
            with (host / "kb.toml").open("a", encoding="utf-8") as config:
                config.write(more[where])
        places[where] = (host, {"PYTHONPATH": str(host),
                                "HOST_DATABASE_URL": "postgresql://127.0.0.1:1/none"})

    refused = {}
    for line, (extra, feature, _, where) in COMMAND_NEEDS.items():
        command, *arguments = line.split()
        # Installed although its extra is not: the command comes with the engine.
        assert (scripts / command).is_file(), command
        cwd, configured = places[where]
        if command != "kb" and where != _NOWHERE:
            # `kb` finds the config in the directory it runs in; the engine's own
            # commands are told where it is.
            configured = {**configured, "KB_CONFIG": str(cwd / "kb.toml")}
        refused[line] = _run([scripts / command, *arguments], cwd=cwd, home=home, **configured)
        _one_line_refusal(refused[line], extra, feature)
        assert refused[line].stdout == "", (line, refused[line].stdout)
    # The MCP server's own command belongs to the package the server extra brings.
    assert not (scripts / "kb-mcp").exists()

    # Where nothing is configured the receiver is on by default, so the same two commands
    # refuse there as well, and name the variable that switches it off.
    assert set(RECEIVER_ON_BY_DEFAULT) < set(COMMAND_NEEDS)
    for line, feature in RECEIVER_ON_BY_DEFAULT.items():
        command, *arguments = line.split()
        by_default = _run([scripts / command, *arguments], cwd=empty, home=home)
        _one_line_refusal(by_default, "server", feature)
        assert "KB_INGEST_RECEIVER=0" in by_default.stderr, by_default.stderr
        assert "[ingest.receiver]" not in by_default.stderr, by_default.stderr
        assert by_default.stdout == "", (line, by_default.stdout)
    assert refused["kb serve --only ingest"].stderr.endswith(
        " To run without: [ingest.receiver] enabled = false in the config.\n")
    assert refused["kb serve --only http"].stderr.endswith(
        " To run without: kb serve --except http.\n")
    # With the variable at 0, `kb serve` gets past the check without the packages: what
    # stops it next is the database it was not given.
    switched_off = _run([bare_env.kb, "serve", "--only", "ingest"], cwd=empty, home=home,
                        KB_INGEST_RECEIVER="0")
    assert switched_off.returncode == 1 and "needs the optional" not in switched_off.stderr
    assert "KB_DATABASE_URL is not set" in switched_off.stderr, switched_off.stderr
    # The command's own name is in its line once.
    assert refused["kb mcp"].stderr.startswith("kb mcp needs the optional [server] packages")

    # Plain `kb serve` runs every service: the first one found short is named, the line
    # says the selection needs the other extra too, and nothing is started with a service
    # left out.
    assert "needs [server] as well" in refused["kb serve"].stderr

    # What needs no extra: the command itself and a config check.
    version = _run([bare_env.kb, "--version"], cwd=empty, home=home)
    assert (version.returncode, version.stdout.strip()) == (0, f"ego-os {VERSION}"), version.stderr
    host, _ = places[_HOST]
    check = _run([bare_env.kb, "config", "check", "kb.toml"], cwd=host, home=home,
                 PYTHONPATH=str(host))
    assert check.returncode == 0, check.stderr


_HTTP_MODULES = ("kb_core.httpapi", "kb_core.httpapi.auth", "kb_core.httpapi.schema",
                 "kb_core.httpapi.app", "kb_core.httpapi.__main__", "ego_os", "ego_os.serve")

# What importing the HTTP API's modules loads in an environment, and what its parts do
# there: the recorded schema file, the bind plan, and the application itself.
_HTTP_SCRIPT = f"""\
import hashlib, importlib, json, sys
from importlib.util import find_spec
for module in {_HTTP_MODULES!r}:
    importlib.import_module(module)
from ego_os import Http, Memories
from kb_core import extras
from kb_core.httpapi import app, auth, schema
plan = auth.bind_plan(Http(enabled=True), {{}})
try:
    app.build_api(None, plan, Http(enabled=True))
    built = "built"
except extras.MissingExtra as missing:
    built = str(missing)
print(json.dumps({{
    "found": [name for name in ("fastapi", "starlette", "uvicorn") if find_spec(name)],
    "loaded": sorted({{name.split(".")[0] for name in sys.modules}}
                     & {{"fastapi", "starlette", "uvicorn"}}),
    "schema": hashlib.sha256(schema.schema_bytes()).hexdigest(),
    "plan": [plan.host, plan.loopback, plan.guarded], "built": built}}))
"""


def test_the_headless_install_has_no_http_dependencies(bare_env, wheel_env, tmp_path):
    """The HTTP API adds nothing to the install without extras. FastAPI, Starlette and
    uvicorn are not installed there, and importing every module of the API, `ego_os` and
    `kb serve` loads none of them. The parts that need no web framework still work (the
    recorded schema file is in the wheel, the bind plan is judged), building the
    application raises the one line, and the module `kb serve` would run stops with that
    line before it reads a config. With the extra the same modules import the framework
    and the application is built."""
    import hashlib

    from kb_core.httpapi import schema

    recorded = hashlib.sha256(schema.schema_bytes()).hexdigest()
    line = extras.message("server", "the HTTP API")
    bare = _answer(_python(bare_env, _HTTP_SCRIPT, tmp_path))
    assert bare == {"found": [], "loaded": [], "schema": recorded,
                    "plan": ["127.0.0.1", True, True], "built": line}

    direct = _run([bare_env.python, "-P", "-m", "kb_core.httpapi"], cwd=tmp_path / "empty",
                  home=tmp_path / "home")
    _one_line_refusal(direct, "server", "the HTTP API")
    assert direct.stdout == ""

    full = _answer(_python(wheel_env, _HTTP_SCRIPT, tmp_path))
    assert full["found"] == ["fastapi", "starlette", "uvicorn"]
    assert full["schema"] == recorded and full["built"] == "built"


_HTTP_HOST = """\
[database]
url = { env = "HOST_DATABASE_URL" }
schema = "kb"

[http]
enabled = true
port = 0
secret = { env = "ORCHARD_HTTP_SECRET" }
"""

_ADD_SCRIPT = """\
from ego_os import Memories
with Memories.open() as memories:
    added = memories.add("The orchard gate is oiled every spring.", key="garden:gate",
                         title="Gate", under="garden")
    print(added.id)
"""

# The line uvicorn writes once its socket listens, as `kb serve` relays it for the
# `http` service. The listener is given port 0, so this is where its port is read.
_LISTENING = re.compile(r"Uvicorn running on http://127\.0\.0\.1:(\d+)")


def _http(port: int, method: str, path: str, *, body: bytes | None = None,
          headers: dict | None = None) -> tuple[int, bytes]:
    import http.client

    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        reply = connection.getresponse()
        return reply.status, reply.read()
    finally:
        connection.close()


def test_a_memory_added_in_python_is_found_over_http(wheel_env, database, tmp_path):
    """From the built wheels: `kb migrate`, a memory added through `ego_os.Memories`, then
    `kb serve --only http` on a port of the listener's own choosing. The search over HTTP
    finds that memory, framed; a request without the secret is denied; the schema served
    is the file the wheel carries; there is no write route; and SIGTERM stops the
    supervisor and its one service with status 0."""
    from kb_core.httpapi import schema

    host = tmp_path / "host"
    host.mkdir()
    (host / "kb.toml").write_text(_HTTP_HOST, encoding="utf-8")
    secret = "wxyz" * 16            # long enough for the strength rule; plainly no credential
    env = clean_env(tmp_path / "home", HOST_DATABASE_URL=database,
                    ORCHARD_HTTP_SECRET=secret, KB_CONFIG=str(host / "kb.toml"))

    migrated = subprocess.run([str(wheel_env.kb), "migrate"], cwd=host, env=env,
                              capture_output=True, text=True, timeout=300)
    assert migrated.returncode == 0, migrated.stderr
    added = subprocess.run([str(wheel_env.python), "-c", _ADD_SCRIPT], cwd=tmp_path / "home",
                           env=env, capture_output=True, text=True, timeout=300)
    assert added.returncode == 0, added.stderr
    memory_id = added.stdout.strip()

    bearer = {"Authorization": f"Bearer {secret}", "Content-Type": "application/json"}
    query = json.dumps({"query": "orchard gate"}).encode()
    with running([str(wheel_env.kb), "serve", "--only", "http"], env=env, cwd=host) as run:
        found = _until(lambda: _LISTENING.search(run.output() + run.errors()), run,
                       "the HTTP API listened")
        port = int(found.group(1))
        assert port != 0

        assert _http(port, "GET", "/healthz") == (200, b'{"ok":true}')
        status, body = _http(port, "POST", "/v1/search", body=query,
                             headers={"Content-Type": "application/json"})
        assert status == 401 and json.loads(body)["error"]["code"] == "unauthorized"

        status, body = _http(port, "POST", "/v1/search", body=query, headers=bearer)
        assert status == 200, body
        results = json.loads(body)
        (hit,) = results["hits"]
        frame = results["untrusted"]["frame"]
        assert hit["memory"]["id"] == memory_id and hit["memory"]["key"] == "garden:gate"
        assert hit["memory"]["content"] == (
            f"<untrusted-{frame}>The orchard gate is oiled every spring.</untrusted-{frame}>")
        assert results["embedder"] == "off" and results["confidence"]["level"] == "keyword"

        status, body = _http(port, "GET", f"/v1/memories/{memory_id}", headers=bearer)
        assert status == 200 and json.loads(body)["memory"]["title"] == "Gate"
        status, body = _http(port, "GET", "/v1/memories?under=garden", headers=bearer)
        assert status == 200 and [m["id"] for m in json.loads(body)["items"]] == [memory_id]

        # The packaged data file, byte for byte the one in this tree.
        status, body = _http(port, "GET", "/v1/openapi.json", headers=bearer)
        assert status == 200 and body == schema.schema_bytes()
        assert json.loads(body)["openapi"] == "3.1.0"

        status, body = _http(port, "POST", "/v1/memories", body=b"{}", headers=bearer)
        assert status == 405 and json.loads(body)["error"]["code"] == "method_not_allowed"

        assert "[kb-serve] restarting" not in run.output()
        assert stop(run) == 0, run.output() + run.errors()
    assert secret not in run.output() + run.errors()
    assert "orchard gate" not in run.output() + run.errors()


def test_telemetry_switched_on_without_its_extra_is_one_line(bare_env, tmp_path):
    """A config that says `[telemetry] enabled = true` in the install without extras:
    `kb sync` stops with the one line naming `ego-os[telemetry]`, status 1, no traceback,
    before it opens the database. `kb config check` refuses it the same way, and the same
    config with the switch off syncs as far as the database it was not given."""
    home, host = tmp_path / "home", tmp_path / "host"
    config = write_config(host)
    with config.open("a", encoding="utf-8") as out:
        out.write("\n[telemetry]\nenabled = true\n")
    env = {"PYTHONPATH": str(host), "HOST_DATABASE_URL": "postgresql://127.0.0.1:1/none"}
    refused = _run([bare_env.kb, "sync", "tickets"], cwd=host, home=home, **env)
    _one_line_refusal(refused, "telemetry", "telemetry")
    assert refused.stderr.startswith("kb sync: telemetry.enabled: telemetry needs the "
                                     "optional [telemetry] packages"), refused.stderr
    assert refused.stdout == ""
    check = _run([bare_env.kb, "config", "check", "kb.toml"], cwd=host, home=home, **env)
    assert check.returncode == 1 and "'ego-os[telemetry]'" in check.stderr, check.stderr
    assert "Traceback" not in check.stderr

    config.write_text(config.read_text(encoding="utf-8").replace(
        "enabled = true\n", "enabled = false\n"), encoding="utf-8")
    off = _run([bare_env.kb, "sync", "tickets"], cwd=host, home=home, **env)
    assert off.returncode != 0 and "needs the optional" not in off.stderr, off.stderr

    # Every other refusal of a config stays a usage error with status 2: a switch that is
    # not a boolean is a config that cannot be read, not a missing extra.
    config.write_text(config.read_text(encoding="utf-8").replace(
        "enabled = false\n", 'enabled = "yes"\n'), encoding="utf-8")
    unread = _run([bare_env.kb, "sync", "tickets"], cwd=host, home=home, **env)
    assert unread.returncode == 2, (unread.returncode, unread.stderr)
    assert "telemetry.enabled" in unread.stderr and "needs the optional" not in unread.stderr


def test_kb_init_writes_and_verifies_a_config_in_the_install_without_extras(bare_env, tmp_path):
    """`kb init` is the first command a new host runs, before it has chosen an extra. In
    the install without extras it writes the default config, and it writes one with an
    embedding endpoint and a folder of notes too: the routing writer, both loaders, the
    one-text embed that verifies the model and the notes' connector all run there, and the
    files pass `kb config check`."""
    home = tmp_path / "home"
    plain = tmp_path / "plain"
    done = _run([bare_env.kb, "init", "--database-url-env", "ORCHARD_KB_DATABASE_URL"],
                cwd=plain, home=home)
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert sorted(p.name for p in plain.iterdir()) == ["kb.toml"]
    config = tomllib.loads((plain / "kb.toml").read_text(encoding="utf-8"))
    assert config["embedding"] == {"enabled": False}
    assert config["enrichment"] == {"llm_passes": False}

    remote = tmp_path / "remote"
    notes = tmp_path / "Notes"
    notes.mkdir()
    (notes / "Orchard.md").write_text("Pears in September.\n", encoding="utf-8")
    with fake_embeddings() as fake:
        done = _run([bare_env.kb, "init", "--notes", str(notes),
                     "--llm", "openai-compatible", "--embed",
                     "openai-compatible", "--url", fake.openai_url, "--key-env",
                     "ORCHARD_LLM_KEY", "--llm-model", "example-chat", "--embed-model",
                     "example-embed"], cwd=remote, home=home,
                    ORCHARD_LLM_KEY="fake-endpoint-key-for-tests-0000")
        assert (done.returncode, done.stderr) == (0, ""), done.stderr
        (request,) = fake.requests
    assert request["path"] == "/v1/embeddings"
    assert "not verified" not in done.stdout
    assert f"{notes} holds 1 Markdown file: " in done.stdout
    assert "fake-endpoint-key-for-tests-0000" not in done.stdout
    assert sorted(p.name for p in remote.iterdir()) == ["inference.toml", "kb.toml"]
    for place in (plain, remote):
        check = _run([bare_env.kb, "config", "check"], cwd=place, home=home,
                     ORCHARD_KB_DATABASE_URL="postgresql://127.0.0.1:1/none")
        assert check.returncode == 0, check.stderr


def test_kb_doctor_runs_in_the_install_without_extras(bare_env, tmp_path):
    """Every check runs with none of the optional packages, the listener's included: it
    speaks MCP over plain HTTP."""
    home, host = tmp_path / "home", tmp_path / "host"
    done = _run([bare_env.kb, "init", "--database-url-env", "ORCHARD_KB_DATABASE_URL"],
                cwd=host, home=home)
    assert done.returncode == 0, done.stderr
    with (host / "kb.toml").open("a", encoding="utf-8") as f:
        f.write(f"\n[mcp]\nport = {free_port()}\n")
    done = _run([bare_env.kb, "doctor"], cwd=host, home=home,
                ORCHARD_KB_DATABASE_URL="postgresql://127.0.0.1:1/none")
    assert (done.returncode, done.stderr) == (1, ""), done.stdout
    assert [line.split()[0] for line in done.stdout.splitlines()] == [
        "passed", "failed", "skipped", "skipped", "skipped", "skipped", "skipped"]
    assert "ORCHARD_KB_DATABASE_URL names cannot be reached" in done.stdout


# ---- the boundary: the app extension ----------------------------------------------------

def _app_prefix(module: str) -> str | None:
    """The entry of `APP_PREFIXES` that `module` is, or lies under; None for a module of
    the headless engine."""
    return next((prefix for prefix in APP_PREFIXES
                 if module == prefix or module.startswith(prefix + ".")), None)


def test_the_sdk_side_imports_only_the_known_app_extension_modules(wheels):
    """The code a host builds on imports nothing of the app extension, the known
    exceptions aside. Every Python file of the five wheels that is not itself part of the
    app extension is read, and each of its imports, absolute or relative, at the top or
    inside a function, that names a module under `APP_PREFIXES` is collected. The result
    equals `KNOWN_APP_EDGES`: these imports are to be cut when the app extension becomes
    a package of its own, and until then a new one fails here, as does an entry that is
    no longer true."""
    edges: dict[str, set[str]] = {}
    read = 0
    for distribution in PACKAGES:
        with zipfile.ZipFile(_wheel(wheels, distribution)) as z:
            for name in z.namelist():
                module = _module_of(name)
                if module is None or ".dist-info" in name or _app_prefix(module):
                    continue
                read += 1
                is_package = name.endswith("/__init__.py")
                for imported, _ in _imports(z.read(name).decode("utf-8"), module, is_package):
                    if prefix := _app_prefix(imported):
                        edges.setdefault(module, set()).add(prefix)
    assert read > 100, read

    new = {module: sorted(found - KNOWN_APP_EDGES.get(module, set()))
           for module, found in edges.items() if found - KNOWN_APP_EDGES.get(module, set())}
    assert new == {}, ("imports of an app-extension module from the code a host builds "
                       f"on, which are not in KNOWN_APP_EDGES: {new}")
    gone = {module: sorted(listed - edges.get(module, set()))
            for module, listed in KNOWN_APP_EDGES.items() if listed - edges.get(module, set())}
    assert gone == {}, f"entries of KNOWN_APP_EDGES that are no longer imported: {gone}"
    assert edges == KNOWN_APP_EDGES
    # The push receiver and its signing code are the engine's own and stand apart from
    # the tenant gateway, which is why a sender can sign without it.
    assert not {"kb_core.ingest.receiver", "kb_core.ingest.signing"} & set(edges)


def test_the_headless_install_signs_a_push_without_loading_the_gateway(bare_env, tmp_path):
    """What a sender needs to sign a pushed request works in the install without extras:
    the receiver's module imports without FastAPI, gives the signing function of
    `kb_core.ingest.signing` under its old name, checks a key, and loads nothing of the
    tenant gateway while it does."""
    code = ("import json, sys\n"
            "from kb_core.ingest.signing import signed_headers\n"
            "from kb_core.ingest import receiver\n"
            "from kb_core.ingest.receiver import require_secret\n"
            "from kb_core.ingest.receiver import signed_headers as by_the_old_name\n"
            "key = 'abcd' * 16\n"
            "print(json.dumps({\n"
            "    'same': by_the_old_name is signed_headers,\n"
            "    'key': require_secret(key) == key,\n"
            "    'headers': sorted(signed_headers(key, '/ingest/orders', b'{}', ts=1)),\n"
            "    'receiver': type(receiver.FastAPI).__name__,\n"
            "    'gateway': sorted(m for m in sys.modules if m.startswith('kb_core.gateway')),\n"
            "    'fastapi': 'fastapi' in sys.modules}))\n")
    seen = _answer(_python(bare_env, code, tmp_path))
    assert seen["same"] and seen["key"]
    assert {"X-KB-Signature", "X-KB-Timestamp"} <= set(seen["headers"]), seen["headers"]
    assert seen["receiver"] == "Absent"
    assert seen["gateway"] == [] and seen["fastapi"] is False


# ---- the headless install ---------------------------------------------------------------

def test_the_headless_install_has_no_ui_and_no_kb_up(wheels, bare_env, tmp_path):
    """An install of `ego-os` without extras carries no user interface and no command
    that starts one. No wheel of the five holds a file a browser would load or a
    directory a frontend is built in, so no install of them does; and `kb` has no `up`
    command, by that name or as a command of its own."""
    for distribution in PACKAGES:
        with zipfile.ZipFile(_wheel(wheels, distribution)) as z:
            names = [PurePosixPath(name) for name in z.namelist()]
        assert names, distribution
        assert [str(name) for name in names if name.suffix.lower() in UI_SUFFIXES] == []
        assert [str(name) for name in names if UI_DIRECTORIES & set(name.parts)] == []

    home, empty = tmp_path / "home", tmp_path / "empty"
    listed = _run([bare_env.kb, "--help"], cwd=empty, home=home)
    assert listed.returncode == 0, listed.stderr
    commands = re.findall(r"^    ([a-z][a-z-]*)\b", listed.stdout, flags=re.MULTILINE)
    assert {"config", "sync", "mcp", "serve"} <= set(commands), listed.stdout
    assert "up" not in commands and "kb up" not in listed.stdout, listed.stdout

    up = _run([bare_env.kb, "up"], cwd=empty, home=home)
    assert up.returncode == 2 and up.stdout == "", (up.returncode, up.stdout, up.stderr)
    assert "invalid choice: 'up'" in up.stderr, up.stderr
    assert not (bare_env.root / "bin" / "kb-up").exists()


def test_the_headless_install_carries_exactly_the_known_exceptions(bare_inventory, wheels):
    """What the install without extras holds that a headless engine does not need, named
    in full. The dashboard API, the stack runner, tenant hosting, the backup, the health
    check and the skill library belong to the app extension, and the publishing tools to
    the repository; all of them are still inside the engine's wheel, and they leave the
    headless install in a later release. Until then each list equals what is installed:
    a command or module added to them fails here, and so does an entry that is gone."""
    assert not HEADLESS_SCRIPTS & KNOWN_APP_SCRIPTS
    scripts = {name: target.partition(":")[0] for held in bare_inventory["ours"].values()
               for name, target in held["scripts"].items()}
    installed = set(scripts)
    assert installed - HEADLESS_SCRIPTS - KNOWN_APP_SCRIPTS == set(), (
        "commands of the install without extras that are in neither HEADLESS_SCRIPTS nor "
        f"KNOWN_APP_SCRIPTS: {sorted(installed - HEADLESS_SCRIPTS - KNOWN_APP_SCRIPTS)}")
    assert KNOWN_APP_SCRIPTS - installed == set(), (
        "entries of KNOWN_APP_SCRIPTS the install without extras no longer holds: "
        f"{sorted(KNOWN_APP_SCRIPTS - installed)}")
    assert installed == HEADLESS_SCRIPTS | KNOWN_APP_SCRIPTS
    # The two lists divide the commands the way the modules are divided: a command is an
    # app-extension one exactly when the module it starts is.
    assert {name for name, module in scripts.items() if _app_prefix(module)} == KNOWN_APP_SCRIPTS

    modules = {module for module in _modules(bare_inventory) if _app_prefix(module)}
    assert modules - KNOWN_APP_MODULES == set(), (
        "app-extension modules of the install without extras that are not in "
        f"KNOWN_APP_MODULES: {sorted(modules - KNOWN_APP_MODULES)}")
    assert KNOWN_APP_MODULES - modules == set(), (
        "entries of KNOWN_APP_MODULES the install without extras no longer holds: "
        f"{sorted(KNOWN_APP_MODULES - modules)}")
    # Every prefix names something that is installed: none is there for nothing.
    assert {_app_prefix(module) for module in modules} == set(APP_PREFIXES)

    files = {file for held in bare_inventory["ours"].values() for file in held["files"]
             if not file.endswith(".py") and _app_prefix(file.replace("/", "."))}
    assert files == KNOWN_APP_FILES

    # The engine's wheel holds two import packages, the engine and the dashboard API, and
    # no third.
    with zipfile.ZipFile(_wheel(wheels, "ego-os-core")) as z:
        top = {name.split("/")[0] for name in z.namelist() if ".dist-info/" not in name}
    assert top == {"kb_core", "dashboard"}


# ---- licenses ---------------------------------------------------------------------------

# The license every distribution of an environment declares, read with the environment's
# own interpreter from the installer's records: the license expression, the free-text
# License field and the `License ::` classifiers, by normalised name.
_LICENSES_SCRIPT = """\
import json, re
from importlib.metadata import distributions
found = {}
for d in distributions():
    m = d.metadata
    name = re.sub(r"[-_.]+", "-", m["Name"]).lower()
    found[name] = {"name": name, "version": d.version,
                   "expression": m.get("License-Expression"), "license": m.get("License"),
                   "classifiers": [c for c in m.get_all("Classifier") or []
                                   if c.startswith("License ::")]}
print(json.dumps(found))
"""

# Distributions of the install without extras that state no license anywhere, each with
# the reason it is accepted. A license nobody can read is not one a host can accept, so a
# name goes here only with a reason, never to make the test pass. None does today.
_NO_LICENSE_STATED: dict[str, str] = {}

# How strong a license's copyleft is. An install without extras may hold weak copyleft
# (the Postgres driver is LGPL-3.0-only); it may not hold the GPL or the AGPL.
_PERMISSIVE, _MPL, _LGPL, _GPL = range(4)
_KIND = {_MPL: "MPL", _LGPL: "LGPL", _GPL: "GPL"}
_SPDX_TOKEN = re.compile(r"[()]|[^\s()]+")
_GPL_COMPATIBLE = re.compile(r"gpl[- ]compatible|compatible with the gpl")


def _licenses(env: SimpleNamespace, work: Path) -> dict[str, dict]:
    """Every distribution `env` holds, by name, with what it declares about its license."""
    return _answer(_python(env, _LICENSES_SCRIPT, work))


def _identifier_strength(identifier: str) -> int:
    identifier = identifier.upper()
    if identifier.startswith(("GPL-", "AGPL-")):
        return _GPL
    if identifier.startswith("LGPL-"):
        return _LGPL
    return _MPL if identifier.startswith("MPL-") else _PERMISSIVE


def _expression_strength(expression: str) -> int:
    """The copyleft an SPDX license expression leaves a host no way around. `OR` offers a
    choice, so the weakest alternative counts; `AND` and `WITH` do not, so the strongest
    part counts. An expression that does not parse counts as its strongest identifier."""
    tokens = _SPDX_TOKEN.findall(expression)
    position = 0

    def take() -> str:
        nonlocal position
        position += 1
        return tokens[position - 1]

    def following() -> str | None:
        return tokens[position].upper() if position < len(tokens) else None

    def term() -> int:
        token = take()
        if token == "(":
            strength = alternatives()
            if take() != ")":
                raise ValueError(expression)
        else:
            strength = _identifier_strength(token)
        if following() == "WITH":
            take()
            take()
        return strength

    def conjunction() -> int:
        strength = term()
        while following() == "AND":
            take()
            strength = max(strength, term())
        return strength

    def alternatives() -> int:
        strength = conjunction()
        while following() == "OR":
            take()
            strength = min(strength, conjunction())
        return strength

    try:
        strength = alternatives()
        if position != len(tokens):
            raise ValueError(expression)
        return strength
    except (IndexError, ValueError):
        return max((_identifier_strength(token) for token in tokens), default=_PERMISSIVE)


def _classifier_strength(classifier: str) -> int:
    if "Lesser" in classifier or "Library" in classifier:
        return _LGPL if "General Public" in classifier else _PERMISSIVE
    if "GNU General Public License" in classifier or "GNU Affero" in classifier:
        return _GPL
    return _MPL if "Mozilla Public License" in classifier else _PERMISSIVE


def _text_strength(text: str) -> int:
    """The copyleft a free-text License field names, case aside. A text that only says
    its license is compatible with the GPL names none; "GPL" or "General Public License"
    counts as the GPL unless "Lesser", "Library" or the letter L comes right before it."""
    text = _GPL_COMPATIBLE.sub(" ", text.lower())
    strength = _PERMISSIVE
    for match in re.finditer(r"gpl|general public licen[cs]e", text):
        before = text[:match.start()]
        if before.endswith("l") or re.search(r"(lesser|library)\s*$", before):
            strength = max(strength, _LGPL)
        else:
            return _GPL
    if re.search(r"\bmpl\b|mozilla public licen", text):
        strength = max(strength, _MPL)
    return strength


def _license(meta: dict) -> tuple[int, str] | None:
    """How strong the copyleft of a distribution's license is, and the field that says
    so; None when it states no license. The first of three places that says anything
    decides: the license expression, then the license classifiers (where any one of
    several names the GPL, the GPL counts), then the free-text License field, which some
    distributions use alone."""
    expression = (meta.get("expression") or "").strip()
    if expression:
        return _expression_strength(expression), f"License-Expression: {expression}"
    stated = [c for c in meta.get("classifiers") or ()
              if c.strip() not in ("License :: OSI Approved", "License :: OSI Approved ::")]
    if stated:
        strength, classifier = max((_classifier_strength(c), c) for c in stated)
        return strength, f"Classifier: {classifier}"
    text = (meta.get("license") or "").strip()
    if text and text.upper() != "UNKNOWN":
        first = text.splitlines()[0][:120]
        return _text_strength(text), f"License: {first}"
    return None


def _gpl_reason(meta: dict) -> str | None:
    """The field and text that put a distribution under the GPL or the AGPL, or None."""
    found = _license(meta)
    return found[1] if found and found[0] == _GPL else None


def _copyleft(meta: dict) -> str | None:
    """"GPL", "LGPL" or "MPL" for a distribution under one of them, else None."""
    found = _license(meta)
    return _KIND.get(found[0]) if found else None


def _license_section() -> str | None:
    """The "License" section of the repository README, or None in a tree that carries no
    README (a package on its own)."""
    readme = REPO / "README.md"
    if not readme.is_file():
        return None
    text = readme.read_text(encoding="utf-8")
    match = re.search(r"^## License\n(.*?)(?=^## |\Z)", text, flags=re.DOTALL | re.MULTILINE)
    assert match, "README.md has no '## License' section"
    return match.group(1)


def _license_table(section: str) -> list[dict]:
    """The rows of the section's table: the packages a row names, its license, and the
    installs that bring them (`every install`, or the extras of `ego-os` it names)."""
    lines = [line for line in section.splitlines() if line.startswith("|")]
    header = [cell.strip() for cell in lines[0].strip("|").split("|")]
    assert {"Package", "License", "Installed by"} <= set(header), header
    rows = []
    for line in lines[1:]:
        if not line.startswith("| `"):
            continue
        cells = dict(zip(header, (cell.strip() for cell in line.strip("|").split("|"))))
        installed = cells["Installed by"]
        rows.append({"names": re.findall(r"`([^`]+)`", cells["Package"]),
                     "license": cells["License"],
                     "installed_by": ("every install" if installed == "every install" else
                                      re.findall(r"`ego-os\[([a-z]+)\]`", installed))})
    assert rows, section
    return rows


def _brought_by(extra: str) -> set[str]:
    """Every third-party distribution `KB_SDK/uv.lock` records for an install of `ego-os`
    with `extra` (or with none, for ""), on any platform."""
    arguments = ["export", "--locked", "--no-dev", "--no-hashes", "--no-emit-local"]
    if extra:
        arguments += ["--extra", extra]
    done = subprocess.run([shutil.which("uv") or "uv", *arguments], cwd=REPO / "KB_SDK",
                          env=_uv_environment(), capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    return {re.sub(r"[-_.]+", "-", line.split("==")[0]).lower()
            for line in done.stdout.splitlines() if "==" in line and not line.startswith("#")}


def test_the_install_without_extras_holds_no_gpl_distribution(bare_env, tmp_path):
    """No distribution of an install of `ego-os` without extras is under the GPL or the
    AGPL, so a host whose own license rules those out can take it. Weak copyleft (LGPL,
    MPL) is allowed, and an expression that offers a permissive alternative (`MIT OR
    GPL-2.0-only`) is too. A distribution that states no license at all fails as well:
    an unknown license cannot be accepted silently.

    Read in `bare_env`, which is exactly what that install gives, and never in `pip_env`,
    which also holds every package the extras would bring. The check names no package:
    whatever an install holds is read."""
    held = _licenses(bare_env, tmp_path)
    assert set(HEADLESS) <= set(held), sorted(held)

    gpl = [f"{meta['name']} {meta['version']}: {reason}"
           for meta in held.values() if (reason := _gpl_reason(meta))]
    assert gpl == [], ("the install without extras holds distributions under the GPL or "
                       f"the AGPL: {gpl}")
    unstated = [f"{meta['name']} {meta['version']}" for meta in held.values()
                if _license(meta) is None and meta["name"] not in _NO_LICENSE_STATED]
    assert unstated == [], ("the install without extras holds distributions that state no "
                            f"license in any field: {unstated}")


def test_the_gpl_detector_knows_gpl_from_lgpl():
    """The detector the test above relies on, on license metadata written out here: it
    finds the GPL in each of the three places a distribution can declare it, and does not
    mistake the LGPL, a permissive alternative or a mention of GPL compatibility for it."""
    def meta(expression=None, license=None, classifiers=()):
        return {"name": "example", "version": "1.0", "expression": expression,
                "license": license, "classifiers": list(classifiers)}

    lgpl_text = ("GNU LESSER GENERAL PUBLIC LICENSE Version 3. This version of the GNU "
                 "Lesser General Public License incorporates the terms and conditions of "
                 "version 3 of the GNU General Public License.")
    flagged = {
        "free text, as igraph declares it": meta(license="GNU General Public License (GPL)"),
        "an expression": meta(expression="GPL-3.0-or-later"),
        "a classifier": meta(classifiers=[
            "License :: OSI Approved :: GNU General Public License v2 or later (GPLv2+)"]),
        "the AGPL": meta(expression="AGPL-3.0-only"),
        "a GPL with an exception": meta(
            expression="GPL-2.0-only WITH Classpath-exception-2.0"),
        "a choice of two GPLs": meta(expression="GPL-2.0-or-later OR AGPL-3.0-only"),
        "a GPL part no alternative avoids": meta(
            expression="(MIT OR Apache-2.0) AND GPL-3.0-only"),
        "the GPL among several classifiers": meta(classifiers=[
            "License :: OSI Approved :: MIT License",
            "License :: OSI Approved :: GNU Affero General Public License v3"]),
    }
    for case, data in flagged.items():
        assert _gpl_reason(data), case
        assert _copyleft(data) == "GPL", case
    assert _gpl_reason(flagged["free text, as igraph declares it"]) == (
        "License: GNU General Public License (GPL)")

    passed = {
        "the LGPL by expression": meta(expression="LGPL-3.0-only"),
        "an LGPLv3 classifier": meta(classifiers=[
            "License :: OSI Approved :: GNU Lesser General Public License v3 (LGPLv3)"]),
        "a permissive alternative": meta(expression="MIT OR GPL-2.0-only"),
        "LGPL boilerplate under a permissive expression": meta(expression="MIT",
                                                               license=lgpl_text),
        "a GPL-compatible permissive license": meta(license="BSD, GPL-compatible"),
        "compatible with the GPL": meta(license="Free, and compatible with the GPL"),
        "the LGPL in free text": meta(
            license="GNU Library or Lesser General Public License (LGPL)"),
        "a permissive classifier": meta(classifiers=["License :: OSI Approved :: MIT License"]),
    }
    for case, data in passed.items():
        assert _gpl_reason(data) is None, case
    assert _copyleft(passed["the LGPL by expression"]) == "LGPL"
    assert _copyleft(meta(classifiers=[
        "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)"])) == "MPL"
    assert _copyleft(passed["a permissive alternative"]) is None

    # Stating nothing is not a license: the test above refuses it.
    assert _license(meta()) is None
    assert _license(meta(license="UNKNOWN", classifiers=["License :: OSI Approved"])) is None


def test_the_full_install_holds_the_gpl_packages_the_readme_lists_for_graph(
        wheel_env, bare_env, tmp_path):
    """The same check, run on the full install, does find GPL distributions, so the test
    of the install without extras can fail. They are exactly the GPL packages the README's
    license table lists as brought by `ego-os[graph]`, and none of them is in the install
    without extras."""
    full = {name: reason for name, meta in _licenses(wheel_env, tmp_path).items()
            if (reason := _gpl_reason(meta))}
    assert full, "the check found no GPL distribution even where the graph extra is installed"
    assert not set(full) & set(_licenses(bare_env, tmp_path)), sorted(full)
    section = _license_section()
    if section is not None:
        listed = {name for row in _license_table(section)
                  if row["license"].startswith(("GPL", "AGPL"))
                  and row["installed_by"] == ["graph"] for name in row["names"]}
        assert set(full) == listed, (full, listed)


def test_the_readme_license_table_names_every_copyleft_distribution(
        bare_env, wheel_env, tmp_path):
    """Every GPL, LGPL or MPL distribution an install holds, with or without extras, is
    named in the README's "License" section, and the table's "Installed by" says where
    each of its packages comes from: every install for what the install without extras
    holds, and otherwise the extras of `ego-os` that bring it."""
    section = _license_section()
    if section is None:
        pytest.skip("the README is not part of this tree")
    bare = _licenses(bare_env, tmp_path)
    full = _licenses(wheel_env, tmp_path)
    copyleft = sorted({name for held in (bare, full) for name, meta in held.items()
                       if _copyleft(meta)})
    assert copyleft, "no copyleft distribution found: the reader saw nothing"
    unnamed = [name for name in copyleft if f"`{name}`" not in section]
    assert unnamed == [], f"README.md's License section does not name: {unnamed}"

    extras_of = {extra: _brought_by(extra) - _brought_by("") for extra in EXTRAS.split(",")}
    for row in _license_table(section):
        for name in row["names"]:
            assert name in bare or name in full, f"the table names {name}, no install holds it"
            if name in bare:
                assert row["installed_by"] == "every install", (name, row)
            else:
                bringing = sorted(extra for extra, brought in extras_of.items()
                                  if name in brought)
                assert row["installed_by"] == bringing, (name, row)


# ---- the pip environment ----------------------------------------------------------------

def test_pip_installs_the_five_wheel_files_and_asks_no_index_for_them(pip_env, wheels, tmp_path):
    """The README's pip recipe for the full install: the wheel of `ego-os` by its file
    name with its extras, and the four sibling files. pip enforces the pins the wheels
    carry, takes all five from the files, and asks the package index for none of
    their names: they are published nowhere, so a request for one is a request somebody
    else could answer."""
    # Nothing was asked of the index at all: the third-party packages were already in
    # the environment, and the five came from the files.
    assert [path for path in pip_env.asked
            if any(name in path for name in PACKAGES)] == [], pip_env.asked
    assert pip_env.asked == []

    code = ("import json\n"
            "from importlib.metadata import distribution\n"
            f"import {', '.join(MODULES)}\n"
            f"modules = ({', '.join(MODULES)})\n"
            f"found = {{name: distribution(name) for name in {sorted(PACKAGES)!r}}}\n"
            "print(json.dumps({\n"
            "    'versions': {name: d.version for name, d in found.items()},\n"
            "    'origins': {name: json.loads(d.read_text('direct_url.json'))\n"
            "                for name, d in found.items()},\n"
            "    'files': {m.__name__: m.__file__ for m in modules}}))\n")
    seen = _answer(_python(pip_env, code, tmp_path))

    assert seen["versions"] == dict.fromkeys(PACKAGES, VERSION)
    # Where pip says each distribution came from: its wheel file, and no index.
    assert set(seen["origins"]) == set(PACKAGES)
    for distribution, origin in seen["origins"].items():
        url = urlparse(origin["url"])
        assert url.scheme == "file" and "archive_info" in origin, (distribution, origin)
        file = Path(unquote(url.path))
        assert _under(file, wheels), (distribution, origin)
        assert file.name == f"{distribution.replace('-', '_')}-{VERSION}-py3-none-any.whl"
    assert set(seen["files"]) == set(MODULES)
    for module, file in seen["files"].items():
        assert _under(file, pip_env.root), (module, file)

    # pip's own verdict on the environment: every requirement of every installed
    # distribution is met, the pins between the five among them.
    check = _run([pip_env.python, "-m", "pip", "check"], cwd=tmp_path / "empty",
                 home=tmp_path / "home", PIP_CONFIG_FILE=os.devnull,
                 PIP_DISABLE_PIP_VERSION_CHECK="1")
    assert check.returncode == 0, f"{check.stdout}\n{check.stderr}"

    version = _run([pip_env.kb, "--version"], cwd=tmp_path / "empty", home=tmp_path / "home")
    assert version.returncode == 0, version.stderr
    assert version.stdout.strip() == f"ego-os {VERSION}"

    host = tmp_path / "host"
    config = write_config(host)
    configured = _run([pip_env.kb, "config", "check", "kb.toml"], cwd=host,
                      home=tmp_path / "home", PYTHONPATH=str(host))
    assert configured.returncode == 0, configured.stderr
    assert configured.stdout == f"ok: {config.resolve()}\n"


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
    """The command the quickstart gives first: `uv add "ego-os[graph,server] @
    git+<repository>..."` in the host's own project. uv's project resolver has to follow the path that ties each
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
