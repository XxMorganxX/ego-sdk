"""One definition of "the suites pass": scripts/ci/<job>.sh.

ci.yml's jobs, publish-candidate's export-ci job and kb-publish's local verify
all run the same scripts, so they cannot drift apart again (verify had silently
lost KB_Agent, the second tenancy database and the eval tests). These tests read the
workflow files as text — the exported tree has no YAML dependency to lean on.

The tests that hold the CI to kb-publish's own list of jobs, or read the manifest it
mirrors by, run only in a tree that holds that manifest (`tests.mirrored_tree`). The
checks of whatever CI a tree has (strict scripts, the refusing python script, pinned
actions, read-only workflows, bounded jobs, one script per job) run in every tree.
"""
import os
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from kb_core.publish import ci_attest, manifest, verify
from tests.mirrored_tree import MIRRORED, mirrored_only

ROOT = Path(__file__).resolve().parents[2]
CI_DIR = ROOT / "scripts" / "ci"
WORKFLOWS = ROOT / ".github" / "workflows"
CI_YML = WORKFLOWS / "ci.yml"
CANDIDATE = WORKFLOWS / "publish-candidate.yml"

# job id in ci.yml == script stem == verify step label
JOBS = ["gitleaks", "lint", "typecheck", "python", "python-compat", "kb-inference",
        "evals-tests", "frontend"]
# The scripts this tree holds. In the mirrored tree they are pinned to JOBS by the
# first test below; another tree may hold fewer, never one JOBS does not name.
SCRIPTS = sorted(p.stem for p in CI_DIR.glob("*.sh"))


def _jobs(text: str) -> dict[str, str]:
    """{job id: that job's block of text}, for the top-level `jobs:` map."""
    body = text.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([A-Za-z0-9_-]+):[ \t]*\n", body, flags=re.MULTILINE)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def _name(block: str) -> str:
    return re.search(r"^    name:\s*(.+?)\s*$", block, re.MULTILINE).group(1)


# --- the scripts ----------------------------------------------------------------

def test_one_script_per_job():
    assert set(SCRIPTS) <= set(JOBS)
    if MIRRORED:
        assert sorted(p.name for p in CI_DIR.glob("*.sh")) == sorted(f"{j}.sh" for j in JOBS)


@pytest.mark.parametrize("job", JOBS if MIRRORED else SCRIPTS)
def test_script_is_strict_bash_and_parses(job):
    path = CI_DIR / f"{job}.sh"
    text = path.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in text
    assert os.access(path, os.X_OK), f"{path} is not executable"
    subprocess.run(["bash", "-n", str(path)], check=True)


def _fake_bin(tmp_path: Path) -> tuple[Path, Path]:
    """A PATH whose uv/uvx/npm/python only record that they were called."""
    bindir, log = tmp_path / "bin", tmp_path / "calls.log"
    bindir.mkdir()
    for tool in ("uv", "uvx", "npm", "python", "python3", "gitleaks"):
        (bindir / tool).write_text(f'#!/bin/sh\necho "{tool} $*" >> "{log}"\nexit 0\n')
        (bindir / tool).chmod(0o755)
    return bindir, log


def _env(bindir: Path, **extra) -> dict:
    keep = {k: v for k, v in os.environ.items()
            if k in ("HOME", "LANG", "TMPDIR") or k.startswith("LC_")}
    return {**keep, "PATH": f"{bindir}:/usr/bin:/bin", **extra}


def test_python_script_refuses_without_a_test_database(tmp_path):
    """Fixtures TRUNCATE their database: never fall back to a default one."""
    bindir, log = _fake_bin(tmp_path)
    r = subprocess.run(["bash", str(CI_DIR / "python.sh")], capture_output=True, text=True,
                       env=_env(bindir), cwd=tmp_path)
    assert r.returncode != 0
    assert "KB_TEST_DATABASE_URL" in r.stderr
    assert not log.exists(), "ran tools before refusing"


@mirrored_only
def test_python_script_runs_every_package_against_a_and_b(tmp_path):
    bindir, log = _fake_bin(tmp_path)
    url = "postgresql://u:p@127.0.0.1:1/kb_verify_x?sslmode=disable"
    r = subprocess.run(["bash", str(CI_DIR / "python.sh")], capture_output=True, text=True,
                       env=_env(bindir, KB_TEST_DATABASE_URL=url), cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    calls = log.read_text()
    for pkg_marker in ("prepare_test_dbs.py", "--cov=kb_core", "validate.py"):
        assert pkg_marker in calls
    # KB_Core, KB_Connectors, KB_Retrieval, KB_MCP, KB_Agent, KB_SDK
    assert calls.count("uv sync") == 6
    assert calls.count("uv run --locked pytest") == 6
    # A pyproject edited without re-locking must fail CI, not silently re-resolve.
    assert calls.count("uv sync --locked") == 6
    assert all("--locked" in c for c in calls.splitlines() if c.startswith("uv "))
    assert "golden.jsonl --static" in calls and "golden_package.jsonl --static" in calls
    assert "mcp_surface/golden.jsonl --static" in calls
    assert "KB_TEST_DATABASE_URL_B=postgresql://u:p@127.0.0.1:1/kb_verify_x_b?sslmode=disable" \
        in r.stdout


def test_python_script_locks_every_call_and_tests_every_package(tmp_path):
    """What the python job must do in any tree: prepare the databases, measure
    kb_core's coverage, test each package that has a pyproject.toml, never
    re-resolve a lockfile, and derive the second database's URL."""
    bindir, log = _fake_bin(tmp_path)
    url = "postgresql://u:p@127.0.0.1:1/kb_verify_x?sslmode=disable"
    r = subprocess.run(["bash", str(CI_DIR / "python.sh")], capture_output=True, text=True,
                       env=_env(bindir, KB_TEST_DATABASE_URL=url), cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    calls = log.read_text()
    assert "prepare_test_dbs.py" in calls
    assert "--cov=kb_core" in calls
    assert all("--locked" in c for c in calls.splitlines() if c.startswith("uv "))
    packages = len(list(ROOT.glob("*/pyproject.toml")))
    assert calls.count("uv sync --locked") == calls.count("uv run --locked pytest") == packages
    assert "KB_TEST_DATABASE_URL_B=postgresql://u:p@127.0.0.1:1/kb_verify_x_b?sslmode=disable" \
        in r.stdout


def test_lint_script_covers_every_python_package():
    """A package the python job tests but ruff never reads is a package whose
    lint errors only show up in somebody else's checkout."""
    text = (CI_DIR / "lint.sh").read_text(encoding="utf-8")
    linted = text.split("ruff check", 1)[1].split()
    for package in ("KB_Core", "KB_Connectors", "KB_Retrieval", "KB_MCP", "KB_Agent",
                    "KB_SDK"):
        assert package in linted, package


# Only a tree without the mirror's manifest lacks the eval tests by design. In the
# mirrored tree a missing script is a moved or renamed one, and this must fail.
@pytest.mark.skipif(not MIRRORED and not (CI_DIR / "evals-tests.sh").is_file(),
                    reason="this tree has no eval tests and no script for them")
def test_evals_script_runs_each_tests_dir_on_its_own(tmp_path):
    bindir, log = _fake_bin(tmp_path)
    r = subprocess.run(["bash", str(CI_DIR / "evals-tests.sh")], capture_output=True,
                       text=True, env=_env(bindir), cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    calls = log.read_text().splitlines()
    dirs = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "evals").glob("*/tests")
                  if p.is_dir())
    assert dirs, "the tree has eval tests; the script must run them"
    ran = [c for c in calls if "pytest" in c]
    assert len(ran) == len(dirs)
    for d in dirs:
        assert any(c.rstrip().endswith(d) or f" {d} " in c for c in ran), d


# --- the type check of the example host -------------------------------------------

TYPECHECK = CI_DIR / "typecheck.sh"
# Only a tree without the mirror's manifest may lack the type check, and then only
# together with its script. In the mirrored tree a missing script must fail.
_has_typecheck = pytest.mark.skipif(
    not MIRRORED and not TYPECHECK.is_file(),
    reason="this tree has no example host and no script that type-checks it")
# What mypy says about each file when everything is as it should be: the host, the
# guides' first example and the memory API's example pass, and each canary is rejected
# with the one error code the script names for it.
_MYPY_AS_IT_SHOULD_BE = {
    "host.py": (0, "Success: no issues found in 1 source file"),
    "first_sync.py": (0, "Success: no issues found in 1 source file"),
    "memories_worker.py": (0, "Success: no issues found in 1 source file"),
    "unknown_name.py": (1, 'unknown_name.py:1: error: Module "ego_os" has no attribute '
                           '"NotAName"  [attr-defined]'),
    "wrong_return.py": (1, 'wrong_return.py:5: error: Incompatible return value type (got '
                           '"list[str]", expected "int")  [return-value]'),
}


# The version the recording uv says the wheel build made: no real release's.
_BUILT = "9.8.7"


def _run_typecheck(tmp_path: Path, built: str = _BUILT,
                   **answers) -> tuple[subprocess.CompletedProcess, list[str]]:
    """Run the script with a uv that only records its calls and a uvx that answers as
    mypy would, by the file it is asked to check. `answers` replaces what mypy says
    about a file, keyed by the file's stem. Asked to run the wheel build, that uv prints
    what the build prints: a wheel's path, then the version, `built`. Returns the run and
    the recorded calls."""
    bindir, log = _fake_bin(tmp_path)
    (bindir / "uv").write_text(
        f'#!/bin/sh\necho "uv $*" >> "{log}"\n'
        f'if [ "$1" = run ] && [ -n "{built}" ]; then echo /somewhere/a.whl; echo "{built}"; fi\n'
        'exit 0\n')
    said = {**_MYPY_AS_IT_SHOULD_BE,
            **{f"{stem}.py": answer for stem, answer in answers.items()}}
    cases = "".join(f"  {name}) echo '{text}'; exit {status};;\n"
                    for name, (status, text) in said.items())
    (bindir / "uvx").write_text(
        f'#!/bin/sh\necho "uvx $*" >> "{log}"\nfor last; do :; done\n'
        f'case "$last" in\n{cases}esac\necho "unexpected file $last"; exit 2\n')
    r = subprocess.run(["bash", str(TYPECHECK)], capture_output=True, text=True,
                       env=_env(bindir), cwd=tmp_path)
    return r, log.read_text().splitlines()


@_has_typecheck
def test_typecheck_script_pins_mypy_and_relaxes_nothing():
    text = TYPECHECK.read_text(encoding="utf-8")
    assert len(re.findall(r"^MYPY_VERSION=\d+\.\d+\.\d+$", text, re.MULTILINE)) == 1
    assert 'uvx --from "mypy==${MYPY_VERSION}" mypy' in text
    assert 'export UV_PYTHON="${UV_PYTHON:-3.13}"' in text
    for relaxed in ("ignore-missing-imports", "follow-imports", "ignore_missing_imports",
                    "MYPYPATH", "type: ignore"):
        assert relaxed not in text, relaxed
    config = (ROOT / "KB_SDK" / "examples" / "typed_host" / "mypy.ini").read_text(
        encoding="utf-8")
    settings = [line.strip() for line in config.splitlines()
                if line.strip() and not line.lstrip().startswith("#")]
    assert settings == ["[mypy]", "strict = True", "warn_unused_configs = True"]


@_has_typecheck
def test_typecheck_script_checks_the_host_against_an_environment_built_from_the_wheels(
        tmp_path):
    r, calls = _run_typecheck(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    uv = [c for c in calls if c.startswith("uv ")]
    assert [c.split()[1] for c in uv] == ["sync", "run", "export", "venv", "pip"]
    # A pyproject edited without re-locking must fail here too, not silently re-resolve.
    assert all("--locked" in c and "--project KB_SDK" in c for c in uv[:3])
    build = uv[1].split()
    assert "KB_SDK/scripts/build_wheels.py" in build
    work = Path(build[build.index("--out-dir") + 1]).parent
    # The wheels, the environment and mypy's cache live in a directory of the script's
    # own, outside the tree, and it is gone when the script ends.
    assert ROOT not in work.parents and work != ROOT
    assert not work.exists()
    assert f"--constraint {work}/constraints.txt {work}/wheels/" in uv[4]
    assert f"--python {work}/venv/bin/python" in uv[4]
    # What is checked is the full install: the wheel of ego-os by its file name, at the
    # version the build printed, with both extras, then the four sibling files. The
    # constraints hold the locked versions of what the extras bring.
    assert "--all-extras" in uv[2].split() and "--no-dev" in uv[2].split()
    assert uv[4].endswith(f" {work}/wheels/ego_os-{_BUILT}-py3-none-any.whl[graph,server] "
                          f"{work}/wheels/ego_os_*.whl"), uv[4]
    assert f"{work}/wheels/*.whl" not in uv[4]

    mypy = [c for c in calls if c.startswith("uvx ")]
    assert [c.split()[-1] for c in mypy] == ["host.py", "first_sync.py", "memories_worker.py",
                                             "unknown_name.py", "wrong_return.py"]
    for c in mypy:
        assert re.match(r"uvx --from mypy==\d+\.\d+\.\d+ mypy ", c), c
        assert f"--config-file {ROOT.resolve()}/KB_SDK/examples/typed_host/mypy.ini" in c
        assert f"--python-executable {work}/venv/bin/python" in c
        assert f"--cache-dir {work}/" in c
    assert "[attr-defined]" in r.stdout and "[return-value]" in r.stdout


@_has_typecheck
def test_typecheck_script_fails_when_the_wheel_build_names_no_version(tmp_path):
    """The file name of the wheel to install carries the version the build printed.
    Without one the script stops, and never installs or checks anything."""
    r, calls = _run_typecheck(tmp_path, built="")
    assert r.returncode != 0
    assert "the wheel build printed no version" in r.stderr
    assert "typecheck: ok" not in r.stdout
    assert not [c for c in calls if c.startswith(("uv pip", "uvx "))]


_BAD_TYPECHECKS = {
    # The package's names are not known to the checker: any import passes.
    "a canary that is accepted": (
        {"unknown_name": (0, "Success: no issues found in 1 source file")},
        ["unknown_name", "accepted", "[attr-defined]"]),
    # What a missing py.typed in the engine package looks like: the value is untyped.
    "a canary rejected for another reason": (
        {"wrong_return": (1, 'wrong_return.py:5: error: Returning Any from function declared '
                             'to return "int"  [no-any-return]')},
        ["wrong_return", "[return-value]", "[no-any-return]"]),
    "a canary rejected for two reasons": (
        {"wrong_return": (1, 'wrong_return.py:1: error: Skipping analyzing "ego_os"  '
                             '[import-untyped]\n'
                             'wrong_return.py:5: error: Incompatible return value type  '
                             '[return-value]')},
        ["wrong_return", "[return-value]", "[import-untyped]"]),
    "a host that does not pass": (
        {"host": (1, 'host.py:25: error: Skipping analyzing "ego_os"  [import-untyped]')},
        ["[import-untyped]"]),
    # The spelling the guides used to show: it runs, and a checker refuses it.
    "a first example that does not pass": (
        {"first_sync": (1, 'first_sync.py:13: error: Unexpected keyword argument "sources" '
                           'for "EngineConfig"; did you mean "source"?  [call-arg]')},
        ["[call-arg]"]),
    # A verb called with an argument it does not take.
    "a memory example that does not pass": (
        {"memories_worker": (1, 'memories_worker.py:30: error: Unexpected keyword argument '
                                '"scope" for "search" of "Memories"  [call-arg]')},
        ["[call-arg]"]),
}


@_has_typecheck
@pytest.mark.parametrize("case", sorted(_BAD_TYPECHECKS))
def test_typecheck_script_fails_on(tmp_path, case):
    """The check is only worth its green when it can go red: a host mypy rejects, a
    canary mypy accepts, and a canary rejected for anything but its own error."""
    answers, words = _BAD_TYPECHECKS[case]
    r, calls = _run_typecheck(tmp_path, **answers)
    assert r.returncode != 0, r.stdout
    for word in words:
        assert word in r.stdout + r.stderr, (word, r.stdout, r.stderr)
    assert "typecheck: ok" not in r.stdout
    if "host" in answers:
        assert [c.split()[-1] for c in calls if c.startswith("uvx ")] == ["host.py"]
    if "first_sync" in answers:
        assert [c.split()[-1] for c in calls if c.startswith("uvx ")] == ["host.py",
                                                                         "first_sync.py"]
    if "memories_worker" in answers:
        # It stops there: no canary is run after an example that does not pass.
        assert [c.split()[-1] for c in calls if c.startswith("uvx ")] == [
            "host.py", "first_sync.py", "memories_worker.py"]


# --- the passes over other Python and dependency versions ---------------------------

COMPAT = CI_DIR / "python-compat.sh"
# Only a tree without the mirror's manifest may lack the passes, and then only
# together with their script. In the mirrored tree a missing script must fail.
_has_compat = pytest.mark.skipif(
    not MIRRORED and not COMPAT.is_file(),
    reason="this tree has no script for the Python and dependency passes")
_COMPAT_URL = "postgresql://u:p@127.0.0.1:1/kb_verify_x?sslmode=disable"
_DEFAULT_PASSES = ["3.11:lowest-direct", "3.12:locked", "3.14:highest"]
# A uv that records its calls and, where the real one would build an environment
# (`uv venv <env>`, and `uv sync` under UV_PROJECT_ENVIRONMENT), leaves a python in it
# that records its own calls. KB_FAKE_FAIL_PYTEST and KB_FAKE_FAIL_INSTALL name the
# Python version whose pytest run, or whose `uv pip install`, fails. Asked which extras
# the package in its working directory declares (the one call that reads tomllib), that
# python answers `graph,server` where the pyproject has the table and nothing elsewhere.
_FAKE_UV = r"""#!/bin/sh
log="@LOG@"
version=""; prev=""
for arg; do
    [ "$prev" = "--python" ] && version="$arg"
    prev="$arg"
done
env=""
case "$1" in
    venv) env="$prev"; echo "uv $*" >> "$log" ;;
    sync) env="${UV_PROJECT_ENVIRONMENT:-}"; echo "uv $* [environment $env]" >> "$log" ;;
    *) echo "uv $*" >> "$log" ;;
esac
if [ "$1 $2" = "pip install" ] && [ "$(cat "$log.version")" = "${KB_FAKE_FAIL_INSTALL:-none}" ]; then
    exit 1
fi
if [ -n "$env" ]; then
    echo "$version" > "$log.version"
    mkdir -p "$env/bin"
    cat > "$env/bin/python" <<EOF
#!/bin/sh
echo "python $version \$(basename "\$PWD") \$*" >> "$log"
echo "\${KB_TEST_DATABASE_URL_B:-}" > "$log.second-database"
case "\$*" in
    *"-m pytest"*) [ "$version" = "\${KB_FAKE_FAIL_PYTEST:-none}" ] && exit 1 ;;
    *tomllib*) grep -q '^\[project.optional-dependencies\]' pyproject.toml && echo graph,server ;;
esac
exit 0
EOF
    chmod 755 "$env/bin/python"
fi
exit 0
"""


def _run_compat(tmp_path: Path, **extra) -> tuple[subprocess.CompletedProcess, list[str], Path]:
    """Run the script with the recording uv. Returns the run, the recorded calls and
    the directory given as KB_COMPAT_WORK."""
    bindir, log = tmp_path / "bin", tmp_path / "calls.log"
    bindir.mkdir(exist_ok=True)
    (bindir / "uv").write_text(_FAKE_UV.replace("@LOG@", str(log)))
    (bindir / "uv").chmod(0o755)
    work = tmp_path / "work"
    env = _env(bindir, **{"KB_TEST_DATABASE_URL": _COMPAT_URL, "KB_COMPAT_WORK": str(work),
                          **extra})
    r = subprocess.run(["bash", str(COMPAT)], capture_output=True, text=True, env=env,
                       cwd=tmp_path)
    return r, (log.read_text().splitlines() if log.exists() else []), work


def _compat_packages() -> list[str]:
    """The packages in the order the script takes them: KB_Core, then the rest sorted."""
    rest = sorted(p.parent.name for p in ROOT.glob("*/pyproject.toml")
                  if p.parent.name != "KB_Core")
    return ["KB_Core", *rest]


def _summary(stdout: str) -> list[str]:
    return [line for line in stdout.splitlines() if line.startswith("compat-summary: ")]


@_has_compat
def test_compat_script_refuses_without_a_test_database(tmp_path):
    """Fixtures TRUNCATE their database: never fall back to a default one."""
    bindir, log = _fake_bin(tmp_path)
    r = subprocess.run(["bash", str(COMPAT)], capture_output=True, text=True,
                       env=_env(bindir), cwd=tmp_path)
    assert r.returncode != 0
    assert "KB_TEST_DATABASE_URL" in r.stderr
    assert not log.exists(), "ran tools before refusing"


@_has_compat
def test_compat_script_runs_every_package_in_each_of_the_three_passes(tmp_path):
    summary_file = tmp_path / "step-summary.md"
    r, calls, work = _run_compat(tmp_path, GITHUB_STEP_SUMMARY=str(summary_file))
    assert r.returncode == 0, r.stdout + r.stderr
    packages = _compat_packages()
    assert len(packages) == len(list(ROOT.glob("*/pyproject.toml"))) >= 1
    units = [(p, pkg) for p in _DEFAULT_PASSES for pkg in packages]

    # One environment and one pytest run per package per pass, in that order.
    builds = [c for c in calls if c.startswith(("uv venv ", "uv sync "))]
    tests = [c for c in calls if c.startswith("python ") and " -m pytest " in c]
    assert len(builds) == len(tests) == 3 * len(packages)
    assert [c.split()[1:3] for c in tests] == [[p.split(":")[0], pkg] for p, pkg in units]
    for c in tests:
        assert c.endswith("-m pytest -q -p no:cacheprovider -m not install"), c
        assert "--cov" not in c
    prepared = [c for c in calls if c.startswith("python ") and "prepare_test_dbs.py" in c]
    assert len(prepared) == len(units)

    # The lowest and the highest pass resolve from pyproject.toml, on their own Python.
    # Whether each package they install declares extras, in the order they install.
    extras_of = [
        "optional-dependencies" in tomllib.loads(
            (ROOT / pkg / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        for pkg in packages] * 2
    assert any(extras_of) and not all(extras_of)
    asked = [c for c in calls if c.startswith("python ") and "tomllib" in c]
    assert [c.split()[1:3] for c in asked] == [
        [version, pkg] for version in ("3.11", "3.14") for pkg in packages]
    version = None
    resolutions = []
    for c in calls:
        words = c.split()
        if c.startswith("uv venv "):
            version = words[words.index("--python") + 1]
        elif c.startswith("uv sync "):
            version = None
            # A stale lock must fail the pass, never be rewritten by it.
            assert "--locked" in words and "--python 3.12" in c, c
        elif c.startswith("uv pip install "):
            resolutions.append((version, words[words.index("--resolution") + 1]))
            assert "-e ." in c and "--group dev" in c, c
            # The package's own extras are named on the line, so the lowest pass
            # installs them at their declared lower bounds; a package that declares
            # none is installed as it always was.
            target = words[words.index("-e") + 1]
            assert target == (".[graph,server]" if extras_of[len(resolutions) - 1] else "."), c
    assert resolutions == ([("3.11", "lowest-direct")] * len(packages)
                           + [("3.14", "highest")] * len(packages))
    assert sum(c.startswith("uv sync ") for c in calls) == len(packages)
    # The engine's own suite needs the built-in connectors; no other package names them.
    installs = [c for c in calls if c.startswith("uv pip install ")]
    assert sum("--group connectors" in c for c in installs) == 2
    # What each pass tested is in the log: one list of installed versions per unit.
    assert sum(c.startswith("uv pip freeze ") for c in calls) == len(units)
    assert [line for line in r.stdout.splitlines() if line.startswith("== compat ")] == [
        f"== compat {p} {pkg}" for p, pkg in units]

    # Nothing here can write a lock file, and nothing asks for wheels only.
    for c in calls:
        if c.startswith("uv "):
            assert not c.startswith(("uv lock", "uv run", "uv add", "uv remove")), c
            for flag in ("--upgrade", "--no-build", "--only-binary", "-U "):
                assert flag not in c, c
    assert not any(c.startswith("uv sync ") and "--resolution" in c for c in calls)

    # Every environment is inside the directory the script made under KB_COMPAT_WORK.
    places = [c.split()[-1] for c in calls if c.startswith("uv venv ")]
    places += [c.split("[environment ")[1].rstrip("]") for c in calls
               if c.startswith("uv sync ")]
    places += [c.split()[c.split().index("--python") + 1] for c in calls
               if c.startswith(("uv pip install ", "uv pip freeze "))]
    assert len(places) == 3 * len(packages) + 2 * len(packages) + len(units)
    for place in places:
        assert Path(place).is_relative_to(work), place
        assert Path(place).relative_to(work).parts[0].startswith("kb-compat."), place

    assert _summary(r.stdout) == [f"compat-summary: {p} {pkg} ok" for p, pkg in units]
    assert summary_file.read_text().splitlines() == _summary(r.stdout)
    # The second database is derived for the suites and never printed.
    assert (tmp_path / "calls.log.second-database").read_text().strip() == \
        "postgresql://u:p@127.0.0.1:1/kb_verify_x_b?sslmode=disable"
    assert "postgresql://" not in r.stdout + r.stderr


@_has_compat
@pytest.mark.parametrize("broken", ["KB_FAKE_FAIL_PYTEST", "KB_FAKE_FAIL_INSTALL"])
def test_compat_script_runs_every_pass_to_the_end_when_the_first_fails(tmp_path, broken):
    """A red lowest pass must not hide the highest one: every unit of the later passes
    still runs, each result is reported, and the script fails at the end. An install
    that fails must fail its unit there: the suite is not run in a half-built
    environment and reported green."""
    r, calls, _work = _run_compat(tmp_path, **{broken: "3.11"})
    assert r.returncode != 0, r.stdout
    packages = _compat_packages()
    assert _summary(r.stdout) == (
        [f"compat-summary: 3.11:lowest-direct {pkg} FAILED" for pkg in packages]
        + [f"compat-summary: {p} {pkg} ok" for p in _DEFAULT_PASSES[1:] for pkg in packages])
    tests = [c.split()[1:3] for c in calls if c.startswith("python ") and " -m pytest " in c]
    later = [[p.split(":")[0], pkg] for p in _DEFAULT_PASSES[1:] for pkg in packages]
    if broken == "KB_FAKE_FAIL_PYTEST":
        assert tests == [["3.11", pkg] for pkg in packages] + later
    else:
        assert tests == later
        # Nothing ran in the environment whose install failed. The one call before the
        # install is the read of the package's extras, which the install line needs.
        assert not [c for c in calls if c.startswith("python 3.11 ") and "tomllib" not in c]


@_has_compat
def test_compat_script_removes_only_the_directory_it_made(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "kept.txt").write_text("somebody else's file\n")
    (work / "kept-dir").mkdir()
    # After a green run and after a red one.
    for extra in ({}, {"KB_FAKE_FAIL_PYTEST": "3.14"}):
        r, calls, _work = _run_compat(tmp_path, **extra)
        assert (r.returncode == 0) == (not extra), r.stdout + r.stderr
        assert calls
        assert sorted(p.name for p in work.iterdir()) == ["kept-dir", "kept.txt"]
        assert (work / "kept.txt").read_text() == "somebody else's file\n"


@_has_compat
def test_compat_script_takes_its_passes_from_the_environment(tmp_path):
    r, calls, _work = _run_compat(tmp_path, KB_COMPAT_PASSES="3.13:highest")
    assert r.returncode == 0, r.stdout + r.stderr
    packages = _compat_packages()
    assert _summary(r.stdout) == [f"compat-summary: 3.13:highest {pkg} ok" for pkg in packages]
    assert not any(c.startswith("uv sync ") for c in calls)
    assert sum("--resolution highest" in c for c in calls) == len(packages)


@_has_compat
@pytest.mark.parametrize("passes", ["3.11", "3.11:newest", "lowest-direct", "3.11:locked x"])
def test_compat_script_refuses_a_pass_it_does_not_know(tmp_path, passes):
    r, calls, work = _run_compat(tmp_path, KB_COMPAT_PASSES=passes)
    assert r.returncode != 0
    assert "REFUSED" in r.stderr
    assert calls == [] and not work.exists()


def test_gitleaks_script_pins_version_and_checksum():
    text = (CI_DIR / "gitleaks.sh").read_text(encoding="utf-8")
    assert re.search(r"^GITLEAKS_VERSION=\d+\.\d+\.\d+$", text, re.MULTILINE)
    assert re.search(r"^GITLEAKS_SHA256=[0-9a-f]{64}$", text, re.MULTILINE)
    assert "sha256sum -c" in text
    assert not re.search(r"curl[^\n]*\|\s*tar", text), "download must be verified before use"


# --- verify runs the same scripts -----------------------------------------------

def test_verify_steps_are_the_scripts_in_order():
    assert [label for label, _cwd, _argv in verify.STEPS] == JOBS
    for label, cwd, argv in verify.STEPS:
        assert cwd == "." and argv == ["bash", f"scripts/ci/{label}.sh"]


# --- ci.yml ---------------------------------------------------------------------

def test_ci_jobs_are_exactly_the_scripts():
    jobs = _jobs(CI_YML.read_text(encoding="utf-8"))
    assert sorted(jobs) == SCRIPTS
    if MIRRORED:
        assert sorted(jobs) == sorted(JOBS)
    for job, block in jobs.items():
        runs = re.findall(r"scripts/ci/([a-z0-9-]+)\.sh", block)
        assert runs == [job], f"ci.yml job {job} must run exactly scripts/ci/{job}.sh"


@mirrored_only
def test_ci_job_names_are_exactly_ci_checks():
    """Both directions: a ci.yml job the push gate ignores is a check that can
    be red at publish time; a CI_CHECKS name no job produces blocks every push."""
    jobs = _jobs(CI_YML.read_text(encoding="utf-8"))
    assert sorted(_name(b) for b in jobs.values()) == sorted(ci_attest.CI_CHECKS)


def test_publish_guard_is_gone_from_exported_ci():
    text = CI_YML.read_text(encoding="utf-8")
    assert "kb-check-publishable" not in text and "publish guard" not in text.lower()


def test_python_jobs_pin_3_13():
    # A job is required where the tree is mirrored or its script is present, so in
    # the mirrored tree all three stay required even if a script were deleted.
    jobs = _jobs(CI_YML.read_text(encoding="utf-8"))
    assert "python" in SCRIPTS
    required = [job for job in ("python", "evals-tests", "kb-inference")
                if MIRRORED or job in SCRIPTS]
    for job in required:
        assert 'UV_PYTHON: "3.13"' in jobs[job], job


def test_ci_jobs_are_bounded_and_drop_the_checkout_token():
    text = CI_YML.read_text(encoding="utf-8")
    for job, block in _jobs(text).items():
        assert re.search(r"^    timeout-minutes: \d+$", block, re.MULTILINE), job
        assert re.search(r"^    runs-on: ubuntu-\d\d\.\d\d$", block, re.MULTILINE), job
        checkouts = block.count("actions/checkout@")
        assert block.count("persist-credentials: false") == checkouts, job


def test_ci_concurrency_never_cancels_main():
    """main's runs are what ci_attest reads at publish time: never cancel them."""
    head = CI_YML.read_text(encoding="utf-8").split("\njobs:\n", 1)[0]
    assert "\nconcurrency:\n" in head
    assert "cancel-in-progress: ${{ github.ref != 'refs/heads/main' }}" in head


_USES =re.compile(r"^\s*-?\s*uses:\s*(\S+)(.*)$", re.MULTILINE)


@pytest.mark.parametrize("wf", sorted(p.name for p in WORKFLOWS.glob("*.yml")))
def test_every_action_is_pinned_by_full_sha(wf):
    text = (WORKFLOWS / wf).read_text(encoding="utf-8")
    uses = _USES.findall(text)
    assert uses
    for ref, rest in uses:
        assert re.fullmatch(r"[a-z0-9-]+/[a-z0-9._-]+@[0-9a-f]{40}", ref), ref
        assert re.fullmatch(r"\s*# v\d+\.\d+\.\d+\s*", rest), f"{ref}: needs '# vX.Y.Z'"


@pytest.mark.parametrize("wf", sorted(p.name for p in WORKFLOWS.glob("*.yml")))
def test_no_unverified_download_in_workflows(wf):
    text = (WORKFLOWS / wf).read_text(encoding="utf-8")
    assert not re.search(r"curl[^\n]*\|\s*(tar|sh|bash)", text)


@pytest.mark.parametrize("wf", sorted(p.name for p in WORKFLOWS.glob("*.yml")))
def test_workflows_are_read_only(wf):
    text = (WORKFLOWS / wf).read_text(encoding="utf-8")
    assert re.search(r"^permissions:\n  contents: read\n", text, re.MULTILINE), wf
    assert "write" not in re.findall(r"^permissions:\n((?:  .*\n)+)", text, re.MULTILINE)[0]


@mirrored_only
def test_scripts_are_exported():
    m = manifest.load_manifest(ROOT / "publish.manifest.toml")
    rels = [f"scripts/ci/{j}.sh" for j in JOBS] + ["scripts/ci/prepare_test_dbs.py"]
    assert sorted(manifest.select(rels, m)) == sorted(rels)


# --- compat-weekly.yml (private only) --------------------------------------------

WEEKLY = WORKFLOWS / "compat-weekly.yml"


def test_weekly_compat_workflow_exists_exactly_where_the_denylist_does():
    """ci.yml runs the three range passes for no pull request, so the weekly run on
    main is what notices a dependency release that breaks the engine. Private repo:
    it must be there. Exported tree: it must not be (it is no public workflow)."""
    assert manifest.hard_deny_reason(".github/workflows/compat-weekly.yml")
    assert WEEKLY.exists() == (ROOT / "publish.deny.toml").exists()


def test_weekly_compat_runs_the_ci_script_under_a_name_kb_publish_does_not_read():
    if not WEEKLY.exists():
        pytest.skip("public tree: compat-weekly.yml is private-only")
    text = WEEKLY.read_text(encoding="utf-8")
    on = text.split("\non:\n", 1)[1].split("\n\n", 1)[0]
    assert re.search(r"schedule:\n\s+- cron: \"\d+ \d+ \* \* \d\"", on)   # once a week
    assert "workflow_dispatch" in on
    assert "push" not in on and "pull_request" not in on
    jobs = _jobs(text)
    assert list(jobs) == ["python-compat"]
    assert "- run: scripts/ci/python-compat.sh" in jobs["python-compat"]
    # ci_attest refuses a commit holding a required check name from any run but a push
    # or hand-started run of ci.yml on main: a scheduled run must not use one.
    assert _name(jobs["python-compat"]) not in ci_attest.REQUIRED_CHECKS
    # The same database service and addresses as ci.yml's job, so the two cannot drift.
    ci_job = _jobs(CI_YML.read_text(encoding="utf-8"))["python-compat"]
    after = "    services:\n"
    assert jobs["python-compat"].split(after, 1)[1].rstrip() == \
        ci_job.split(after, 1)[1].rstrip()


# --- publish-candidate.yml (private only) ----------------------------------------

def test_candidate_workflow_is_hard_denied():
    assert manifest.hard_deny_reason(".github/workflows/publish-candidate.yml")


@mirrored_only
def test_candidate_workflow_is_excluded_by_name():
    rel = ".github/workflows/publish-candidate.yml"
    m = manifest.load_manifest(ROOT / "publish.manifest.toml")
    assert rel in m.exclude, "also excluded by name, so the intent is visible in the manifest"
    assert manifest.select([rel], m) == []


def test_candidate_workflow_exists_exactly_where_the_denylist_does():
    """Private repo (has publish.deny.toml): the workflow must be there, or the
    push gate's two required checks can never pass and nobody notices why.
    Exported tree (no denylist): it must not be there."""
    if (ROOT / "publish.deny.toml").exists():
        assert CANDIDATE.exists()
    else:
        assert not CANDIDATE.exists()


def _candidate() -> str:
    if not (ROOT / "publish.deny.toml").exists():
        pytest.skip("public tree: publish-candidate.yml is private-only")
    return CANDIDATE.read_text(encoding="utf-8")


def test_candidate_job_names_are_the_required_checks():
    jobs = _jobs(_candidate())
    assert sorted(_name(b) for b in jobs.values()) == sorted(ci_attest.PUBLISH_CANDIDATE_CHECKS)


def test_candidate_runs_only_on_main_and_by_hand():
    text = _candidate()
    on = text.split("\non:\n", 1)[1].split("\n\n", 1)[0]
    assert "pull_request" not in on                    # secrets never meet PR code
    assert re.search(r"push:\n\s+branches:\s*\[\s*main\s*\]", on)
    assert "workflow_dispatch" in on


def test_candidate_guard_steps():
    guard = _jobs(_candidate())["guard"]
    order = ["kb-check-publishable --strict", "kb-publish export", "gitleaks.sh",
             "kb-publish diff", "upload-artifact"]
    positions = [guard.index(s) for s in order]
    assert positions == sorted(positions)
    assert "secrets.PUBLISH_DENY_CANARIES" in guard
    assert 'GITHUB_STEP_SUMMARY' in guard
    assert "fetch-depth: 0" in guard


def test_candidate_export_ci_runs_every_script_inside_the_export():
    job = _jobs(_candidate())["export-ci"]
    assert "needs: guard" in job
    assert "pgvector/pgvector:" in job
    assert "download-artifact" in job
    assert "scripts/ci/*.sh" in job
    # never the private checkout: no actions/checkout in this job
    assert "actions/checkout" not in job


def test_only_the_canary_secret_is_used():
    assert set(re.findall(r"secrets\.([A-Z_]+)", _candidate())) == {"PUBLISH_DENY_CANARIES"}
    for wf in WORKFLOWS.glob("*.yml"):
        if wf != CANDIDATE:
            assert "secrets." not in wf.read_text(encoding="utf-8"), wf.name
