"""The Python versions the packages run on, and the dependency bounds that go with them.

Locally and in the `python` CI job every package runs on 3.13: uv reads each package's
.python-version, and without that pin `uv run` can rebuild a live venv on an older
interpreter. That is the one version the lock files are tested on with coverage. The
packages claim more than it: requires-python is >=3.11 and the classifiers name 3.11 to
3.14. Each of those is run by a CI pass (`python` on 3.13; `python-compat` on 3.11 with
the lowest versions the declared bounds resolve to, on 3.12 with the lock, and on 3.14
with the newest versions the bounds allow), and the tests below hold the claim to the
passes."""
import re
import tomllib
from pathlib import Path

from tests.mirrored_tree import MIRRORED

ROOT = Path(__file__).resolve().parent.parent.parent
PACKAGES = ("KB_Core", "KB_MCP", "KB_Retrieval", "KB_Agent", "KB_Connectors", "KB_SDK")
CLAIMED = {"3.11", "3.12", "3.13", "3.14"}
_MINOR = re.compile(r"Programming Language :: Python :: (3\.\d+)")


def _job(ci: str, name: str) -> str:
    """One top-level job's text: from `  <name>:` to the blank line before the next job."""
    return ci.split(f"\n  {name}:\n", 1)[1].split("\n\n  ", 1)[0]


def _project(pkg: str) -> dict:
    return tomllib.loads((ROOT / pkg / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def _order(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _requirement(pkg: str, name: str) -> str:
    """The one entry among `pkg`'s requirements that names `name`: in its dependencies,
    or in an extra, which is where the HTTP packages and the mcp library of `ego-os`
    are."""
    project = _project(pkg)
    declared = [*project["dependencies"],
                *(dep for extra in project.get("optional-dependencies", {}).values()
                  for dep in extra)]
    found = [dep for dep in declared
             if re.match(rf"{re.escape(name)}(?![A-Za-z0-9_.-])", dep)]
    assert len(found) == 1, (pkg, name, found)
    return found[0]


def test_each_package_pins_python_3_13():
    for pkg in PACKAGES:
        pin = ROOT / pkg / ".python-version"
        assert pin.is_file(), pkg
        assert pin.read_text(encoding="utf-8").strip() == "3.13", pkg


def test_ci_python_jobs_use_3_13():
    """A job is required where the tree is mirrored or its script is present: the
    mirrored tree keeps all three whatever its scripts are, and a tree without a
    job's script must not have the job either."""
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert (ROOT / "scripts" / "ci" / "python.sh").is_file()
    for job in ("python", "kb-inference", "evals-tests"):
        if MIRRORED or (ROOT / "scripts" / "ci" / f"{job}.sh").is_file():
            assert 'UV_PYTHON: "3.13"' in _job(ci, job), job
        else:
            assert f"\n  {job}:\n" not in ci, job


def test_each_package_declares_the_same_python_range():
    """requires-python has a floor and no cap (a cap would refuse a Python nobody has
    tried yet instead of letting a host try it); the classifiers say which versions are
    tested."""
    for pkg in PACKAGES:
        project = _project(pkg)
        assert project["requires-python"] == ">=3.11", pkg
        classifiers = project["classifiers"]
        assert "Programming Language :: Python :: 3 :: Only" in classifiers, pkg
        minors = [m.group(1) for c in classifiers if (m := _MINOR.fullmatch(c))]
        assert sorted(minors, key=_order) == sorted(CLAIMED, key=_order), pkg


def test_the_declared_python_versions_are_the_ones_ci_runs():
    """Every version a classifier names is run by a CI pass and no pass runs another:
    the python job's interpreter plus the default passes of python-compat.sh. The oldest
    of them is the requires-python floor, tested with the lowest dependencies the
    declared bounds resolve to; the newest is tested with the newest dependencies."""
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    locked = re.search(r'^      UV_PYTHON: "(\d+\.\d+)"$', _job(ci, "python"), re.MULTILINE)
    script = (ROOT / "scripts" / "ci" / "python-compat.sh").read_text(encoding="utf-8")
    default = re.search(r'^passes="\$\{KB_COMPAT_PASSES:-([^}"]+)\}"$', script, re.MULTILINE)
    assert locked and default
    passes = dict(entry.split(":") for entry in default.group(1).split())
    assert {locked.group(1), *passes} == CLAIMED
    assert "\n  python-compat:\n" in ci

    floor, top = min(CLAIMED, key=_order), max(CLAIMED, key=_order)
    assert passes[floor] == "lowest-direct" and passes[top] == "highest"
    assert "locked" in passes.values()
    for pkg in PACKAGES:
        assert _project(pkg)["requires-python"] == f">={floor}", pkg
    # The two guides a host reads say the same range.
    for guide in ("docs/setup/sdk-quickstart.md", "KB_SDK/README.md"):
        text = " ".join((ROOT / guide).read_text(encoding="utf-8").split())
        assert f"tested on Python {floor} to {top}" in text, guide


def test_ci_spends_its_minutes_once_per_commit_and_the_guide_says_so():
    """What starts a run, and which jobs a pull request pays for.

    A commit is tested once: a push starts a run on main only, and any other branch is
    tested by its pull request. Two jobs have a condition. `python` (about twenty
    minutes) waits until a pull request is no longer a draft; a draft cannot be merged,
    so nothing merges without it. `python-compat` (most of an hour) runs for no pull
    request: it runs on main, where kb-publish reads it before a release, and when the
    workflow is started by hand. The operator guide says so, because a skipped check
    is easy to read as a passed one."""
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    head, jobs = ci.split("\njobs:\n", 1)
    assert ("\non:\n  push:\n    branches: [main]\n  pull_request:\n"
            "    types: [opened, synchronize, reopened, ready_for_review]\n"
            "  workflow_dispatch:\n") in head
    assert "schedule" not in head     # a scheduled run's checks would make kb-publish refuse
    conditions = re.findall(r"^    if: (.+)$", jobs, re.MULTILINE)
    assert conditions == [
        "github.event_name != 'pull_request' || !github.event.pull_request.draft",
        "github.event_name != 'pull_request'"]
    assert conditions[0] in _job(ci, "python")
    assert conditions[1] in _job(ci, "python-compat")

    guide = " ".join((ROOT / "docs" / "operations.md").read_text(encoding="utf-8").split())
    assert ("A commit is tested once" in guide
            and "`python` waits until the pull request is marked ready for review" in guide
            and "`python-compat`, whose three passes take most of an hour, runs for no pull "
                "request" in guide
            and "gh workflow run CI --ref" in guide)


def test_the_engine_bounds_the_majors_no_pass_has_run():
    """A lower bound alone lets a new install take a major release nobody has run the
    suites on. The engine caps the three packages whose majors have broken it or are
    about to change under it, and names Starlette itself because it imports it."""
    for name in ("anthropic", "fastapi", "starlette"):
        assert re.fullmatch(rf"{name}>=\d+(\.\d+)*,<\d+", _requirement("KB_Core", name)), name
    for pkg in ("KB_MCP", "KB_SDK"):
        assert re.fullmatch(r"mcp>=\d+(\.\d+)*,<2", _requirement(pkg, "mcp")), pkg
