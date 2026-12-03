"""The agent's install text names every distribution an install brings in.

The agent is installed from a repository URL, and uv takes the packages it depends on
from the same repository and commit. So the text an owner or a tenant reads has to name
all of them: a repository that lacks one of their directories cannot install the agent,
and each name is one that must never be installed bare from a package index. The agent
gained a second dependency, the connectors package, and the text went on naming one.
"""
import re
import tomllib
from pathlib import Path

AGENT = Path(__file__).resolve().parents[1]
ROOT = AGENT.parent

DISTRIBUTIONS = ("ego-os-agent", "ego-os-core", "ego-os-connectors")

# How the text read while the agent had one dependency.
OLD_WORDING = "depends on `ego-os-core`)"


def _install_texts() -> dict[str, str]:
    """The agent's own README, and the onboarding guide where the tree carries the
    operator documentation (a package tree on its own does not)."""
    texts = {"KB_Agent/README.md": (AGENT / "README.md").read_text(encoding="utf-8")}
    if (ROOT / "docs" / "ops").is_dir():
        texts["docs/ops/tenant-onboarding.md"] = (
            ROOT / "docs" / "ops" / "tenant-onboarding.md").read_text(encoding="utf-8")
    return texts


def _name(requirement: str) -> str:
    """The distribution a requirement string asks for, without its extras, version
    specifier or marker, and spelt the way package indexes compare names."""
    name = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement).group(1)
    return re.sub(r"[-_.]+", "-", name).lower()


def _repository_distributions(pyproject: dict) -> set[str]:
    """The package itself and those of its dependencies that uv is told to take from a
    path, which are the ones that come from the same repository and commit.

    Only those have to be named in the install text. A dependency resolved from a package
    index is installed like any other and needs no warning, and a version specifier on a
    sibling changes nothing about where it comes from."""
    project = pyproject["project"]
    sources = pyproject.get("tool", {}).get("uv", {}).get("sources", {})
    siblings = {_name(name) for name, source in sources.items() if "path" in source}
    return {_name(project["name"]),
            *(_name(dependency) for dependency in project.get("dependencies", ())
              if _name(dependency) in siblings)}


def test_the_names_checked_are_the_ones_the_package_declares():
    """The list above is the agent itself and the dependencies it takes from this
    repository, so a fourth one fails here until the install text and this test name it."""
    pyproject = tomllib.loads((AGENT / "pyproject.toml").read_text(encoding="utf-8"))
    assert _repository_distributions(pyproject) == set(DISTRIBUTIONS)


def test_only_dependencies_taken_from_the_repository_are_counted():
    """A dependency from a package index, a version specifier on a sibling and an entry
    in the sources table that is not a path leave the answer alone; a sibling added to
    both tables changes it."""
    pyproject = {
        "project": {"name": "ego-os-agent", "dependencies": [
            "ego-os-core>=0.1", "ego_os.connectors[extra] ; python_version >= '3.11'",
            "httpx>=0.27", "example-forked @ git+https://example.com/forked.git"]},
        "tool": {"uv": {"sources": {
            "ego-os-core": {"path": "../KB_Core", "editable": True},
            "ego-os-connectors": {"path": "../KB_Connectors"},
            "example-forked": {"git": "https://example.com/forked.git"}}}},
    }
    assert _repository_distributions(pyproject) == set(DISTRIBUTIONS)

    pyproject["project"]["dependencies"].append("ego-os-retrieval")
    pyproject["tool"]["uv"]["sources"]["ego-os-retrieval"] = {"path": "../KB_Retrieval"}
    assert _repository_distributions(pyproject) == {*DISTRIBUTIONS, "ego-os-retrieval"}


def test_the_install_text_names_the_three_distributions():
    for name, text in _install_texts().items():
        missing = [distribution for distribution in DISTRIBUTIONS if distribution not in text]
        assert missing == [], f"{name} does not name {missing}"
        assert OLD_WORDING not in text, f"{name} still says the agent has one dependency"
