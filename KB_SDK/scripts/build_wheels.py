"""Build the five wheels of one release, and refuse anything that is not one release.

The documented command, from the repository root:

    uv run --project KB_SDK --locked python KB_SDK/scripts/build_wheels.py --out-dir ../ego-os-wheels

`ego-os`, `ego-os-core`, `ego-os-connectors`, `ego-os-retrieval` and `ego-os-mcp` are
released together at one version, and each names the siblings it needs as
`<name>==<version>`, or as `<name>[<extras>]==<version>` where one of its own extras
asks a sibling for that sibling's extra. An installer that is handed the files therefore
takes every sibling from those files, or refuses when one of them belongs to another
release. This script is the one place the wheels are built, so that rule is checked
wherever they are made:

- before building: the five `[project].version` values are equal, every requirement
  between the five, in `dependencies` and in every list of `optional-dependencies`, is
  exactly one of those two forms, and each `__version__` literal a package carries says
  the same;
- after building: exactly five wheels came out, each under its expected file name, and
  each wheel's own metadata carries that version and those pins.

`--check` runs the first half only and prints the version. `--out-dir` must lie outside
the repository and hold no wheel yet: build output never lands in the tree, and a
directory that already holds wheels would mix two builds into one set.

The build runs the build backend with this interpreter (`python -m hatchling`), with no
build isolation and so no network; `uv run --project KB_SDK --locked` provides it. Only
the standard library is imported here. A refusal is one line on standard error that
starts with `build_wheels: REFUSED`, and exit status 1.
"""
import argparse
import email
import re
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

# Each distribution and the directory it is built from, in the order they are built.
# Nothing depends on the order: a wheel build installs no dependency.
PACKAGES = {
    "ego-os-core": "KB_Core",
    "ego-os-connectors": "KB_Connectors",
    "ego-os-retrieval": "KB_Retrieval",
    "ego-os-mcp": "KB_MCP",
    "ego-os": "KB_SDK",
}
# The package whose version is the reference the other four are compared with.
REFERENCE = "ego-os"
# The modules that carry a `__version__` literal, by package directory. They are read as
# text and never imported: importing one would load the checkout's code, not check it.
VERSION_MODULES = {
    "KB_Core": "src/kb_core/__init__.py",
    "KB_MCP": "src/kb_mcp/__init__.py",
    "KB_Retrieval": "src/kb_retrieval/__init__.py",
}
COMMAND = ("uv run --project KB_SDK --locked python KB_SDK/scripts/build_wheels.py "
           "--out-dir <a directory outside the repository>")

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# The extras a requirement may ask a sibling for: `[graph]`, `[graph,server]`.
_EXTRAS = r"(?:\[[a-z0-9]+(?:[-_.][a-z0-9]+)*(?:,[a-z0-9]+(?:[-_.][a-z0-9]+)*)*\])?"
# What a built wheel's metadata adds to a requirement that one of its extras brings.
_EXTRA_MARKER = r"""(?: ?; ?extra == (?:'[a-z0-9._-]+'|"[a-z0-9._-]+"))?"""
_VERSION_LITERAL = re.compile(r"""^__version__\s*=\s*["']([^"']*)["']""", re.MULTILINE)


class Refused(Exception):
    """The tree, the output directory or a built wheel is not what one release is."""


def _distribution(requirement: str) -> str:
    """The normalised name of the distribution a requirement string names."""
    found = _NAME.match(requirement.strip())
    return re.sub(r"[-_.]+", "-", found.group(0)).lower() if found else ""


def _pins(requirement: str, sibling: str, version: str, *, built: bool = False) -> bool:
    """Whether a requirement that names a sibling is exactly `<name>==<version>` or
    `<name>[<extras>]==<version>`. A built wheel's metadata (`built`) may follow it with
    the marker of the extra that brings it, and with nothing else."""
    pattern = re.escape(sibling) + _EXTRAS + "==" + re.escape(version)
    return re.fullmatch(pattern + (_EXTRA_MARKER if built else ""), requirement) is not None


def _allowed(sibling: str, version: str) -> str:
    return f"'{sibling}=={version}' or '{sibling}[<extras>]=={version}'"


def _project(root: Path, directory: str) -> dict:
    path = root / directory / "pyproject.toml"
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))["project"]
    except (OSError, tomllib.TOMLDecodeError, KeyError) as error:
        raise Refused(f"{directory}/pyproject.toml: cannot read its [project] table "
                      f"({type(error).__name__}: {error})") from error


def validate(root: Path) -> str:
    """The one version of the five packages under `root`. Raises `Refused` naming the
    first file and value that disagree."""
    projects = {name: _project(root, directory) for name, directory in PACKAGES.items()}
    version = projects[REFERENCE].get("version")
    if not isinstance(version, str) or not version:
        raise Refused(f"{PACKAGES[REFERENCE]}/pyproject.toml: [project].version is "
                      f"{version!r}, expected a version string")

    for name, directory in PACKAGES.items():
        project = projects[name]
        if project.get("name") != name:
            raise Refused(f"{directory}/pyproject.toml: [project].name is "
                          f"{project.get('name')!r}, expected {name!r}")
        if project.get("version") != version:
            raise Refused(f"{directory}/pyproject.toml: [project].version is "
                          f"{project.get('version')!r}, but {PACKAGES[REFERENCE]}/pyproject.toml "
                          f"says {version!r}")
        optional = project.get("optional-dependencies", {})
        for requirement in [*project.get("dependencies", []),
                            *(entry for extra in optional.values() for entry in extra)]:
            sibling = _distribution(requirement)
            if sibling in PACKAGES and not _pins(requirement, sibling, version):
                raise Refused(f"{directory}/pyproject.toml: the requirement {requirement!r} "
                              f"must be exactly {_allowed(sibling, version)}")

    for directory, module in VERSION_MODULES.items():
        path = root / directory / module
        if not path.is_file():
            continue
        found = _VERSION_LITERAL.search(path.read_text(encoding="utf-8"))
        literal = found.group(1) if found else None
        if literal != version:
            raise Refused(f"{directory}/{module}: __version__ is {literal!r}, but "
                          f"{PACKAGES[REFERENCE]}/pyproject.toml says {version!r}")
    return version


def _wheel_name(distribution: str, version: str) -> str:
    return f"{distribution.replace('-', '_')}-{version}-py3-none-any.whl"


def _check_wheel(wheel: Path, distribution: str, version: str) -> None:
    """Refuse a built wheel whose own metadata is not this release's."""
    info = f"{distribution.replace('-', '_')}-{version}.dist-info"
    try:
        with zipfile.ZipFile(wheel) as archive:
            metadata = email.message_from_string(archive.read(f"{info}/METADATA").decode("utf-8"))
    except (OSError, KeyError, zipfile.BadZipFile) as error:
        raise Refused(f"{wheel.name}: cannot read {info}/METADATA "
                      f"({type(error).__name__}: {error})") from error
    if metadata.get("Name") != distribution:
        raise Refused(f"{wheel.name}: its metadata says Name {metadata.get('Name')!r}, "
                      f"expected {distribution!r}")
    if metadata.get("Version") != version:
        raise Refused(f"{wheel.name}: its metadata says Version {metadata.get('Version')!r}, "
                      f"expected {version!r}")
    for requirement in metadata.get_all("Requires-Dist") or []:
        sibling = _distribution(requirement)
        if sibling in PACKAGES and not _pins(requirement, sibling, version, built=True):
            raise Refused(f"{wheel.name}: its metadata says Requires-Dist {requirement!r}, "
                          f"which must be exactly {_allowed(sibling, version)}, followed "
                          f"by nothing but the marker of the extra that brings it")


def build(root: Path, out: Path, version: str) -> list[Path]:
    """Build the five wheels into `out` and check each one. Returns their paths in the
    order of `PACKAGES`. A build that is refused leaves no wheel behind."""
    out = out.resolve()
    if out.is_relative_to(root):
        raise Refused(f"--out-dir {out} is inside the repository {root}; "
                      f"name a directory outside it")
    if out.exists() and not out.is_dir():
        raise Refused(f"--out-dir {out} is not a directory")
    present = sorted(path.name for path in out.glob("*.whl")) if out.is_dir() else []
    if present:
        raise Refused(f"--out-dir {out} already holds {present[0]}; "
                      f"name an empty directory, so one set of wheels is one build")

    try:
        for directory in PACKAGES.values():
            done = subprocess.run(
                [sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", str(out)],
                cwd=root / directory, capture_output=True, text=True)
            if done.returncode != 0:
                if "No module named hatchling" in done.stderr:
                    raise Refused(f"{sys.executable} has no hatchling; run this script "
                                  f"as: {COMMAND}")
                detail = " | ".join((done.stdout + done.stderr).split("\n")).strip(" |")
                raise Refused(f"{directory}: the wheel build failed with status "
                              f"{done.returncode}: {detail}")

        expected = {_wheel_name(name, version): name for name in PACKAGES}
        built = sorted(path.name for path in out.glob("*.whl"))
        if built != sorted(expected):
            raise Refused(f"--out-dir {out} holds {built}, expected exactly "
                          f"{sorted(expected)}")
        for file_name, distribution in expected.items():
            _check_wheel(out / file_name, distribution, version)
    except Refused:
        # The directory held no wheel before this run, so every wheel in it is this
        # run's. A set that was refused must not stay where it could be installed.
        if out.is_dir():
            for path in out.glob("*.whl"):
                path.unlink()
        raise
    return [out / _wheel_name(name, version) for name in PACKAGES]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="build_wheels.py",
        description="Build the five wheels of one release, or check that the tree is one.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2],
                        help="the repository to build (default: the one this script is in)")
    parser.add_argument("--check", action="store_true",
                        help="validate the versions and pins only; build nothing")
    parser.add_argument("--out-dir", type=Path,
                        help="where the wheels go: a directory outside the repository "
                             "that holds no wheel yet")
    arguments = parser.parse_args(argv)
    if not arguments.check and arguments.out_dir is None:
        parser.error("--out-dir is required unless --check is given")

    root = arguments.root.resolve()
    try:
        version = validate(root)
        wheels = [] if arguments.check else build(root, arguments.out_dir, version)
    except Refused as refusal:
        print(f"build_wheels: REFUSED {refusal}", file=sys.stderr)
        return 1
    for wheel in wheels:
        print(wheel)
    print(version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
