"""Where the engine's default files are found. Pure: no DB, no network.

The routing file, the enrichment passes and the `prompts/` and `schemas/` directories
beside them used to be found only in the process's working directory, so the engine ran
only from its own checkout. They now also ship inside the wheel (pyproject.toml,
`force-include`), from the single copies at the project root, and `locate` gives every
loader the same order:

  1. an explicit path the caller was handed;
  2. the loader's environment variable, when it is set at all;
  3. a file of that name in the working directory (the only place looked at before);
  4. the copy packaged in an installed wheel;
  5. the copy at the root of a checkout (an editable install).

A variable that is set decides the path even when it names a missing file or is empty: the
loader then reports the file missing, exactly as it did before, instead of quietly loading
some other file.

`prompts/` and `schemas/` are directories, and each file in them is found by the same
order one step at a time: first beside whichever `enrichment.toml` the order above picked,
then the engine's own copy (`shipped`). So an install that names an enrichment file of
its own may bring every prompt and schema with it, bring a few, or bring none: the
prompts the engine reads from code (the meaning judge, the concept labeller) and any
shipped file a pass of its own names are still found. A file the install does bring is
the one read.

The policy file is not located here: an absent policy already means the built-in
defaults, and `policy.toml.example` is packaged only as a template to copy. The sources
file is never packaged, because it describes one install.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from kb_core.tenants import core_root

# What the wheel carries under kb_core/_defaults, as named at the project root. Nothing
# in the engine reads this tuple to find a file (`locate` is asked for one name at a
# time); it is the statement of what an install holds, and two tests keep it true. One
# holds it to the build's force-include table in pyproject.toml, so the two lists cannot
# drift. The other installs a built wheel into a clean environment and compares it with
# the directory that is actually there. A default file is added in both places, or
# neither.
PACKAGED = ("inference.toml", "enrichment.toml", "prompts", "schemas", "policy.toml.example")

# The directories among them, the only places `shipped` answers for: the entries named
# without a suffix.
_SHIPPED_DIRECTORIES = frozenset(name for name in PACKAGED if not Path(name).suffix)


def packaged_dir() -> Path | None:
    """The `_defaults` directory of an installed wheel, or None in a checkout.

    Looked for beside this module's own file and nowhere else. An editable install also
    leaves a `kb_core/_defaults` copy in site-packages (the build backend force-includes
    the files into the editable wheel too), frozen at install time. It is not part of the
    package that is actually imported, which lives under `src/` and has no `_defaults`,
    so it must never be read: a search of site-packages or importlib.resources could find
    it and serve stale files to a checkout."""
    path = Path(__file__).resolve().parent / "_defaults"
    return path if path.is_dir() else None


def checkout_dir() -> Path | None:
    """The project root of an editable install (where the single copies live), or None
    when the engine is not running from a checkout."""
    return core_root()


def shipped(relative: str) -> Path | None:
    """The engine's own copy of the default file at `relative` (`"prompts/x.system.md"`,
    `"schemas/x.json"`): the one packaged in an installed wheel, else the one at the root
    of a checkout. None when the engine ships no such file.

    For a file that was looked for beside an enrichment file and is not there. Only a
    file under `prompts/` or `schemas/` (the directories of `PACKAGED`) is answered: an
    absolute path, one that climbs out with `..`, and any other name are the install's own
    business and have no shipped copy. Checked before either root is searched, because a
    checkout's root also holds files that are not defaults (`pyproject.toml`, the
    README), and a checkout must answer exactly what a wheel would."""
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        return None
    if len(path.parts) < 2 or path.parts[0] not in _SHIPPED_DIRECTORIES:
        return None
    for root in (packaged_dir(), checkout_dir()):
        if root is not None and (root / path).is_file():
            return root / path
    return None


def locate(name: str, env: Mapping[str, str], variable: str, *,
           explicit: str | None = None) -> str:
    """The path a loader should open for the default file `name`, in the order the module
    docstring gives. When the file is nowhere, returns `name` itself (the working-directory
    spelling), so each loader keeps its own missing-file behaviour and message.

    The two directories are looked up on every call, never captured: a process may change
    its working directory, and tests replace both functions."""
    if explicit:
        return explicit
    if variable in env:
        return env[variable]
    if Path(name).is_file():
        return name
    for root in (packaged_dir(), checkout_dir()):
        if root is not None and (root / name).is_file():
            return str(root / name)
    return name
