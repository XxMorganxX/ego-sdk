"""The optional parts of an install, and the one error a missing part gives.

An install of ego-os without extras is headless: it stores, ingests, enriches and
searches, and it holds no clustering package and nothing that listens on HTTP, and the
engine requires no OpenTelemetry package. (At the versions the lock file pins that is
all it holds; the declared range of `anthropic` reaches version 2, which requires the
OpenTelemetry API, so a resolve to the newest versions can bring the API without the
extra.) Three extras add those:

- `graph`: concept and lobe clustering (igraph and leidenalg);
- `server`: everything that serves HTTP (FastAPI, Starlette and uvicorn) and the MCP
  server (the mcp library and kb_mcp);
- `telemetry`: the OpenTelemetry API, for the spans and metrics `[telemetry] enabled =
  true` switches on (`kb_core.telemetry`).

`EXTRAS` is the one table of what each extra brings, by import name. A test holds it equal
to what the packages declare.

No module requires an optional package at import. A module that uses one imports it at
the top inside a guard and binds a stand-in when it is absent:

    try:
        import igraph
    except ModuleNotFoundError as error:
        igraph = extras.stand_in("graph", "concept clustering", error)

so every module of a headless install imports, and its constants and its functions that
need no extra keep working. The feature itself never goes on without its packages, and
never skips quietly: the stand-in raises `MissingExtra` the moment it is used, a factory
calls `require` first, and a command calls `require_or_exit` before it opens a database
or enters a loop. All three give the same single line, from `message`.

The line names the requirement to install (`ego-os[graph]`) and where the README says
how. It holds no install command on purpose: none of these packages is on a package
index, so a command that asks an index for one by name could install someone else's
package. The requirement is written for the distribution the install holds: `ego-os`
where it is installed, and the engine's own, `ego-os-core[graph]`, where the engine was
installed without it.

This module imports only the standard library, and nothing else from kb_core.
"""
from importlib.util import find_spec

# The import names each extra brings. `server` is two things in one extra, because the
# mcp library requires uvicorn and starlette itself: the HTTP packages the engine imports
# (fastapi, starlette, uvicorn), and the MCP server (mcp, kb_mcp). The engine's own
# `server` extra holds the first three only, so a caller in kb_core always names the
# modules it uses. `opentelemetry` is a namespace package: another distribution under that
# name can make it findable without the API, so `kb_core.telemetry` also looks for the two
# modules of the API it imports before it says the extra is there.
EXTRAS: dict[str, tuple[str, ...]] = {
    "graph": ("igraph", "leidenalg"),
    "server": ("fastapi", "starlette", "uvicorn", "mcp", "kb_mcp"),
    "telemetry": ("opentelemetry",),
}


class MissingExtra(ImportError):
    """A feature was used whose optional packages are not installed."""


def distribution_to_name() -> str:
    """The distribution whose extra the line names: `ego-os` where it is installed, since
    its extras ask the engine for theirs, and `ego-os-core` where the engine was installed
    without it (as a dependency of a host's own, or of the tenant agent). Telling such an
    install to add `ego-os[graph]` would name a distribution it does not hold."""
    # Imported here: only an error path asks, and the module is not a cheap one.
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        distribution("ego-os")
    except PackageNotFoundError:
        return "ego-os-core"
    return "ego-os"


def message(extra: str, feature: str) -> str:
    """The one line every missing-extra error is: what needs the extra, and what to
    install."""
    name = distribution_to_name()
    return (f"{feature} needs the optional [{extra}] packages, which are not installed. "
            f"Install {name} with that extra, written '{name}[{extra}]', from the same git "
            f"URL or wheel files as before, never by name from a package index: see "
            f"\"Installing\" in the ego-os README.")


def missing(extra: str, *modules: str) -> list[str]:
    """The names among `modules` that are not installed; with no `modules`, among
    everything the extra brings. Nothing is imported: only the top-level name is looked
    up."""
    known = EXTRAS[extra]
    for name in modules:
        if name not in known:
            raise ValueError(f"{name!r} is not a module of the [{extra}] extra {known}")
    return [name for name in (modules or known) if find_spec(name) is None]


def require(extra: str, feature: str, *modules: str) -> None:
    """Raise `MissingExtra` unless the extra's modules (or the ones named) are
    installed."""
    if missing(extra, *modules):
        raise MissingExtra(message(extra, feature))


def require_or_exit(extra: str, feature: str, *modules: str) -> None:
    """The same check for a command's `main`: one line on standard error and exit status
    1, and no traceback."""
    if missing(extra, *modules):
        raise SystemExit(message(extra, feature))


class Absent:
    """What a guarded import binds in place of an optional package that is not
    installed. Using it in any way, a call or an attribute, raises `MissingExtra`.

    Names with two leading and two trailing underscores raise `AttributeError` instead,
    as on any object without them, so `hasattr`, `inspect`, doctest discovery and
    `getattr(x, "__wrapped__", None)` treat a stand-in as an ordinary value."""

    def __init__(self, extra: str, feature: str) -> None:
        self.extra = extra
        self.feature = feature

    def __call__(self, *args: object, **kwargs: object) -> object:
        raise MissingExtra(message(self.extra, self.feature))

    def __getattr__(self, name: str) -> object:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        raise MissingExtra(message(self.extra, self.feature))

    def __repr__(self) -> str:
        return f"<not installed: the [{self.extra}] extra, for {self.feature}>"


def stand_in(extra: str, feature: str, error: ModuleNotFoundError) -> Absent:
    """What a guarded import binds when it fails. `error` is raised again unless the
    module it could not find is one the extra brings, so a failure of anything else is
    never taken for a missing extra."""
    if (error.name or "").partition(".")[0] not in EXTRAS[extra]:
        raise error
    return Absent(extra, feature)
