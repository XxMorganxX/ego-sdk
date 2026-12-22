#!/usr/bin/env bash
# CI job `python-compat`: every package's suite on the Python versions and the
# dependency versions the packages declare, beside the one set the lock files
# record. Shared by ci.yml, publish-candidate's export-ci and kb-publish's verify
# (one definition, no drift). Run from anywhere; it works on the repo root it lives in.
#
# A pass is `<python version>:<mode>`. The default is three passes:
#   3.11:lowest-direct  the oldest Python `requires-python` allows, with every
#                       dependency a package names itself at the lowest version its
#                       pyproject.toml resolves to: the declared lower bounds are
#                       real. Where another requirement needs a newer release than
#                       a bound (leidenalg 0.12 needs igraph 1.0, above
#                       `igraph>=0.11`), the newer one is installed and the bound
#                       itself is not run; the freeze each unit prints says which;
#   3.12:locked         the versions uv.lock records, on a Python between the
#                       floor and the 3.13 the locked suites run on;
#   3.14:highest        the newest Python the packages claim, with every dependency
#                       at the newest version the declared bounds allow: what a new
#                       install gets today, so a release that breaks the engine
#                       shows up here before it reaches a host.
# These are three passes of ONE job, and all of them always run: every package
# of every pass runs to completion, each result is remembered, one
# `compat-summary:` line is printed per pass and package at the end, and the
# script fails if any of them failed. A red lowest pass never hides the highest
# one. KB_COMPAT_PASSES names other passes (`KB_COMPAT_PASSES=3.14:highest`
# runs one).
#
# A package's extras are installed in every pass, because its suite exercises
# them. The locked pass gets them through the package's dev group, as every
# `uv sync` does. The other two name them on the install line, as `.[graph,server]`,
# read from the package's own pyproject.toml: named there they are requirements
# of the package itself, so the lowest pass installs them at their declared
# lower bounds. Left to the dev group alone they would be someone else's
# requirements to that pass, and it would install the newest release of each.
#
# No command here can write a uv.lock. The lowest and highest passes build an
# environment with `uv venv` and `uv pip install --resolution ...`, which read
# pyproject.toml and never a lock file; the locked pass is `uv sync --locked`,
# which fails on a stale lock instead of rewriting it.
#
# The tests marked `install` are left out: they build wheels and install them at
# the third-party versions the lock records, whatever environment runs them, so
# they would test the same thing three more times. They run once, in the python
# job.
#
# Source builds are allowed on purpose (the installs do not ask for wheels only).
# A declared lower bound whose release was published without a wheel would
# otherwise be skipped silently for a newer release that has one, and the bound
# would go untested.
#
# KB_TEST_DATABASE_URL is REQUIRED and never defaulted: the fixtures TRUNCATE
# their database. KB_TEST_DATABASE_URL_B defaults to the same URL with `_b`
# appended to the database name. Neither is ever printed by this script.
#
# Each environment is built in a directory this script creates and removes on
# exit. KB_COMPAT_WORK names the PARENT of that directory (default: the system's
# temporary directory); nothing else in it is touched.
set -euo pipefail
cd "$(dirname "$0")/../.."

if [ -z "${KB_TEST_DATABASE_URL:-}" ]; then
    echo "scripts/ci/python-compat.sh: REFUSED — set KB_TEST_DATABASE_URL to a" \
         "disposable test database (the suites TRUNCATE it)" >&2
    exit 2
fi
if [ -z "${KB_TEST_DATABASE_URL_B:-}" ]; then
    base="${KB_TEST_DATABASE_URL%%\?*}"
    query="${KB_TEST_DATABASE_URL#"$base"}"
    KB_TEST_DATABASE_URL_B="${base}_b${query}"
fi
export KB_TEST_DATABASE_URL KB_TEST_DATABASE_URL_B

passes="${KB_COMPAT_PASSES:-3.11:lowest-direct 3.12:locked 3.14:highest}"
for pass in $passes; do
    case "$pass" in
        [0-9]*.[0-9]*:lowest-direct | [0-9]*.[0-9]*:locked | [0-9]*.[0-9]*:highest) ;;
        *)
            echo "scripts/ci/python-compat.sh: REFUSED — the pass '$pass' is not" \
                 "<python version>:lowest-direct, :locked or :highest" >&2
            exit 2
            ;;
    esac
done

# KB_Core first (the others are built on it), then every other directory that
# holds a pyproject.toml, in sorted order. Discovered, not listed: a tree with
# fewer packages runs this script unchanged.
packages=()
if [ -f KB_Core/pyproject.toml ]; then
    packages+=(KB_Core)
fi
for file in */pyproject.toml; do
    pkg="${file%/pyproject.toml}"
    if [ -f "$file" ] && [ "$pkg" != KB_Core ]; then
        packages+=("$pkg")
    fi
done
if [ "${#packages[@]}" -eq 0 ]; then
    echo "scripts/ci/python-compat.sh: no package (*/pyproject.toml) in this tree" >&2
    exit 2
fi

parent="${KB_COMPAT_WORK:-${TMPDIR:-/tmp}}"
mkdir -p "$parent"
work="$(mktemp -d "$parent/kb-compat.XXXXXX")"
trap 'rm -rf "$work"' EXIT
env_dir="$work/env"

# unit <python version> <mode> <package>: build the environment, say what is in
# it, and run the package's suite in it. Called in a subshell under `set -e`.
unit() {
    local version="$1" mode="$2" pkg="$3"
    local python="$env_dir/bin/python"
    local groups=(--group dev)
    cd "$pkg"
    if [ "$mode" = locked ]; then
        UV_PROJECT_ENVIRONMENT="$env_dir" uv sync --locked --python "$version"
    else
        # KB_Core's suite needs the built-in connectors, which the engine cannot
        # require (they depend on it): the `connectors` group names them.
        if [ "$pkg" = KB_Core ]; then
            groups+=(--group connectors)
        fi
        uv venv --python "$version" "$env_dir"
        # Every extra the package declares, by name (see the header). Read with the
        # new environment's own Python: every version a pass runs on has tomllib.
        local extras target=. read_extras='import tomllib; print(",".join(sorted('
        read_extras+='tomllib.load(open("pyproject.toml", "rb"))["project"]'
        read_extras+='.get("optional-dependencies", {}))))'
        extras="$("$python" -c "$read_extras")"
        if [ -n "$extras" ]; then
            target=".[$extras]"
        fi
        uv pip install --python "$python" --resolution "$mode" -e "$target" "${groups[@]}"
    fi
    # This list is the record of what the pass tested.
    echo "== compat $version:$mode $pkg"
    uv pip freeze --python "$python"
    "$python" ../scripts/ci/prepare_test_dbs.py
    "$python" -m pytest -q -p no:cacheprovider -m "not install"
}

results=()
failed=0
for pass in $passes; do
    version="${pass%%:*}"
    mode="${pass#*:}"
    for pkg in "${packages[@]}"; do
        # The status is taken from a plain subshell, never from `if ! ( ... )` or
        # `( ... ) || ...`: bash ignores `set -e` inside a subshell used as a
        # condition, and a unit whose install failed would go on to report ok.
        set +e
        (
            set -euo pipefail
            unit "$version" "$mode" "$pkg"
        )
        status=$?
        set -e
        rm -rf "$env_dir"
        if [ "$status" -eq 0 ]; then
            results+=("$pass $pkg ok")
        else
            results+=("$pass $pkg FAILED")
            failed=1
        fi
    done
done

for line in "${results[@]}"; do
    echo "compat-summary: $line"
    if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
        echo "compat-summary: $line" >> "$GITHUB_STEP_SUMMARY"
    fi
done
exit "$failed"
