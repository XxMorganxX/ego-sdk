#!/usr/bin/env bash
# CI job `typecheck`: the type information a host gets from the built wheels.
# Shared by ci.yml, publish-candidate's export-ci and kb-publish's verify (one
# definition, no drift). Run from anywhere; it works on the repo root it lives in.
#
# It builds the five wheels with KB_SDK/scripts/build_wheels.py, installs them
# into a new environment with the two extras of ego-os the commands need (the
# README's full install: the wheel of ego-os named with `[graph,server]`, and the
# four sibling files; third-party packages at the versions KB_SDK/uv.lock records
# for every extra; `telemetry` is left out, as no command needs it),
# and runs `mypy --strict` against that environment on the three files
# of KB_SDK/examples/typed_host: host.py, the example host, first_sync.py,
# the example the guides show first, and memories_worker.py, the README's
# example of the memory API. The source tree is never on mypy's path:
# what is checked is what an installed host sees.
#
# A check that cannot fail proves nothing, so two canaries must be REJECTED,
# each with the one error code named for it:
#   - a name `ego_os` does not export must be [attr-defined]: the package's
#     names are known to the checker, and a misspelt one is an error;
#   - returning `Engine.migrate()` as an int must be [return-value]: the
#     engine's own annotations reach the caller. Without the engine package's
#     py.typed marker that value would be untyped and no such error would come.
# A canary that is accepted, or rejected for another reason, fails this script.
#
# Everything is written to a temporary directory of the script's own, removed
# on exit; nothing is left in the tree but KB_SDK's ignored .venv.
set -euo pipefail
cd "$(dirname "$0")/../.."
export UV_PYTHON="${UV_PYTHON:-3.13}"
# The one place mypy's version is written; uvx runs exactly this release.
MYPY_VERSION=2.5.0

root="$(pwd -P)"
host_dir="$root/KB_SDK/examples/typed_host"
config="$host_dir/mypy.ini"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
python="$work/venv/bin/python"

# mypy on one file of the directory it is run in, against the wheel environment.
check() {
    (cd "$1" && uvx --from "mypy==${MYPY_VERSION}" mypy --config-file "$config" \
        --python-executable "$python" --cache-dir "$work/mypy-cache" "$2")
}

# canary <name> <error code>: canary/<name>.py must be rejected, and every
# error mypy reports for it must carry that code.
canary() {
    local name="$1" code="$2" out status=0
    out="$(check "$work/canary" "$name.py" 2>&1)" || status=$?
    if [ "$status" -eq 0 ]; then
        echo "scripts/ci/typecheck.sh: FAILED — the canary $name was accepted; mypy" \
             "must reject it with [$code]" >&2
        exit 1
    fi
    if ! grep -qF "[$code]" <<<"$out" || grep -F "error:" <<<"$out" | grep -qvF "[$code]"; then
        echo "scripts/ci/typecheck.sh: FAILED — the canary $name was rejected, but not" \
             "with [$code] alone:" >&2
        printf '%s\n' "$out" >&2
        exit 1
    fi
    echo "typecheck: the canary $name is rejected with [$code], as it must be"
}

echo "typecheck: building the five wheels"
uv sync --locked --project KB_SDK
# The build prints each wheel's path and then, last, the one version of the five.
version="$(uv run --locked --project KB_SDK python KB_SDK/scripts/build_wheels.py \
    --out-dir "$work/wheels" | tail -n 1)"
if [ -z "$version" ]; then
    echo "scripts/ci/typecheck.sh: FAILED — the wheel build printed no version" >&2
    exit 1
fi

echo "typecheck: installing the wheels into a new environment"
uv export --locked --project KB_SDK --no-dev --all-extras --no-hashes --no-emit-local \
    --quiet --output-file "$work/constraints.txt"
uv venv --quiet "$work/venv"
# The extras are written after the file name of ego-os's wheel, in quotes: unquoted,
# the shell would read the brackets as a pattern. `ego_os_*.whl` is the four siblings.
uv pip install --quiet --python "$python" --constraint "$work/constraints.txt" \
    "$work/wheels/ego_os-${version}-py3-none-any.whl[graph,server]" \
    "$work"/wheels/ego_os_*.whl

echo "typecheck: mypy ${MYPY_VERSION} --strict on KB_SDK/examples/typed_host/host.py"
check "$host_dir" host.py
echo "typecheck: mypy ${MYPY_VERSION} --strict on KB_SDK/examples/typed_host/first_sync.py"
check "$host_dir" first_sync.py
echo "typecheck: mypy ${MYPY_VERSION} --strict on KB_SDK/examples/typed_host/memories_worker.py"
check "$host_dir" memories_worker.py

mkdir "$work/canary"
cat > "$work/canary/unknown_name.py" <<'EOF'
from ego_os import NotAName
EOF
cat > "$work/canary/wrong_return.py" <<'EOF'
from ego_os import Engine


def applied(engine: Engine) -> int:
    return engine.migrate()
EOF
canary unknown_name attr-defined
canary wrong_return return-value

echo "typecheck: ok"
