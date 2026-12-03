#!/usr/bin/env bash
# CI job `lint`. .github/workflows/ci.yml runs this script, so it is the one
# definition of the check; run it here and you run what CI runs. Run from
# anywhere; it works on the repository root it lives in.
set -euo pipefail
cd "$(dirname "$0")/../.."

# Config in the repo-root ruff.toml.
uvx ruff check KB_Core KB_Connectors KB_Retrieval KB_MCP KB_Agent KB_SDK KB_Inference evals scripts
