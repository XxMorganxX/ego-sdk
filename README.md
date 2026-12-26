# ego-OS

The embeddable knowledge-base engine of ego-OS: storage and migrations, ingestion,
enrichment, retrieval, an MCP server and the `kb` command, installed into your own
application as one package, `ego-os`. It keeps its tables in a Postgres schema of its
own, pulls your sources on a schedule, accepts records you push, and answers an agent
over MCP.

## Install

```bash
uv add "ego-os[graph,server] @ git+https://github.com/XxMorganxX/ego-sdk.git#subdirectory=KB_SDK"
```

`ego-os` is the only name to ask for: uv takes its sibling packages from the same
commit, so they always match, and pip does not follow the paths that tie them together,
so do not install from a git URL with pip. The two extras add concept clustering
(`graph`) and everything that serves HTTP, the MCP server among it (`server`); without
them the install is the headless engine. The details are in
[`KB_SDK/README.md`](KB_SDK/README.md).

## Quickstart

To search a folder of your own Markdown notes from Claude Code, follow the one-page
[personal quickstart](docs/setup/personal-quickstart.md).

To put the engine inside an application, write a `kb.toml` (a database, a schema and a
source of notes), then:

```sh
kb config check      # validate kb.toml and its connectors; connects to nothing
kb serve             # migrate, then run the engine's services in the foreground
kb mcp --attach      # for an agent that starts a subprocess: relay to the running server
```

The [SDK quickstart](docs/setup/sdk-quickstart.md) walks through each step with an
invented host application.

## Packages

- [`KB_Core`](KB_Core/README.md): Hierarchical knowledge-base engine: storage, ingestion, enrichment, migrations, and the dashboard API
- [`KB_Connectors`](KB_Connectors/README.md): Connectors for the ego-OS engine: a Markdown notes folder, pushed vault notes, and git-backed file identity
- [`KB_Retrieval`](KB_Retrieval/README.md): Retrieval strategies behind one contract, over the ego-OS engine (kb_core)
- [`KB_MCP`](KB_MCP/README.md): Thin MCP transport exposing agent-driven CRUD over the ego-OS engine (kb_core)
- [`KB_Agent`](KB_Agent/README.md): ego-OS tenant agent: pushes your vault and runs your enrichment on your own Claude login
- [`KB_SDK`](KB_SDK/README.md): ego-OS: the embeddable knowledge-base engine, its prebooted server and the kb command
- [`KB_Inference`](KB_Inference/README.md): A FastAPI HTTP server that runs your locally downloaded **Gemma** model (served by **Ollama**) through a **LangChain** conversation manager.

## Documentation

- [All docs](docs/README.md)
- [Operations](docs/operations.md)
- [Changelog](CHANGELOG.md)
- [Security policy](SECURITY.md)

## Running the tests

The suites need a Postgres 16 server with the `vector`, `ltree` and `pg_trgm`
extensions available, and a role that may create databases. Point the scripts at a
disposable database (the suites empty it):

```sh
export KB_TEST_DATABASE_URL=postgresql://kb:kb@localhost:5432/kb_mcp_test
```

Each CI job runs one script, and running it here runs the same check:

```sh
scripts/ci/lint.sh
scripts/ci/python.sh
scripts/ci/python-compat.sh
scripts/ci/typecheck.sh
scripts/ci/kb-inference.sh
scripts/ci/evals-tests.sh
scripts/ci/gitleaks.sh
```

To run one package on its own, use `uv run --locked pytest` in its directory. In
KB_SDK, add `-m "not install"` to leave out the slow tests that build wheels and
virtual environments.

## License

ego-OS is licensed under the [Apache License 2.0](LICENSE); see also [NOTICE](NOTICE).

ego-OS's own code is Apache-2.0, but some Python dependencies it installs use copyleft
licenses (as declared in each package's own metadata). Which ones depends on the extras
an install names (see "Installing" in [`KB_SDK/README.md`](KB_SDK/README.md#installing)):

- **Without extras** an install holds no GPL-licensed package. Its copyleft dependencies
  are the weak-copyleft ones below: psycopg (LGPL) and `certifi` (MPL-2.0).
- **`graph`** adds two GPL-licensed packages, igraph and leidenalg, which cluster
  memories into concepts. A host that cannot accept the GPL leaves this extra out, and
  goes without concept and lobe clustering (`kb-consolidate`, `kb-mcp-consolidated`,
  the `consolidate` service of `kb serve`).
- **`server`** adds only permissively licensed packages (MIT, BSD-3-Clause or
  Apache-2.0): FastAPI, Starlette, uvicorn and what its `standard` extra brings, and the
  MCP server with the `mcp` library.

A test reads the license every installed package declares and fails when an install
without extras holds a GPL-licensed one, or when this table no longer names a copyleft
package an install holds.

| Package | License | Installed by | Used for |
|---|---|---|---|
| `leidenalg` | GPL-3.0-or-later | `ego-os[graph]` | concept clustering (Leiden communities) |
| `igraph` (python-igraph) | GPL (the wheel's metadata says only "GPL" and ships the GPL v2 text) | `ego-os[graph]` | graph structure for concept clustering |
| `psycopg`, `psycopg-binary`, `psycopg-pool` | LGPL-3.0-only | every install | Postgres driver and pool |

`certifi` (MPL-2.0) and `orjson` (partly MPL-2.0) arrive transitively. Nothing is
vendored: all of it installs from PyPI. If you redistribute ego-OS in a bundled form (an
app, a container image), check how those licenses apply.
