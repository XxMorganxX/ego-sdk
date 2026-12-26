# ego-OS documentation

Start with the [README](../README.md): what ego-OS is, the 5-minute demo and the
Quickstart.

## Setting up and running

- [Agent-driven setup guide](setup/README.md): written for an AI agent (Claude Code
  `/setup-kb`, or any coding agent) to install ego-OS for you, with checks after each step
- Source recipes: [repository docs](setup/recipes/repo-docs.md) ·
  [email](setup/recipes/email.md) · [webhook push](setup/recipes/webhook.md)
- [Personal skill registry](setup/recipes/skill-registry.md): agent skills stored in the
  KB and served over kb-mcp, and the client setup that makes agents use them
- [The engine in a schema of its own](setup/recipes/shared-database.md): sharing a
  database with another application, the role and schema to create, and what each
  start-up refusal means
- [A remote embedder](setup/recipes/remote-embedder.md): embedding with an
  OpenAI-compatible endpoint instead of the local server, what is sent to it, and why the
  choice is made once per database
- [Prompt preferences](setup/recipes/preferences.md): the typed `[preferences]` section of
  `kb.toml`, what each setting changes and where it is rendered, what is not
  configurable, each refusal, and when a change reaches notes already processed
- [Routing the engine's log](setup/recipes/logging.md): the loggers a host application
  gives a handler and a level, what the installed commands write by default, and what
  `KB_LOG_FORMAT` and `KB_LOG_LEVEL` change
- [Search your notes from Claude Code](setup/personal-quickstart.md): one page for a person
  with a folder of Markdown notes, from installing the `ego-os` package to a first question
- [Embedding the engine in your own application](setup/sdk-quickstart.md): install the
  `ego-os` package from a git URL, write a `kb.toml` and a connector, run `kb serve`,
  and attach an agent with `kb mcp --attach`, with no checkout
- [Operations](operations.md): services and ports, `kb-run`, `kb serve`, running at boot, a second
  isolated instance, running without models, retrying failed enrichment, your own
  sources, health checks, backups, tests and CI
- [Exposing ego-OS beyond localhost](exposure.md): the authenticated MCP listener and a
  login-protected dashboard
- [Postgres in Docker](../KB_Core/docs/docker.md)
- [Per-install policy](../KB_Core/docs/policy-setup.md): decay, project dormancy,
  taxonomy, prompt overlays

## How it works

- [Design principles](../KB_Core/docs/PRINCIPLES.md)
- [Ingestion architecture](../KB_Core/docs/ingestion-architecture.md) and the
  [pipeline as built](../KB_Core/docs/ingestion-pipeline-visualization.md)
- [LLM call map](llm-inference-map.md): every place the engine calls a model, with its
  input and prompt source

## Packages

- [KB_Core](../KB_Core/README.md): the engine, its CLIs and migrations
- [KB_MCP](../KB_MCP/README.md): the MCP server and its tools
- [KB_Retrieval](../KB_Retrieval/README.md): retrieval strategies
- [KB_Inference](../KB_Inference/README.md): the local model server
- [KB_Core dashboard API](../KB_Core/dashboard/README.md)
- [KB_Agent](../KB_Agent/README.md): the agent for hosted setups
- [KB_SDK](../KB_SDK/README.md): the `ego-os` package and the `kb` command, for a host
  application that installs the engine

## Evaluation

- [Retrieval evals](../evals/retrieval/README.md) ·
  [MCP-surface evals](../evals/mcp_surface/README.md) ·
  [Extraction evals](../evals/extraction/README.md)
- [Demo vault](../examples/demo-vault/): invented notes for trying ego-OS without your own
  data

## Contributing

[CONTRIBUTING](../CONTRIBUTING.md) · [Code of conduct](../CODE_OF_CONDUCT.md) ·
[Security policy](../SECURITY.md) · [Changelog](../CHANGELOG.md)
