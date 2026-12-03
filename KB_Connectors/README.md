# KB_Connectors

The connectors that ship with ego-OS, as a package of their own: distribution
`ego-os-connectors`, import package `kb_connectors`.

A connector turns a source into records. The contract it implements lives in the engine
(`kb_core.connectors`), and the engine reaches a connector only through the import path
written in its config. So this package depends on the engine, and the engine never
imports this package.

## What is in it

| Import path | Kind | Options |
|---|---|---|
| `kb_connectors.obsidian:ObsidianAdapter` | pull source: a folder of Markdown notes | `vault` (required), `layer` (default `"Obsidian"`), `stamp` (default `true`) |
| `kb_connectors.vault:VaultDecoder` | push source: notes a tenant's agent sends through the gateway | `layer` (default `"Obsidian"`) |
| `kb_connectors.git.identity:GitVersionedIdentity` | identity strategy, not a source | set in code |

- `vault` is the notes folder. It is not checked when the config is read: a missing folder
  fails each sync, so a folder that is mounted later is picked up without a restart.
- `layer` is the top-level label every note is placed under. An empty string places notes
  at the root of the tree.
- `stamp` writes a stable `id:` into the frontmatter of notes that lack one, so a note
  keeps its identity when it is moved or renamed. The id is a pure function of the note's
  path, so a sync tool that reverts the line cannot change it.

`VaultDecoder` places a pushed note exactly as `ObsidianAdapter` would place the same
file, with the same parser, so a pushed folder and a folder read from disk produce the
same records.

## Configuring a source

In `kb.toml`:

```toml
[[source]]
name      = "obsidian"
connector = "kb_connectors.obsidian:ObsidianAdapter"
every     = "tick"
enrich    = true
[source.options]
vault = "/Users/you/Notes"
layer = "Obsidian"
stamp = true
```

The source's name is stored on every node it produces, so renaming a source re-keys its
nodes. An install with no `kb.toml` gets the same connectors from `KB_OBSIDIAN_VAULT` and
`sources.toml`, as before.

## Git-backed identity

`kb_connectors.git` is not a source. `GitVersionedIdentity` replays a repository's history
into a map from path to a stable file id, so a note keeps one identity across every move
and rename git recorded. It is an object, so it is passed in code and cannot be named in a
config file:

```python
from kb_connectors.git.identity import GitVersionedIdentity
from kb_connectors.obsidian import ObsidianAdapter

adapter = ObsidianAdapter("/Users/you/Notes",
                          identity=GitVersionedIdentity("/Users/you/Notes"))
```

## Writing your own

A connector does not have to live here. Any importable class that implements
`kb_core.connectors` can be named in `connector`; see the contract's module docstring for
the rules (pull or push, the `Options` model, naming, and what may use the
`KnowledgeBase`).

## Install / test

```bash
uv sync          # installs ego-os-core (KB_Core) as an editable path dependency
uv run pytest    # no database needed
```

No module in this package imports a database driver, and the tests hold it to that: the
tenant agent imports `kb_connectors.obsidian.stamp` on machines that have none.
