"""Connectors for the ego-OS engine.

- `kb_connectors.obsidian`: `ObsidianAdapter`, a pull source over a folder of Markdown
  notes, with the note parser and the frontmatter id stamper it is built from.
- `kb_connectors.vault`: `VaultDecoder`, a push source for notes a tenant's agent sends
  through the gateway, placed exactly as the adapter would place the same file.
- `kb_connectors.git`: `GitVersionedIdentity`, an identity strategy that carries a file's
  id across renames by replaying git history. It is passed to an adapter in code and is
  not a source of its own.

Each class implements the contract in `kb_core.connectors`. The engine names these
classes by import path (`"kb_connectors.obsidian:ObsidianAdapter"` in a config file) and
never imports this package, so the dependency runs one way: from here to the engine.

No module here may import a database driver. The tenant agent imports the stamp module on
machines that have none, and a connector never opens a connection of its own: it turns a
source into records, and anything it needs from the store it asks of the `KnowledgeBase`
the engine hands to `prepare`.
"""
