"""Source adapters. The contract they implement is `kb_core.connectors`.

`base`, `identity` and `webhook` here are deprecated re-exports of that package, kept for
one release so code written against the old paths keeps importing.

`obsidian`, `vault` and `git` cannot be re-exported. Their code moved to the
`kb_connectors` package (distribution `ego-os-connectors`), which depends on this engine,
so the engine never imports it. Importing one of those three raises an `ImportError` that
names the new module.
"""
