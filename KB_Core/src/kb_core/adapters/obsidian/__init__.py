"""Where the Markdown-folder connector used to live. It is `kb_connectors.obsidian` now.

Importing this package, or any module that was under it, fails with a message naming the
new home.
"""
# No re-export here, unlike the contract's old paths beside this one: the connectors
# package depends on the engine, so the engine never imports it. This file exists so the
# old path says where the code went. Were the directory simply removed, bytecode left
# behind in an existing checkout would still import as an empty package and fail one
# level further down, with an error that names nothing.
raise ImportError(
    "kb_core.adapters.obsidian moved to kb_connectors.obsidian "
    "(distribution ego-os-connectors); import it from there")
