"""`python -m kb_core.config check|show`. The commands themselves are in `cli`."""
from kb_core.config.cli import main

# Guarded although this module has no other use: something that imports every module of
# the package to look at it must not be made to exit.
if __name__ == "__main__":
    raise SystemExit(main())
