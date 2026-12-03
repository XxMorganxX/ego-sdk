"""`python -m ego_os`: the `kb` command, for an environment whose scripts directory is
not on the search path."""
import os
import sys

# `python -m` puts the working directory first on the import path, and the `kb` script
# has no such entry. `kb serve` starts each child with `-P`, which leaves it off, and its
# start-up checks import every connector the config names: with the entry kept here, a
# connector that only the working directory holds would pass those checks and then stop
# every child at its first import, for ever. So the entry is removed before anything is
# imported, and this command imports what `kb` and the children import. A `PYTHONPATH`
# entry naming the working directory comes after this first one, so it is kept. Under
# `-P` (or `PYTHONSAFEPATH`) the entry was never added and nothing is removed.
if not sys.flags.safe_path and sys.path and sys.path[0] in ("", os.getcwd()):
    del sys.path[0]

from ego_os.cli import main  # noqa: E402  (the import path is settled first, above)

if __name__ == "__main__":
    raise SystemExit(main())
