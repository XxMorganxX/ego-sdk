"""Whether this suite runs in a tree kb-publish mirrors.

The suite runs in two trees. One is the repository the publishing command mirrors
from, which holds `publish.manifest.toml` at its root. The other is a tree of the
engine packages alone, without the mirror's manifest or its full list of CI jobs.

A few tests belong to the first tree only: those that read the manifest kb-publish
mirrors by, and those that hold the CI to kb-publish's own list of jobs. They are
marked `mirrored_only` (or ask `MIRRORED` themselves when only part of a test is
about the mirror), so in the mirrored tree every one of them still runs, and in the
other they are reported as skipped with `REASON`. Every other test runs in both
trees, including the checks of whatever CI a tree has.
"""
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "publish.manifest.toml"
MIRRORED: bool = MANIFEST.is_file()
REASON = ("no publish.manifest.toml in this tree: the test reads the manifest kb-publish "
          "mirrors by, or holds the CI to kb-publish's own list of jobs")

mirrored_only = pytest.mark.skipif(not MIRRORED, reason=REASON)
