"""The end-to-end scenario, run with the `kb` command of the environment the suite runs
in. What the scenario does and asserts is in `tests.end_to_end`."""
import sys

from tests.end_to_end import run_scenario


def test_serve_and_attach_end_to_end(database, tmp_path):
    """A host's directory, `kb serve` in it, a record pulled and a record pushed, and an
    agent attached with `kb mcp --attach` that finds both by search."""
    run_scenario([sys.executable, "-m", "ego_os"], database=database, work=tmp_path)
