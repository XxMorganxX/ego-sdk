"""The default output of this package's entry points, held to goldens.

What is captured, how it is normalised and how a golden is recorded is in
`output_harness.py`; the scenarios and how each daemon is ended are in
`output_scenarios.py`. Each scenario is run three ways, and each way is a test of its
own, so a scenario that needs the database gets it clean every time.
"""
from pathlib import Path

import pytest

from tests import output_harness as H
from tests.conftest import TEST_DATABASE_URL
from tests.output_scenarios import MODULES, SCENARIOS, SURFACE_SCENARIOS

DRIVER = Path(__file__).with_name("output_scenarios.py")
GOLDENS = Path(__file__).with_name("output_goldens")


def _newest_migration() -> str:
    from kb_core import db

    return max(path.stem for path in Path(db.__file__).with_name("migrations").glob("*.sql"))


@pytest.fixture
def run(request, tmp_path):
    """`run(name, mode)`: one capture of a scenario, normalised. A scenario with
    `database` gets this suite's database, emptied by the `kb` fixture, and its seed."""
    def capture(name: str, mode: str) -> dict:
        scenario = SCENARIOS[name]
        context = H.Context(tmp=tmp_path, port=H.free_port(), dead_port=H.free_port(),
                            dsn=TEST_DATABASE_URL if scenario.database else None)
        if scenario.database:
            kb = request.getfixturevalue("kb")
            if scenario.seed is not None:
                scenario.seed(context, kb)
        got = H.capture(DRIVER, name, H.environment(scenario, context), tmp_path, mode)
        newest = _newest_migration()
        return {key: value if key == "exit" else H.normalise(value, scenario, context, newest)
                for key, value in got.items()}
    return capture


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_each_stream_is_what_it_was(name, run):
    """stdout and stderr on a pipe each, and the exit status."""
    H.compare(GOLDENS, name, SCENARIOS[name], run(name, "pipes"))


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_the_two_streams_come_in_the_order_they_did(name, run):
    """Both streams on one pipe, unbuffered: the order in which the lines were written."""
    H.compare(GOLDENS, name, SCENARIOS[name], run(name, "merged"))


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_a_shared_log_file_holds_the_same_lines(name, run):
    """Both streams sent to one file, as a service manager that gives a daemon one log
    file does, with Python's own buffering: the same lines as the unbuffered run. Their
    order may differ (a buffered stdout lands late); none may change or be lost."""
    if H.recording():
        pytest.skip("recording: this capture is compared with the golden, never written")
    scenario = SCENARIOS[name]
    got = run(name, "file")
    exact = not scenario.argparse or H.recorded_with(GOLDENS) == H.this_python()
    golden = (GOLDENS / f"{name}.merged").read_text()
    assert got["exit"] == int((GOLDENS / f"{name}.exit").read_text())
    if exact:
        assert sorted(got["merged"].splitlines()) == sorted(golden.splitlines())
    else:
        assert bool(got["merged"]) == bool(golden)


def test_every_scenario_has_its_goldens_and_every_golden_its_scenario():
    assert H.golden_files(GOLDENS) == H.expected_files(SCENARIOS)


def test_the_goldens_that_follow_the_public_surface_are_scenarios():
    assert set(SURFACE_SCENARIOS) <= set(SCENARIOS)


@pytest.mark.parametrize("module", MODULES)
def test_a_module_kb_serve_starts_is_pinned_both_ways(module):
    """`kb serve` runs these with `python -m`, where the module is `__main__`; a console
    script imports them under their own name. Each has a scenario of both kinds."""
    starts = {scenario.starts for scenario in SCENARIOS.values() if scenario.module == module}
    assert starts >= {"module", "main"}, f"{module} is started only as {sorted(starts)}"
