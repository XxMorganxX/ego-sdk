"""A shipped command reports its spans to whatever the process it runs in set up.

The engine never sets a tracer provider or an exporter. A host that wants the spans of a
command sets the providers up in that process itself; here a `sitecustomize` module of
the test's own does, as a host's own start-up code would, with an exporter written in
this test that appends each finished span's name to a file. `kb sync` then leaves
`kb.ingest.sync` in that file when its config says `[telemetry] enabled = true`, and
nothing when the config has no `[telemetry]` table.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from tests.hosts import write_config
from tests.processes import clean_env

KB = Path(sys.executable).parent / "kb"

_SITECUSTOMIZE = '''\
"""The host's own start-up: an SDK tracer provider, set as the global one, whose
exporter appends the name of every finished span to the file SPANS_FILE names."""
import os

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult


class _NamesToFile(SpanExporter):
    def export(self, spans):
        with open(os.environ["SPANS_FILE"], "a", encoding="utf-8") as out:
            for span in spans:
                out.write(span.name + "\\n")
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass


_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(_NamesToFile()))
trace.set_tracer_provider(_provider)
'''


def _sync(tmp_path: Path, database: str, telemetry: str | None) -> tuple[subprocess.CompletedProcess, str]:
    """Run `kb sync tickets` in a host directory whose kb.toml ends with `telemetry`, in a
    process whose start-up installs the recording provider. Returns the process and what
    the exporter wrote."""
    host, startup = tmp_path / "host", tmp_path / "startup"
    config = write_config(host)
    if telemetry is not None:
        with config.open("a", encoding="utf-8") as out:
            out.write(telemetry)
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(_SITECUSTOMIZE, encoding="utf-8")
    spans = tmp_path / "spans.txt"
    spans.write_text("", encoding="utf-8")
    done = subprocess.run(
        [str(KB), "sync", "tickets"], cwd=host, capture_output=True, text=True, timeout=120,
        env=clean_env(tmp_path / "home", PYTHONPATH=f"{startup}:{host}",
                      HOST_DATABASE_URL=database, SPANS_FILE=str(spans)))
    return done, spans.read_text(encoding="utf-8")


def test_kb_sync_reports_to_the_provider_its_process_set_up(tmp_path, database):
    done, spans = _sync(tmp_path, database, "\n[telemetry]\nenabled = true\n")
    assert done.returncode == 0, done.stderr
    assert done.stdout == "[tickets] upserted=2 deleted=0 errors=0\n"
    assert spans.splitlines() == ["kb.ingest.sync"]


def test_kb_sync_reports_nothing_when_the_config_does_not_switch_it_on(tmp_path, database):
    done, spans = _sync(tmp_path, database, None)
    assert done.returncode == 0, done.stderr
    assert done.stdout == "[tickets] upserted=2 deleted=0 errors=0\n"
    assert spans == ""
    # The same with the table written and the switch off.
    done, spans = _sync(tmp_path / "off", database, "\n[telemetry]\nenabled = false\n")
    assert done.returncode == 0, done.stderr
    assert spans == ""


def test_every_command_that_opens_an_engine_refuses_the_missing_extra_in_one_line(
        tmp_path, monkeypatch, capsys):
    """`kb migrate` and `kb usage` end as `kb sync` does for telemetry switched on where
    the OpenTelemetry API cannot be imported: one `kb <command>: ...` line, status 1, and no
    usage text. Every other refusal of a config stays a usage error with status 2."""
    from kb_core import extras

    from ego_os import cli

    host = tmp_path / "host"
    config = write_config(host)
    with config.open("a", encoding="utf-8") as out:
        out.write("\n[telemetry]\nenabled = true\n")
    monkeypatch.setenv("HOST_DATABASE_URL", "postgresql://kb:example@db.example.com:5432/kb")
    monkeypatch.setattr(extras, "find_spec", lambda name: None)
    for command in (["migrate"], ["migrate", "--list"], ["usage"]):
        assert cli.main([*command, "--config", str(config)]) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        [line] = captured.err.splitlines()
        assert line.startswith(f"kb {command[0]}: telemetry.enabled: ")
        assert "Traceback" not in line
