"""The one module that imports OpenTelemetry: the backend `kb_core.telemetry` reports to
while telemetry is on. Imported only by `kb_core.telemetry.enable`.

It takes a tracer and a meter from the providers it is given, or from the process's
global ones through the API (which hands out proxies that follow a provider the host sets
later). It never sets a provider and never creates an exporter or a reader: where spans
and metrics go is the host's choice.

A span is started with `record_exception=False` and `set_status_on_exception=False`, and
ended here: an exception adds no event to it (an exception's message and traceback may
hold note text, a path or a database address), only its class name as `error.type` and
the status ERROR with no description.
"""
from __future__ import annotations

from typing import Any

from kb_core import extras, telemetry

# Each module by its full name: where only another distribution under the namespace
# `opentelemetry` is installed, the import fails as ModuleNotFoundError for that module,
# which the guard takes for the missing extra.
try:
    import opentelemetry.context as context
    import opentelemetry.metrics as metrics
    import opentelemetry.trace as trace
    from opentelemetry.trace import Status, StatusCode
except ModuleNotFoundError as error:
    context = metrics = trace = extras.stand_in("telemetry", "telemetry", error)
    Status = StatusCode = context


class _Handle:
    """One started span and the context token that made it current."""

    __slots__ = ("_span", "_token")

    def __init__(self, span: Any, token: Any) -> None:
        self._span = span
        self._token = token

    def set(self, key: str, value: object) -> None:
        self._span.set_attribute(key, value)

    def end(self, exc_type: type[BaseException] | None) -> None:
        try:
            if exc_type is not None:
                self._span.set_attribute(telemetry.ATTR_ERROR_TYPE, exc_type.__name__)
                self._span.set_status(Status(StatusCode.ERROR))
        finally:
            try:
                context.detach(self._token)
            finally:
                self._span.end()


class Backend:
    """The tracer, the meter and one instrument per metric of `telemetry.METRICS`."""

    def __init__(self, *, tracer_provider: Any = None, meter_provider: Any = None) -> None:
        if isinstance(trace, extras.Absent) or isinstance(metrics, extras.Absent):
            # The namespace package is there and the API is not: the same line as a
            # missing extra, never an AttributeError later.
            raise extras.MissingExtra(extras.message(telemetry.EXTRA, telemetry.FEATURE))
        self._tracer = trace.get_tracer(telemetry.INSTRUMENTATION_SCOPE,
                                        tracer_provider=tracer_provider)
        meter = metrics.get_meter(telemetry.INSTRUMENTATION_SCOPE,
                                  meter_provider=meter_provider)
        self._counters: dict[str, Any] = {}
        self._histograms: dict[str, Any] = {}
        for name, (kind, unit, _) in telemetry.METRICS.items():
            if kind == telemetry.COUNTER:
                self._counters[name] = meter.create_counter(name, unit=unit)
            else:
                self._histograms[name] = meter.create_histogram(name, unit=unit)

    def start(self, name: str) -> _Handle:
        span = self._tracer.start_span(name, record_exception=False,
                                       set_status_on_exception=False)
        token = context.attach(trace.set_span_in_context(span))
        return _Handle(span, token)

    def add(self, name: str, value: int, attributes: dict[str, object]) -> None:
        self._counters[name].add(value, attributes)

    def record(self, name: str, value: float, attributes: dict[str, object]) -> None:
        self._histograms[name].record(value, attributes)
