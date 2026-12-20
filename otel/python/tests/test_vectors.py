"""Runs `otel/vectors.json`: observer events in, spans and measurements out."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from descoped_llm_client import (
    AttemptEndEvent,
    CallEndEvent,
    CallOutcome,
    Operation,
    ProviderKind,
    RetrySource,
    RetryWait,
    TokenUsage,
)
from opentelemetry.metrics import Counter, Histogram, Meter, MeterProvider, NoOpMeter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from descoped_llm_client_otel import OpenTelemetryObserver

VECTORS = json.loads((Path(__file__).parents[2] / "vectors.json").read_text())


class _Instrument(Counter, Histogram):
    def __init__(self, log: list[dict[str, Any]], kind: str, name: str, unit: str) -> None:
        self._log, self._kind, self._name, self._unit = log, kind, name, unit

    def record(self, amount: Any, attributes: Any = None, context: Any = None) -> None:
        self._log.append(
            {
                "name": self._name,
                "instrument": self._kind,
                "unit": self._unit,
                "value": amount,
                "attributes": dict(attributes),
            }
        )

    add = record


class _Meter(NoOpMeter):
    def __init__(self, log: list[dict[str, Any]]) -> None:
        super().__init__("test")
        self._log = log

    def create_counter(self, name: str, unit: str = "", *_: Any, **__: Any) -> Any:
        return _Instrument(self._log, "counter", name, unit)

    def create_histogram(self, name: str, unit: str = "", *_: Any, **__: Any) -> Any:
        return _Instrument(self._log, "histogram", name, unit)


class _MeterProvider(MeterProvider):
    """Keeps every single measurement, in order, where the SDK would add them up."""

    def __init__(self) -> None:
        self.log: list[dict[str, Any]] = []

    def get_meter(self, *_: Any, **__: Any) -> Meter:
        return _Meter(self.log)


def _attempt_end(e: dict[str, Any]) -> AttemptEndEvent:
    retry = e.get("retry")
    return AttemptEndEvent(
        call_id=e["call_id"],
        operation=Operation(e["operation"]),
        provider=e["provider"],
        provider_kind=ProviderKind(e["provider_kind"]),
        model=e.get("model"),
        attempt=e["attempt"],
        http_status=e.get("http_status"),
        duration_ms=e["duration_ms"],
        safe_headers=e["safe_headers"],
        retry=None if retry is None else RetryWait(retry["delay_ms"], RetrySource(retry["source"])),
        queued_ms=e.get("queued_ms"),
    )


def _call_end(e: dict[str, Any]) -> CallEndEvent:
    usage = e.get("usage")
    return CallEndEvent(
        call_id=e["call_id"],
        operation=Operation(e["operation"]),
        provider=e["provider"],
        provider_kind=ProviderKind(e["provider_kind"]),
        model=e.get("model"),
        outcome=CallOutcome(e["outcome"]),
        duration_ms=e["duration_ms"],
        attempts=e["attempts"],
        ttft_ms=e.get("ttft_ms"),
        usage=None if usage is None else TokenUsage(**usage),
        audio_seconds=e.get("audio_seconds"),
        error_kind=e.get("error_kind"),
        timeout_phase=e.get("timeout_phase"),
    )


@pytest.mark.parametrize("case", VECTORS["cases"], ids=lambda c: c["id"])
def test_vector(case: dict[str, Any]) -> None:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    meter_provider = _MeterProvider()
    observer = OpenTelemetryObserver(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        provider_names=case.get("provider_names"),
    )
    for event in case["events"]:
        ((kind, fields),) = event.items()
        if kind == "attempt_end":
            observer.on_attempt_end(_attempt_end(fields))
        else:
            observer.on_call_end(_call_end(fields))

    spans = [
        {
            "name": span.name,
            "kind": span.kind.name.lower(),
            "status": span.status.status_code.name.lower(),
            "duration_seconds": ((span.end_time or 0) - (span.start_time or 0)) / 1e9,
            "attributes": dict(span.attributes or {}),
        }
        for span in exporter.get_finished_spans()
    ]
    assert spans == case["expected"]["spans"]
    assert meter_provider.log == case["expected"]["measurements"]
