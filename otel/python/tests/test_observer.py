"""The observer on a real provider with the OpenTelemetry SDK: what the events alone do not show."""

from __future__ import annotations

import asyncio
from typing import Any

from descoped_llm_client import (
    ClientOptions,
    DecisionRequest,
    LlmRequest,
    Message,
    TextState,
    YesNoQuestion,
    collect_stream,
    openai_compatible,
    system_one,
)
from opentelemetry import trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from descoped_llm_client_otel import OpenTelemetryObserver

_RATE_LIMITED = (
    b"HTTP/1.1 429 Too Many Requests\r\nretry-after-ms: 20\r\ncontent-length: 0\r\n"
    b"connection: close\r\n\r\n"
)
_STREAMED = (
    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n"
    b'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}],'
    b'"usage":{"prompt_tokens":7,"completion_tokens":3}}\n\n'
    b"data: [DONE]\n\n"
)


async def _stream_after_a_429(observer: OpenTelemetryObserver) -> str:
    answers = [_RATE_LIMITED, _STREAMED]

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
        await reader.readexactly(int(head.split("content-length:")[1].split("\r\n")[0]))
        writer.write(answers.pop(0))
        await writer.drain()
        writer.close()

    request = LlmRequest(model="m", messages=[Message.user("a secret prompt")], max_tokens=16)
    async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
        base_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        async with openai_compatible(
            base_url, options=ClientOptions(observer=observer)
        ) as provider:
            chat = provider.chat()
            assert chat is not None
            reply = await collect_stream(await chat.dispatch_stream(request), lambda _: None)
    return reply.text


async def test_the_span_is_a_child_of_the_callers_and_covers_the_retry() -> None:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[reader])
    observer = OpenTelemetryObserver(tracer_provider=tracer_provider, meter_provider=meter_provider)

    with tracer_provider.get_tracer("app").start_as_current_span("handle request") as parent:
        assert await _stream_after_a_429(observer) == "hi"

    call, outer = exporter.get_finished_spans()
    assert call.parent is not None
    assert call.parent.span_id == parent.get_span_context().span_id
    assert call.start_time is not None
    assert call.end_time is not None
    assert outer.start_time is not None
    assert outer.end_time is not None
    # Event times are whole milliseconds, so the start can be off by one.
    assert outer.start_time - 1_000_000 <= call.start_time
    assert call.end_time <= outer.end_time
    assert call.end_time - call.start_time >= 20_000_000
    assert call.instrumentation_scope is not None
    assert call.instrumentation_scope.name == "descoped-llm-client-otel"
    assert "secret" not in call.to_json()

    points: dict[str, Any] = {}
    data = reader.get_metrics_data()
    assert data is not None
    for resource in data.resource_metrics:
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                points[metric.name] = list(metric.data.data_points)
    attempts = points["io.descoped.llm_client.attempt.duration"]
    assert [p.attributes["http.response.status_code"] for p in attempts] == [429, 200]
    assert attempts[0].explicit_bounds[-1] == 600
    assert points["gen_ai.client.inference.duration"][0].explicit_bounds[-1] == 60
    assert points["gen_ai.client.inference.usage.input_tokens"][0].value == 7


async def test_without_an_sdk_the_call_is_untouched() -> None:
    assert isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider)
    assert await _stream_after_a_429(OpenTelemetryObserver()) == "hi"


_DECIDED = (
    b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nconnection: close\r\n\r\n"
    b'{"model":"laya","answers":{"refund":{"type":"noul","noul":0.75}},'
    b'"usage":{"input_tokens":12,"output_tokens":1}}'
)


async def test_a_decision_is_its_own_operation() -> None:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[reader])
    observer = OpenTelemetryObserver(tracer_provider=tracer_provider, meter_provider=meter_provider)

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
        await reader.readexactly(int(head.split("content-length:")[1].split("\r\n")[0]))
        writer.write(_DECIDED)
        await writer.drain()
        writer.close()

    request = DecisionRequest(
        model="laya",
        state=TextState("a secret state"),
        questions=[YesNoQuestion(id="refund", instructions="Refund?")],
    )
    async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
        base_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        async with system_one(base_url=base_url, options=ClientOptions(observer=observer)) as p:
            decider = p.decider()
            assert decider is not None
            await decider.decide(request)

    (call,) = exporter.get_finished_spans()
    assert call.name == "decision laya"
    assert call.attributes is not None
    assert call.attributes["gen_ai.operation.name"] == "decision"
    assert call.attributes["gen_ai.provider.name"] == "system_one"
    assert call.attributes["gen_ai.usage.input_tokens"] == 12
    assert "secret" not in call.to_json()
    data = reader.get_metrics_data()
    assert data is not None
    names = {
        metric.name
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    assert "gen_ai.client.inference.duration" in names
