"""Turns observer events into OpenTelemetry spans and measurements. The names and rules are in
`otel/README.md`."""

from __future__ import annotations

import time
from collections.abc import Mapping
from importlib.metadata import version
from typing import Final, assert_never

from descoped_llm_client import (
    AttemptEndEvent,
    CallEndEvent,
    CallOutcome,
    Operation,
    ProviderKind,
    TokenUsage,
)
from opentelemetry.metrics import MeterProvider, get_meter
from opentelemetry.trace import SpanKind, Status, StatusCode, TracerProvider, get_tracer
from opentelemetry.util.types import AttributeValue

_PACKAGE: Final = "descoped-llm-client-otel"
_SCHEMA_URL: Final = "https://opentelemetry.io/schemas/semconv-genai-dev/0.1.0-dev"
_OWN: Final = "io.descoped.llm_client."
_TOKEN_UNIT: Final = "{token}"
# The conventions' attribute of the error kind on a failed call.
_ERROR_TYPE: Final = "error.type"
# The buckets of the GenAI conventions stop at a minute; ours go on to the client's ten.
_GEN_AI_BUCKETS: Final = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)
_OWN_BUCKETS: Final = (*_GEN_AI_BUCKETS, 120.0, 300.0, 600.0)
# The buckets the conventions give the two metrics of embeddings.
# fmt: off
_EMBEDDINGS_BUCKETS: Final = (
    0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92,
)
_TOKEN_BUCKETS: Final = (
    1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864,
)
# fmt: on

_Attributes = dict[str, AttributeValue]


class OpenTelemetryObserver:
    """An observer that reports every call as a span and as metrics.

    One instance serves any number of providers and concurrent calls. Without `tracer_provider` or
    `meter_provider` it uses the application's global ones. `provider_names` gives the
    `gen_ai.provider.name` of a profile by its `id`, for an endpoint the kind alone does not name,
    such as `{"laptop": "ollama"}`.
    """

    def __init__(
        self,
        *,
        tracer_provider: TracerProvider | None = None,
        meter_provider: MeterProvider | None = None,
        provider_names: Mapping[str, str] | None = None,
    ) -> None:
        self._provider_names = dict(provider_names or {})
        package_version = version(_PACKAGE)
        self._tracer = get_tracer(_PACKAGE, package_version, tracer_provider, _SCHEMA_URL)
        meter = get_meter(_PACKAGE, package_version, meter_provider, _SCHEMA_URL)
        self._duration = meter.create_histogram(
            "gen_ai.client.inference.duration",
            unit="s",
            description="Duration of a call, retries and the whole stream included.",
            explicit_bucket_boundaries_advisory=_GEN_AI_BUCKETS,
        )
        self._first_chunk = meter.create_histogram(
            "gen_ai.client.inference.time_to_first_chunk",
            unit="s",
            description="Time from the start of a streaming call to its first output.",
            explicit_bucket_boundaries_advisory=_GEN_AI_BUCKETS,
        )
        self._input_tokens = meter.create_counter(
            "gen_ai.client.inference.usage.input_tokens",
            unit=_TOKEN_UNIT,
            description="Input tokens used, cached tokens included.",
        )
        self._output_tokens = meter.create_counter(
            "gen_ai.client.inference.usage.output_tokens",
            unit=_TOKEN_UNIT,
            description="Output tokens used, reasoning tokens included.",
        )
        self._cached_tokens = meter.create_counter(
            "gen_ai.client.inference.usage.cache_read.input_tokens",
            unit=_TOKEN_UNIT,
            description="Input tokens served from the provider's cache.",
        )
        self._cache_write_tokens = meter.create_counter(
            "gen_ai.client.inference.usage.cache_write.input_tokens",
            unit=_TOKEN_UNIT,
            description="Input tokens written to the provider's cache.",
        )
        self._web_searches = meter.create_counter(
            _OWN + "web_searches",
            unit="{search}",
            description="Web searches the provider ran.",
        )
        self._audio = meter.create_counter(
            _OWN + "transcription.audio",
            unit="s",
            description="Length of the recordings transcribed.",
        )
        self._embeddings_duration = meter.create_histogram(
            "gen_ai.client.embeddings.duration",
            unit="s",
            description="Duration of an embeddings call, retries included.",
            explicit_bucket_boundaries_advisory=_EMBEDDINGS_BUCKETS,
        )
        self._embeddings_tokens = meter.create_histogram(
            "gen_ai.client.embeddings.operation.input_tokens",
            unit=_TOKEN_UNIT,
            description="Input tokens of an embeddings call.",
            explicit_bucket_boundaries_advisory=_TOKEN_BUCKETS,
        )
        self._attempt_duration = meter.create_histogram(
            _OWN + "attempt.duration",
            unit="s",
            description="Duration of one HTTP attempt, until the response head or the failure.",
            explicit_bucket_boundaries_advisory=_OWN_BUCKETS,
        )
        self._retry_delay = meter.create_histogram(
            _OWN + "retry.delay",
            unit="s",
            description="Wait before the next attempt, when an attempt is retried.",
            explicit_bucket_boundaries_advisory=_OWN_BUCKETS,
        )
        self._limiter_wait = meter.create_histogram(
            _OWN + "limiter.wait",
            unit="s",
            description="Time an attempt waited for the limiter.",
            explicit_bucket_boundaries_advisory=_OWN_BUCKETS,
        )

    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        attributes = self._common(event)
        answered = dict(attributes)
        if event.http_status is not None:
            answered["http.response.status_code"] = event.http_status
        self._attempt_duration.record(event.duration_ms / 1000, answered)
        if event.retry is not None:
            self._retry_delay.record(
                event.retry.delay_ms / 1000,
                {**attributes, _OWN + "retry.source": event.retry.source.value},
            )
        if event.queued_ms is not None:
            self._limiter_wait.record(event.queued_ms / 1000, attributes)

    def on_call_end(self, event: CallEndEvent) -> None:
        end = time.time_ns()
        attributes = self._common(event)
        self._span(event, attributes, end)
        operation = event.operation
        match operation:
            case (
                Operation.DISPATCH
                | Operation.DISPATCH_STREAM
                | Operation.TRANSCRIBE
                | Operation.GENERATE_IMAGE
                | Operation.GENERATE_SPEECH
                | Operation.GENERATE_SPEECH_STREAM
                | Operation.DECIDE
            ):
                self._measure(event, attributes)
            case Operation.EMBED:
                self._measure_embeddings(event, attributes)
            case Operation.LIST_MODELS:
                # The conventions have no metric of listing the models: its span is all it gives.
                pass
            case _ as unreachable:
                assert_never(unreachable)

    def _common(self, event: AttemptEndEvent | CallEndEvent) -> _Attributes:
        attributes: _Attributes = {
            "gen_ai.operation.name": _operation_name(event.operation, event.provider_kind),
            "gen_ai.provider.name": self._provider_names.get(event.provider)
            or _provider_name(event.provider, event.provider_kind),
            _OWN + "profile": event.provider,
        }
        if event.model is not None:
            attributes["gen_ai.request.model"] = event.model
        return attributes

    def _span(self, event: CallEndEvent, common: _Attributes, end: int) -> None:
        attributes = {
            **common,
            _OWN + "outcome": event.outcome.value,
            _OWN + "attempts": event.attempts,
        }
        if event.operation is Operation.DISPATCH_STREAM:
            attributes["gen_ai.request.stream"] = True
        if event.ttft_ms is not None:
            attributes["gen_ai.response.time_to_first_chunk"] = event.ttft_ms / 1000
        if event.usage is not None:
            attributes |= _usage_attributes(event.usage)
        if event.audio_seconds is not None:
            attributes[_OWN + "audio_seconds"] = event.audio_seconds
        if event.error_kind is not None:
            attributes[_ERROR_TYPE] = event.error_kind
        if event.timeout_phase is not None:
            attributes[_OWN + "timeout_phase"] = event.timeout_phase
        operation = str(common["gen_ai.operation.name"])
        span = self._tracer.start_span(
            operation if event.model is None else f"{operation} {event.model}",
            kind=SpanKind.CLIENT,
            attributes=attributes,
            start_time=end - event.duration_ms * 1_000_000,
        )
        if event.outcome is CallOutcome.ERROR:
            span.set_status(Status(StatusCode.ERROR))
        span.end(end)

    def _measure_embeddings(self, event: CallEndEvent, common: _Attributes) -> None:
        attributes = dict(common)
        if event.error_kind is not None:
            attributes[_ERROR_TYPE] = event.error_kind
        self._embeddings_duration.record(event.duration_ms / 1000, attributes)
        self._embeddings_tokens.record(
            0 if event.usage is None else event.usage.input_tokens or 0, attributes
        )

    def _measure(self, event: CallEndEvent, attributes: _Attributes) -> None:
        ended = dict(attributes)
        if event.error_kind is not None:
            ended[_ERROR_TYPE] = event.error_kind
        self._duration.record(event.duration_ms / 1000, ended)
        if event.ttft_ms is not None:
            self._first_chunk.record(event.ttft_ms / 1000, attributes)
        if event.audio_seconds:
            self._audio.add(event.audio_seconds, attributes)
        if event.usage is None:
            return
        # A provider's count may hold image or audio tokens, and the events do not split them.
        tokens = {**attributes, "gen_ai.token.modality": "unknown"}
        for counter, count in (
            (self._input_tokens, event.usage.input_tokens),
            (self._output_tokens, event.usage.output_tokens),
            (self._cached_tokens, event.usage.cached_tokens),
            (self._cache_write_tokens, event.usage.cache_write_tokens),
        ):
            if count:
                counter.add(count, tokens)
        if event.usage.web_search_requests:
            self._web_searches.add(event.usage.web_search_requests, attributes)


def _usage_attributes(usage: TokenUsage) -> _Attributes:
    attributes: _Attributes = {}
    if usage.input_tokens is not None:
        attributes["gen_ai.usage.input_tokens"] = usage.input_tokens
    if usage.output_tokens is not None:
        attributes["gen_ai.usage.output_tokens"] = usage.output_tokens
    # The conventions want these two only above 0.
    if usage.cached_tokens:
        attributes["gen_ai.usage.cache_read.input_tokens"] = usage.cached_tokens
    if usage.cache_write_tokens:
        attributes["gen_ai.usage.cache_write.input_tokens"] = usage.cache_write_tokens
    return attributes


def _operation_name(operation: Operation, kind: ProviderKind) -> str:
    match operation:
        case Operation.DISPATCH | Operation.DISPATCH_STREAM:
            return "generate_content" if kind is ProviderKind.GEMINI else "chat"
        case Operation.EMBED:
            return "embeddings"
        case Operation.TRANSCRIBE:
            return "generate_content" if kind is ProviderKind.GEMINI else "transcription"
        case Operation.GENERATE_IMAGE:
            return "generate_content" if kind is ProviderKind.GEMINI else "image_generation"
        case Operation.GENERATE_SPEECH | Operation.GENERATE_SPEECH_STREAM:
            return "generate_content" if kind is ProviderKind.GEMINI else "speech_generation"
        case Operation.DECIDE:
            return "decision"
        case Operation.LIST_MODELS:
            return "list_models"
        case _ as unreachable:
            assert_never(unreachable)


def _provider_name(profile: str, kind: ProviderKind) -> str:
    match kind:
        case ProviderKind.OPENAI:
            return "openai"
        case ProviderKind.OPENAI_COMPATIBLE:
            return "azure.ai.openai" if profile == "azure-openai" else "openai_compatible"
        case ProviderKind.GEMINI:
            return "gcp.vertex_ai" if profile == "gemini-vertex" else "gcp.gemini"
        case ProviderKind.ANTHROPIC:
            return "anthropic"
        case ProviderKind.OPENROUTER:
            return "openrouter"
        case ProviderKind.SYSTEM_ONE:
            return "system_one"
        case _ as unreachable:
            assert_never(unreachable)
