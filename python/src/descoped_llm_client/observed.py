"""The provider wrapper that reports calls to a `ClientOptions.observer` (`spec/v0.3.md` §6.5)."""

from __future__ import annotations

import inspect
import time
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Generic, Self, TypeVar, assert_never

from descoped_llm_client.decision import DecisionCapabilities, DecisionRequest, DecisionResponse
from descoped_llm_client.observer import Call, CallOutcome, LlmObserver, Operation
from descoped_llm_client.provider import (
    CancellationToken,
    Chat,
    Decider,
    Embedder,
    ImageGenerator,
    Provider,
    SpeechGenerator,
    SpeechStream,
    Transcriber,
)
from descoped_llm_client.types import (
    ChatCapability,
    CitationChunk,
    EmbeddingRequest,
    EmbeddingResponse,
    ImageRequest,
    ImageResponse,
    LlmRequest,
    LlmResponse,
    MessageDeltaChunk,
    ModelIdChunk,
    ModelInfo,
    ProviderAuthMode,
    ProviderKind,
    ProviderToolChunk,
    RedactedThinkingChunk,
    SpeechAudioChunk,
    SpeechChunk,
    SpeechEndChunk,
    SpeechRequest,
    SpeechResponse,
    StreamingChunk,
    TextDeltaChunk,
    TextSignatureChunk,
    TextStopChunk,
    ThinkingDeltaChunk,
    ThinkingEncryptedChunk,
    ThinkingSignatureChunk,
    ThinkingStopChunk,
    TokenUsage,
    ToolUseDeltaChunk,
    ToolUseSignatureChunk,
    ToolUseStartChunk,
    ToolUseStopChunk,
    TranscriptionRequest,
    TranscriptionResponse,
    UpstreamRouteChunk,
)


def embed_call_usage(response: EmbeddingResponse) -> TokenUsage | None:
    """The tokens of an `embed` call as an event and a limiter get them: it has no output."""
    return None if response.usage is None else TokenUsage(response.usage.input_tokens)


def decision_call_usage(response: DecisionResponse) -> TokenUsage | None:
    """The tokens of a `decide` call as an event and a limiter get them (spec §6.5); None when the
    provider reports none."""
    return None if response.usage is None else response.usage.to_token_usage()


def counted_tokens(
    response: TranscriptionResponse | ImageResponse | SpeechResponse | SpeechEndChunk,
) -> TokenUsage | None:
    """The counted tokens as an event and a limiter get them; None when the provider reports
    none."""
    usage = response.usage
    if usage is None or (usage.input_tokens is None and usage.output_tokens is None):
        return None
    return TokenUsage(usage.input_tokens or 0, usage.output_tokens or 0)


C = TypeVar("C")


@dataclass(frozen=True, slots=True)
class StreamItem(Generic[C]):
    """What the egress and the observer read of the chunks of a stream, whatever it carries."""

    #: The usage of a stream before any chunk has stated one.
    no_usage: TokenUsage | None
    #: Whether a chunk is output, for the time to the first one (spec §6.5 `ttft_ms`).
    is_output: Callable[[C], bool]
    #: The usage a chunk states; the last one stated is the stream's.
    usage: Callable[[C], TokenUsage | None]


def _is_output(chunk: StreamingChunk) -> bool:
    """True for the chunks that count as first output (spec §6.5 `ttft_ms`)."""
    match chunk:
        case (
            TextDeltaChunk()
            | ThinkingDeltaChunk()
            | ToolUseStartChunk()
            | RedactedThinkingChunk()
            | ProviderToolChunk()
        ):
            return True
        case (
            TextSignatureChunk()
            | TextStopChunk()
            | CitationChunk()
            | ThinkingSignatureChunk()
            | ThinkingEncryptedChunk()
            | ThinkingStopChunk()
            | ToolUseDeltaChunk()
            | ToolUseSignatureChunk()
            | ToolUseStopChunk()
            | MessageDeltaChunk()
            | ModelIdChunk()
            | UpstreamRouteChunk()
        ):
            return False
        case _:
            assert_never(chunk)


def _delta_usage(chunk: StreamingChunk) -> TokenUsage | None:
    """The usage of a `message_delta` chunk: the latest non-null one is what `StreamAggregator`
    keeps."""
    return chunk.usage if isinstance(chunk, MessageDeltaChunk) else None


def _is_audio(chunk: SpeechChunk) -> bool:
    match chunk:
        case SpeechAudioChunk():
            return True
        case SpeechEndChunk():
            return False
        case _:
            assert_never(chunk)


def _end_usage(chunk: SpeechChunk) -> TokenUsage | None:
    match chunk:
        case SpeechAudioChunk():
            return None
        case SpeechEndChunk():
            return counted_tokens(chunk)
        case _:
            assert_never(chunk)


#: The chunks of `dispatch_stream`.
CHAT_CHUNKS: StreamItem[StreamingChunk] = StreamItem(TokenUsage(), _is_output, _delta_usage)
#: The chunks of `generate_speech_stream`: output is audio, and the usage is the end chunk's.
SPEECH_CHUNKS: StreamItem[SpeechChunk] = StreamItem(None, _is_audio, _end_usage)


def _model_of(
    request: LlmRequest
    | EmbeddingRequest
    | TranscriptionRequest
    | ImageRequest
    | SpeechRequest
    | DecisionRequest
    | Mapping[str, Any],
) -> str | None:
    if isinstance(
        request,
        LlmRequest
        | EmbeddingRequest
        | TranscriptionRequest
        | ImageRequest
        | SpeechRequest
        | DecisionRequest,
    ):
        return request.model
    model = request.get("model") if isinstance(request, Mapping) else None
    return model if isinstance(model, str) else None


class ObservedStream(AsyncIterator[C], Generic[C]):
    """Reports the call when the stream ends, fails, or is closed early (`abandoned`)."""

    def __init__(self, inner: AsyncIterator[C], call: Call, items: StreamItem[C]) -> None:
        self._inner = inner
        self._call = call
        self._items = items
        self._ttft: float | None = None
        self._closing = False
        #: The latest usage a chunk stated.
        self._usage = items.no_usage

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> C:
        try:
            chunk = await self._inner.__anext__()
        except StopAsyncIteration:
            # The end a read finds because the stream is being closed is not the answer's.
            if not self._closing:
                self._call.finish(CallOutcome.OK, ttft=self._ttft, usage=self._usage)
            raise
        except BaseException as exc:
            # A read that ends because another task closed the stream does not report an error.
            if not self._closing:
                self._call.finish(CallOutcome.ERROR, exc, self._ttft)
            raise
        if self._ttft is None and self._items.is_output(chunk):
            self._ttft = time.monotonic() - self._call.started
        stated = self._items.usage(chunk)
        if stated is not None:
            self._usage = stated
        return chunk

    async def aclose(self) -> None:
        self._closing = True
        try:
            closed: Any = getattr(self._inner, "aclose", None)
            if callable(closed):
                result = closed()
                if inspect.isawaitable(result):
                    await result
        finally:
            self._call.finish(CallOutcome.ABANDONED, ttft=self._ttft)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.aclose()


class _ObservedSpeechStream(ObservedStream[SpeechChunk], SpeechStream):
    """An observed `SpeechStream`."""


class ObservedProvider(Provider):
    """Delegates to ``inner`` and reports every call, and every call of the call interfaces it
    gives out."""

    def __init__(self, inner: Provider, observer: LlmObserver) -> None:
        self._inner = inner
        self._observer = observer
        self._calls = 0

    def name(self) -> str:
        return self._inner.name()

    def kind(self) -> ProviderKind:
        return self._inner.kind()

    def auth_mode(self) -> ProviderAuthMode:
        return self._inner.auth_mode()

    def _begin(self, operation: Operation, model: str | None) -> Call:
        self._calls += 1
        return Call(
            self._observer, self._calls, operation, self._inner.name(), self._inner.kind(), model
        )

    async def list_models(self, cancel: CancellationToken | None = None) -> list[ModelInfo]:
        call = self._begin(Operation.LIST_MODELS, None)
        token = call.enter()
        try:
            models = await self._inner.list_models(cancel)
        except BaseException as exc:
            call.leave(token)
            call.finish(CallOutcome.ERROR, exc)
            raise
        call.leave(token)
        call.finish(CallOutcome.OK)
        return models

    def chat(self) -> Chat | None:
        inner = self._inner.chat()
        return None if inner is None else _ObservedChat(inner, self._begin)

    def embedder(self) -> Embedder | None:
        inner = self._inner.embedder()
        return None if inner is None else _ObservedEmbedder(inner, self._begin)

    def transcriber(self) -> Transcriber | None:
        inner = self._inner.transcriber()
        return None if inner is None else _ObservedTranscriber(inner, self._begin)

    def image_generator(self) -> ImageGenerator | None:
        inner = self._inner.image_generator()
        return None if inner is None else _ObservedImageGenerator(inner, self._begin)

    def speech_generator(self) -> SpeechGenerator | None:
        inner = self._inner.speech_generator()
        return None if inner is None else _ObservedSpeechGenerator(inner, self._begin)

    def decider(self) -> Decider | None:
        inner = self._inner.decider()
        return None if inner is None else _ObservedDecider(inner, self._begin)

    async def aclose(self) -> None:
        await self._inner.aclose()


class _ObservedChat(Chat):
    """Delegates to ``inner`` and reports every call with the ids of its provider."""

    def __init__(self, inner: Chat, begin: Callable[[Operation, str | None], Call]) -> None:
        self._inner = inner
        self._begin = begin

    def capabilities(self) -> frozenset[ChatCapability]:
        return self._inner.capabilities()

    def min_output_tokens(self) -> int:
        return self._inner.min_output_tokens()

    async def dispatch(
        self,
        request: LlmRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> LlmResponse:
        call = self._begin(Operation.DISPATCH, _model_of(request))
        token = call.enter()
        try:
            response = await self._inner.dispatch(request, cancel)
        except BaseException as exc:
            call.leave(token)
            call.finish(CallOutcome.ERROR, exc)
            raise
        call.leave(token)
        call.finish(CallOutcome.OK, usage=response.usage)
        return response

    async def dispatch_stream(
        self,
        request: LlmRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> AsyncIterator[StreamingChunk]:
        call = self._begin(Operation.DISPATCH_STREAM, _model_of(request))
        token = call.enter()
        try:
            stream = await self._inner.dispatch_stream(request, cancel)
        except BaseException as exc:
            call.leave(token)
            call.finish(CallOutcome.ERROR, exc)
            raise
        call.leave(token)
        return ObservedStream(stream, call, CHAT_CHUNKS)


class _ObservedEmbedder(Embedder):
    """Delegates to ``inner`` and reports every call with the ids of its provider."""

    def __init__(self, inner: Embedder, begin: Callable[[Operation, str | None], Call]) -> None:
        self._inner = inner
        self._begin = begin

    async def embed(
        self,
        request: EmbeddingRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> EmbeddingResponse:
        call = self._begin(Operation.EMBED, _model_of(request))
        token = call.enter()
        try:
            response = await self._inner.embed(request, cancel)
        except BaseException as exc:
            call.leave(token)
            call.finish(CallOutcome.ERROR, exc)
            raise
        call.leave(token)
        call.finish(CallOutcome.OK, usage=embed_call_usage(response))
        return response


class _ObservedTranscriber(Transcriber):
    """Delegates to ``inner`` and reports every call with the ids of its provider."""

    def __init__(self, inner: Transcriber, begin: Callable[[Operation, str | None], Call]) -> None:
        self._inner = inner
        self._begin = begin

    async def transcribe(
        self,
        request: TranscriptionRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> TranscriptionResponse:
        call = self._begin(Operation.TRANSCRIBE, _model_of(request))
        token = call.enter()
        try:
            response = await self._inner.transcribe(request, cancel)
        except BaseException as exc:
            call.leave(token)
            call.finish(CallOutcome.ERROR, exc)
            raise
        call.leave(token)
        call.finish(
            CallOutcome.OK,
            usage=counted_tokens(response),
            audio_seconds=None if response.usage is None else response.usage.audio_seconds,
        )
        return response


class _ObservedImageGenerator(ImageGenerator):
    """Delegates to ``inner`` and reports every call with the ids of its provider."""

    def __init__(
        self, inner: ImageGenerator, begin: Callable[[Operation, str | None], Call]
    ) -> None:
        self._inner = inner
        self._begin = begin

    async def generate_image(
        self,
        request: ImageRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> ImageResponse:
        call = self._begin(Operation.GENERATE_IMAGE, _model_of(request))
        token = call.enter()
        try:
            response = await self._inner.generate_image(request, cancel)
        except BaseException as exc:
            call.leave(token)
            call.finish(CallOutcome.ERROR, exc)
            raise
        call.leave(token)
        call.finish(CallOutcome.OK, usage=counted_tokens(response))
        return response


class _ObservedSpeechGenerator(SpeechGenerator):
    """Delegates to ``inner`` and reports every call with the ids of its provider."""

    def __init__(
        self, inner: SpeechGenerator, begin: Callable[[Operation, str | None], Call]
    ) -> None:
        self._inner = inner
        self._begin = begin

    async def generate_speech(
        self,
        request: SpeechRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> SpeechResponse:
        call = self._begin(Operation.GENERATE_SPEECH, _model_of(request))
        token = call.enter()
        try:
            response = await self._inner.generate_speech(request, cancel)
        except BaseException as exc:
            call.leave(token)
            call.finish(CallOutcome.ERROR, exc)
            raise
        call.leave(token)
        call.finish(CallOutcome.OK, usage=counted_tokens(response))
        return response

    async def generate_speech_stream(
        self,
        request: SpeechRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> SpeechStream:
        call = self._begin(Operation.GENERATE_SPEECH_STREAM, _model_of(request))
        token = call.enter()
        try:
            stream = await self._inner.generate_speech_stream(request, cancel)
        except BaseException as exc:
            call.leave(token)
            call.finish(CallOutcome.ERROR, exc)
            raise
        call.leave(token)
        return _ObservedSpeechStream(stream, call, SPEECH_CHUNKS)


class _ObservedDecider(Decider):
    """Delegates to ``inner`` and reports every call with the ids of its provider."""

    def __init__(self, inner: Decider, begin: Callable[[Operation, str | None], Call]) -> None:
        self._inner = inner
        self._begin = begin

    def capabilities(self) -> DecisionCapabilities:
        return self._inner.capabilities()

    async def decide(
        self,
        request: DecisionRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> DecisionResponse:
        call = self._begin(Operation.DECIDE, _model_of(request))
        token = call.enter()
        try:
            response = await self._inner.decide(request, cancel)
        except BaseException as exc:
            call.leave(token)
            call.finish(CallOutcome.ERROR, exc)
            raise
        call.leave(token)
        call.finish(CallOutcome.OK, usage=decision_call_usage(response))
        return response
