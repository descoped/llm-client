from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import inspect
import re
import threading
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import dropwhile, takewhile
from typing import Any, Self, assert_never

from descoped_llm_client.aggregator import StreamAggregator
from descoped_llm_client.credential import OauthBearerCredential
from descoped_llm_client.decision import (
    DecisionCapabilities,
    DecisionRequest,
    DecisionResponse,
)
from descoped_llm_client.error import AggregatorError, LlmProviderError
from descoped_llm_client.limiter import Limiter
from descoped_llm_client.observer import LlmObserver
from descoped_llm_client.profile import WHITE_SPACE, _is_blank
from descoped_llm_client.retry import RateLimitRetry, RetryPolicy
from descoped_llm_client.tls import ClientIdentity
from descoped_llm_client.trace_context import TraceContext
from descoped_llm_client.types import (
    MAX_COUNT,
    MAX_INTEGER,
    Base64Source,
    ChatCapability,
    CodeExecution,
    ComputerEnvironment,
    ContentBlock,
    DocumentBlock,
    EmbeddingRequest,
    EmbeddingResponse,
    FileSearch,
    ImageBlock,
    ImageRequest,
    ImageResponse,
    LlmRequest,
    LlmResponse,
    Mcp,
    McpServer,
    Message,
    ModelInfo,
    ProviderAuthMode,
    ProviderKind,
    ProviderTool,
    ProviderToolBlock,
    ReasoningEffort,
    RedactedThinkingBlock,
    ResponseFormatJsonSchema,
    Role,
    Sampling,
    SpeechChunk,
    SpeechRequest,
    SpeechResponse,
    StreamingChunk,
    TextBlock,
    ThinkingBlock,
    ToolChoiceNone,
    ToolResultBlock,
    ToolSearch,
    ToolUseBlock,
    TranscriptionRequest,
    TranscriptionResponse,
    UrlSource,
    UserLocation,
    WebFetch,
    WebSearch,
    _check_image_source,
    is_finite,
)

DEFAULT_CONNECT_TIMEOUT: float = 30.0
DEFAULT_UNARY_DEADLINE: float = 600.0
DEFAULT_AWAITING_RESPONSE: float = 600.0
DEFAULT_STREAM_IDLE: float = 600.0
MAX_MODEL_LIST_PAGES: int = 20


class CancellationToken:
    """Thread-safe cooperative cancellation token: ``cancel`` wakes every waiter, whatever event
    loop it waits in."""

    __slots__ = ("_cancelled", "_events", "_lock")

    def __init__(self) -> None:
        self._cancelled: bool = False
        #: The event of each loop a waiter has waited in.
        self._events: dict[asyncio.AbstractEventLoop, asyncio.Event] = {}
        self._lock: threading.Lock = threading.Lock()

    def _get_event(self) -> asyncio.Event:
        loop = asyncio.get_running_loop()
        # Under the lock that sets the flag, so that no event is made between the flag and the wake.
        with self._lock:
            event = self._events.get(loop)
            if event is None:
                for ended in [known for known in self._events if known.is_closed()]:
                    del self._events[ended]
                event = self._events[loop] = asyncio.Event()
                if self._cancelled:
                    event.set()
            return event

    def cancel(self) -> None:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        with self._lock:
            self._cancelled = True
            for loop, event in self._events.items():
                if loop is running:
                    event.set()
                else:
                    # A loop that is closed has no waiter left.
                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(event.set)

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    async def wait(self) -> None:
        if self._cancelled:
            return
        await self._get_event().wait()


@dataclass(frozen=True, slots=True)
class ClientOptions:
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT
    unary_deadline: float = DEFAULT_UNARY_DEADLINE
    awaiting_response: float = DEFAULT_AWAITING_RESPONSE
    stream_idle: float = DEFAULT_STREAM_IDLE
    #: Decides whether a failed attempt is retried (spec §6.2); `RateLimitRetry` by default.
    retry_policy: RetryPolicy = dataclasses.field(default_factory=RateLimitRetry)
    #: Admits each attempt (spec §6.2.5); None means no admission step and no overhead.
    limiter: Limiter | None = None
    #: Replaces the default capabilities the adapter's `Chat` advertises (spec §2.5); None keeps
    #: them, and an empty set is a chat with none. It changes nothing else the provider gives out.
    chat_capabilities_override: frozenset[ChatCapability] | None = None
    openrouter_referer: str | None = None
    openrouter_title: str | None = None
    openrouter_provider_preferences: dict[str, Any] | None = None
    observer: LlmObserver | None = None
    #: PEM text with the only authorities the provider trusts (spec §6.6); None means httpx's
    #: default roots.
    trust_anchors_pem: str | None = None
    #: What the provider presents to a server that asks for a client certificate (spec §6.6). The
    #: provider reads it once, when it is built.
    client_identity: ClientIdentity | None = None
    #: Called before each HTTP attempt, on the caller's task, for the `traceparent` and
    #: `tracestate` it sends (spec §6.7). It must not block, and an exception inside it is
    #: contained.
    trace_context: Callable[[], TraceContext | None] | None = None

    def __post_init__(self) -> None:
        # Refuse unusable options before any provider or network exists (spec §6.1).
        self._check_timeouts()
        self._check_hooks()
        self._check_tls()
        self._check_openrouter_headers()

    def _check_timeouts(self) -> None:
        """Each timeout is a positive, finite number of seconds (spec §6.1)."""
        for name in ("connect_timeout", "unary_deadline", "awaiting_response", "stream_idle"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise LlmProviderError.configuration(f"ClientOptions.{name} must be a number")
            if not (is_finite(value) and value > 0):
                raise LlmProviderError.configuration(f"ClientOptions.{name} must be positive")

    def _check_hooks(self) -> None:
        """The retry policy, the limiter and the observer implement their protocols (spec §6.2,
        §6.5), and the trace context can be called (spec §6.7)."""
        if not isinstance(self.retry_policy, RetryPolicy):
            raise LlmProviderError.configuration("ClientOptions.retry_policy must implement decide")
        if hasattr(self.retry_policy, "on_success") and (
            not callable(on_success := self.retry_policy.on_success)
            or inspect.iscoroutinefunction(on_success)
        ):
            raise LlmProviderError.configuration(
                "ClientOptions.retry_policy.on_success must be a plain (not async) method"
            )
        if self.limiter is not None and not isinstance(self.limiter, Limiter):
            raise LlmProviderError.configuration("ClientOptions.limiter must implement acquire")
        if self.observer is not None and not isinstance(self.observer, LlmObserver):
            raise LlmProviderError.configuration(
                "ClientOptions.observer must implement on_attempt_end and on_call_end"
            )
        if self.trace_context is not None and not callable(self.trace_context):
            raise LlmProviderError.configuration("ClientOptions.trace_context must be callable")

    def _check_tls(self) -> None:
        """The types of the TLS options (spec §6.6); the provider reads the anchors when it is
        built."""
        if self.trust_anchors_pem is not None and not isinstance(self.trust_anchors_pem, str):
            raise LlmProviderError.configuration("ClientOptions.trust_anchors_pem must be a string")
        if self.client_identity is not None and not isinstance(
            self.client_identity, ClientIdentity
        ):
            raise LlmProviderError.configuration(
                "ClientOptions.client_identity must be a ClientIdentity"
            )

    def _check_openrouter_headers(self) -> None:
        """OpenRouter's attribution headers are single-line printable ASCII, with no space at
        either end: a header value has none (RFC 9110 §5.5)."""
        for name in ("openrouter_referer", "openrouter_title"):
            text = getattr(self, name)
            if text is not None and (
                not isinstance(text, str)
                or not text.strip()
                or text != text.strip(" ")
                or any(ord(ch) < 0x20 or ord(ch) >= 0x7F for ch in text)
            ):
                raise LlmProviderError.configuration(
                    f"ClientOptions.{name} must be non-blank single-line printable ASCII "
                    "with no space at either end"
                )


def coerce_request(request: LlmRequest | Mapping[str, Any]) -> LlmRequest:
    if isinstance(request, LlmRequest):
        return request
    return LlmRequest.from_dict(request)


class Provider(ABC):
    """The connection to one provider instance: its profile, its credential and the egress
    (`spec/v0.3.md` §2.5).

    Apart from `list_models` it makes no call of its own. Each kind of call goes through a call
    interface it gives out, which shares its credential, limiter, retry policy, timeouts and
    observer; None means the provider does not offer that kind of call. ``aclose()``, or leaving
    ``async with``, wipes the provider's copy of the secret, and every call of what it gave out
    then fails with `LlmProviderError.configuration`."""

    @abstractmethod
    def name(self) -> str:
        """Profile/provider identifier for tracing."""

    @abstractmethod
    def kind(self) -> ProviderKind:
        """Wire protocol adapter kind."""

    @abstractmethod
    def auth_mode(self) -> ProviderAuthMode:
        """Secret-free auth mode projection safe for health/status output."""

    @abstractmethod
    async def list_models(
        self,
        cancel: CancellationToken | None = None,
    ) -> list[ModelInfo]:
        """Live model discovery (`spec/v0.3.md` §7.1)."""

    def chat(self) -> Chat | None:
        """The provider's chat (`spec/v0.3.md` §2.5); None when it has none."""
        return None

    def embedder(self) -> Embedder | None:
        """The provider's embeddings (`spec/v0.3.md` §7.2); None when it has none."""
        return None

    def transcriber(self) -> Transcriber | None:
        """The provider's speech to text (`spec/v0.3.md` §7.3); None when it has none."""
        return None

    def image_generator(self) -> ImageGenerator | None:
        """The provider's image models (`spec/v0.3.md` §7.4); None when it has none."""
        return None

    def speech_generator(self) -> SpeechGenerator | None:
        """The provider's text to speech (`spec/v0.3.md` §7.5); None when it has none."""
        return None

    def decider(self) -> Decider | None:
        """The provider's decisions (`spec/v0.3.md` §7.6): given out by `system_one`,
        `openrouter` and `openai`; None when it has none."""
        return None

    async def aclose(self) -> None:  # noqa: B027
        """Release underlying HTTP resources."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.aclose()


class Chat(ABC):
    """Sends a conversation and returns the model's answer, with the provider's credential,
    limiter, retry policy and observer (`spec/v0.3.md` §2.5). `Provider.chat` gives it out;
    closing the provider ends it."""

    @abstractmethod
    def capabilities(self) -> frozenset[ChatCapability]:
        """What the adapter can send, the same for every model."""

    def min_output_tokens(self) -> int:
        """The smallest ``max_tokens`` a request may ask for."""
        return 1

    @abstractmethod
    async def dispatch(
        self,
        request: LlmRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> LlmResponse:
        """Execute a unary completion request."""

    async def dispatch_stream(
        self,
        request: LlmRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> AsyncIterator[StreamingChunk]:
        """Open a streaming request and yield typed chunks."""
        del request, cancel
        raise LlmProviderError.capability_unsupported(ChatCapability.STREAMING)


class Embedder(ABC):
    """Turns texts into vectors, with the provider's credential, limiter, retry policy and observer
    (`spec/v0.3.md` §7.2). `Provider.embedder` gives it out; closing the provider ends it."""

    @abstractmethod
    async def embed(
        self,
        request: EmbeddingRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> EmbeddingResponse:
        """One vector per text, in the order of ``request.inputs``."""


class Decider(ABC):
    """Answers typed questions about one state with probabilities, with the provider's credential,
    limiter, retry policy and observer (`spec/v0.3.md` §7.6). `Provider.decider` gives it out;
    closing the provider ends it."""

    @abstractmethod
    def capabilities(self) -> DecisionCapabilities:
        """What the provider's wire can send, the same for every model."""

    @abstractmethod
    async def decide(
        self,
        request: DecisionRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> DecisionResponse:
        """Asks every question of ``request`` about its state in one call; one answer per
        question, in the order asked."""


class Transcriber(ABC):
    """Turns a recording into text, with the provider's credential, limiter, retry policy and
    observer (`spec/v0.3.md` §7.3). `Provider.transcriber` gives it out; closing the provider
    ends it."""

    @abstractmethod
    async def transcribe(
        self,
        request: TranscriptionRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> TranscriptionResponse:
        """The text of ``request.audio``."""


class ImageGenerator(ABC):
    """Makes an image from a text, or from a text and images, with the provider's credential,
    limiter, retry policy and observer (`spec/v0.3.md` §7.4). `Provider.image_generator` gives it
    out; closing the provider ends it."""

    @abstractmethod
    async def generate_image(
        self,
        request: ImageRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> ImageResponse:
        """At least one image of what ``request.prompt`` says."""


class SpeechGenerator(ABC):
    """Reads a text aloud, with the provider's credential, limiter, retry policy and observer
    (`spec/v0.3.md` §7.5). `Provider.speech_generator` gives it out; closing the provider ends
    it."""

    @abstractmethod
    async def generate_speech(
        self,
        request: SpeechRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> SpeechResponse:
        """The audio of ``request.input`` read aloud."""

    @abstractmethod
    async def generate_speech_stream(
        self,
        request: SpeechRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> SpeechStream:
        """The same audio as it is made (`spec/v0.3.md` §7.5, "Streaming"). Closing the stream
        ends the call."""


class SpeechStream(AsyncIterator[SpeechChunk]):
    """The chunks of `SpeechGenerator.generate_speech_stream`: `SpeechAudioChunk`s, then one
    `SpeechEndChunk` when the stream ended well. An error ends it after the chunks before it.

    ``aclose()``, or leaving ``async with``, ends the call and closes its HTTP response, even when
    iteration never started; cancellation ends it as it ends `Chat.dispatch_stream`."""

    @abstractmethod
    async def aclose(self) -> None:
        """Ends the stream; a second call does nothing."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.aclose()


def preflight_check(
    chat: Chat,
    kind: ProviderKind,
    auth_mode: ProviderAuthMode,
    request: LlmRequest,
    streaming: bool,
    cancel: CancellationToken | None = None,
) -> None:
    """Normative pre-flight guards executed before any outbound HTTP call (spec/v0.3.md §2.5), for
    a request to ``chat``, which a provider of ``kind`` with a credential of ``auth_mode`` gave
    out."""
    if cancel is not None and cancel.is_cancelled:
        raise LlmProviderError.cancelled()
    if kind is ProviderKind.SYSTEM_ONE:
        raise LlmProviderError.configuration("a system_one provider has no chat")

    if _is_blank(request.model):
        raise LlmProviderError.configuration("request.model must not be empty")

    min_out = chat.min_output_tokens()
    if request.max_tokens < min_out:
        raise LlmProviderError.configuration(
            f"request.max_tokens ({request.max_tokens}) is below min_output_tokens ({min_out})"
        )
    _check_counts(request)
    _check_tool_definitions(request)
    _check_capabilities(chat.capabilities(), kind, auth_mode, request, streaming)
    _check_sampling_and_reasoning(kind, request)
    _check_reasoning_blocks(request)
    if not request.messages:
        raise LlmProviderError.configuration("request.messages must not be empty")
    for message in request.messages:
        for block in message.content:
            _check_role(message.role, block)
            _check_media(kind, auth_mode, message.role, block)
    for provider_tool in request.provider_tools:
        _check_provider_tool(kind, auth_mode, request, provider_tool)
    _check_deferred(request)
    if kind is ProviderKind.GEMINI and any(tool.strict for tool in request.tools):
        raise LlmProviderError.configuration(
            "gemini has no strict tools: leave ToolDefinition.strict unset"
        )
    _check_computer_use(kind, request)
    _check_result_data(kind, request)


def _is_int(value: object, least: int, most: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and least <= value <= most


def _check_counts(request: LlmRequest) -> None:
    """Refuses an integer that is negative or above the largest every language can hold (spec §2.5,
    step 3)."""
    counts = [("max_tokens", request.max_tokens), ("sampling.top_k", request.sampling.top_k)]
    for tool in request.provider_tools:
        match tool:
            case WebSearch():
                counts.append(("max_uses", tool.max_uses))
            case WebFetch():
                counts.append(("max_uses", tool.max_uses))
                counts.append(("max_content_tokens", tool.max_content_tokens))
            case FileSearch():
                counts.append(("max_results", tool.max_results))
            case CodeExecution() | Mcp() | ToolSearch():
                pass
            case _:
                assert_never(tool)
    for name, value in counts:
        if value is not None and not _is_int(value, 0, MAX_COUNT):
            raise LlmProviderError.configuration(
                f"request.{name} must be an integer from 0 to {MAX_COUNT}"
            )
    texts = [b for m in request.messages for b in m.content if isinstance(b, TextBlock)]
    for citation in (c for text in texts for c in text.citations):
        for value in (citation.page, citation.start, citation.end):
            if value is not None and not _is_int(value, 0, MAX_INTEGER):
                raise LlmProviderError.configuration(
                    "the page, start and end of a citation must be integers"
                    f" from 0 to {MAX_INTEGER}"
                )


def _check_tool_definitions(request: LlmRequest) -> None:
    """Every tool has a name of its own, and each kind of provider tool is given once (§2.5,
    step 4)."""
    seen_tools: set[str] = set()
    for tool in request.tools:
        if _is_blank(tool.name):
            raise LlmProviderError.configuration("tool name must not be empty")
        if tool.name in seen_tools:
            raise LlmProviderError.configuration(f"duplicate tool name '{tool.name}'")
        seen_tools.add(tool.name)

    seen_kinds: set[str] = set()
    for provider_tool in request.provider_tools:
        if provider_tool.kind in seen_kinds:
            raise LlmProviderError.configuration("each kind of provider tool may be given once")
        seen_kinds.add(provider_tool.kind)


def _check_capabilities(
    caps: frozenset[ChatCapability],
    kind: ProviderKind,
    auth_mode: ProviderAuthMode,
    request: LlmRequest,
    streaming: bool,
) -> None:
    """Refuse what the chat does not advertise, or its wire has no form for (§2.5, step 5)."""
    if request.tools and ChatCapability.TOOL_USE not in caps:
        raise LlmProviderError.capability_unsupported(ChatCapability.TOOL_USE)

    if (
        isinstance(request.response_format, ResponseFormatJsonSchema)
        and ChatCapability.STRUCTURED_OUTPUTS not in caps
    ):
        raise LlmProviderError.capability_unsupported(ChatCapability.STRUCTURED_OUTPUTS)

    if streaming and ChatCapability.STREAMING not in caps:
        raise LlmProviderError.capability_unsupported(ChatCapability.STREAMING)

    if request.prompt_caching and ChatCapability.PROMPT_CACHING not in caps:
        raise LlmProviderError.capability_unsupported(ChatCapability.PROMPT_CACHING)

    for provider_tool in request.provider_tools:
        capability = ChatCapability(provider_tool.kind)
        if capability not in caps or not _has_wire_form(kind, auth_mode, provider_tool):
            raise LlmProviderError.capability_unsupported(capability)

    if request.computer_use is not None and not (
        ChatCapability.COMPUTER_USE in caps and _has_computer_use(kind)
    ):
        raise LlmProviderError.capability_unsupported(ChatCapability.COMPUTER_USE)

    if (
        _opening_system_messages(request.messages) > 1
        and ChatCapability.MULTIPLE_OPENING_SYSTEM_MESSAGES not in caps
    ):
        raise LlmProviderError.capability_unsupported(
            ChatCapability.MULTIPLE_OPENING_SYSTEM_MESSAGES
        )

    if _has_later_system_message(request.messages) and not (
        ChatCapability.LATER_SYSTEM_MESSAGE in caps and _takes_later_system_message(kind)
    ):
        raise LlmProviderError.capability_unsupported(ChatCapability.LATER_SYSTEM_MESSAGE)


def _check_sampling_and_reasoning(kind: ProviderKind, request: LlmRequest) -> None:
    """Refuse sampling and reasoning settings this provider kind cannot take (§2.5, steps 6
    and 7)."""
    for field, value in (
        ("temperature", request.sampling.temperature),
        ("top_p", request.sampling.top_p),
    ):
        if value is not None and not is_finite(value):
            raise LlmProviderError.configuration(f"sampling.{field} must be a finite number")
    match kind:
        case ProviderKind.OPENAI:
            if request.sampling.top_k is not None:
                raise LlmProviderError.configuration("sampling.top_k is not supported by OpenAI")
        case ProviderKind.GEMINI:
            if request.reasoning is ReasoningEffort.NONE:
                raise LlmProviderError.configuration(
                    "reasoning none is not supported by Gemini: "
                    "thinkingLevel cannot turn thinking off"
                )
        case ProviderKind.ANTHROPIC:
            if request.sampling != Sampling():
                raise LlmProviderError.configuration(
                    "Anthropic's API has no temperature, top_p or top_k"
                )
        case ProviderKind.OPENAI_COMPATIBLE | ProviderKind.OPENROUTER | ProviderKind.SYSTEM_ONE:
            # These take top_k and every reasoning effort, none included; system_one has no chat,
            # which the first step refuses.
            pass
        case _:
            assert_never(kind)


def _check_reasoning_blocks(request: LlmRequest) -> None:
    """Refuse a signed or encrypted ``thinking`` block that does not say who can read it (§2.5,
    step 7)."""
    for message in request.messages:
        for block in message.content:
            if (
                isinstance(block, ThinkingBlock)
                and block.provider is None
                and (block.signature or block.encrypted)
            ):
                raise LlmProviderError.configuration(
                    "a thinking block with a signature or encrypted value needs its provider"
                )


def _opening_system_messages(messages: Sequence[Message]) -> int:
    """How many ``system`` messages stand before the first ``user`` or ``assistant`` message
    (§2.4)."""
    return sum(1 for _ in takewhile(lambda message: message.role is Role.SYSTEM, messages))


def _has_later_system_message(messages: Sequence[Message]) -> bool:
    """Whether a ``system`` message stands after the first ``user`` or ``assistant`` message
    (§2.4)."""
    conversation = dropwhile(lambda message: message.role is Role.SYSTEM, messages)
    return any(message.role is Role.SYSTEM for message in conversation)


def _takes_later_system_message(kind: ProviderKind) -> bool:
    """Whether the provider's wire has a form for a later ``system`` message, whatever the
    caller's capabilities say."""
    match kind:
        case (
            ProviderKind.OPENAI
            | ProviderKind.OPENAI_COMPATIBLE
            | ProviderKind.OPENROUTER
            | ProviderKind.ANTHROPIC
        ):
            return True
        case ProviderKind.GEMINI | ProviderKind.SYSTEM_ONE:
            # Gemini's ``contents`` has only the roles ``user`` and ``model``.
            return False
        case _:
            assert_never(kind)


def _has_computer_use(kind: ProviderKind) -> bool:
    """Whether the provider's wire has a form for computer use, whatever the caller's
    capabilities say."""
    match kind:
        case ProviderKind.OPENAI | ProviderKind.GEMINI | ProviderKind.ANTHROPIC:
            return True
        case ProviderKind.OPENAI_COMPATIBLE | ProviderKind.OPENROUTER | ProviderKind.SYSTEM_ONE:
            return False
        case _:
            assert_never(kind)


def _check_computer_use(kind: ProviderKind, request: LlmRequest) -> None:
    """Refuse computer use this provider cannot be sent (§2.5, step 11)."""
    computer_use = request.computer_use
    if computer_use is None:
        return
    match kind:
        case ProviderKind.ANTHROPIC:
            if computer_use.environment is ComputerEnvironment.MOBILE:
                raise LlmProviderError.configuration(
                    "Anthropic's computer use has a desktop and a browser, no mobile"
                )
        case ProviderKind.OPENAI:
            if computer_use.excluded_actions:
                raise LlmProviderError.configuration(
                    "OpenAI's computer use takes no excluded_actions"
                )
        case ProviderKind.GEMINI:
            if isinstance(request.tool_choice, ToolChoiceNone):
                raise LlmProviderError.configuration(
                    "Gemini uses the computer even when tool_choice is none; leave computer_use out"
                )
        case ProviderKind.OPENAI_COMPATIBLE | ProviderKind.OPENROUTER | ProviderKind.SYSTEM_ONE:
            # Step 5 has refused computer use on these kinds: their wire has no form for it.
            pass
        case _:
            assert_never(kind)


def _check_result_data(kind: ProviderKind, request: LlmRequest) -> None:
    """Refuse a tool result whose own form this provider cannot be sent (§2.5, step 11)."""
    toolsets = toolsets_by_id(request.messages)
    results = (
        block
        for message in request.messages
        for block in message.content
        if isinstance(block, ToolResultBlock)
    )
    for block in results:
        match kind:
            case ProviderKind.OPENAI_COMPATIBLE | ProviderKind.OPENROUTER | ProviderKind.SYSTEM_ONE:
                if block.data is not None:
                    raise LlmProviderError.configuration(
                        "this provider has no place for the data of a tool result"
                    )
            case ProviderKind.ANTHROPIC:
                if block.data is not None and block.is_error:
                    raise LlmProviderError.configuration(
                        "Anthropic takes only text in an error result"
                    )
            case ProviderKind.OPENAI:
                computer_call = toolsets.get(block.tool_use_id) == OPENAI_COMPUTER_CALL
                if computer_call and not _is_screenshot(block):
                    raise LlmProviderError.configuration(
                        "the result of an OpenAI computer call is one image, "
                        "with no text and no error"
                    )
            case ProviderKind.GEMINI:
                # Gemini's functionResponse holds the data beside the output and the error.
                pass
            case _:
                assert_never(kind)


def _is_screenshot(block: ToolResultBlock) -> bool:
    """One image, with no text and no error: the only result an OpenAI computer call takes."""
    one_image = len(block.media) == 1 and isinstance(block.media[0], ImageBlock)
    return one_image and not block.output and not block.is_error


#: The ``toolset`` of a ``tool_use`` block for a ``computer_call`` of OpenAI.
OPENAI_COMPUTER_CALL = "computer_call"


def toolsets_by_id(messages: Sequence[Message]) -> dict[str, str]:
    """The toolset of each earlier call that has one, by the call's id."""
    return {
        block.id: block.toolset
        for message in messages
        for block in message.content
        if isinstance(block, ToolUseBlock) and block.toolset is not None
    }


def _has_wire_form(kind: ProviderKind, auth_mode: ProviderAuthMode, tool: ProviderTool) -> bool:
    """Whether the provider's wire has a form for the tool (§7), whatever the caller's
    capabilities say."""
    match tool:
        case WebSearch():
            match kind:
                case (
                    ProviderKind.OPENAI
                    | ProviderKind.GEMINI
                    | ProviderKind.ANTHROPIC
                    | ProviderKind.OPENROUTER
                ):
                    return True
                case ProviderKind.OPENAI_COMPATIBLE | ProviderKind.SYSTEM_ONE:
                    return False
                case _:
                    assert_never(kind)
        case WebFetch():
            match kind:
                case ProviderKind.GEMINI | ProviderKind.ANTHROPIC | ProviderKind.OPENROUTER:
                    return True
                case ProviderKind.OPENAI | ProviderKind.OPENAI_COMPATIBLE | ProviderKind.SYSTEM_ONE:
                    return False
                case _:
                    assert_never(kind)
        case CodeExecution():
            match kind:
                case ProviderKind.OPENAI | ProviderKind.GEMINI | ProviderKind.ANTHROPIC:
                    return True
                case (
                    ProviderKind.OPENROUTER
                    | ProviderKind.OPENAI_COMPATIBLE
                    | ProviderKind.SYSTEM_ONE
                ):
                    return False
                case _:
                    assert_never(kind)
        case FileSearch():
            match kind:
                case ProviderKind.OPENAI | ProviderKind.GEMINI:
                    return True
                case (
                    ProviderKind.ANTHROPIC
                    | ProviderKind.OPENROUTER
                    | ProviderKind.OPENAI_COMPATIBLE
                    | ProviderKind.SYSTEM_ONE
                ):
                    return False
                case _:
                    assert_never(kind)
        case Mcp():
            match kind:
                case ProviderKind.OPENAI | ProviderKind.ANTHROPIC:
                    return True
                case ProviderKind.GEMINI:
                    # Vertex AI has no MCP servers in `generateContent`.
                    return auth_mode is not ProviderAuthMode.GCP_ADC
                case (
                    ProviderKind.OPENROUTER
                    | ProviderKind.OPENAI_COMPATIBLE
                    | ProviderKind.SYSTEM_ONE
                ):
                    return False
                case _:
                    assert_never(kind)
        case ToolSearch():
            match kind:
                case ProviderKind.OPENAI | ProviderKind.ANTHROPIC:
                    return True
                case (
                    ProviderKind.GEMINI
                    | ProviderKind.OPENROUTER
                    | ProviderKind.OPENAI_COMPATIBLE
                    | ProviderKind.SYSTEM_ONE
                ):
                    return False
                case _:
                    assert_never(kind)
        case _:
            assert_never(tool)


def _check_provider_tool(
    kind: ProviderKind, auth_mode: ProviderAuthMode, request: LlmRequest, tool: ProviderTool
) -> None:
    """Refuse a provider tool whose options this provider cannot be sent (§2.5, step 9)."""
    if kind is ProviderKind.GEMINI and isinstance(request.tool_choice, ToolChoiceNone):
        raise LlmProviderError.configuration(
            "Gemini uses a provider tool even when tool_choice is none; leave the tool out"
        )
    match tool:
        case WebSearch() | WebFetch():
            _check_web_tool(kind, auth_mode, request, tool)
        case CodeExecution(container=container):
            if container == "":
                raise LlmProviderError.configuration("code_execution.container must not be empty")
            if container is not None and kind is ProviderKind.GEMINI:
                raise LlmProviderError.configuration("Gemini's code execution takes no container")
        case FileSearch():
            _check_file_search(kind, tool)
        case Mcp():
            _check_mcp(kind, tool)
        case ToolSearch():
            # tool_search has no options to check.
            pass
        case _:
            assert_never(tool)


def _check_file_search(kind: ProviderKind, tool: FileSearch) -> None:
    """Refuse file_search options this provider cannot be sent (§2.5, step 9)."""
    if not tool.stores or "" in tool.stores:
        raise LlmProviderError.configuration(
            "file_search needs at least one store, and none may be empty"
        )
    if kind is ProviderKind.OPENAI and isinstance(tool.filter, str):
        raise LlmProviderError.configuration("OpenAI's file_search.filter is a JSON object")
    if kind is ProviderKind.GEMINI and isinstance(tool.filter, dict):
        raise LlmProviderError.configuration("Gemini's file_search.filter is a string")


def _check_deferred(request: LlmRequest) -> None:
    """Refuse a deferred tool or MCP server without a tool search to load it (§2.5, step 9)."""
    deferred = any(tool.defer_loading is True for tool in request.tools)
    searched = False
    for provider_tool in request.provider_tools:
        match provider_tool:
            case Mcp(servers=servers):
                deferred = deferred or any(server.defer_loading is True for server in servers)
            case ToolSearch():
                searched = True
            case WebSearch() | WebFetch() | CodeExecution() | FileSearch():
                # These tools are never deferred, and load no other tool.
                pass
            case _:
                assert_never(provider_tool)
    if deferred and not searched:
        raise LlmProviderError.configuration(
            "a tool or MCP server with defer_loading needs a tool_search provider tool to load it"
        )


def _check_mcp(kind: ProviderKind, mcp: Mcp) -> None:
    """Refuse MCP servers this provider cannot be sent (§2.5, step 9)."""
    if not mcp.servers:
        raise LlmProviderError.configuration("mcp needs at least one server")
    names: set[str] = set()
    for server in mcp.servers:
        if _is_blank(server.name):
            raise LlmProviderError.configuration("an MCP server's name must not be empty")
        if server.name in names:
            raise LlmProviderError.configuration(f"two MCP servers are named '{server.name}'")
        names.add(server.name)
        if not _is_https_url(server.url):
            raise LlmProviderError.configuration(
                f"MCP server '{server.name}' needs an https:// URL with a host"
            )
        _check_mcp_allowed_tools(kind, server)
        _check_mcp_authorization(server)


def _check_mcp_allowed_tools(kind: ProviderKind, server: McpServer) -> None:
    """An MCP server's allowed tools name each tool once, on a provider that takes them."""
    tools = server.allowed_tools
    if tools is None:
        return
    if not tools or "" in tools or len(set(tools)) != len(tools):
        raise LlmProviderError.configuration(
            f"allowed_tools of MCP server '{server.name}' must name each tool once, "
            "and at least one"
        )
    if kind is ProviderKind.GEMINI:
        raise LlmProviderError.configuration(
            "Gemini has no field for an MCP server's allowed tools"
        )


def _check_mcp_authorization(server: McpServer) -> None:
    """An MCP server's authorization is an open oauth_bearer credential."""
    credential = server.authorization
    if credential is None:
        return
    if not isinstance(credential, OauthBearerCredential):
        raise LlmProviderError.configuration(
            f"the authorization of MCP server '{server.name}' must be an oauth_bearer credential"
        )
    if credential.is_closed:
        raise LlmProviderError.configuration(
            f"the authorization of MCP server '{server.name}' has been closed"
        )


def _is_https_url(url: str) -> bool:
    """``https://`` (the scheme in any ASCII case) and a non-empty authority, which ends at the
    first ``/``, ``?`` or ``#``, with no whitespace or control character anywhere (§2.5, step
    9)."""
    if any(ch in WHITE_SPACE or unicodedata.category(ch) == "Cc" for ch in url):
        return False
    scheme, separator, rest = url.partition("://")
    authority = re.split(r"[/?#]", rest, maxsplit=1)[0]
    return bool(separator) and scheme.isascii() and scheme.lower() == "https" and bool(authority)


def _check_web_tool(
    kind: ProviderKind,
    auth_mode: ProviderAuthMode,
    request: LlmRequest,
    tool: WebSearch | WebFetch,
) -> None:
    allowed, blocked = tool.allowed_domains, tool.blocked_domains
    if allowed is not None and blocked is not None:
        raise LlmProviderError.configuration(
            "a provider tool takes allowed_domains or blocked_domains, not both"
        )
    if any(domains is not None and not domains for domains in (allowed, blocked)):
        raise LlmProviderError.configuration("a provider tool's domain list must not be empty")
    if isinstance(tool, WebSearch) and tool.user_location == UserLocation():
        raise LlmProviderError.configuration("user_location needs at least one field")
    time_range = tool.time_range if isinstance(tool, WebSearch) else None
    if time_range is not None and (
        kind is not ProviderKind.GEMINI or auth_mode is ProviderAuthMode.GCP_ADC
    ):
        raise LlmProviderError.configuration("only the Gemini API's web search takes a time_range")
    match kind:
        case ProviderKind.GEMINI:
            if tool not in (WebSearch(time_range=time_range), WebFetch()):
                raise LlmProviderError.configuration(
                    "Gemini's web search takes only a time_range, and its web fetch no option"
                )
        case ProviderKind.OPENAI:
            if tool.max_uses is not None and len(request.provider_tools) > 1:
                raise LlmProviderError.configuration(
                    "OpenAI counts the calls of all its tools together; leave max_uses out beside "
                    "another provider tool"
                )
        case (
            ProviderKind.OPENAI_COMPATIBLE
            | ProviderKind.OPENROUTER
            | ProviderKind.ANTHROPIC
            | ProviderKind.SYSTEM_ONE
        ):
            # Anthropic and OpenRouter send every option; step 5 has refused web tools on
            # openai_compatible, whose wire has no form for them.
            pass
        case _:
            assert_never(kind)


def _check_result_media(kind: ProviderKind, block: ContentBlock, *, is_error: bool) -> None:
    """Refuse media a tool result cannot carry to a provider of this kind (§2.5, step 8)."""
    if not isinstance(block, (ImageBlock, DocumentBlock)):
        raise LlmProviderError.configuration(
            "the media of a tool result holds only image and document blocks"
        )
    match kind:
        case ProviderKind.OPENAI_COMPATIBLE:
            raise LlmProviderError.configuration(
                "Chat Completions takes only text in a tool result; send the file in a user message"
            )
        case ProviderKind.OPENROUTER:
            if isinstance(block, DocumentBlock):
                raise LlmProviderError.configuration(
                    "not every provider behind OpenRouter reads a document in a tool result; "
                    "send it in a user message"
                )
        case ProviderKind.ANTHROPIC:
            if is_error:
                raise LlmProviderError.configuration("Anthropic takes only text in an error result")
        case ProviderKind.OPENAI | ProviderKind.GEMINI | ProviderKind.SYSTEM_ONE:
            # OpenAI and Gemini take images and documents in any tool result; system_one has no
            # chat, which the first step refuses.
            pass
        case _:
            assert_never(kind)


def _check_role(role: Role, block: ContentBlock) -> None:
    """Refuse a block in a message of the wrong role (§2.5, step 8). What a ``system`` message
    holds is checked when the request is built, and an image or a document by `_check_media`."""
    match block:
        case TextBlock() | ImageBlock() | DocumentBlock():
            pass
        case ToolResultBlock():
            if role is Role.ASSISTANT:
                raise LlmProviderError.configuration(
                    "a tool_result block belongs in a user message"
                )
        case ToolUseBlock() | ThinkingBlock() | RedactedThinkingBlock() | ProviderToolBlock():
            if role is Role.USER:
                raise LlmProviderError.configuration(
                    "tool_use, thinking, redacted_thinking and provider_tool blocks belong in "
                    "assistant messages"
                )
        case _:
            assert_never(block)


def _check_media(
    kind: ProviderKind, auth_mode: ProviderAuthMode, role: Role, block: ContentBlock
) -> None:
    """Refuse an image or a document no provider of this kind can be sent (§2.5, step 8)."""
    match block:
        case ImageBlock() | DocumentBlock():
            # Checked below the match: the role of the message, then the source.
            pass
        case ToolResultBlock(is_error=is_error, media=media):
            for item in media:
                _check_result_media(kind, item, is_error=is_error)
                _check_media(kind, auth_mode, role, item)
            return
        case (
            TextBlock()
            | ToolUseBlock()
            | ThinkingBlock()
            | RedactedThinkingBlock()
            | ProviderToolBlock()
        ):
            return
        case _:
            assert_never(block)
    if role is not Role.USER:
        raise LlmProviderError.configuration("image and document blocks belong in user messages")
    document = isinstance(block, DocumentBlock)
    match block.source:
        case Base64Source(media_type=media_type):
            if not document:
                _check_image_source(block.source)
            elif media_type != "application/pdf":
                raise LlmProviderError.configuration(
                    "a document must have the media type application/pdf"
                )
        case UrlSource():
            if document and kind is ProviderKind.OPENAI_COMPATIBLE:
                raise LlmProviderError.configuration(
                    "Chat Completions takes a PDF only as base64 data, not by URL"
                )
            if not document and auth_mode is ProviderAuthMode.GCP_ADC:
                raise LlmProviderError.configuration(
                    "Agent Platform needs the media type of an image by URL; "
                    "send the image as base64 data"
                )
        case _:
            assert_never(block.source)


async def collect_stream(
    stream: AsyncIterator[StreamingChunk],
    on_chunk: Callable[[StreamingChunk], None] | None = None,
) -> LlmResponse:
    """Drain a chunk stream through StreamAggregator into a final LlmResponse (spec/v0.3.md §4.3).

    Calls ``agg.push(chunk)`` first and invokes ``on_chunk(chunk)`` only for chunks that pushed
    cleanly. Always closes ``stream`` (awaiting ``aclose()`` if present) even when the stream,
    aggregator, or ``on_chunk`` raises. Maps ``AggregatorError`` to ``LlmProviderError.parse``.
    """
    agg = StreamAggregator()
    has_error = False
    try:
        async for chunk in stream:
            try:
                agg.push(chunk)
            except AggregatorError as exc:
                raise exc.to_provider_error() from exc
            if on_chunk is not None:
                on_chunk(chunk)
    except BaseException:
        has_error = True
        raise
    finally:
        aclose: Any = getattr(stream, "aclose", None)
        if callable(aclose):
            try:
                closed = aclose()
                if inspect.isawaitable(closed):
                    await closed
            except BaseException:
                if not has_error:
                    raise
    try:
        return agg.finalize()
    except AggregatorError as exc:
        raise exc.to_provider_error() from exc
