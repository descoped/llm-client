from __future__ import annotations

from dataclasses import dataclass, replace
from typing import assert_never

from descoped_llm_client.error import (
    AggregatorError,
    InvalidToolArgsDetail,
    MissingFinishReasonDetail,
    OverlappingToolUseStartDetail,
    UnstartedToolUseDeltaDetail,
    UnstartedToolUseSignatureDetail,
    UnstartedToolUseStopDetail,
    UnterminatedToolUseDetail,
)
from descoped_llm_client.types import (
    Citation,
    CitationChunk,
    ContentBlock,
    FinishReason,
    FinishReasonEndTurn,
    FinishReasonFiltered,
    FinishReasonMalformedOutput,
    FinishReasonMaxTokens,
    FinishReasonPaused,
    FinishReasonStopSequence,
    FinishReasonToolUse,
    LlmResponse,
    MessageDeltaChunk,
    ModelIdChunk,
    ProviderKind,
    ProviderToolBlock,
    ProviderToolChunk,
    RedactedThinkingBlock,
    RedactedThinkingChunk,
    StreamingChunk,
    TextBlock,
    TextDeltaChunk,
    TextSignatureChunk,
    TextStopChunk,
    ThinkingBlock,
    ThinkingDeltaChunk,
    ThinkingEncryptedChunk,
    ThinkingSignatureChunk,
    ThinkingStopChunk,
    TokenUsage,
    ToolUseBlock,
    ToolUseDeltaChunk,
    ToolUseSignatureChunk,
    ToolUseStartChunk,
    ToolUseStopChunk,
    UpstreamRoute,
    UpstreamRouteChunk,
    _loads_strict_json,
)


@dataclass(slots=True)
class _ToolUseInFlight:
    id: str
    name: str
    toolset: str | None
    namespace: str | None
    args: list[str]
    signature: list[str] | None = None

    def block(self) -> ToolUseBlock:
        """The finished block: the argument deltas joined and parsed, the signature joined."""
        return ToolUseBlock(
            id=self.id,
            name=self.name,
            input=_tool_input("".join(self.args)),
            signature=None if self.signature is None else "".join(self.signature),
            toolset=self.toolset,
            namespace=self.namespace,
        )


def _extended(buffer: list[str] | None, piece: str) -> list[str]:
    """``buffer`` with ``piece`` appended; a buffer not started yet starts with it."""
    if buffer is None:
        return [piece]
    buffer.append(piece)
    return buffer


def _tool_input(raw_args: str) -> dict[str, object]:
    """The input of a finished tool use: its argument deltas joined, as a JSON object (spec
    §4.2). No arguments, or JSON ``null``, is the empty object."""
    if raw_args == "":
        return {}
    try:
        parsed = _loads_strict_json(raw_args)
    except (ValueError, RecursionError) as exc:
        raise AggregatorError(InvalidToolArgsDetail(str(exc))) from exc
    if parsed is None:  # a tool without arguments (spec §4.2)
        return {}
    if not isinstance(parsed, dict):
        raise AggregatorError(
            InvalidToolArgsDetail(f"tool input must be a JSON object, got {type(parsed).__name__}")
        )
    return parsed


def cite_last_text(content: list[ContentBlock], citation: Citation) -> None:
    """Add ``citation`` to the last text block; without one it is dropped (spec §4.2)."""
    for at in range(len(content) - 1, -1, -1):
        block = content[at]
        if isinstance(block, TextBlock):
            content[at] = replace(block, citations=(*block.citations, citation))
            return


class StreamAggregator:
    """Normative StreamAggregator state machine (spec/v0.3.md §4.2)."""

    def __init__(self) -> None:
        self._content: list[ContentBlock] = []
        self._text_buf: list[str] | None = None
        self._text_phase_buf: str | None = None
        self._text_signature_buf: list[str] | None = None
        self._citations_buf: list[Citation] = []
        self._thinking_buf: list[str] | None = None
        self._thinking_signature_buf: list[str] | None = None
        self._thinking_encrypted_buf: list[str] | None = None
        self._thinking_provider_buf: ProviderKind | None = None
        self._tool_use_buf: _ToolUseInFlight | None = None
        self._finish_reason: FinishReason | None = None
        self._usage: TokenUsage | None = None
        self._service_tier: str | None = None
        self._model_id: str | None = None
        self._upstream_route: UpstreamRoute | None = None
        self._saw_tool_use: bool = False

    def push(self, chunk: StreamingChunk) -> None:
        match chunk:
            case TextDeltaChunk(text=text, phase=phase):
                self._flush_thinking()
                # A signature closes the text before it.
                if self._text_signature_buf is not None or phase != self._text_phase_buf:
                    self._flush_text()
                    self._text_phase_buf = phase
                self._text_buf = _extended(self._text_buf, text)
            case TextSignatureChunk(signature=signature):
                self._flush_thinking()
                self._text_signature_buf = _extended(self._text_signature_buf, signature)
            case TextStopChunk():
                self._flush_text()
            case CitationChunk(citation=citation):
                self._cite(citation)
            case ThinkingDeltaChunk(text=text):
                self._flush_text()
                if (
                    self._thinking_signature_buf is not None
                    or self._thinking_encrypted_buf is not None
                ):
                    self._flush_thinking()
                self._thinking_buf = _extended(self._thinking_buf, text)
            case ThinkingSignatureChunk(provider=provider, signature=signature):
                self._flush_text()
                self._thinking_provider_buf = provider
                self._thinking_signature_buf = _extended(self._thinking_signature_buf, signature)
            case ThinkingEncryptedChunk(provider=provider, encrypted=encrypted):
                self._flush_text()
                self._thinking_provider_buf = provider
                self._thinking_encrypted_buf = _extended(self._thinking_encrypted_buf, encrypted)
            case ThinkingStopChunk():
                self._flush_thinking()
            case RedactedThinkingChunk(data=data):
                self._flush_text()
                self._flush_thinking()
                self._content.append(RedactedThinkingBlock(data=data))
            case ProviderToolChunk(provider=provider, data=tool_data):
                self._flush_text()
                self._flush_thinking()
                self._content.append(ProviderToolBlock(provider=provider, data=tool_data))
            case ToolUseStartChunk(id=id_, name=name, toolset=toolset, namespace=namespace):
                self._flush_text()
                self._flush_thinking()
                if self._tool_use_buf is not None:
                    raise AggregatorError(OverlappingToolUseStartDetail())
                self._tool_use_buf = _ToolUseInFlight(
                    id=id_, name=name, toolset=toolset, namespace=namespace, args=[]
                )
            case ToolUseDeltaChunk(partial_args=partial_args):
                self._tool_use(UnstartedToolUseDeltaDetail()).args.append(partial_args)
            case ToolUseSignatureChunk(signature=signature):
                in_flight = self._tool_use(UnstartedToolUseSignatureDetail())
                in_flight.signature = _extended(in_flight.signature, signature)
            case ToolUseStopChunk():
                in_flight = self._tool_use(UnstartedToolUseStopDetail())
                self._tool_use_buf = None
                self._content.append(in_flight.block())
                self._saw_tool_use = True
            case MessageDeltaChunk(finish_reason=fr, usage=u, service_tier=tier):
                if fr is not None:
                    self._finish_reason = fr
                if u is not None:
                    self._usage = u
                if tier is not None:
                    self._service_tier = tier
            case ModelIdChunk(model=model):
                self._model_id = model
            case UpstreamRouteChunk(route=route):
                self._upstream_route = route
            case _:
                assert_never(chunk)

    def _cite(self, citation: Citation) -> None:
        """A citation of the open text block, or else of the last one in the content."""
        if self._text_buf is not None and any(self._text_buf):
            self._citations_buf.append(citation)
        else:
            cite_last_text(self._content, citation)

    def _tool_use(
        self,
        unstarted: UnstartedToolUseDeltaDetail
        | UnstartedToolUseSignatureDetail
        | UnstartedToolUseStopDetail,
    ) -> _ToolUseInFlight:
        """The tool use in flight; a chunk of one that was never started is refused."""
        if self._tool_use_buf is None:
            raise AggregatorError(unstarted)
        return self._tool_use_buf

    def finalize(self) -> LlmResponse:
        self._flush_text()
        self._flush_thinking()

        finish_reason = self._finish_reason
        if finish_reason is None:
            raise AggregatorError(MissingFinishReasonDetail())

        if self._tool_use_buf is not None:
            match finish_reason:
                case (
                    FinishReasonMaxTokens()
                    | FinishReasonStopSequence()
                    | FinishReasonMalformedOutput()
                    | FinishReasonFiltered()
                ):
                    self._tool_use_buf = None
                case FinishReasonEndTurn() | FinishReasonToolUse() | FinishReasonPaused():
                    raise AggregatorError(UnterminatedToolUseDetail())
                case _:
                    assert_never(finish_reason)

        if self._saw_tool_use and isinstance(finish_reason, FinishReasonEndTurn):
            finish_reason = FinishReasonToolUse()

        return LlmResponse(
            content=tuple(self._content),
            finish_reason=finish_reason,
            usage=self._usage,
            model_id=self._model_id if self._model_id is not None else "",
            service_tier=self._service_tier,
            upstream_route=self._upstream_route,
        )

    def _flush_text(self) -> None:
        text = "" if self._text_buf is None else "".join(self._text_buf)
        citations = tuple(self._citations_buf)
        phase = self._text_phase_buf
        signature = None if self._text_signature_buf is None else "".join(self._text_signature_buf)
        self._text_buf = None
        self._citations_buf = []
        self._text_phase_buf = None
        self._text_signature_buf = None
        if text or signature is not None:
            self._content.append(
                TextBlock(text=text, citations=citations, phase=phase, signature=signature)
            )

    def _flush_thinking(self) -> None:
        text = "" if self._thinking_buf is None else "".join(self._thinking_buf)
        signature = (
            None if self._thinking_signature_buf is None else "".join(self._thinking_signature_buf)
        )
        encrypted = (
            None if self._thinking_encrypted_buf is None else "".join(self._thinking_encrypted_buf)
        )
        self._thinking_buf = None
        self._thinking_signature_buf = None
        self._thinking_encrypted_buf = None
        provider = self._thinking_provider_buf
        self._thinking_provider_buf = None
        if text or signature is not None or encrypted is not None:
            self._content.append(
                ThinkingBlock(
                    text=text, signature=signature, encrypted=encrypted, provider=provider
                )
            )
