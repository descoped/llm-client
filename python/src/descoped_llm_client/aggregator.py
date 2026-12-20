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
    FinishReasonMaxTokens,
    FinishReasonPaused,
    FinishReasonStopSequence,
    FinishReasonToolUse,
    LlmResponse,
    MessageDeltaChunk,
    ModelIdChunk,
    ProviderToolBlock,
    ProviderToolChunk,
    RedactedThinkingBlock,
    RedactedThinkingChunk,
    StreamingChunk,
    TextBlock,
    TextDeltaChunk,
    TextStopChunk,
    ThinkingBlock,
    ThinkingDeltaChunk,
    ThinkingEncryptedChunk,
    ThinkingSignatureChunk,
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


def cite_last_text(content: list[ContentBlock], citation: Citation) -> None:
    """Add ``citation`` to the last text block; without one it is dropped (spec §4.2)."""
    for at in range(len(content) - 1, -1, -1):
        block = content[at]
        if isinstance(block, TextBlock):
            content[at] = replace(block, citations=(*block.citations, citation))
            return


class StreamAggregator:
    """Normative StreamAggregator state machine (spec/v0.1.md §4.2)."""

    def __init__(self) -> None:
        self._content: list[ContentBlock] = []
        self._text_buf: list[str] | None = None
        self._citations_buf: list[Citation] = []
        self._thinking_buf: list[str] | None = None
        self._thinking_signature_buf: list[str] | None = None
        self._thinking_encrypted_buf: list[str] | None = None
        self._tool_use_buf: _ToolUseInFlight | None = None
        self._finish_reason: FinishReason | None = None
        self._usage: TokenUsage | None = None
        self._model_id: str | None = None
        self._upstream_route: UpstreamRoute | None = None
        self._saw_tool_use: bool = False

    def push(self, chunk: StreamingChunk) -> None:
        match chunk:
            case TextDeltaChunk(text=text):
                self._flush_thinking()
                if self._text_buf is None:
                    self._text_buf = [text]
                else:
                    self._text_buf.append(text)
            case TextStopChunk():
                self._flush_text()
            case CitationChunk(citation=citation):
                # Of the open text block, or else of the last one in the content.
                if self._text_buf is not None and any(self._text_buf):
                    self._citations_buf.append(citation)
                else:
                    cite_last_text(self._content, citation)
            case ThinkingDeltaChunk(text=text):
                self._flush_text()
                if (
                    self._thinking_signature_buf is not None
                    or self._thinking_encrypted_buf is not None
                ):
                    self._flush_thinking()
                if self._thinking_buf is None:
                    self._thinking_buf = [text]
                else:
                    self._thinking_buf.append(text)
            case ThinkingSignatureChunk(signature=signature):
                self._flush_text()
                if self._thinking_signature_buf is None:
                    self._thinking_signature_buf = [signature]
                else:
                    self._thinking_signature_buf.append(signature)
            case ThinkingEncryptedChunk(encrypted=encrypted):
                self._flush_text()
                if self._thinking_encrypted_buf is None:
                    self._thinking_encrypted_buf = [encrypted]
                else:
                    self._thinking_encrypted_buf.append(encrypted)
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
                if self._tool_use_buf is None:
                    raise AggregatorError(UnstartedToolUseDeltaDetail())
                self._tool_use_buf.args.append(partial_args)
            case ToolUseSignatureChunk(signature=signature):
                if self._tool_use_buf is None:
                    raise AggregatorError(UnstartedToolUseSignatureDetail())
                if self._tool_use_buf.signature is None:
                    self._tool_use_buf.signature = [signature]
                else:
                    self._tool_use_buf.signature.append(signature)
            case ToolUseStopChunk():
                if self._tool_use_buf is None:
                    raise AggregatorError(UnstartedToolUseStopDetail())
                in_flight = self._tool_use_buf
                self._tool_use_buf = None
                raw_args = "".join(in_flight.args)
                if raw_args == "":
                    parsed_input: dict[str, object] = {}
                else:
                    try:
                        parsed = _loads_strict_json(raw_args)
                    except (ValueError, RecursionError) as exc:
                        raise AggregatorError(InvalidToolArgsDetail(str(exc))) from exc
                    if parsed is None:  # a tool without arguments (spec §4.2)
                        parsed = {}
                    if not isinstance(parsed, dict):
                        raise AggregatorError(
                            InvalidToolArgsDetail(
                                f"tool input must be a JSON object, got {type(parsed).__name__}"
                            )
                        )
                    parsed_input = parsed
                sig = None if in_flight.signature is None else "".join(in_flight.signature)
                self._content.append(
                    ToolUseBlock(
                        id=in_flight.id,
                        name=in_flight.name,
                        input=parsed_input,
                        signature=sig,
                        toolset=in_flight.toolset,
                        namespace=in_flight.namespace,
                    )
                )
                self._saw_tool_use = True
            case MessageDeltaChunk(finish_reason=fr, usage=u):
                if fr is not None:
                    self._finish_reason = fr
                if u is not None:
                    self._usage = u
            case ModelIdChunk(model=model):
                self._model_id = model
            case UpstreamRouteChunk(route=route):
                self._upstream_route = route
            case _:
                assert_never(chunk)

    def finalize(self) -> LlmResponse:
        self._flush_text()
        self._flush_thinking()

        finish_reason = self._finish_reason
        if finish_reason is None:
            raise AggregatorError(MissingFinishReasonDetail())

        if self._tool_use_buf is not None:
            match finish_reason:
                case FinishReasonMaxTokens() | FinishReasonStopSequence() | FinishReasonFiltered():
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
            usage=self._usage if self._usage is not None else TokenUsage(),
            model_id=self._model_id if self._model_id is not None else "",
            upstream_route=self._upstream_route,
        )

    def _flush_text(self) -> None:
        if self._text_buf is not None:
            text = "".join(self._text_buf)
            citations = tuple(self._citations_buf)
            self._text_buf = None
            self._citations_buf = []
            if text:
                self._content.append(TextBlock(text=text, citations=citations))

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
        if text or signature is not None or encrypted is not None:
            self._content.append(ThinkingBlock(text=text, signature=signature, encrypted=encrypted))
