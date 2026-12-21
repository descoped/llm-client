"""The chat of every adapter (`spec/v0.1.md` §2.5): the checks before any HTTP call, in the
spec's order, then the adapter's own request and answer."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from descoped_llm_client.egress import ChunkStream
from descoped_llm_client.error import _PROVIDER_CLOSED, LlmProviderError
from descoped_llm_client.provider import (
    CancellationToken,
    Chat,
    coerce_request,
    preflight_check,
)
from descoped_llm_client.types import (
    ChatCapability,
    LlmRequest,
    LlmResponse,
    ProviderAuthMode,
    ProviderKind,
)


@dataclass(frozen=True, slots=True)
class ChatConnection:
    """What the chat uses of its provider, which keeps the only copy of the secret and can be
    closed."""

    kind: ProviderKind
    auth_mode: ProviderAuthMode
    capabilities: frozenset[ChatCapability]
    min_output_tokens: int
    is_closed: Callable[[], bool]
    #: Sends a request that passed the pre-flight and reads the answer.
    send: Callable[[LlmRequest, CancellationToken | None], Awaitable[LlmResponse]]
    #: Opens the stream of a request that passed the pre-flight.
    open_stream: Callable[[LlmRequest, CancellationToken | None], Awaitable[ChunkStream]]


class HttpChat(Chat):
    def __init__(self, connection: ChatConnection) -> None:
        self._connection = connection

    def capabilities(self) -> frozenset[ChatCapability]:
        return self._connection.capabilities

    def min_output_tokens(self) -> int:
        return self._connection.min_output_tokens

    async def dispatch(
        self,
        request: LlmRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> LlmResponse:
        req = self._preflight(request, streaming=False, cancel=cancel)
        return await self._connection.send(req, cancel)

    async def dispatch_stream(
        self,
        request: LlmRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> ChunkStream:
        req = self._preflight(request, streaming=True, cancel=cancel)
        return await self._connection.open_stream(req, cancel)

    def _preflight(
        self,
        request: LlmRequest | Mapping[str, Any],
        *,
        streaming: bool,
        cancel: CancellationToken | None,
    ) -> LlmRequest:
        """Cancellation, then a closed provider, then the pre-flight guards (spec §2.5)."""
        if cancel is not None and cancel.is_cancelled:
            raise LlmProviderError.cancelled()
        connection = self._connection
        if connection.is_closed():
            raise LlmProviderError.configuration(_PROVIDER_CLOSED)
        req = coerce_request(request)
        preflight_check(self, connection.kind, connection.auth_mode, req, streaming, cancel)
        return req
