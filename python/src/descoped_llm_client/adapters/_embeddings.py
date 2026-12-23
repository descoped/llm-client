"""The embedder of every adapter that has one (`spec/v0.3.md` §7.2): the pre-flight, the request
bodies, the refusal of a text that is too long, and the vectors of the answer."""

from __future__ import annotations

import math
import sys
from array import array
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, assert_never

from descoped_llm_client.adapters._common import (
    as_token_count_or_none,
    decode_base64,
    json_body,
    reported,
    usage_count,
)
from descoped_llm_client.adapters._errors import openai_dialect_error, with_provider_message
from descoped_llm_client.adapters._provider_options import with_options
from descoped_llm_client.egress import (
    CallSpec,
    ErrorResponse,
    HttpEgress,
    ReadUsage,
)
from descoped_llm_client.error import _PROVIDER_CLOSED, LlmProviderError
from descoped_llm_client.observed import embed_call_usage
from descoped_llm_client.provider import CancellationToken, Embedder, _is_blank, _is_int
from descoped_llm_client.types import (
    MAX_COUNT,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingUsage,
    ProviderKind,
    TokenUsage,
    _loads_strict_json,
)


@dataclass(frozen=True, slots=True)
class EmbeddingConnection:
    """What the embedder uses of its provider, which keeps the only copy of the secret and can be
    closed."""

    kind: ProviderKind
    egress: HttpEgress
    is_closed: Callable[[], bool]
    url: Callable[[str], str]
    headers: Callable[[], dict[str, str]]
    body: Callable[[EmbeddingRequest], dict[str, Any]]
    classify_error: Callable[[ErrorResponse, str], LlmProviderError]
    read: Callable[[bytes, EmbeddingRequest], EmbeddingResponse]
    read_usage: ReadUsage


class HttpEmbedder(Embedder):
    def __init__(self, connection: EmbeddingConnection) -> None:
        self._connection = connection

    async def embed(
        self,
        request: EmbeddingRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> EmbeddingResponse:
        connection = self._connection
        req = _preflight(connection, request, cancel)
        body = connection.body(req)
        return await connection.egress.unary(
            cancel,
            CallSpec.embed(req.model, connection.read_usage),
            # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
            lambda client: client.build_request(
                "POST",
                connection.url(req.model),
                headers=connection.headers(),
                content=json_body(body),
            ),
            lambda resp: connection.classify_error(resp, req.model),
            lambda raw_body: connection.read(raw_body, req),
            embed_call_usage,
        )


def _preflight(
    connection: EmbeddingConnection,
    request: EmbeddingRequest | Mapping[str, Any],
    cancel: CancellationToken | None,
) -> EmbeddingRequest:
    """The checks before any HTTP call, in the spec's order."""
    if cancel is not None and cancel.is_cancelled:
        raise LlmProviderError.cancelled()
    if connection.is_closed():
        raise LlmProviderError.configuration(_PROVIDER_CLOSED)
    req = request if isinstance(request, EmbeddingRequest) else EmbeddingRequest.from_dict(request)
    if _is_blank(req.model):
        raise LlmProviderError.configuration("request.model must not be empty")
    if isinstance(req.inputs, (str, bytes)):
        raise LlmProviderError.configuration("request.inputs must be a list of texts, not one")
    if not req.inputs:
        raise LlmProviderError.configuration("request.inputs must not be empty")
    if not all(isinstance(text, str) for text in req.inputs):
        raise LlmProviderError.configuration("request.inputs must hold only texts")
    if not all(req.inputs):
        raise LlmProviderError.configuration("request.inputs must not hold an empty text")
    if req.dimensions is not None and not _is_int(req.dimensions, 1, MAX_COUNT):
        raise LlmProviderError.configuration(
            f"request.dimensions must be an integer from 1 to {MAX_COUNT}"
        )
    if req.input_type is not None and not _has_input_type(connection.kind):
        raise LlmProviderError.configuration("this provider has no field for request.input_type")
    if req.input_type == "":
        raise LlmProviderError.configuration("request.input_type must not be empty")
    return req


def _has_input_type(kind: ProviderKind) -> bool:
    match kind:
        case ProviderKind.OPENROUTER | ProviderKind.GEMINI:
            return True
        case (
            ProviderKind.OPENAI
            | ProviderKind.OPENAI_COMPATIBLE
            | ProviderKind.ANTHROPIC
            | ProviderKind.SYSTEM_ONE
        ):
            return False
        case _:
            assert_never(kind)


def openai_embedding_error(resp: ErrorResponse, model: str) -> LlmProviderError:
    """The error of an embeddings answer in OpenAI's dialect: a text that is too long, then the
    errors of every other operation of it."""
    return _openai_text_too_long(resp, model) or openai_dialect_error(resp, model)


def _openai_text_too_long(resp: ErrorResponse, model: str) -> LlmProviderError | None:
    """A text too long for the model, refused in OpenAI's dialect. ``type`` is absent (OpenRouter)
    or names only a bad request, and ``code`` is absent or the number of the status (OpenRouter), so
    the message decides, OpenRouter's with the provider's."""
    error: Mapping[str, Any] = _error_object(resp)
    if resp.kind is ProviderKind.OPENROUTER:
        error = with_provider_message(error)
    code, type_, message = error.get("code"), error.get("type"), error.get("message")
    named_code = isinstance(code, str) and code != ""
    named_type = type_ if isinstance(type_, str) and type_ else None
    lower = message.lower() if isinstance(message, str) else ""
    too_long = (
        resp.status == 400
        and not named_code
        and named_type in (None, "invalid_request_error")
        and ("maximum input length" in lower or "maximum context length" in lower)
    )
    return LlmProviderError.context_exceeded(model=model) if too_long else None


def gemini_text_too_long(resp: ErrorResponse, model: str) -> LlmProviderError | None:
    """A text too long for a Gemini model that was told not to cut it."""
    error = _error_object(resp)
    message = error.get("message")
    too_long = (
        resp.status == 400
        and error.get("status") == "INVALID_ARGUMENT"
        and isinstance(message, str)
        and "exceeds the maximum number of tokens" in message.lower()
    )
    return LlmProviderError.context_exceeded(model=model) if too_long else None


def _error_object(resp: ErrorResponse) -> dict[str, Any]:
    try:
        val = _loads_strict_json(resp.body.decode("utf-8", errors="replace"))
    except (ValueError, RecursionError):
        return {}
    error = val.get("error") if isinstance(val, dict) else None
    return error if isinstance(error, dict) else {}


def openai_body(
    request: EmbeddingRequest, encoding_format: str, preferences: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The body of OpenAI's dialect; ``preferences`` is OpenRouter's `provider` object."""
    body: dict[str, Any] = {
        "model": request.model,
        "input": list(request.inputs),
        "encoding_format": encoding_format,
    }
    if request.dimensions is not None:
        body["dimensions"] = request.dimensions
    if request.input_type is not None:
        body["input_type"] = request.input_type
    if preferences is not None:
        body["provider"] = preferences
    return with_options(body, request.provider_options)


def gemini_body(request: EmbeddingRequest) -> dict[str, Any]:
    """One entry per text: several texts as parts of one `content` come back as one vector."""
    # Marked deprecated by Google, but the only place that every embedding model reads.
    settings: dict[str, Any] = {}
    if request.input_type is not None:
        settings["taskType"] = request.input_type
    if request.dimensions is not None:
        settings["outputDimensionality"] = request.dimensions
    return {
        "requests": [
            with_options(
                {
                    "model": f"models/{request.model}",
                    "content": {"parts": [{"text": text}]},
                    "embedContentConfig": {"autoTruncate": False},
                    **settings,
                },
                request.provider_options,
            )
            for text in request.inputs
        ]
    }


def read_gemini_embeddings(val: dict[str, Any], request: EmbeddingRequest) -> EmbeddingResponse:
    return EmbeddingResponse(
        embeddings=vectors_in_order(val.get("embeddings"), "values", request),
        usage=embedding_usage(val.get("usageMetadata"), "promptTokenCount"),
    )


def openai_embedding_usage(answer: dict[str, Any]) -> TokenUsage | None:
    """The input tokens of an answer of OpenAI's dialect."""
    return reported(TokenUsage(usage_count(answer, "usage", "prompt_tokens")))


def gemini_embedding_usage(answer: dict[str, Any]) -> TokenUsage | None:
    """The input tokens of an answer of Gemini."""
    return reported(TokenUsage(usage_count(answer, "usageMetadata", "promptTokenCount")))


def embedding_usage(counts: Any, key: str) -> EmbeddingUsage | None:
    """The usage of a response, or None when the provider reports no count."""
    count = as_token_count_or_none(counts.get(key)) if isinstance(counts, dict) else None
    return None if count is None else EmbeddingUsage(input_tokens=count)


def vectors_in_order(entries: Any, vector_key: str, request: EmbeddingRequest) -> list[list[float]]:
    """The vectors in the order of the texts, or `parse`: a wrong vector cannot be told from a
    right one."""
    if not isinstance(entries, list):
        raise LlmProviderError.parse("the embeddings answer has no list of vectors")
    count = len(request.inputs)
    if len(entries) != count:
        raise LlmProviderError.parse(f"{len(entries)} vectors for {count} texts")
    if not all(isinstance(entry, dict) for entry in entries):
        raise LlmProviderError.parse("an entry of the embeddings answer is not an object")
    indexed = any(entry.get("index") is not None for entry in entries)
    ordered: dict[int, list[float]] = {}
    for position, entry in enumerate(entries):
        place = as_token_count_or_none(entry.get("index")) if indexed else position
        if place is None or place >= count or place in ordered:
            raise LlmProviderError.parse(
                "the index values of the vectors are not one for each text"
            )
        ordered[place] = _read_vector(entry.get(vector_key))
    vectors = [ordered[i] for i in range(count)]
    length = len(vectors[0]) if request.dimensions is None else request.dimensions
    if length == 0 or any(len(vector) != length for vector in vectors):
        raise LlmProviderError.parse(
            "the vectors are empty or of unequal length"
            if request.dimensions is None
            else f"a vector does not have the {request.dimensions} dimensions asked for"
        )
    return vectors


def _read_vector(value: Any) -> list[float]:
    """One vector: a list of numbers, or base64 of little-endian 32-bit floats."""
    floats = array("f")
    if isinstance(value, str):
        decoded = decode_base64(value)
        if decoded is None or len(decoded) % floats.itemsize != 0:
            raise LlmProviderError.parse("a vector is not base64 that holds whole 32-bit floats")
        floats.frombytes(decoded)
        if sys.byteorder == "big":
            floats.byteswap()
    elif isinstance(value, list) and all(type(n) in (int, float) for n in value):
        try:
            floats.extend(value)
        except OverflowError as exc:
            raise LlmProviderError.parse("a vector holds a value that is not finite") from exc
    else:
        raise LlmProviderError.parse("a vector is neither a list of numbers nor a base64 string")
    if not all(map(math.isfinite, floats)):
        raise LlmProviderError.parse("a vector holds a value that is not finite")
    return floats.tolist()
