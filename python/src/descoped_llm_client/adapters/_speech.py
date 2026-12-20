"""The speech generator of every adapter that has one (`spec/v0.1.md` §7.5): the pre-flight, the
request bodies and the answer."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, assert_never

from descoped_llm_client.adapters._call_body import CallBody, json_call_body
from descoped_llm_client.adapters._common import (
    decode_base64,
    entries,
    finished_gemini_candidate,
    gemini_token_counts,
    non_empty_str,
)
from descoped_llm_client.egress import CallSpec, ErrorResponse, HttpEgress
from descoped_llm_client.error import LlmProviderError
from descoped_llm_client.observed import counted_tokens
from descoped_llm_client.provider import CancellationToken, SpeechGenerator, _is_blank
from descoped_llm_client.types import (
    FinishReason,
    ProviderKind,
    SpeechFormat,
    SpeechRequest,
    SpeechResponse,
    SpeechUsage,
)


@dataclass(frozen=True, slots=True)
class SpeechConnection:
    """What the speech generator uses of its provider, which keeps the only copy of the secret and
    can be closed."""

    kind: ProviderKind
    egress: HttpEgress
    is_closed: Callable[[], bool]
    url: Callable[[SpeechRequest], str]
    #: The headers without `content-type`, which the body decides.
    headers: Callable[[], dict[str, str]]
    body: Callable[[SpeechRequest], CallBody]
    classify_error: Callable[[ErrorResponse, str], LlmProviderError]
    read: Callable[[str | None, bytes, SpeechRequest], SpeechResponse]


class HttpSpeechGenerator(SpeechGenerator):
    def __init__(self, connection: SpeechConnection) -> None:
        self._connection = connection

    async def generate_speech(
        self,
        request: SpeechRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> SpeechResponse:
        connection = self._connection
        req = _preflight(connection, request, cancel)
        content_type, content = connection.body(req)
        url = connection.url(req)
        return await connection.egress.unary_typed(
            cancel,
            CallSpec.generate_speech(req.model),
            lambda client: client.build_request(
                "POST",
                url,
                headers={**connection.headers(), "content-type": content_type},
                content=content,
            ),
            lambda resp: connection.classify_error(resp, req.model),
            lambda answer_type, raw_body: connection.read(answer_type, raw_body, req),
            counted_tokens,
        )


def _preflight(
    connection: SpeechConnection,
    request: SpeechRequest | Mapping[str, Any],
    cancel: CancellationToken | None,
) -> SpeechRequest:
    """The checks before any HTTP call, in the spec's order."""
    refuse = LlmProviderError.configuration
    if cancel is not None and cancel.is_cancelled:
        raise LlmProviderError.cancelled()
    if connection.is_closed():
        raise refuse("provider has been closed")
    req = request if isinstance(request, SpeechRequest) else SpeechRequest.from_dict(request)
    if _is_blank(req.model):
        raise refuse("request.model must not be empty")
    if not isinstance(req.input, str) or not req.input:
        raise refuse("request.input must be a text that is not empty")
    if not isinstance(req.format, SpeechFormat):
        raise refuse("request.format must be a SpeechFormat")
    for name in ("voice", "instructions"):
        text = getattr(req, name)
        if text is not None and (not isinstance(text, str) or not text):
            raise refuse(f"request.{name} must be a text that is not empty")
    speed = req.speed
    if speed is not None and not (
        isinstance(speed, int | float)
        and not isinstance(speed, bool)
        and math.isfinite(speed)
        and speed > 0
    ):
        raise refuse("request.speed must be a finite number above 0")
    if speed is not None and connection.kind is ProviderKind.GEMINI:
        raise refuse(
            "this provider has no field for request.speed; ask for a pace in request.instructions"
        )
    return req


def openai_speech_body(request: SpeechRequest, preferences: Any) -> CallBody:
    """The body of `openai_compatible` and OpenRouter; ``preferences`` is OpenRouter's
    ``provider`` object."""
    body: dict[str, Any] = {
        "model": request.model,
        "input": request.input,
        "response_format": request.format.value,
    }
    for name, value in (
        ("voice", request.voice),
        ("instructions", request.instructions),
        ("speed", request.speed),
        ("provider", preferences),
    ):
        if value is not None:
            body[name] = value
    return json_call_body(body, request.provider_options)


def _gemini_format(format: SpeechFormat) -> str:
    match format:
        case SpeechFormat.WAV:
            return "AUDIO_WAV"
        case SpeechFormat.PCM:
            return "AUDIO_L16"
        case SpeechFormat.MP3:
            return "AUDIO_MP3"
        case _:
            assert_never(format)


def _format_type(format: SpeechFormat) -> str:
    """The media type of a format, for an answer that does not state one."""
    match format:
        case SpeechFormat.WAV:
            return "audio/wav"
        case SpeechFormat.PCM:
            return "audio/pcm"
        case SpeechFormat.MP3:
            return "audio/mpeg"
        case _:
            assert_never(format)


def gemini_speech_body(request: SpeechRequest) -> CallBody:
    part: dict[str, Any] = {"text": request.input}
    if request.instructions is not None:
        part["speechMetadata"] = {"style": request.instructions}
    config: dict[str, Any] = {"responseModalities": ["AUDIO"]}
    if request.voice is not None:
        config["speechConfig"] = {
            "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": request.voice}}
        }
    config["responseFormat"] = {"audio": {"mimeType": _gemini_format(request.format)}}
    body = {"contents": [{"role": "user", "parts": [part]}], "generationConfig": config}
    return json_call_body(body, request.provider_options)


def read_audio(
    content_type: str | None,
    raw: bytes,
    format: SpeechFormat,
    upstream_error: Callable[[dict[str, Any]], LlmProviderError],
) -> SpeechResponse:
    """Reads an answer of OpenAI's dialect: the body is the audio, and its ``Content-Type`` says
    what it is. A body not stated as audio that is a JSON object with a top-level ``error``
    object is the upstream failure of spec §7, which ``upstream_error`` classifies as on every
    other call of the dialect."""
    stated = (content_type or "").strip()
    essence = stated.split(";", 1)[0].strip().lower()
    if not essence.startswith("audio/"):
        error = _json_object(raw).get("error")
        if isinstance(error, dict):
            raise upstream_error(error)
    # RFC 9110 §8.3: what a recipient assumes without a type.
    if essence in ("", "application/octet-stream"):
        media_type = _format_type(format)
    elif essence.startswith("audio/"):
        media_type = stated
    else:
        raise LlmProviderError.parse(f"the answer is {essence}, not audio")
    if not raw:
        raise LlmProviderError.parse("the answer has no audio")
    return SpeechResponse(raw, media_type)


def _json_object(raw: bytes) -> dict[str, Any]:
    """The body as a JSON object, or an empty one when it is not one."""
    try:
        val = json.loads(raw.decode("utf-8"))
    except ValueError:
        return {}
    return val if isinstance(val, dict) else {}


def read_gemini_speech(
    val: dict[str, Any], finish_reason: Callable[[Any], FinishReason]
) -> SpeechResponse:
    """Reads an answer of Gemini; ``finish_reason`` maps its reasons (spec §7)."""
    content = finished_gemini_candidate(val, "speech", finish_reason).get("content")
    files = [
        file
        for part in entries(content.get("parts") if isinstance(content, dict) else None)
        if isinstance(file := part.get("inlineData"), dict)
    ]
    if len(files) != 1:
        raise LlmProviderError.parse(f"the answer has {len(files)} parts with audio, not one")
    media_type = non_empty_str(files[0].get("mimeType"))
    if media_type is None:
        raise LlmProviderError.parse("the answer does not say what type the audio is")
    data = files[0].get("data")
    audio = decode_base64(data) if isinstance(data, str) else None
    if audio is None:
        raise LlmProviderError.parse("the audio of the answer is missing, empty or not base64")
    usage = SpeechUsage(*gemini_token_counts(val))
    return SpeechResponse(
        audio,
        media_type,
        non_empty_str(val.get("modelVersion")),
        None if usage == SpeechUsage() else usage,
    )
