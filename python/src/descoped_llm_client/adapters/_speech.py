"""The speech generator of every adapter that has one (`spec/v0.3.md` §7.5): the pre-flight, the
request bodies and the answer, whole or as a stream."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, assert_never

from descoped_llm_client.adapters._call_body import CallBody, json_call_body
from descoped_llm_client.adapters._common import (
    decode_base64,
    entries,
    finished_gemini_candidate,
    gemini_token_counts,
    merge_counts,
    no_answer,
    non_empty_str,
    read_gemini_candidate,
    refuse_empty_texts,
    reported,
)
from descoped_llm_client.adapters._errors import openai_dialect_error, refuse_upstream_error
from descoped_llm_client.egress import (
    CallSpec,
    Decoder,
    ErrorResponse,
    HttpEgress,
    HttpSpeechStream,
    ReadUsage,
    SseDecoder,
)
from descoped_llm_client.error import _PROVIDER_CLOSED, LlmProviderError
from descoped_llm_client.observed import counted_tokens
from descoped_llm_client.provider import (
    CancellationToken,
    SpeechGenerator,
    SpeechStream,
    _is_blank,
)
from descoped_llm_client.sse import SseEvent
from descoped_llm_client.types import (
    FinishReason,
    ProviderKind,
    SpeechAudioChunk,
    SpeechChunk,
    SpeechEndChunk,
    SpeechFormat,
    SpeechRequest,
    SpeechResponse,
    SpeechUsage,
    TokenUsage,
    _loads_strict_json,
    is_finite,
)

#: The parse error of an answer, whole or streamed, that holds no audio.
_NO_AUDIO = "the answer has no audio"


@dataclass(frozen=True, slots=True)
class SpeechStreaming:
    """How a provider streams speech (spec §7.5, "Streaming")."""

    url: Callable[[SpeechRequest], str]
    #: The headers without `content-type`, which the body decides.
    headers: Callable[[], dict[str, str]]
    #: The reader of the body of a `2xx` head with this `Content-Type` (None when it has none), or
    #: None when the head says the answer is not audio: that body is then read whole and fails as
    #: `generate_speech` fails on it.
    decoder: Callable[[str | None, SpeechRequest], Decoder[SpeechChunk] | None]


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
    read_usage: ReadUsage
    streaming: SpeechStreaming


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
        body = connection.body(req)
        return await connection.egress.unary_typed(
            cancel,
            CallSpec.generate_speech(req.model, connection.read_usage),
            # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
            lambda client: client.build_request(
                "POST",
                connection.url(req),
                headers={**connection.headers(), "content-type": body.content_type},
                content=body.encode(),
            ),
            lambda resp: connection.classify_error(resp, req.model),
            lambda answer_type, raw_body: connection.read(answer_type, raw_body, req),
            counted_tokens,
        )

    async def generate_speech_stream(
        self,
        request: SpeechRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> SpeechStream:
        connection = self._connection
        req = _preflight(connection, request, cancel)
        if connection.kind is ProviderKind.GEMINI and req.format is SpeechFormat.WAV:
            raise LlmProviderError.configuration(
                "this provider cannot stream wav: the first piece of its stream is a whole WAV "
                "file and every later piece raw samples; ask for pcm or mp3"
            )
        streaming = connection.streaming
        body = connection.body(req)
        call = CallSpec.generate_speech_stream(req.model)
        egress = connection.egress
        head = await egress.stream(
            cancel,
            call,
            # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
            lambda client: client.build_request(
                "POST",
                streaming.url(req),
                headers={**streaming.headers(), "content-type": body.content_type},
                content=body.encode(),
            ),
            lambda resp: connection.classify_error(resp, req.model),
        )
        answer_type = head.content_type
        decoder = streaming.decoder(answer_type, req)
        if decoder is None:

            def refuse(raw_body: bytes) -> LlmProviderError:
                try:
                    connection.read(answer_type, raw_body, req)
                except LlmProviderError as error:
                    return error
                return LlmProviderError.parse("the answer is not audio")

            await egress.refuse_stream(cancel, call, head, refuse)
        return HttpSpeechStream(
            head,
            egress.decode_stream(head, (), cancel, decoder),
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
        raise refuse(_PROVIDER_CLOSED)
    req = request if isinstance(request, SpeechRequest) else SpeechRequest.from_dict(request)
    if _is_blank(req.model):
        raise refuse("request.model must not be empty")
    if not isinstance(req.input, str) or not req.input:
        raise refuse("request.input must be a text that is not empty")
    if not isinstance(req.format, SpeechFormat):
        raise refuse("request.format must be a SpeechFormat")
    refuse_empty_texts(req, ("voice", "instructions"))
    _check_speed(connection.kind, req.speed)
    return req


def _check_speed(kind: ProviderKind, speed: Any) -> None:
    """request.speed: a finite number above 0, on a provider that has a field for it."""
    if speed is None:
        return
    if not (
        isinstance(speed, int | float)
        and not isinstance(speed, bool)
        and is_finite(speed)
        and speed > 0
    ):
        raise LlmProviderError.configuration("request.speed must be a finite number above 0")
    if kind is ProviderKind.GEMINI:
        raise LlmProviderError.configuration(
            "this provider has no field for request.speed; ask for a pace in request.instructions"
        )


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
    """Gemini's name of an audio format; it has none for every format."""
    match format:
        case SpeechFormat.WAV:
            return "AUDIO_WAV"
        case SpeechFormat.PCM:
            return "AUDIO_L16"
        case SpeechFormat.MP3:
            return "AUDIO_MP3"
        case SpeechFormat.OPUS | SpeechFormat.AAC | SpeechFormat.FLAC:
            raise LlmProviderError.configuration(
                f"this provider cannot make {format.value}; ask for wav, pcm or mp3"
            )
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
        case SpeechFormat.OPUS:
            return "audio/ogg"
        case SpeechFormat.AAC:
            return "audio/aac"
        case SpeechFormat.FLAC:
            return "audio/flac"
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


def _essence(content_type: str | None) -> str:
    """The type and subtype of a media type, in lower case (RFC 9110 §8.3.1)."""
    return (content_type or "").strip().split(";", 1)[0].strip().lower()


def audio_type(content_type: str | None, format: SpeechFormat) -> str | None:
    """The media type the head of an answer of OpenAI's dialect gives the audio, or None when the
    head says the answer is not audio."""
    essence = _essence(content_type)
    # RFC 9110 §8.3: what a recipient assumes without a type.
    if essence in ("", "application/octet-stream"):
        return _format_type(format)
    if essence.startswith("audio/"):
        return (content_type or "").strip()
    return None


def read_audio(
    content_type: str | None,
    raw: bytes,
    request: SpeechRequest,
    kind: ProviderKind,
) -> SpeechResponse:
    """Reads an answer of OpenAI's dialect: the body is the audio, and its ``Content-Type`` says
    what it is. A body not stated as audio that is a JSON object with a top-level ``error``
    object is the upstream failure of spec §7, classified as on every other call of the
    dialect."""
    essence = _essence(content_type)
    if not essence.startswith("audio/"):
        refuse_upstream_error(
            kind,
            _json_object(raw).get("error"),
            lambda resp: openai_dialect_error(resp, request.model),
        )
    media_type = audio_type(content_type, request.format)
    if media_type is None:
        raise LlmProviderError.parse(f"the answer is {essence}, not audio")
    if not raw:
        raise LlmProviderError.parse(_NO_AUDIO)
    return SpeechResponse(raw, media_type)


def audio_decoder(content_type: str | None, format: SpeechFormat) -> AudioDecoder | None:
    """The reader of a stream of OpenAI's dialect whose head has this ``Content-Type``; None when
    the head says the answer is not audio."""
    media_type = audio_type(content_type, format)
    return None if media_type is None else AudioDecoder(media_type)


class AudioDecoder:
    """Reads the body of an answer of OpenAI's dialect as audio of one media type: each piece of
    bytes is one audio chunk as it is read."""

    def __init__(self, media_type: str) -> None:
        self._media_type = media_type
        self._heard = False

    def push(self, data: bytes) -> list[SpeechChunk]:
        if not data:
            return []
        self._heard = True
        return [SpeechAudioChunk(data, self._media_type)]

    def finish(self) -> list[SpeechChunk]:
        if not self._heard:
            raise LlmProviderError.parse(_NO_AUDIO)
        return [SpeechEndChunk()]

    def usage(self) -> None:
        """Audio states no usage."""
        return None


def _json_object(raw: bytes) -> dict[str, Any]:
    """The body as a JSON object, or an empty one when it is not one."""
    try:
        val = _loads_strict_json(raw)
    except (ValueError, RecursionError):
        return {}
    return val if isinstance(val, dict) else {}


def read_gemini_speech(
    val: dict[str, Any], finish_reason: Callable[[str], FinishReason]
) -> SpeechResponse:
    """Reads an answer of Gemini; ``finish_reason`` maps its reasons (spec §7)."""
    files = _inline_data(finished_gemini_candidate(val, "speech", finish_reason))
    if len(files) != 1:
        raise LlmProviderError.parse(f"the answer has {len(files)} parts with audio, not one")
    audio, media_type = _read_audio_part(files[0])
    return SpeechResponse(
        audio, media_type, non_empty_str(val.get("modelVersion")), _speech_usage(val)
    )


def _inline_data(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    """The ``inlineData`` of each part of a Gemini candidate."""
    content = candidate.get("content")
    return [
        file
        for part in entries(content.get("parts") if isinstance(content, dict) else None)
        if isinstance(file := part.get("inlineData"), dict)
    ]


def _read_audio_part(file: dict[str, Any]) -> tuple[bytes, str]:
    """The bytes and the media type of one Gemini ``inlineData`` part."""
    media_type = non_empty_str(file.get("mimeType"))
    if media_type is None:
        raise LlmProviderError.parse("the answer does not say what type the audio is")
    data = file.get("data")
    audio = decode_base64(data) if isinstance(data, str) else None
    if audio is None:
        raise LlmProviderError.parse("the audio of the answer is missing, empty or not base64")
    return audio, media_type


def _speech_usage(val: dict[str, Any]) -> SpeechUsage | None:
    """The tokens of a Gemini answer; None when it counts none."""
    usage = SpeechUsage(*gemini_token_counts(val))
    return None if usage == SpeechUsage() else usage


class GeminiSpeechEvents:
    """Reads Gemini's ``streamGenerateContent`` events: each ``inlineData`` part is a piece of the
    audio, and the last ``modelVersion`` and the counts of all ``usageMetadata`` are the end
    chunk's.

    ``finish_reason`` maps Gemini's reasons (spec §7); ``refuse_error`` refuses an event whose
    ``error`` is an object."""

    def __init__(
        self,
        finish_reason: Callable[[str], FinishReason],
        refuse_error: Callable[[object], None],
    ) -> None:
        self._finish_reason = finish_reason
        self._refuse_error = refuse_error
        self._model: str | None = None
        self._usage: dict[str, Any] = {}
        self._heard = False
        self._finished = False

    def decoder(self) -> SseDecoder[SpeechChunk]:
        return SseDecoder(self, self._end)

    def usage(self) -> TokenUsage | None:
        return reported(TokenUsage(*gemini_token_counts({"usageMetadata": self._usage})))

    def translate(self, ev: SseEvent) -> Iterator[SpeechChunk]:
        data = ev.data.strip()
        if not data:
            return
        try:
            val = _loads_strict_json(data)
        except (ValueError, RecursionError) as exc:
            raise LlmProviderError.parse(f"invalid Gemini SSE JSON: {exc}") from exc
        if not isinstance(val, dict):
            raise LlmProviderError.parse("a Gemini SSE event is not a JSON object")
        # Before anything that can fail: an event that fails states its usage too (spec §6.5).
        if isinstance(usage := val.get("usageMetadata"), dict):
            self._usage = merge_counts(self._usage, usage)
        self._refuse_error(val.get("error"))
        model = non_empty_str(val.get("modelVersion"))
        if model is not None:
            self._model = model
        if "candidates" not in val and "promptFeedback" not in val:
            return
        candidate, finished = read_gemini_candidate(val, "speech", self._finish_reason)
        # An event that fails gives none of its audio (spec §7).
        chunks = [SpeechAudioChunk(*_read_audio_part(file)) for file in _inline_data(candidate)]
        self._finished = self._finished or finished
        self._heard = self._heard or bool(chunks)
        yield from chunks

    def _end(self) -> list[SpeechChunk]:
        if not self._heard:
            raise LlmProviderError.parse(_NO_AUDIO)
        if not self._finished:
            raise no_answer("speech", "finishReason")
        return [SpeechEndChunk(self._model, _speech_usage({"usageMetadata": self._usage}))]
