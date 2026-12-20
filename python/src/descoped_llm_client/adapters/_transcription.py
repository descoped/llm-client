"""The transcriber of every adapter that has one (`spec/v0.1.md` §7.3): the pre-flight, the request
bodies and the answer."""

from __future__ import annotations

import base64
import re
import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, assert_never

from descoped_llm_client.adapters._common import (
    as_token_count_or_none,
    json_body,
    non_empty_str,
    sum_token_counts,
)
from descoped_llm_client.egress import CallSpec, ErrorResponse, HttpEgress, parse_proto_seconds
from descoped_llm_client.error import LlmProviderError
from descoped_llm_client.observed import transcribe_call_usage
from descoped_llm_client.provider import CancellationToken, Transcriber, _is_blank
from descoped_llm_client.types import (
    Base64Source,
    FinishReason,
    FinishReasonFiltered,
    FinishReasonMaxTokens,
    ProviderKind,
    TranscriptionRequest,
    TranscriptionResponse,
    TranscriptionUsage,
    TranscriptSegment,
    TranscriptWord,
    UrlSource,
    _loads_strict_json,
)


@dataclass(frozen=True, slots=True)
class Recording:
    """Base64 data after the pre-flight."""

    media_type: str
    base64: str
    data: bytes


#: The content type of a request body, and the body.
Body = tuple[str, bytes]


@dataclass(frozen=True, slots=True)
class TranscriptionConnection:
    """What the transcriber uses of its provider, which keeps the only copy of the secret and can be
    closed."""

    kind: ProviderKind
    egress: HttpEgress
    is_closed: Callable[[], bool]
    url: Callable[[str], str]
    #: The headers without `content-type`, which the body decides.
    headers: Callable[[], dict[str, str]]
    body: Callable[[TranscriptionRequest, Recording | UrlSource], Body]
    classify_error: Callable[[ErrorResponse, str], LlmProviderError]
    read: Callable[[bytes, str], TranscriptionResponse]


class HttpTranscriber(Transcriber):
    def __init__(self, connection: TranscriptionConnection) -> None:
        self._connection = connection

    async def transcribe(
        self,
        request: TranscriptionRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> TranscriptionResponse:
        connection = self._connection
        req, audio = _preflight(connection, request, cancel)
        content_type, content = connection.body(req, audio)
        url = connection.url(req.model)
        return await connection.egress.unary(
            cancel,
            CallSpec.transcribe(req.model),
            lambda client: client.build_request(
                "POST",
                url,
                headers={**connection.headers(), "content-type": content_type},
                content=content,
            ),
            lambda resp: connection.classify_error(resp, req.model),
            lambda raw_body: _complete(req, connection.read(raw_body, req.model)),
            transcribe_call_usage,
        )


@dataclass(frozen=True, slots=True)
class _Fields:
    """The fields a provider takes; a request with another one is refused."""

    url: bool
    one_language: bool
    vocabulary: bool
    prompt: bool
    speakers: bool


def _fields_of(kind: ProviderKind) -> _Fields:
    match kind:
        case ProviderKind.OPENAI:
            return _Fields(
                url=False, one_language=False, vocabulary=True, prompt=True, speakers=False
            )
        case ProviderKind.OPENAI_COMPATIBLE:
            return _Fields(
                url=False, one_language=True, vocabulary=False, prompt=True, speakers=False
            )
        case ProviderKind.OPENROUTER:
            return _Fields(url=True, one_language=True, vocabulary=True, prompt=True, speakers=True)
        case ProviderKind.GEMINI:
            return _Fields(
                url=True, one_language=False, vocabulary=True, prompt=False, speakers=True
            )
        case ProviderKind.ANTHROPIC:
            raise LlmProviderError.configuration("anthropic has no speech to text")
        case _:
            assert_never(kind)


_AUDIO_TYPE = re.compile(r"audio/[a-z0-9!#$&\-^_.+]+", re.IGNORECASE | re.ASCII)


def _preflight(
    connection: TranscriptionConnection,
    request: TranscriptionRequest | Mapping[str, Any],
    cancel: CancellationToken | None,
) -> tuple[TranscriptionRequest, Recording | UrlSource]:
    """The checks before any HTTP call, in the spec's order."""
    refuse = LlmProviderError.configuration
    if cancel is not None and cancel.is_cancelled:
        raise LlmProviderError.cancelled()
    if connection.is_closed():
        raise refuse("provider has been closed")
    req = (
        request
        if isinstance(request, TranscriptionRequest)
        else TranscriptionRequest.from_dict(request)
    )
    if _is_blank(req.model):
        raise refuse("request.model must not be empty")
    for name, texts in (("languages", req.languages), ("vocabulary", req.vocabulary)):
        if isinstance(texts, (str, bytes)):
            raise refuse(f"request.{name} must be a list of texts, not one")
        if not all(isinstance(text, str) and text for text in texts):
            raise refuse(f"request.{name} must hold only non-empty texts")
    if req.prompt is not None and not isinstance(req.prompt, str):
        raise refuse("request.prompt must be a text")
    if req.prompt == "":
        raise refuse("request.prompt must not be empty")
    fields = _fields_of(connection.kind)
    if fields.one_language and len(req.languages) > 1:
        raise refuse("this provider takes one language")
    if not fields.vocabulary and req.vocabulary:
        raise refuse("this provider has no field for request.vocabulary")
    if not fields.prompt and req.prompt is not None:
        raise refuse("this provider has no field for request.prompt")
    if not fields.speakers and req.speakers:
        raise refuse("this provider has no field for request.speakers")
    audio = req.audio
    if not isinstance(audio, (Base64Source, UrlSource)):
        raise refuse("request.audio must be a Base64Source or a UrlSource")
    match audio:
        case UrlSource(url=url):
            if not fields.url:
                raise refuse("this provider takes a recording only as base64 data, not by URL")
            if _is_blank(url):
                raise refuse("the url of a recording must not be empty")
            return req, audio
        case Base64Source(media_type=media_type, data=data):
            if not isinstance(media_type, str) or not isinstance(data, str):
                raise refuse("the media_type and the data of a recording must be texts")
            if _AUDIO_TYPE.fullmatch(media_type) is None:
                raise refuse("a recording must have an audio media type, such as audio/wav")
            if connection.kind is not ProviderKind.GEMINI and _audio_format(media_type) is None:
                raise refuse(
                    "this provider reads the format from the file name, and the recording's media "
                    "type has none"
                )
            return req, Recording(media_type, data, _decode(data))
        case _:
            assert_never(audio)


def _decode(data: str) -> bytes:
    try:
        decoded = base64.b64decode(data, validate=True)
    except ValueError:
        decoded = b""
    # The decoder takes a text with bits left over, which no encoder writes.
    if not decoded or base64.b64encode(decoded).decode() != data:
        raise LlmProviderError.configuration("the data of a recording must be base64 and not empty")
    return decoded


def _audio_format(media_type: str) -> str | None:
    """The ending of a file of this media type, which is also OpenRouter's `format`."""
    match media_type.lower():
        case "audio/mpeg" | "audio/mp3":
            return "mp3"
        case "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave":
            return "wav"
        case "audio/flac" | "audio/x-flac":
            return "flac"
        case "audio/ogg":
            return "ogg"
        case "audio/webm":
            return "webm"
        case "audio/mp4" | "audio/m4a" | "audio/x-m4a":
            return "m4a"
        case _:
            return None


def openai_body(
    request: TranscriptionRequest, audio: Recording | UrlSource, language_field: str
) -> Body:
    """The `multipart/form-data` body (RFC 7578) of OpenAI's dialect; ``language_field`` is
    `languages[]` (OpenAI) or `language`."""
    if isinstance(audio, UrlSource):
        raise LlmProviderError.configuration(
            "this provider takes a recording only as base64 data, not by URL"
        )
    fields = [("model", request.model)]
    if request.prompt is not None:
        fields.append(("prompt", request.prompt))
    fields += [(language_field, language) for language in request.languages]
    fields += [("keywords[]", word) for word in request.vocabulary]
    if request.word_timestamps:
        fields += [("response_format", "verbose_json"), ("timestamp_granularities[]", "word")]
    boundary = secrets.token_hex(32)
    head = "".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
        for name, value in fields
    )
    file = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="audio.{_audio_format(audio.media_type)}"\r\n'
        f"Content-Type: {audio.media_type}\r\n\r\n"
    )
    try:
        start = (head + file).encode()
    except UnicodeEncodeError:
        start = b""
    if not start:
        raise LlmProviderError.configuration("request is not encodable: UnicodeEncodeError")
    content = b"".join((start, audio.data, f"\r\n--{boundary}--\r\n".encode()))
    return f"multipart/form-data; boundary={boundary}", content


def openrouter_body(
    request: TranscriptionRequest,
    audio: Recording | UrlSource,
    preferences: Mapping[str, Any] | None,
) -> Body:
    """``preferences`` is OpenRouter's `provider` object."""
    body: dict[str, Any] = {
        "model": request.model,
        "input_audio": (
            {"url": audio.url}
            if isinstance(audio, UrlSource)
            else {"data": audio.base64, "format": _audio_format(audio.media_type)}
        ),
    }
    if request.languages:
        body["language"] = request.languages[0]
    if request.vocabulary:
        body["keyterms"] = list(request.vocabulary)
    if request.prompt is not None:
        body["prompt"] = request.prompt
    if request.word_timestamps or request.speakers:
        body["response_format"] = "verbose_json"
    if request.word_timestamps:
        body["timestamp_granularities"] = ["word"]
    if request.speakers:
        body["diarize"] = True
    if preferences is not None:
        body["provider"] = preferences
    return "application/json", json_body(body)


def gemini_body(request: TranscriptionRequest, audio: Recording | UrlSource) -> Body:
    part: dict[str, Any] = (
        {"fileData": {"fileUri": audio.url}}
        if isinstance(audio, UrlSource)
        else {"inlineData": {"mimeType": audio.media_type, "data": audio.base64}}
    )
    config: dict[str, Any] = {}
    if request.languages:
        config["languageCodes"] = list(request.languages)
    if request.vocabulary:
        config["customVocabulary"] = list(request.vocabulary)
    if request.word_timestamps:
        config["wordTimestamp"] = True
    if request.speakers:
        config["diarization"] = True
    return "application/json", json_body(
        {
            "contents": [{"role": "user", "parts": [part]}],
            "generationConfig": {"audioTranscriptionConfig": config},
        }
    )


def read_answer(raw_body: bytes) -> dict[str, Any]:
    try:
        val = _loads_strict_json(raw_body)
    except (ValueError, RecursionError) as exc:
        raise LlmProviderError.parse(f"invalid transcription JSON: {exc}") from exc
    if not isinstance(val, dict):
        raise LlmProviderError.parse("the transcription answer is not a JSON object")
    return val


def read_openai_transcript(val: dict[str, Any]) -> TranscriptionResponse:
    """The transcript in an answer of OpenAI's dialect; the caller has handled an error object."""
    text = val.get("text")
    if not isinstance(text, str):
        raise LlmProviderError.parse("the transcription answer has no text")
    codes = [non_empty_str(entry.get("code")) for entry in _entries(val.get("languages"))]
    languages = [code for code in codes if code is not None]
    language = non_empty_str(val.get("language"))
    if not languages and language is not None:
        languages = [language]
    segments: list[TranscriptSegment] = []
    for entry in _entries(val.get("segments")):
        said = entry.get("text")
        if not isinstance(said, str):
            raise LlmProviderError.parse("a segment has no text")
        segments.append(
            TranscriptSegment(
                text=said,
                start=_seconds(entry.get("start")),
                end=_seconds(entry.get("end")),
                speaker=_speaker(entry),
            )
        )
    words = [
        _word(entry, _seconds(entry.get("start")), _seconds(entry.get("end")), _speaker(entry))
        for entry in _entries(val.get("words"))
    ]
    counts = val.get("usage")
    counts = counts if isinstance(counts, dict) else {}
    return TranscriptionResponse(
        text=text,
        languages=languages,
        segments=segments,
        words=words,
        model=non_empty_str(val.get("model")),
        usage=_usage(
            _non_negative(counts.get("seconds")),
            as_token_count_or_none(counts.get("input_tokens")),
            as_token_count_or_none(counts.get("output_tokens")),
        ),
    )


def parse_gemini_transcript(
    raw_body: bytes, finish_reason: Callable[[Any], FinishReason]
) -> TranscriptionResponse:
    """The transcript in an answer of Gemini; ``finish_reason`` maps its reasons (spec §7)."""
    val = read_answer(raw_body)
    candidates = _entries(val.get("candidates"))
    candidate = candidates[0] if candidates else {}
    reason = candidate.get("finishReason")
    if not candidates:
        feedback = val.get("promptFeedback")
        reason = non_empty_str(feedback.get("blockReason")) if isinstance(feedback, dict) else None
        if reason is None:
            raise LlmProviderError.parse("the transcription answer has no candidate")
    finish = finish_reason(reason)
    if isinstance(finish, FinishReasonFiltered):
        raise LlmProviderError.filtered(finish.reason)
    if isinstance(finish, FinishReasonMaxTokens):
        raise LlmProviderError.parse("the transcript is cut off at the model's output limit")
    content = candidate.get("content")
    segments: list[TranscriptSegment] = []
    words: list[TranscriptWord] = []
    for part in _entries(content.get("parts") if isinstance(content, dict) else None):
        heard = part.get("audioTranscription")
        if not isinstance(heard, dict):
            if non_empty_str(part.get("text")) is not None:
                raise LlmProviderError.parse(
                    "the model answered with text instead of a transcript: it does not transcribe"
                )
            continue
        speaker = non_empty_str(heard.get("speakerLabel"))
        segments.append(
            TranscriptSegment(
                text=non_empty_str(heard.get("text")) or "",
                speaker=speaker,
                language=non_empty_str(heard.get("languageCode")),
            )
        )
        words += [
            _word(
                entry,
                parse_proto_seconds(entry.get("startOffset")),
                parse_proto_seconds(entry.get("endOffset")),
                speaker,
            )
            for entry in _entries(heard.get("words"))
        ]
    metadata = val.get("usageMetadata")
    counts = metadata if isinstance(metadata, dict) else {}
    return TranscriptionResponse(
        text=" ".join(segment.text for segment in segments if segment.text),
        languages=list(dict.fromkeys(s.language for s in segments if s.language is not None)),
        segments=segments,
        words=words,
        model=non_empty_str(val.get("modelVersion")),
        usage=_usage(
            None,
            _sum_of(counts, "promptTokenCount", "toolUsePromptTokenCount"),
            _sum_of(counts, "candidatesTokenCount", "thoughtsTokenCount"),
        ),
    )


def _complete(
    request: TranscriptionRequest, response: TranscriptionResponse
) -> TranscriptionResponse:
    """Refuses a transcript without what was asked for: a server may ignore a field it does not
    know."""
    if response.text and request.word_timestamps and not response.words:
        raise LlmProviderError.parse("the transcript has no word times, which were asked for")
    if (
        response.text
        and request.speakers
        and all(part.speaker is None for part in (*response.segments, *response.words))
    ):
        raise LlmProviderError.parse("the transcript names no speaker, which was asked for")
    return response


def _entries(value: Any) -> list[dict[str, Any]]:
    """The objects of a list; another entry is an object without fields, so what it lacks is
    refused."""
    if not isinstance(value, list):
        return []
    return [entry if isinstance(entry, dict) else {} for entry in value]


def _seconds(value: Any) -> float | None:
    """Seconds as a JSON number; None when there is none."""
    if value is None:
        return None
    seconds = _non_negative(value)
    if seconds is None:
        raise LlmProviderError.parse("a time of the transcript is no time")
    return seconds


def _non_negative(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return None
    try:
        return float(value)
    except OverflowError:
        return None


def _word(
    entry: dict[str, Any], start: float | None, end: float | None, speaker: str | None
) -> TranscriptWord:
    text = non_empty_str(entry.get("word"))
    if text is None or start is None or end is None:
        raise LlmProviderError.parse("a word of the transcript lacks its text or a time")
    return TranscriptWord(text=text, start=start, end=end, speaker=speaker)


def _speaker(entry: dict[str, Any]) -> str | None:
    """The provider's label, or else its number for the speaker."""
    label = non_empty_str(entry.get("speaker_label")) or non_empty_str(entry.get("speaker"))
    number = as_token_count_or_none(entry.get("speaker"))
    return str(number) if label is None and number is not None else label


def _sum_of(counts: Mapping[str, Any], *names: str) -> int | None:
    """The sum of the named counts, or None when there is none of them."""
    found = [as_token_count_or_none(counts.get(name)) for name in names]
    present = [count for count in found if count is not None]
    return sum_token_counts(*present) if present else None


def _usage(
    audio_seconds: float | None, input_tokens: int | None, output_tokens: int | None
) -> TranscriptionUsage | None:
    usage = TranscriptionUsage(audio_seconds, input_tokens, output_tokens)
    return None if usage == TranscriptionUsage() else usage
