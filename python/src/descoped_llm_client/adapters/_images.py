"""The image generator of every adapter that has one (`spec/v0.1.md` §7.4): the pre-flight, the
request bodies and the answer."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, assert_never

from descoped_llm_client.adapters._call_body import (
    CallBody,
    FilePart,
    form_call_body,
    json_call_body,
)
from descoped_llm_client.adapters._common import (
    as_token_count_or_none,
    decode_base64,
    entries,
    finished_gemini_candidate,
    gemini_token_counts,
    media_url,
    non_empty_str,
    refuse_empty_texts,
)
from descoped_llm_client.egress import CallSpec, ErrorResponse, HttpEgress
from descoped_llm_client.error import _PROVIDER_CLOSED, LlmProviderError
from descoped_llm_client.observed import counted_tokens
from descoped_llm_client.provider import (
    _IMAGE_MEDIA_TYPE,
    CancellationToken,
    ImageGenerator,
    _is_blank,
)
from descoped_llm_client.types import (
    Base64Source,
    FinishReason,
    GeneratedImage,
    ImageBackground,
    ImageFormat,
    ImageRequest,
    ImageResponse,
    ImageSize,
    ImageUsage,
    ProviderKind,
    SafetyCategorySafety,
    UrlSource,
    _loads_strict_json,
)


@dataclass(frozen=True, slots=True)
class ImageConnection:
    """What the image generator uses of its provider, which keeps the only copy of the secret and
    can be closed."""

    kind: ProviderKind
    egress: HttpEgress
    is_closed: Callable[[], bool]
    url: Callable[[ImageRequest], str]
    #: The headers without `content-type`, which the body decides.
    headers: Callable[[], dict[str, str]]
    body: Callable[[ImageRequest], CallBody]
    classify_error: Callable[[ErrorResponse, str], LlmProviderError]
    read: Callable[[bytes, str], ImageResponse]


class HttpImageGenerator(ImageGenerator):
    def __init__(self, connection: ImageConnection) -> None:
        self._connection = connection

    async def generate_image(
        self,
        request: ImageRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> ImageResponse:
        connection = self._connection
        req = _preflight(connection, request, cancel)
        body = connection.body(req)
        return await connection.egress.unary(
            cancel,
            CallSpec.generate_image(req.model),
            # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
            lambda client: client.build_request(
                "POST",
                connection.url(req),
                headers={**connection.headers(), "content-type": body.content_type},
                content=body.encode(),
            ),
            lambda resp: connection.classify_error(resp, req.model),
            lambda raw_body: connection.read(raw_body, req.model),
            counted_tokens,
        )


#: The largest integer that every JSON reader holds exactly (RFC 8259 §6).
_MAX_SEED = 2**53 - 1
_BY_URL = "this provider takes an image only as base64 data, not by URL"


def _missing_fields(kind: ProviderKind) -> tuple[str, ...]:
    """What a provider has no field for; a request with one of them is refused."""
    match kind:
        case ProviderKind.OPENAI:
            return ("aspect_ratio", "resolution", "seed")
        case ProviderKind.OPENAI_COMPATIBLE:
            return ("aspect_ratio", "resolution")
        case ProviderKind.OPENROUTER:
            return ()
        case ProviderKind.GEMINI:
            return ("size", "quality", "count", "seed")
        case ProviderKind.ANTHROPIC:
            raise LlmProviderError.configuration("anthropic makes no images")
        case ProviderKind.SYSTEM_ONE:
            raise LlmProviderError.configuration("system_one makes no images")
        case _:
            assert_never(kind)


def _is_int(value: object, least: int, most: float = math.inf) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and least <= value <= most


def _preflight(
    connection: ImageConnection,
    request: ImageRequest | Mapping[str, Any],
    cancel: CancellationToken | None,
) -> ImageRequest:
    """The checks before any HTTP call, in the spec's order."""
    if cancel is not None and cancel.is_cancelled:
        raise LlmProviderError.cancelled()
    if connection.is_closed():
        raise LlmProviderError.configuration(_PROVIDER_CLOSED)
    req = request if isinstance(request, ImageRequest) else ImageRequest.from_dict(request)
    _check_request(req)
    _check_fields(connection.kind, req)
    for image in req.images:
        _check_image(connection.kind, image)
    return req


def _check_request(req: ImageRequest) -> None:
    """The fields of the request, whatever the provider."""
    refuse = LlmProviderError.configuration
    if _is_blank(req.model):
        raise refuse("request.model must not be empty")
    if not isinstance(req.prompt, str) or not req.prompt:
        raise refuse("request.prompt must be a text that is not empty")
    size = req.size
    if size is not None and not (
        isinstance(size, ImageSize) and _is_int(size.width, 1) and _is_int(size.height, 1)
    ):
        raise refuse("request.size must be an ImageSize of at least 1 pixel each way")
    refuse_empty_texts(req, ("aspect_ratio", "resolution", "quality"))
    if req.count is not None and not _is_int(req.count, 1):
        raise refuse("request.count must be an integer of at least 1")
    if req.seed is not None and not _is_int(req.seed, 0, _MAX_SEED):
        raise refuse(f"request.seed must be from 0 to {_MAX_SEED}")
    for name, kind in (("background", ImageBackground), ("output_format", ImageFormat)):
        value = getattr(req, name)
        if value is not None and not isinstance(value, kind):
            raise refuse(f"request.{name} must be an {kind.__name__}")


def _check_fields(kind: ProviderKind, req: ImageRequest) -> None:
    """Refuses a field the provider does not take."""
    for name in _missing_fields(kind):
        if getattr(req, name) is not None:
            raise LlmProviderError.configuration(f"this provider has no field for request.{name}")
    if kind is ProviderKind.GEMINI and req.output_format is ImageFormat.WEBP:
        raise LlmProviderError.configuration("gemini makes no webp")


def _check_image(kind: ProviderKind, image: Any) -> None:
    """An image to change: by URL where the provider takes one, or as base64 image data."""
    refuse = LlmProviderError.configuration
    if not isinstance(image, (Base64Source, UrlSource)):
        raise refuse("request.images must hold only Base64Source and UrlSource")
    match image:
        case UrlSource(url=url):
            if kind is ProviderKind.OPENAI_COMPATIBLE:
                raise refuse(_BY_URL)
            if _is_blank(url):
                raise refuse("the url of an image must not be empty")
        case Base64Source(media_type=media_type, data=data):
            if not isinstance(media_type, str) or not isinstance(data, str):
                raise refuse("the media_type and the data of an image must be texts")
            if _IMAGE_MEDIA_TYPE.fullmatch(media_type) is None:
                raise refuse("an image must have an image media type, such as image/png")
            if decode_base64(data) is None:
                raise refuse("the data of an image must be base64 and not empty")
        case _:
            assert_never(image)


def _common_body(request: ImageRequest) -> dict[str, Any]:
    """The fields of OpenAI's dialect, in the order a form has them."""
    size = request.size
    fields = {
        "model": request.model,
        "prompt": request.prompt,
        "size": None if size is None else f"{size.width}x{size.height}",
        "quality": request.quality,
        "background": request.background,
        "output_format": request.output_format,
        "n": request.count,
        "seed": request.seed,
    }
    return {key: value for key, value in fields.items() if value is not None}


def openai_body(request: ImageRequest) -> CallBody:
    """The body for OpenAI's own API; with images it goes to `images/edits`."""
    body = _common_body(request)
    if request.images:
        body["images"] = [{"image_url": media_url(image)} for image in request.images]
    return json_call_body(body, request.provider_options)


def compat_body(request: ImageRequest, *, response_format: bool) -> CallBody:
    """The body for another server of OpenAI's dialect: JSON, or a form when it holds images.
    ``response_format`` asks the server for the image instead of its URL; Azure's models refuse the
    field."""
    body = _common_body(request)
    if response_format:
        body["response_format"] = "b64_json"
    if not request.images:
        return json_call_body(body, request.provider_options)
    name = "image" if len(request.images) == 1 else "image[]"
    files = []
    for image in request.images:
        if isinstance(image, UrlSource):
            raise LlmProviderError.configuration(_BY_URL)
        data = decode_base64(image.data) or b""
        filename = image.media_type.lower().replace("/", ".", 1)
        files.append(FilePart(name, filename, image.media_type, data))
    fields = [(key, str(value)) for key, value in body.items()]
    return form_call_body(fields, files, request.provider_options)


def openrouter_body(request: ImageRequest, preferences: Mapping[str, Any] | None) -> CallBody:
    """``preferences`` is OpenRouter's `provider` object."""
    body = _common_body(request)
    if request.aspect_ratio is not None:
        body["aspect_ratio"] = request.aspect_ratio
    if request.resolution is not None:
        body["resolution"] = request.resolution
    if request.images:
        body["input_references"] = [
            {"type": "image_url", "image_url": {"url": media_url(image)}}
            for image in request.images
        ]
    if preferences is not None:
        body["provider"] = preferences
    return json_call_body(body, request.provider_options)


def gemini_body(request: ImageRequest) -> CallBody:
    parts: list[dict[str, Any]] = [{"text": request.prompt}]
    parts += [
        {"fileData": {"fileUri": image.url}}
        if isinstance(image, UrlSource)
        else {"inlineData": {"mimeType": image.media_type, "data": image.data}}
        for image in request.images
    ]
    image_config: dict[str, Any] = {}
    if request.aspect_ratio is not None:
        image_config["aspectRatio"] = request.aspect_ratio
    if request.resolution is not None:
        image_config["imageSize"] = request.resolution
    if request.background is not None:
        image_config["background"] = request.background.upper()
    # With TEXT beside it, a model that makes no image answers with a sentence and STOP.
    config: dict[str, Any] = {"responseModalities": ["IMAGE"]}
    if image_config:
        config["imageConfig"] = image_config
    if request.output_format is not None:
        mime_type = f"IMAGE_{request.output_format.upper()}"
        config["responseFormat"] = {"image": {"mimeType": mime_type}}
    body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": config}
    return json_call_body(body, request.provider_options)


def refused_prompt(raw_body: bytes) -> LlmProviderError | None:
    """The error of a prompt that OpenAI or Azure refuses, whatever the HTTP status."""
    try:
        val = _loads_strict_json(raw_body)
    except (ValueError, RecursionError):
        return None
    error = val.get("error") if isinstance(val, dict) else None
    match error.get("code") if isinstance(error, dict) else None:
        case "moderation_blocked" | "content_policy_violation" | "contentFilter":
            return LlmProviderError.filtered(SafetyCategorySafety())
        case _:
            return None


def read_openai_images(val: dict[str, Any]) -> ImageResponse:
    """The images in an answer of OpenAI's dialect; the caller has handled an error object."""
    output_format = val.get("output_format")
    stated = f"image/{output_format}" if output_format in ("png", "jpeg", "webp") else None
    images = [
        _image(entry.get("b64_json"), non_empty_str(entry.get("media_type")) or stated)
        for entry in entries(val.get("data"))
    ]
    found = val.get("usage")
    counts = found if isinstance(found, dict) else {}

    def count(name: str, other: str) -> int | None:
        tokens = as_token_count_or_none(counts.get(name))
        return as_token_count_or_none(counts.get(other)) if tokens is None else tokens

    return _response(
        images,
        val.get("model"),
        count("input_tokens", "prompt_tokens"),
        count("output_tokens", "completion_tokens"),
    )


def read_gemini_images(
    val: dict[str, Any], finish_reason: Callable[[Any], FinishReason]
) -> ImageResponse:
    """The images in an answer of Gemini; ``finish_reason`` maps its reasons (spec §7)."""
    content = finished_gemini_candidate(val, "image", finish_reason).get("content")
    images: list[GeneratedImage] = []
    for part in entries(content.get("parts") if isinstance(content, dict) else None):
        file = part.get("inlineData")
        # A thought is a draft.
        if part.get("thought") is not True and isinstance(file, dict):
            images.append(_image(file.get("data"), non_empty_str(file.get("mimeType"))))
    return _response(images, val.get("modelVersion"), *gemini_token_counts(val))


def _response(
    images: list[GeneratedImage], model: Any, input_tokens: int | None, output_tokens: int | None
) -> ImageResponse:
    if not images:
        raise LlmProviderError.parse("the answer has no image")
    usage = ImageUsage(input_tokens, output_tokens)
    return ImageResponse(images, non_empty_str(model), None if usage == ImageUsage() else usage)


def _image(data: Any, stated: str | None) -> GeneratedImage:
    """An image of the type the provider states, or else of the type its first bytes show."""
    decoded = decode_base64(data) if isinstance(data, str) else None
    if decoded is None:
        raise LlmProviderError.parse("an image of the answer is missing, empty or not base64")
    media_type = stated or _sniff(decoded)
    if media_type is None:
        raise LlmProviderError.parse("the answer does not say what type an image is")
    return GeneratedImage(media_type, decoded)


def _sniff(data: bytes) -> str | None:
    """The image type patterns of the WHATWG MIME Sniffing Standard, for the formats a request can
    name."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"RIFF") and data[8:14] == b"WEBPVP":
        return "image/webp"
    return None
