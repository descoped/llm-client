"""The comparison's client in Python. README.md says what every client does."""

import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from descoped_llm_client import (
    ApiKeyCredential,
    AttemptEndEvent,
    CallEndEvent,
    ClientOptions,
    DecisionRequest,
    EmbeddingRequest,
    ImageRequest,
    LlmProviderError,
    LlmRequest,
    NoRetry,
    Provider,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    ReasoningField,
    SpeechRequest,
    TranscriptionRequest,
    collect_stream,
    create_provider,
    speech_chunk_to_dict,
    streaming_chunk_to_dict,
)


class Seen:
    """What one case reports besides its result."""

    def __init__(self) -> None:
        self.chunks: list[Any] = []
        self.events: list[Any] = []

    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        self.events.append(asdict(event))

    def on_call_end(self, event: CallEndEvent) -> None:
        fields = asdict(event)
        # An empty vendor is left out of the JSON form, which asdict does not know.
        if event.usage is not None:
            fields["usage"] = event.usage.to_dict()
        self.events.append(fields)


def decoded(kind: Any, request: Any) -> Any:
    try:
        return kind.from_dict(request)
    except (ValueError, TypeError) as error:
        raise LlmProviderError.configuration(str(error)) from None


async def call(provider: Provider, operation: str, request: Any, seen: Seen) -> Any:
    if operation == "list_models":
        return [model.to_dict() for model in await provider.list_models()]
    if operation == "unary":
        chat = decoded(LlmRequest, request)
        return (await provider.chat().dispatch(chat)).to_dict()
    if operation == "stream":
        chat = decoded(LlmRequest, request)
        stream = await provider.chat().dispatch_stream(chat)
        response = await collect_stream(
            stream, lambda chunk: seen.chunks.append(streaming_chunk_to_dict(chunk))
        )
        return response.to_dict()
    if operation == "embed":
        texts = decoded(EmbeddingRequest, request)
        return (await provider.embedder().embed(texts)).to_dict()
    if operation == "decide":
        question = decoded(DecisionRequest, request)
        return (await provider.decider().decide(question)).to_dict()
    if operation == "transcribe":
        audio = decoded(TranscriptionRequest, request)
        return (await provider.transcriber().transcribe(audio)).to_dict()
    if operation == "generate_image":
        image = decoded(ImageRequest, request)
        return (await provider.image_generator().generate_image(image)).to_dict()
    speech = decoded(SpeechRequest, request)
    if operation == "generate_speech":
        return (await provider.speech_generator().generate_speech(speech)).to_dict()
    assert operation == "generate_speech_stream"
    async with await provider.speech_generator().generate_speech_stream(speech) as parts:
        async for part in parts:
            seen.chunks.append(speech_chunk_to_dict(part))
    return None


async def run(case: dict[str, Any], url: str) -> dict[str, Any]:
    seen = Seen()
    profile = case["profile"]
    field = profile.get("reasoning_field")
    try:
        provider = create_provider(
            ProviderProfile.create(
                ProviderProfileParams(
                    id=profile["id"],
                    kind=ProviderKind(profile["kind"]),
                    base_url=f"{url}/{case['id']}{profile.get('base_url_suffix', '')}",
                    api_version=profile.get("api_version"),
                    deployment=profile.get("deployment"),
                    reasoning_field=ReasoningField(field) if field else None,
                )
            ),
            ApiKeyCredential(case["key"]) if case["key"] else None,
            ClientOptions(observer=seen, retry_policy=NoRetry()),
        )
        async with provider:
            result = await call(provider, case["operation"], case["request"], seen)
        report = {"result": result}
    except LlmProviderError as error:
        report = {"error": error.to_dict()}
    except Exception as error:
        report = {"crash": repr(error)}
    return {"id": case["id"], **report, "chunks": seen.chunks, "events": seen.events}


async def main() -> None:
    url, cases = sys.argv[1:]
    with Path(cases).open() as lines:
        for line in lines:
            print(json.dumps(await run(json.loads(line), url)))


asyncio.run(main())
