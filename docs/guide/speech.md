---
title: Text-to-speech
description: >-
  Synthesize unary or streaming speech audio as WAV, raw 16-bit PCM, MP3, Opus, AAC or FLAC through an existing
  provider.
order: 16
section: Core
---

# Text-to-speech

Supported providers expose a `SpeechGenerator` with `generate_speech` and `generate_speech_stream` for text-to-speech
synthesis. It inherits the parent provider's credentials, base URL, limiter, retry policy, timeouts, and observer. Its
lifecycle is bound to the provider: calling it after closing the provider fails with `configuration`. Rust has no
explicit close method, and a `SpeechGenerator` there remains usable after the provider handle is dropped.

`openai_compatible`, `openrouter`, and `gemini` expose a `SpeechGenerator`. `openai` returns none because all models of
its HTTP speech endpoint are deprecated and their replacement supports only realtime sessions. `anthropic`,
`system_one`, and `gemini` with `gcp_adc` also return none.

## Example

This Python example synthesizes speech with Gemini and writes a WAV file.

```python
import asyncio
import os
from pathlib import Path

from descoped_llm_client import SpeechFormat, SpeechRequest, gemini


async def main() -> None:
    request = SpeechRequest(
        "gemini-3.8-flash-lite-tts",
        "Your order has shipped and will arrive on Tuesday.",
        SpeechFormat.WAV,
        voice="Kore",
        instructions="Say it warmly",
    )
    async with gemini(os.environ["GEMINI_API_KEY"]) as provider:
        generator = provider.speech_generator()
        if generator is None:
            raise SystemExit("this provider has no text to speech")
        speech = await generator.generate_speech(request)

    Path("shipped.wav").write_bytes(speech.audio)
    print(speech.media_type, speech.model, speech.usage)


asyncio.run(main())
```

```text
audio/wav gemini-3.8-flash-lite-tts SpeechUsage(input_tokens=11, output_tokens=80)
```

## Request

| `SpeechRequest` field | Meaning | `openai_compatible`, `openrouter` | `gemini` |
|---|---|---|---|
| `model` | Target TTS model identifier | `model` | path parameter |
| `input` | Input text to synthesize | `input` | text part |
| `format` | `wav`, `pcm` (headerless 16-bit samples), `mp3`, `opus` (in an Ogg container), `aac` or `flac`; required because provider defaults differ | `response_format` | `responseFormat.audio.mimeType`; `opus`, `aac` and `flac` are rejected |
| `voice` | Optional. Provider-specific voice identifier | `voice` | `prebuiltVoiceConfig.voiceName` |
| `instructions` | Optional. Delivery guidance (tone, pace, accent) | `instructions` | `speechMetadata.style` |
| `speed` | Optional. Playback speed multiplier (`1` = default pace) | `speed` | rejected |
| `provider_options` | Optional. Escape hatch for provider-specific parameters; see [Provider options](requests.md#provider-options) | yes | yes |

Azure uses the `openai_compatible` adapter. Gemini has no `speed` wire field and rejects it with `configuration` during
preflight; specify speaking pace in `instructions` instead. It also rejects `opus`, `aac` and `flac` with
`configuration` before any network call, because the Gemini API defines no value for them. All other formats are sent; a
model that does not support the format returns HTTP `400` (`status`).

Preflight also rejects unknown keys, a blank `model`, an empty `input`, `voice`, or `instructions`, and a non-positive
or non-finite `speed` with `configuration`.

Model support for optional parameters varies: models may silently ignore `voice`, `instructions`, or `speed`, or reject
them with HTTP `400` (`status`).

## Response

| `SpeechResponse` field | Meaning |
|---|---|
| `audio` | Non-empty synthesized audio bytes |
| `media_type` | Provider-reported MIME type including parameters, such as `audio/pcm;rate=24000` |
| `model` | `gemini` only: responding model identifier |
| `usage` | `gemini` only: `input_tokens` and `output_tokens`, each omitted when unreported |

`media_type` parameters carry the sample rate, channel count, and encoding needed to decode raw `pcm`. Gemini labels
`pcm` output as `audio/l16` while emitting 16-bit little-endian samples, even though RFC 2586 defines `L16` as
big-endian.

`openai_compatible` and `openrouter` return raw audio in the HTTP response body. If `Content-Type` is absent or
`application/octet-stream` (RFC 9110 §8.3), `media_type` falls back to the type of the requested format: `audio/wav`,
`audio/pcm`, `audio/mpeg`, `audio/ogg` for `opus`, `audio/aac`, or `audio/flac`. Non-audio responses and empty bodies
fail closed with `parse`.

Gemini responses truncated at the output limit, reported as [malformed](responses.md#malformed-output), missing audio,
containing multiple audio parts, or carrying invalid base64 fail with `parse`. Safety-blocked Gemini responses fail with
`filtered`.

## Streaming

`generate_speech_stream` accepts the same `SpeechRequest` and streams audio chunks as they are synthesized, reducing
time to first chunk (TTFC). A valid stream yields one or more `audio` chunks followed by a single `end` chunk.

```python
import asyncio
import os
from pathlib import Path

from descoped_llm_client import SpeechAudioChunk, SpeechEndChunk, SpeechFormat, SpeechRequest, gemini


async def main() -> None:
    request = SpeechRequest("gemini-3.8-flash-lite-tts", "Your order has shipped.", SpeechFormat.PCM)
    audio = bytearray()
    async with gemini(os.environ["GEMINI_API_KEY"]) as provider:
        generator = provider.speech_generator()
        if generator is None:
            raise SystemExit("this provider has no text to speech")
        async with await generator.generate_speech_stream(request) as stream:
            async for chunk in stream:
                match chunk:
                    case SpeechAudioChunk(data=data):
                        audio += data
                    case SpeechEndChunk(usage=usage):
                        print(len(audio), "bytes", usage)

    Path("shipped.pcm").write_bytes(audio)


asyncio.run(main())
```

```text
60960 bytes SpeechUsage(input_tokens=6, output_tokens=32)
```

| Chunk | Fields |
|---|---|
| `audio` | `data` (non-empty audio byte slice) and `media_type` (same semantics as `SpeechResponse`) |
| `end` | `model` and `usage` (same semantics as `SpeechResponse`); emitted once after at least one `audio` chunk |

Concatenating `audio` chunks in arrival order reproduces the audio stream. Chunk boundaries depend on network framing
and are not aligned to audio frames.

- `openai_compatible` and `openrouter` stream HTTP response body chunks incrementally. Responses with a non-audio
  `Content-Type` are buffered and fail identically to `generate_speech`.
- `gemini` streams each event-stream audio payload. Streaming `wav` is rejected with `configuration` during preflight
  because Gemini wraps only the first chunk in a WAV header and emits raw PCM thereafter; use `pcm` or `mp3`.
- Retries occur only before `2xx` response headers arrive. Mid-stream truncation fails with `http`, streams ending
  without audio fail with `parse`, and idle periods exceeding `stream_idle` fail with `upstream_timeout`. Chunks
  received before an error are delivered before it.
- Closing the stream early cancels the in-flight request. The [observer](observer.md) reports the operation as
  `generate_speech_stream`, with the time to the first `audio` chunk in `ttft_ms`.

## Providers

| Provider | Observed behaviour |
|---|---|
| `gemini` | Supports `wav`, `pcm` and `mp3`; preview models return HTTP `400` for unsupported formats. `voice` is optional; unknown voices return HTTP `400`. |
| `openrouter` (Google models) | Supports `wav` and `pcm` only (`mp3` returns HTTP `400`). `voice` is required; omitting it returns HTTP `400`. |
| `llama-server` (Qwen3-TTS) | Supports `wav` and `pcm` only. Ignores `voice` and `instructions`, and rejects `speed` with HTTP `400`. |

`llama-server` caps synthesis at 41 seconds and returns HTTP `200` with truncated audio. Validate output duration or
chunk long inputs client-side when complete playback is required.

## Local TTS servers

`openai_compatible` also connects to local TTS servers. This example synthesizes speech with Qwen3-TTS on
`llama-server`:

```python
import asyncio

from descoped_llm_client import SpeechFormat, SpeechRequest, openai_compatible


async def main() -> None:
    async with openai_compatible("http://127.0.0.1:18095") as provider:
        generator = provider.speech_generator()
        assert generator is not None
        request = SpeechRequest("qwen3-tts", "Hello from a server of my own.", SpeechFormat.PCM)
        speech = await generator.generate_speech(request)
    print(speech.media_type, len(speech.audio))


asyncio.run(main())
```

```text
audio/pcm;rate=24000;encoding=signed-int;bits=16 99840
```

## Timeouts and size limits

Speech synthesis typically takes longer than chat completion. `generate_speech` is bounded by `unary_deadline` (see
[Retries and timeouts](retries-and-timeouts.md#clientoptions)) and accepts `2xx` response bodies up to 256 MiB.
`generate_speech_stream` has no overall call deadline; `awaiting_response` bounds the time to response headers and
`stream_idle` bounds the time between body bytes on the wire.

## Next

- [Names across languages](names.md#text-to-speech) lists the names in each language.
- [Transcription](transcription.md) converts speech audio back to text.
- [Errors](errors.md) lists every error kind.
