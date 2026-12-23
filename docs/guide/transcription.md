---
title: Transcription
description: Transcribe audio to text with optional word timestamps and speaker diarization via an existing provider.
order: 14
section: Core
---

# Transcription

Supported providers expose a `Transcriber` with a single `transcribe` method that converts an audio recording into text.
It inherits the parent provider's credentials, base URL, limiter, retry policy, timeouts, and observer. Its lifecycle is
bound to the provider: calling `transcribe` after closing the provider fails with `configuration`. Rust has no explicit
close method, and a `Transcriber` there remains usable after the provider handle is dropped.

`transcriber()` is the sole indicator of speech-to-text support; the chat's `capabilities()` does not report it.
`anthropic`, `system_one`, and `gemini` with `gcp_adc` return no transcriber.

## Example

This Python example transcribes a WAV recording with speaker diarization enabled.

```python
import asyncio
import base64
import os
from pathlib import Path

from descoped_llm_client import Base64Source, TranscriptionRequest, gemini


async def main() -> None:
    audio = base64.b64encode(Path("meeting.wav").read_bytes()).decode()
    request = TranscriptionRequest(
        "gemini-transcribe-1",
        Base64Source(media_type="audio/wav", data=audio),
        vocabulary=["Ben", "Anna"],
        speakers=True,
    )
    async with gemini(os.environ["GEMINI_API_KEY"]) as provider:
        transcriber = provider.transcriber()
        if transcriber is None:
            raise SystemExit("this provider has no speech to text")
        transcript = await transcriber.transcribe(request)

    for segment in transcript.segments:
        print(f"{segment.speaker}: {segment.text}")


asyncio.run(main())
```

```text
spk:0: Good morning, Ben.
spk:0: Did you read the report?
spk:1: Yes, Anna. The numbers look fine to me.
spk:0: Great. Then we send it today.
```

## Request

| `TranscriptionRequest` field | Meaning | `openai` | `openai_compatible` | `openrouter` | `gemini` |
|---|---|---|---|---|---|
| `model` | Target transcription model identifier | yes | yes | yes | yes |
| `audio` | Audio recording as base64 data | yes | yes | yes | yes |
| | Audio recording as a provider-fetched URL | rejected | rejected | yes | yes |
| `languages` | Optional. Expected spoken language hints (for example `en`) | yes | one only | one only | yes |
| `vocabulary` | Optional. Domain terms and proper nouns to bias recognition | yes | rejected | yes | yes |
| `prompt` | Optional. Context string describing the recording | yes | yes | yes | rejected |
| `word_timestamps` | Request per-word start and end timestamps | yes | yes | yes | yes |
| `speakers` | Request speaker diarization labels | rejected | rejected | yes | yes |
| `provider_options` | Optional. Escape hatch for provider-specific parameters; see [Provider options](requests.md#provider-options) | yes | yes | yes | yes |

Azure uses the `openai_compatible` adapter. "Rejected" denotes a preflight `configuration` error before any network
call because the provider lacks a matching wire field. Individual models may still reject fields supported by their
provider with HTTP `400` (`status`). For example, OpenAI's `gpt-transcribe` does not return word timestamps.

Audio inputs require a bare `audio/*` media type without parameters. Every adapter except `gemini` derives the container
format name from the media type and requires one of the following:

| Format | Media types |
|---|---|
| MP3 | `audio/mpeg`, `audio/mp3` |
| WAV | `audio/wav`, `audio/x-wav`, `audio/wave`, `audio/vnd.wave` |
| FLAC | `audio/flac`, `audio/x-flac` |
| Ogg | `audio/ogg` |
| WebM | `audio/webm` |
| M4A | `audio/mp4`, `audio/m4a`, `audio/x-m4a` |

Preflight also rejects unknown keys, a blank `model`, empty strings in `languages`, `vocabulary`, or `prompt`, and empty
or invalid base64 audio with `configuration`.

## Response

| `TranscriptionResponse` field | Meaning |
|---|---|
| `text` | Full transcript text; empty when no speech is detected |
| `languages` | Provider-reported detected languages in vendor format (`en`, `eng`, `english`, etc.) |
| `segments` | Transcript segments with `text` and optional `start`, `end`, `speaker`, and `language`; empty when not reported |
| `words` | Word entries with `text`, `start`, `end`, and optional `speaker`; empty when not reported |
| `model` | Model identifier, when reported by the provider |
| `usage` | `audio_seconds`, or `input_tokens` and `output_tokens`; absent if neither is reported |
| `upstream_route` | `openrouter` only: settled cost and provider receipt; see [Routing metadata](responses.md#routing-metadata) |

Timestamps are measured in seconds from the start of the recording. Speaker identifiers are opaque provider labels (such
as `spk:0`), not personal names, and appear on segments, words, or both depending on the provider.

## Strict output validation

Adapters reject responses that silently omit requested annotations or fail to produce a valid transcript. The following
conditions fail closed with `parse`:

- Non-empty transcript text lacking word timestamps when `word_timestamps` was requested, or lacking speaker labels when
  `speakers` was requested.
- Conversational text instead of a transcript from a Gemini model without transcription support.
- A Gemini response truncated at its output token limit or reported as [malformed](responses.md#malformed-output).

Audio blocked by provider safety filters fails with `filtered`.

Output validation verifies structure rather than transcription accuracy; evaluate model accuracy on representative audio
samples and avoid relying on language detection for short segments.

## Long recordings and chunking

`transcribe` performs a single HTTP request and never splits audio files. OpenAI enforces a 25 MB upload limit; larger
payloads fail upstream with `status`. Compress audio (for example MP3 instead of WAV), split recordings client-side, or
pass a URL on `gemini` and `openrouter`.

Large recordings increase processing latency; ensure `unary_deadline` accommodates the full call duration (see
[Retries and timeouts](retries-and-timeouts.md#clientoptions)).

## Single base URL per provider

On Azure OpenAI, each provider instance targets a single deployment, so speech-to-text requires a separate provider
instance from chat. Separate providers can share a [limiter](limiters.md) and an [observer](observer.md).

## Next

- [Names across languages](names.md#transcription) lists the names in each language.
- [Errors](errors.md) lists every error kind.
- [Observer](observer.md) reports transcribed audio duration via `audio_seconds`.
