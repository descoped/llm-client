---
title: Transcription
description: Turn a recording into text with the provider you already have, with word times and speakers where it has them.
order: 14
section: Core
---

# Transcription

A provider gives out a `Transcriber`, with one method: `transcribe`. It sends one recording and returns what is said in
it. It uses the provider's own credential, address, limiter, retry policy, timeouts and observer. It ends with the
provider: after the provider is closed, `transcribe` fails with `configuration`. Rust has no close, and a transcriber
there works on after the provider is dropped.

The `Transcriber` is the only sign that a provider offers speech to text: `capabilities()` is about chat. `anthropic`
gives out none, and neither does `gemini` with `gcp_adc`.

## Example

This Python program writes down a conversation, with a label for who speaks.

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
| `model` | The model | yes | yes | yes | yes |
| `audio` | The recording, as base64 data | yes | yes | yes | yes |
| | The recording, as a URL the provider fetches | refused | refused | yes | yes |
| `languages` | Optional. The languages that may be spoken, such as `en` | yes | one | one | yes |
| `vocabulary` | Optional. Names and terms to expect | yes | refused | yes | yes |
| `prompt` | Optional. A text that says what the recording is about | yes | yes | yes | refused |
| `word_timestamps` | Asks for the start and end of every word | yes | yes | yes | yes |
| `speakers` | Asks who says what | refused | refused | yes | yes |
| `provider_options` | Optional. Settings of the provider that have no field here; see [Provider options](requests.md#provider-options) | yes | yes | yes | yes |

Azure is `openai_compatible`. "Refused" means `configuration` before the network, because the provider has no field for
it. A model may still lack what its provider has a field for, and then the provider refuses the call, as `status`:
OpenAI's `gpt-transcribe` gives no word times, for example.

The data needs an `audio/*` media type without parameters. All but `gemini` also want the name of the format. llm-client
takes it from the media type, so for them it must be one of these:

| Format | Media types |
|---|---|
| MP3 | `audio/mpeg`, `audio/mp3` |
| WAV | `audio/wav`, `audio/x-wav`, `audio/wave`, `audio/vnd.wave` |
| FLAC | `audio/flac`, `audio/x-flac` |
| Ogg | `audio/ogg` |
| WebM | `audio/webm` |
| M4A | `audio/mp4`, `audio/m4a`, `audio/x-m4a` |

An unknown key, a blank `model`, an empty text in `languages`, `vocabulary` or `prompt`, and data that is empty or not
base64 also fail with `configuration`.

## Response

| `TranscriptionResponse` field | Meaning |
|---|---|
| `text` | The whole transcript. Empty when nothing is said |
| `languages` | The languages the provider heard, in its own words: `en`, `eng` and `english` all occur |
| `segments` | The parts the provider divides the transcript into, each with `text` and optional `start`, `end`, `speaker` and `language`. Empty when it gives none |
| `words` | Each with `text`, `start`, `end` and an optional `speaker`. Empty when it gives none |
| `model` | The model the provider names in its answer. Absent when it names none |
| `usage` | What the provider counted: `audio_seconds`, or `input_tokens` and `output_tokens`. Absent when it reports neither |
| `upstream_route` | `openrouter` only: the host that answered, and the cost |

Times are seconds from the start of the recording. A speaker is the provider's own label, such as `spk:0`; it names no
person. Depending on the provider it is on the segments, on the words, or on both.

## You get what you asked for

Some models ignore a request they do not understand and answer with something else. These answers fail with `parse`:

- There is text but no word times, or no speaker, when you asked for them.
- A Gemini model that does not transcribe answered as in a chat.
- Gemini stopped at its output limit, so the end is missing.

A recording the provider blocks fails with `filtered`.

llm-client cannot see a wrong or missing sentence. Listen to a sample before you rely on a model, and do not rely on the
language of a short segment.

## Long recordings

`transcribe` makes one call and never splits a recording. OpenAI's documentation gives a limit of 25 MB for a file, and
a larger one fails with the provider's refusal, as `status`. Compress the recording (MP3 is far smaller than WAV), split
it in your code, or give `gemini` and `openrouter` a URL.

A long recording takes time. The whole call must fit in `unary_deadline`, see
[Retries and timeouts](retries-and-timeouts.md#clientoptions).

## One provider, one address

On Azure a provider calls one deployment, so speech to text needs a provider of its own beside the one for chat. They
can share a [limiter](limiters.md) and an [observer](observer.md).

## Next

- [Names across languages](names.md#transcription) has the names in each language.
- [Errors](errors.md) lists every error kind.
- [Observer](observer.md) reports the length of the recordings transcribed.
