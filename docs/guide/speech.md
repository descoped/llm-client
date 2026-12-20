---
title: Text to speech
description: Read a text aloud with the provider you already have, as WAV, raw 16-bit samples or MP3.
order: 16
section: Core
---

# Text to speech

A provider gives out a `SpeechGenerator`, with one method: `generate_speech`. It reads a text aloud and returns the
audio. It uses the provider's own credential, address, limiter, retry policy, timeouts and observer. It ends with the
provider: after the provider is closed, `generate_speech` fails with `configuration`. Rust has no close, and a speech
generator there works on after the provider is dropped.

`openai_compatible`, `openrouter` and `gemini` give one out. `openai` gives none: every model of OpenAI's speech
endpoint is deprecated, and the model it names in their place works only over a live session. `anthropic` gives none,
and neither does `gemini` with `gcp_adc`.

## Example

This Python program reads a sentence aloud with Gemini and saves it as a WAV file.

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
| `model` | The model | `model` | in the path |
| `input` | The text to read | `input` | the text part |
| `format` | `wav`, `pcm` (16-bit samples without a header) or `mp3`. Required: the providers' defaults differ | `response_format` | `responseFormat.audio.mimeType` |
| `voice` | Optional. The provider's name for a voice | `voice` | `prebuiltVoiceConfig.voiceName` |
| `instructions` | Optional. How to speak: tone, pace, accent | `instructions` | `speechMetadata.style` |
| `speed` | Optional. How fast, `1` being the model's own pace | `speed` | refused |
| `provider_options` | Optional. Settings of the provider that have no field here; see [Provider options](requests.md#provider-options) | yes | yes |

Azure is `openai_compatible`. Gemini has no field for `speed`: it fails with `configuration` before the network. Ask for
a pace in `instructions` instead.

An unknown key, a blank `model`, an empty `input`, an empty `voice` or `instructions`, and a `speed` that is not a
number above 0 also fail with `configuration`.

The rest is the model's to decide, and models differ. A model may ignore `voice`, `instructions` or `speed` without a
sign, or refuse them with a `400`, which fails as `status`.

## Response

| `SpeechResponse` field | Meaning |
|---|---|
| `audio` | The bytes of the audio. Never empty |
| `media_type` | The type the provider states, with its parameters, such as `audio/pcm;rate=24000` |
| `model` | `gemini` only: the model that answered |
| `usage` | `gemini` only: `input_tokens` and `output_tokens`, each absent when it does not count it |

`media_type` says how to play `pcm`: its parameters hold the sample rate and, where the provider states them, the
channels and the encoding. Gemini answers `pcm` as `audio/l16` with 16-bit little-endian samples, although RFC 2586
defines `L16` as big-endian.

`openai_compatible` and `openrouter` send the audio as the body of the answer. When the answer has no `Content-Type`, or
`application/octet-stream`, `media_type` is the type of the format asked for: `audio/wav`, `audio/pcm` or `audio/mpeg`
(RFC 9110 §8.3). An answer of another type than audio, or without audio, fails with `parse`.

A Gemini answer that is cut off at the output limit, has no audio or more than one piece of it, or audio that is not
base64 fails with `parse`. A Gemini answer stopped for safety fails with `filtered`.

## Streaming

`generate_speech_stream` takes the same request and gives the audio while the model makes it, so playback can start
before the text is read to the end. The stream is a series of `audio` chunks and then one `end` chunk.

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
| `audio` | `data`, a piece of the audio, never empty; `media_type`, as in `SpeechResponse` |
| `end` | `model` and `usage`, as in `SpeechResponse`; sent once, after at least one `audio` chunk |

The pieces joined in order are the audio. How the audio is cut into pieces depends on the network, so do not count
on their sizes.

- `openai_compatible` and `openrouter` stream the body of the answer as it arrives. An answer whose head is not audio
  is read whole and fails as `generate_speech` fails on it.
- `gemini` streams each piece of its event stream. It cannot stream `wav`: its first piece is a whole WAV file and every
  later one raw samples, so `wav` is refused with `configuration` before any call. Ask for `pcm` or `mp3`.
- Retries happen only before the head of the answer. A body cut off fails with `http`, a stream that ends without
  audio with `parse`, and a pause longer than `stream_idle` with `upstream_timeout`. Chunks that came before an error
  reach you before it.
- Closing the stream early ends the call. The observer reports it as `generate_speech_stream`, with the time to the
  first audio.

## Providers

| Provider | What a live call showed |
|---|---|
| `gemini` | `wav`, `pcm` and `mp3`. A request without `voice` works. An unknown voice is a `400` |
| `openrouter` with a Google model | `wav` and `pcm` only: `mp3` is a `400`. `voice` is required: without it the call is a `400` |
| `llama-server` with Qwen3-TTS | `wav` and `pcm` only. It ignores `voice` and `instructions`, and refuses `speed` with a `400` |

`llama-server` reads at most 41 seconds of a text and answers `200` for the part it read. Check the length of the audio
when the whole text matters, or send a long text in parts.

## A server of your own

`openai_compatible` reaches a speech server on your own machine. This reads a sentence with Qwen3-TTS in `llama-server`:

```python
import asyncio

from descoped_llm_client import SpeechFormat, SpeechRequest, openai_compatible


async def main() -> None:
    async with openai_compatible("http://127.0.0.1:18095") as provider:
        generator = provider.speech_generator()
        request = SpeechRequest("qwen3-tts", "Hello from a server of my own.", SpeechFormat.PCM)
        speech = await generator.generate_speech(request)
    print(speech.media_type, len(speech.audio))


asyncio.run(main())
```

```text
audio/pcm;rate=24000;encoding=signed-int;bits=16 99840
```

## Time and size

Audio takes longer than a chat answer. The whole `generate_speech` call must fit in `unary_deadline`, see
[Retries and timeouts](retries-and-timeouts.md#clientoptions), and a `2xx` body may be up to 256 MiB. A stream has no
deadline for the whole call: `awaiting_response` bounds the wait for its head and `stream_idle` each pause.

## Next

- [Names across languages](names.md#text-to-speech) has the names in each language.
- [Transcription](transcription.md) turns audio back into text.
- [Errors](errors.md) lists every error kind.
