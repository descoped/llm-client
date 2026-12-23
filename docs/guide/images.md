---
title: Images
description: Generate and edit images through an existing provider or local OpenAI-compatible diffusion server.
order: 15
section: Core
---

# Images

Supported providers expose an `ImageGenerator` with a single `generate_image` method for text-to-image generation and
image editing. It inherits the parent provider's credentials, base URL, limiter, retry policy, timeouts, and observer.
Its lifecycle is bound to the provider: calling `generate_image` after closing the provider fails with `configuration`.
Rust has no explicit close method, and an `ImageGenerator` there remains usable after the provider handle is dropped.

`image_generator()` is the sole indicator of image support; the chat's `capabilities()` does not report it.
`anthropic`, `system_one`, and `gemini` with `gcp_adc` return no image generator.

## Example

This Python example generates an image and submits a follow-up edit request.

```python
import asyncio
import base64
import os
from dataclasses import replace
from pathlib import Path

from descoped_llm_client import Base64Source, ImageFormat, ImageRequest, openai


async def main() -> None:
    request = ImageRequest(
        "gpt-image-2.5-flare",
        "A red bicycle against a white wall, as a flat illustration",
        quality="low",
        output_format=ImageFormat.JPEG,
    )
    async with openai(os.environ["OPENAI_API_KEY"]) as provider:
        generator = provider.image_generator()
        if generator is None:
            raise SystemExit("this provider makes no images")

        image = (await generator.generate_image(request)).images[0]
        Path("red.jpg").write_bytes(image.data)

        source = Base64Source(
            media_type=image.media_type,
            data=base64.b64encode(image.data).decode(),
        )
        edit = replace(request, prompt="Make the bicycle blue", images=[source])
        image = (await generator.generate_image(edit)).images[0]
        Path("blue.jpg").write_bytes(image.data)

    print(image.media_type)


asyncio.run(main())
```

```text
image/jpeg
```

Image generation is stateless across calls; pass the source image again for iterative edits.

## Request

| `ImageRequest` field | Meaning | `openai` | `openai_compatible` | `openrouter` | `gemini` |
|---|---|---|---|---|---|
| `model` | Target image model identifier | yes | yes | yes | yes |
| `prompt` | Generation or editing prompt | yes | yes | yes | yes |
| `images` | Optional. Reference or source images for editing, as base64 data or URLs | yes | base64 data only | yes | yes |
| `size` | Optional. Explicit `width` and `height` in pixels | yes | yes | yes | rejected |
| `aspect_ratio` | Optional. Output aspect ratio, such as `16:9` | rejected | rejected | yes | yes |
| `resolution` | Optional. Resolution tier paired with `aspect_ratio`, such as `2K` | rejected | rejected | yes | yes |
| `quality` | Optional. Provider-specific quality level, such as `low` or `high` | yes | yes | yes | rejected |
| `background` | Optional. `opaque` or `transparent` | yes | yes | yes | yes |
| `output_format` | Optional. `png`, `jpeg`, or `webp` | yes | yes | yes | `png`, `jpeg` |
| `count` | Optional. Number of images to generate | yes | yes | yes | `1` only |
| `seed` | Optional. Reproducibility seed, where supported by the server | rejected | yes | yes | rejected |
| `provider_options` | Optional. Escape hatch for provider-specific parameters; see [Provider options](requests.md#provider-options) | yes | yes | yes | yes |

Azure uses the `openai_compatible` adapter. "Rejected" denotes a preflight `configuration` error before any network call
because the provider lacks that wire field. Individual models may still reject fields supported by their provider with
HTTP `400` (`status`), while `openrouter` may ignore unsupported fields or coerce them to the nearest supported value.
Verify output dimensions when exact sizing is required.

Preflight also rejects these values with `configuration`:

- unknown keys, a blank `model`, or an empty `prompt`, `aspect_ratio`, `resolution`, or `quality`
- a `width`, `height`, or `count` below 1 or above 2147483647
- a `seed` above 2^53 − 1
- images with missing data, invalid base64, or non-`image/*` media types

Omitted fields defer to the provider's defaults. For `quality` and `size`, defaults directly affect billing.

## Local diffusion servers

`openai_compatible` also connects to local OpenAI-compatible image servers. This example generates and edits an image
using `sd-server` from stable-diffusion.cpp:

```python
import asyncio
import base64
from pathlib import Path

from descoped_llm_client import Base64Source, ImageRequest, ImageSize, openai_compatible


async def main() -> None:
    size = ImageSize(512, 512)
    async with openai_compatible("http://127.0.0.1:1234") as provider:
        generator = provider.image_generator()
        assert generator is not None
        request = ImageRequest("flux-2-klein-4b", "A red paper boat on calm blue water", size=size)
        boat = (await generator.generate_image(request)).images[0]

        source = Base64Source(boat.media_type, base64.b64encode(boat.data).decode())
        request = ImageRequest("flux-2-klein-4b", "Make the boat green", images=[source], size=size)
        boat = (await generator.generate_image(request)).images[0]
        Path("green.png").write_bytes(boat.data)
        print(boat.media_type)


asyncio.run(main())
```

```text
image/png
```

Local diffusion servers expose model-specific parameters through distinct mechanisms:

- **vLLM-Omni** accepts `negative_prompt`, `num_inference_steps`, and `guidance_scale` via `provider_options`.
- **`sd-server`** ignores `seed` and top-level extra fields, reading parameters instead from an inline
  `<sd_cpp_extra_args>{"seed": 7}</sd_cpp_extra_args>` tag inside `prompt`. Sanitize untrusted user prompts if exposing
  `sd-server` directly.

## Response

| `ImageResponse` field | Meaning |
|---|---|
| `images` | Non-empty list of generated images, each with `media_type` and raw file `data` bytes; providers may return fewer than `count` |
| `model` | Model identifier, when reported by the provider |
| `usage` | `input_tokens` and `output_tokens`, each omitted when unreported; `usage` is absent if neither is reported |
| `upstream_route` | `openrouter` only: settled cost and provider receipt; see [Routing metadata](responses.md#routing-metadata) |

Accompanying assistant text and intermediate Gemini reasoning drafts are discarded from `ImageResponse`.

## Policy refusals and empty responses

Safety-blocked prompts fail with `filtered`. `openrouter` is the exception: it forwards refusals as HTTP `400` without a
structured refusal code, surfacing as `status`.

Responses containing no image, empty or invalid base64 data, output truncated at the token limit, or output that Gemini
reports as [malformed](responses.md#malformed-output) fail closed with `parse`. Responses returning an image URL instead
of inline bytes also fail with `parse`, because llm-client requests raw image bytes and never fetches third-party URLs.

## Timeouts and size limits

Image generation typically takes longer than chat completion. Configure `unary_deadline` to cover the entire request
duration (see [Retries and timeouts](retries-and-timeouts.md#clientoptions)).

Uncompressed PNG responses can reach tens of megabytes; prefer JPEG or WebP when bandwidth or storage matters.

## Single base URL per provider

On Azure OpenAI, each provider instance targets a single deployment, so image generation requires a separate provider
instance from chat. Separate providers can share a [limiter](limiters.md) and an [observer](observer.md).

## Next

- [Names across languages](names.md#images) lists the names in each language.
- [Errors](errors.md) lists every error kind.
- [Requests](requests.md) covers image inputs for chat completions.
