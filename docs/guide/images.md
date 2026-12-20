---
title: Images
description: Make an image from a text, or change images you have, with the provider you already have.
order: 15
section: Core
---

# Images

A provider gives out an `ImageGenerator`, with one method: `generate_image`. It makes images from a text, or from a text
and other images. It uses the provider's own credential, address, limiter, retry policy, timeouts and observer. It ends
with the provider: after the provider is closed, `generate_image` fails with `configuration`. Rust has no close, and an
image generator there works on after the provider is dropped.

The `ImageGenerator` is the only sign that a provider makes images: `capabilities()` is about chat. `anthropic` gives
out none, and neither does `gemini` with `gcp_adc`.

## Example

This Python program makes an image, and then changes it.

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

No provider remembers an image between two calls. To change it again, send it again.

## Request

| `ImageRequest` field | Meaning | `openai` | `openai_compatible` | `openrouter` | `gemini` |
|---|---|---|---|---|---|
| `model` | The model | yes | yes | yes | yes |
| `prompt` | What the image shows, or what to change | yes | yes | yes | yes |
| `images` | Optional. Images to change or to work from, as base64 data or as URLs | yes | base64 data only | yes | yes |
| `size` | Optional. `width` and `height` in pixels | yes | yes | yes | refused |
| `aspect_ratio` | Optional. The shape, such as `16:9` | refused | refused | yes | yes |
| `resolution` | Optional. The size class that goes with a shape, such as `2K` | refused | refused | yes | yes |
| `quality` | Optional. The provider's own word, such as `low` or `high` | yes | yes | yes | refused |
| `background` | Optional. `opaque` or `transparent` | yes | yes | yes | yes |
| `output_format` | Optional. `png`, `jpeg` or `webp` | yes | yes | yes | `png`, `jpeg` |
| `count` | Optional. How many images to make | yes | yes | yes | refused |
| `seed` | Optional. Asks for the same image again, where the server honours it | refused | yes | yes | refused |
| `provider_options` | Optional. Settings of the provider that have no field here; see [Provider options](requests.md#provider-options) | yes | yes | yes | yes |

Azure is `openai_compatible`. "Refused" means `configuration` before the network, because the provider has no field for
it. A model may still lack what its provider has a field for. The provider then refuses the call, as `status`, but
`openrouter` may also leave the field out or take the nearest value. Check the size of an image that must be exact.

An unknown key, a blank `model`, an empty `prompt`, a `size` or `count` of 0, a `seed` above 2^53 − 1, an empty text in
`aspect_ratio`, `resolution` or `quality`, and an image without data, with data that is not base64 or with a media type
that is not `image/*` also fail with `configuration`.

A field you leave out is the provider's choice. For `quality` and `size` that is also a choice of price.

## A server of your own

`openai_compatible` also reaches an image server on your own machine. This makes an image with `sd-server` of
stable-diffusion.cpp and changes it:

```python
import asyncio
import base64
from pathlib import Path

from descoped_llm_client import Base64Source, ImageRequest, ImageSize, openai_compatible


async def main() -> None:
    size = ImageSize(512, 512)
    async with openai_compatible("http://127.0.0.1:1234") as provider:
        generator = provider.image_generator()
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

A diffusion model has settings of its own, and each server takes them in its own way:

- **vLLM-Omni** takes `negative_prompt`, `num_inference_steps` and `guidance_scale`. Pass them as `provider_options`.
- **`sd-server`** ignores `seed` and settings beside the prompt. It reads them from a tag in the prompt itself:
  `<sd_cpp_extra_args>{"seed": 7}</sd_cpp_extra_args>`. A prompt that comes from your users can hold such a tag too.

## Response

| `ImageResponse` field | Meaning |
|---|---|
| `images` | At least one, each with `media_type` and `data`, the bytes of the file. A provider may make fewer than `count` |
| `model` | The model the provider names in its answer. Absent when it names none |
| `usage` | `input_tokens` and `output_tokens`, each absent when the provider does not count it. Absent when it counts neither |
| `upstream_route` | `openrouter` only: the host that answered, and the cost |

A text the model writes beside an image is left out, and so are the drafts of a Gemini model that reasons.

## Refusals and answers without an image

A prompt that the provider refuses fails with `filtered`. `openrouter` is the exception: it passes a refusal on as a
`400` with a sentence and no code, so it fails with `status`.

An answer without an image, with an image that is empty or not base64, or cut off at the output limit fails with
`parse`. A server that answers with a link to the image fails so too: llm-client asks for the bytes and follows no link.

## Time and size

An image takes longer than a chat answer. The whole call must fit in `unary_deadline`, see
[Retries and timeouts](retries-and-timeouts.md#clientoptions).

A large PNG can be tens of megabytes. JPEG and WebP are far smaller.

## One provider, one address

On Azure a provider calls one deployment, so images need a provider of their own beside the one for chat. They can share
a [limiter](limiters.md) and an [observer](observer.md).

## Next

- [Names across languages](names.md#images) has the names in each language.
- [Errors](errors.md) lists every error kind.
- [Requests](requests.md) has the images a chat model looks at.
