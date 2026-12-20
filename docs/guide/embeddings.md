---
title: Embeddings
description: Turn texts into vectors with the provider you already have, and compare them by meaning.
order: 13
section: Core
---

# Embeddings

An embedding model turns a text into a vector, a list of numbers that stands for its meaning. Texts with similar meaning
get vectors that lie close together, which is what semantic search and grouping build on.

A provider gives out an `Embedder`, with one method: `embed`. It uses the provider's own credential, address, limiter,
retry policy, timeouts and observer, so there is nothing more to configure. It ends with the provider: after the
provider is closed, `embed` fails with `configuration`. Rust has no close, and an embedder there works on after the
provider is dropped.

| Provider kind | `Embedder` | `input_type` |
|---|---|---|
| `openai` | yes | refused |
| `openai_compatible`, Azure included | yes | refused |
| `openrouter` | yes | sent as `input_type` |
| `gemini` with an API key or an OAuth token | yes | sent as `taskType` |
| `gemini` with `gcp_adc` | none | |
| `anthropic` | none | |

The `Embedder` is the only sign that a provider offers embeddings: `capabilities()` is about chat. llm-client keeps no
list of models, so it is the provider that refuses a model that cannot embed, as `status`.

## Example

This Python program finds the text that answers a question best.

```python
import asyncio
import math
import os

from descoped_llm_client import EmbeddingRequest, openai

MODEL = "text-embedding-3-small"
TEXTS = [
    "Parcels are delivered within three working days.",
    "Send the item back within 30 days for a full refund.",
    "Our support team answers on weekdays from 8 to 16.",
]


def similarity(a: list[float], b: list[float]) -> float:
    def dot(x: list[float], y: list[float]) -> float:
        return sum(p * q for p, q in zip(x, y, strict=True))

    return dot(a, b) / math.sqrt(dot(a, a) * dot(b, b))


async def main() -> None:
    async with openai(os.environ["OPENAI_API_KEY"]) as provider:
        embedder = provider.embedder()
        if embedder is None:
            raise SystemExit("this provider has no embeddings")
        texts = await embedder.embed(EmbeddingRequest(MODEL, TEXTS))
        question = await embedder.embed(EmbeddingRequest(MODEL, ["Can I get my money back?"]))

    scores = [similarity(question.embeddings[0], vector) for vector in texts.embeddings]
    for score, text in sorted(zip(scores, TEXTS, strict=True), reverse=True):
        print(f"{score:.2f}  {text}")


asyncio.run(main())
```

```text
0.42  Send the item back within 30 days for a full refund.
0.13  Parcels are delivered within three working days.
0.12  Our support team answers on weekdays from 8 to 16.
```

## Request and response

| `EmbeddingRequest` field | Meaning |
|---|---|
| `model` | The embedding model |
| `inputs` | The texts. Each gets one vector |
| `dimensions` | Optional. A shorter vector, from a model that can shorten it |
| `input_type` | Optional. What the texts are for, in the provider's own words, such as `RETRIEVAL_QUERY` on Gemini |
| `provider_options` | Optional. Settings of the provider that have no field here; see [Provider options](requests.md#provider-options) |

| `EmbeddingResponse` field | Meaning |
|---|---|
| `embeddings` | The vectors, of 32-bit floats. `embeddings[i]` belongs to `inputs[i]` |
| `model` | The model the provider names in its answer. Absent when it names none |
| `usage` | `input_tokens`, one count for the whole call. Absent when the provider reports none |
| `upstream_route` | `openrouter` only: the host that answered, and the cost |

An unknown key, a blank `model`, no texts, an empty text, `dimensions` below 1 and an `input_type` the provider has no
field for fail with `configuration`, before the network.

A wrong vector looks like any other, so an answer that is not complete never reaches you: a missing vector, an index
that is there twice, or a value that is not a finite number fails with `parse`.

## Long texts and many texts

`embed` makes one call and never cuts, splits or joins your texts. How to split a document depends on the document and
on what you search for, so that is your code's decision: embed each part and keep one vector for each.

- **A text that is too long** fails with `context_exceeded`. The error does not say which text it was.
- **Too many texts** for one call fail with the provider's `400`, as `status`. OpenAI's documentation gives 2,048 texts
  and 300,000 tokens a call, Gemini's 100 texts.

Some models cut a long text themselves and say nothing, and llm-client cannot see it. For these, keep the texts within
the model's limit:

- `gemini-embedding-001` cuts at 2,048 tokens, although llm-client asks Gemini to refuse instead. `gemini-embedding-2`
  does refuse.
- Gemini models reached through `openrouter` cut, because OpenRouter has no such setting.
- Ollama and LM Studio cut. llama.cpp's `llama-server` refuses. Hugging Face's Text Embeddings Inference cuts by
  default, says its documentation.

## Use the vectors

- **Compare only vectors of the same model** and the same `dimensions`. After a change of model, embed every text again.
- **Divide by the length**, as `similarity` does above. A shortened vector may not have length 1:
  `gemini-embedding-001` returns 0.38 at 256 dimensions.
- **Give `input_type` where the model knows it.** `gemini-embedding-001` and Cohere's models make different vectors for
  a question and for the text that answers it. `gemini-embedding-2` ignores it.

## One provider, one address

A provider calls one address. On Azure that is one deployment, so an embedding deployment needs a provider of its own
beside the one for chat, as does a local server for embeddings on another port. They can share a
[limiter](limiters.md) and an [observer](observer.md).

## Next

- [Names across languages](names.md#embeddings) has the names in each language.
- [Errors](errors.md) lists every error kind.
- [Retries and timeouts](retries-and-timeouts.md) covers the attempt loop, which `embed` shares with `dispatch`.
