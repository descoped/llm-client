---
title: Embeddings
description: Generate dense text embedding vectors through an existing provider instance.
order: 13
section: Core
---

# Embeddings

Embedding models map text inputs to dense float vectors for semantic search, clustering, and retrieval.

Supported providers expose an `Embedder` with a single `embed` method that reuses the provider's credentials, base URL,
limiter, retry policy, timeouts, and observer. Its lifecycle is bound to the parent provider: calling `embed` after
closing the provider fails with `configuration`. Rust has no explicit close method, and an `Embedder` there remains
usable after the provider handle is dropped.

| Provider kind | `Embedder` | `input_type` |
|---|---|---|
| `openai` | yes | rejected |
| `openai_compatible` (including Azure) | yes | rejected |
| `openrouter` | yes | sent as `input_type` |
| `gemini` (API key or OAuth) | yes | sent as `taskType` |
| `gemini` (`gcp_adc`) | none | |
| `anthropic`, `system_one` | none | |

`embedder()` is the sole indicator of embedding support; the chat's `capabilities()` does not report it. Because
llm-client maintains no static model catalog, passing a non-embedding model fails upstream with `status`.

## Example

This Python example ranks candidate passages by cosine similarity against a query.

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
| `model` | Target embedding model identifier |
| `inputs` | Non-empty sequence of input strings; one vector is returned per entry |
| `dimensions` | Optional. Truncated vector length for models supporting dimension reduction |
| `input_type` | Optional. Provider-specific task hint, such as `RETRIEVAL_QUERY` on Gemini |
| `provider_options` | Optional. Escape hatch for provider-specific parameters; see [Provider options](requests.md#provider-options) |

| `EmbeddingResponse` field | Meaning |
|---|---|
| `embeddings` | 32-bit float vectors aligned 1:1 with `inputs` (`embeddings[i]` corresponds to `inputs[i]`) |
| `model` | Model identifier, when reported by the provider |
| `usage` | `input_tokens` across the batch, when reported by the provider |
| `upstream_route` | `openrouter` only: settled cost and provider receipt; see [Routing metadata](responses.md#routing-metadata) |

Preflight rejects unknown keys, a blank `model`, empty `inputs`, any empty input string, `dimensions` below 1 or
above 2147483647, and `input_type` on providers without that wire field with `configuration` before any network call.

Response parsing fails closed with `parse` on missing vectors, duplicate indices, or non-finite float values (`NaN`,
`Infinity`).

## Input length and batching

`embed` executes a single HTTP request and never truncates, chunks, or joins inputs. Chunking strategy is
domain-specific and owned by the caller; embed each chunk separately and store one vector per chunk.

- **Oversized input** fails with `context_exceeded`. The error does not identify which element exceeded the limit.
- **Oversized batch** fails with HTTP `400` (`status`). Documented batch caps include 2,048 inputs and 300,000 tokens
  per request on OpenAI, and 100 inputs on Gemini.

Some backends silently truncate over-length inputs without signalling an error; enforce model token limits client-side
for these backends:

- `gemini-embedding-001` truncates at 2,048 tokens even though llm-client requests strict rejection
  (`gemini-embedding-2` rejects as requested).
- Gemini models accessed via `openrouter` silently truncate because OpenRouter exposes no truncation flag.
- Ollama, LM Studio, and Hugging Face Text Embeddings Inference (by default) silently truncate; llama.cpp `llama-server`
  rejects oversized inputs.

## Vector format and comparison

- **Match model and dimensions.** Compare vectors produced by the same model and `dimensions` value only; re-embed the
  corpus when changing models.
- **Normalize before comparing.** Divide by L2 norm (as `similarity` does above). Reduced-dimension vectors are not
  guaranteed to be unit-length (`gemini-embedding-001` returns norm 0.38 at 256 dimensions).
- **Set `input_type` for asymmetric models.** Models such as `gemini-embedding-001` and Cohere separate query and
  document vector spaces; `gemini-embedding-2` ignores `input_type`.

## Single base URL per provider

Each provider targets one base URL. On Azure OpenAI, a base URL maps to a single deployment, so an embedding deployment
requires a separate provider instance from chat. The same applies to a local embedding server on a different port.
Separate providers can share a [limiter](limiters.md) and an [observer](observer.md).

## Next

- [Names across languages](names.md#embeddings) lists the names in each language.
- [Errors](errors.md) lists every error kind.
- [Retries and timeouts](retries-and-timeouts.md) covers the attempt loop, which `embed` shares with `dispatch`.
