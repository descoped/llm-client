---
title: How it works
description: Request lifecycle through llm-client and how the specification and TCK enforce cross-language parity.
order: 1
---

# How it works

![Request path from the application through provider, adapter and egress to the vendor](images/topology.svg)

Callers construct an `LlmRequest` and pass it to the provider's `Chat`, returned by `provider.chat()`. `dispatch`
returns a unary `LlmResponse`, and `dispatch_stream` returns a stream of typed `StreamingChunk` items. Each request
passes through four stages:

- **Provider.** Built via `create_provider` or a direct factory (`openai`, `anthropic`, `gemini`, `openrouter`, and
  others) from a secret-free `ProviderProfile` and a `ProviderCredential`. The provider owns an isolated copy of the
  secret bytes and wipes it on close. It exposes one call interface per type of operation, such as `chat()` for
  conversations. Before any network I/O, the chat's preflight validation rejects invalid requests, such as those with
  duplicate tool names or those that require an unadvertised capability.
- **Adapter.** One per `ProviderKind`. Translates `LlmRequest` into the vendor wire format and decodes responses and
  errors. `openai` targets the Responses API, `openai_compatible` targets Chat Completions, `anthropic`, `gemini`,
  and `openrouter` target their native vendor APIs, and `system_one` targets the System One decision protocol.
- **Egress.** Executes HTTP requests with explicit timeouts, optional limiter admission, pluggable retry policies (`429`
  rate limits by default), disabled redirects, cooperative cancellation, and bounded SSE parsing.
- **Typed response.** Normalized text, reasoning blocks, tool calls, `TokenUsage`, and `FinishReason`. Streaming chunks
  fold through `StreamAggregator` into the same `LlmResponse` that `dispatch` returns.

[Embeddings](guide/embeddings.md), [transcription](guide/transcription.md), [images](guide/images.md),
[text-to-speech](guide/speech.md), and [decisions](guide/decisions.md) follow the same pipeline. A provider exposes an
`Embedder`, `Transcriber`, `ImageGenerator`, `SpeechGenerator`, or `Decider` for each of these operations it supports.
They share the adapter and egress layers and return vectors, transcripts, images, audio, or probabilities.

Cassettes and observers wrap the provider boundary. `RecordingProvider` captures unary chat exchanges into a portable
cassette, and `ReplayProvider` replays them offline. An `LlmObserver` configured via `ClientOptions` receives structured
events for every HTTP attempt and every completed call.

## Cross-language parity

![One specification and one shared conformance suite for five implementations](images/repository.svg)

[`spec/v0.3.md`](../spec/v0.3.md) defines the normative contract. The shared conformance suite in
[`tck/`](../tck/README.md) enforces it with pure JSON vectors, loopback HTTP and SSE wire scenarios, and a parity gate
requiring every language to pass `tck/manifest.json`. Contract changes follow a strict order: specification, TCK
fixtures, Rust (North Star), then TypeScript, Python, Java, and Go.

## Next

- [Getting started](guide/getting-started.md) covers installation and a first request.
- [Architecture](developer/architecture.md) details the internal layers and module layout of each implementation.
- [Glossary](glossary.md) defines the terms used across the documentation.
