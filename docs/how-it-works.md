---
title: How it works
description: Request lifecycle through llm-client and how the specification and TCK enforce cross-language parity.
order: 1
---

# How it works

![How a call travels from your code to the vendor and back](images/topology.svg)

Callers construct an `LlmRequest` and invoke the provider's chat, `provider.chat()`, with `dispatch` for a unary
`LlmResponse` or `dispatch_stream` for typed `StreamingChunk` events. Each request passes through four stages:

- **Provider.** Built via `create_provider` or a direct factory (`openai`, `anthropic`, `gemini`, `openrouter`, and
  others) from a secret-free `ProviderProfile` and a `ProviderCredential`. The provider owns an isolated copy of the
  secret bytes and wipes it on close. It gives out one call interface per kind of call, `chat()` for conversations.
  Before any network I/O, the chat's preflight validation rejects unknown parameters, duplicate tool names, and
  unadvertised capabilities.
- **Adapter.** One per `ProviderKind`. Translates `LlmRequest` into the vendor wire format and decodes responses and
  errors. `openai` targets the Responses API, `openai_compatible` targets Chat Completions, `anthropic`, `gemini`,
  and `openrouter` target their native vendor APIs, and `system_one` targets the System One decision protocol.
- **Egress.** Executes HTTP requests with explicit timeouts, optional limiter admission, pluggable retry policies (`429`
  rate limits by default), redirect refusal, cooperative cancellation, and bounded SSE parsing.
- **Typed response.** Normalized text, reasoning blocks, tool calls, `TokenUsage`, and `FinishReason`. Streaming chunks
  fold through `StreamAggregator` into the same `LlmResponse` that `dispatch` returns.

[Embeddings](guide/embeddings.md), [transcription](guide/transcription.md), [images](guide/images.md),
[text to speech](guide/speech.md), and [decisions](guide/decisions.md) follow the same pipeline. A provider gives out an
`Embedder`, `Transcriber`, `ImageGenerator`, `SpeechGenerator`, and `Decider` where it offers that kind of call; each
shares the adapter and egress layer to return vectors, transcripts, images, audio, or probabilities.

Cassettes and observers wrap the provider boundary. `RecordingProvider` captures unary chat exchanges into a portable
cassette, and `ReplayProvider` replays them offline. An `LlmObserver` configured via `ClientOptions` receives structured
events for every HTTP attempt and every completed call.

## Cross-language parity

![One specification, one shared test suite, an implementation per language](images/repository.svg)

[`spec/v0.1.md`](../spec/v0.1.md) defines the normative contract. The shared conformance suite in
[`tck/`](../tck/README.md) enforces it with pure JSON vectors, loopback HTTP and SSE wire scenarios, and a parity gate
requiring every language to pass `tck/manifest.json`. Contract changes follow a strict order: specification, TCK
fixtures, Rust (North Star), then TypeScript, Python, Java, and Go.

## Next

- [Getting started](guide/getting-started.md) covers installation and a first request.
- [Architecture](developer/architecture.md) details the internal layers and module layout of each implementation.
- [Glossary](glossary.md) defines the terms used across the documentation.
