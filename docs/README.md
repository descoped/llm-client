---
title: Documentation
description: >-
  The documentation of llm-client: how to use the library in Rust, TypeScript, Python, Java, Kotlin and Go, and how it
  is built.
order: 0
---

# Documentation

llm-client is a direct client for model vendors in six languages: Rust, TypeScript, Python, Java, Kotlin and Go (five
implementations; Kotlin uses the Java 25 artifact directly). These pages are written for developers, and for the AI
assistants that work with them.

## Start here

- [How it works](how-it-works.md): the parts a call passes through, and how the implementations stay alike.
- [Design principles](design.md): the wire boundary llm-client owns and the factual reason for each invariant.
- [Glossary](glossary.md): the terms llm-client uses, each defined once.

## Using llm-client

- [Getting started](guide/getting-started.md): add llm-client to your project and run a first call.

### Core

- [Providers and endpoints](guide/providers.md): the provider kinds, profile rules, direct factories, and choosing
  Responses or Chat Completions.
- [Credentials](guide/credentials.md): credential variants, provider compatibility rules, and auth mode projections.
- [Requests](guide/requests.md): `LlmRequest`, messages, content blocks, sampling, and preflight checks.
- [Responses](guide/responses.md): `LlmResponse`, projections, per-vendor token accounting, and finish reasons.
- [Tool use](guide/tool-use.md): tool definitions, tool choice, multi-turn loops, and signature replay.
- [Provider tools](guide/provider-tools.md): web search and fetch, code execution, file search, MCP servers and tool
  search on the provider's own servers, with their options, sources, and paused answers.
- [Computer use](guide/computer-use.md): the provider's own actions on a screen, the screenshots you answer with, and
  safety checks.
- [Reasoning](guide/reasoning.md): reasoning effort per dialect and verbatim thinking round trips.
- [Structured output](guide/structured-output.md): strict JSON Schema dialect validation, `parse_json`, and opt-in
  tool coercion.
- [Streaming](guide/streaming.md): `dispatch_stream`, chunk kinds, `StreamAggregator`, `collect_stream`, and SSE bounds.
- [Models and routing](guide/models-and-routing.md): one credential across many models, `list_models()`, fail-closed
  routing, and `reconcile_catalog`.
- [Embeddings](guide/embeddings.md): vectors for texts from the same provider, long texts, and comparing by meaning.
- [Transcription](guide/transcription.md): a recording to text, with word times and speakers.
- [Images](guide/images.md): a text to an image, and changing images you have.
- [Text to speech](guide/speech.md): a text read aloud, as WAV, raw samples or MP3.

### Reliability and security

- [Errors](guide/errors.md): the closed `LlmProviderError` vocabulary, related error sets, and error hygiene.
- [Retries and timeouts](guide/retries-and-timeouts.md): `ClientOptions`, the timeouts, the attempt loop, the
  retry policies, delay hints, redirect refusal, and body limits.
- [Limiters](guide/limiters.md): the `Limiter` contract, `AimdLimiter` and `AimdCore`, and writing your own limiter.
- [Cancellation](guide/cancellation.md): per-language cancellation primitives, retry-wait interruption, and tie rules.
- [Secrets](guide/secrets.md): redaction, safe header capture, memory wiping on close or drop, and Java off-heap
  storage.

### Testing and observability

- [Cassettes](guide/cassettes.md): `RecordingProvider`, `ReplayProvider`, and cross-language RFC 8785 digests.
- [Observer](guide/observer.md): `ClientOptions.observer`, attempt and call events, privacy rules, and containment.

### Languages

- [Names across languages](guide/names.md): the main types, factories, methods, options, and errors across all six
  languages.
- [Rust](guide/rust.md): Rust 2024 idioms and runnable examples.
- [TypeScript](guide/typescript.md): TypeScript and Node 24 idioms and runnable examples.
- [Python](guide/python.md): Python 3.11 idioms and runnable examples.
- [Java and Kotlin](guide/java.md): Java 25 JPMS and Kotlin JVM 25 idioms with runnable examples.
- [Go](guide/go.md): Go 1.26 standard-library idioms and runnable examples.

## Working on llm-client

- [Architecture](developer/architecture.md): internal layers, the layout of each implementation, and runtime
  dependencies.
- [Specification](developer/specification.md): how `spec/v0.1.md` and `spec/schemas/` are structured and validated.
- [Conformance suite](developer/tck.md): Layer 1 vectors, Layer 2 wire scenarios, loopback server, and parity gate.
- [Wire adapters](developer/wire-adapters.md): adapter translation rules and every union touched by a new kind.
- [Changing behaviour](developer/changing-behaviour.md): the strict change order and verification gate.
- [CI, smoke tests and releases](developer/ci-and-releases.md): toolchain matrices, opt-in live smoke tests, site
  builds, and release packaging.
