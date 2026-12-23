---
title: Documentation
description: >-
  Documentation for llm-client across Rust, TypeScript, Python, Java, Kotlin, and Go, plus repository architecture and
  conformance guides.
order: 0
---

# Documentation

llm-client is a direct wire client for model vendors in six languages: Rust, TypeScript, Python, Java, Kotlin, and Go
(five implementations; Kotlin uses the Java 25 artifact directly). These pages are written for application developers
and coding assistants.

## Start here

- [How it works](how-it-works.md): request lifecycle, internal components, and cross-language parity.
- [Design principles](design.md): the wire boundary llm-client owns and the invariants behind it.
- [Glossary](glossary.md): canonical definitions of llm-client terms.

## Using llm-client

- [Getting started](guide/getting-started.md): install llm-client and run a first request.

### Core

- [Providers and endpoints](guide/providers.md): the provider and its call interfaces, provider kinds, profile
  validation, direct factories, and Responses vs. Chat Completions.
- [Credentials](guide/credentials.md): credential variants, provider compatibility rules, and auth mode projections.
- [Requests](guide/requests.md): `LlmRequest`, messages, content blocks, sampling, and preflight checks.
- [Responses](guide/responses.md): `LlmResponse`, projections, per-vendor token accounting, and finish reasons.
- [Tool use](guide/tool-use.md): tool definitions, tool choice, multi-turn loops, and signature replay.
- [Provider tools](guide/provider-tools.md): provider-hosted web search, web fetch, code execution, file search, MCP
  servers, and tool search, with citations and paused turns.
- [Computer use](guide/computer-use.md): model-requested screen actions, screenshot tool results, and safety checks.
- [Reasoning](guide/reasoning.md): reasoning effort per provider kind and verbatim thinking round trips.
- [Structured output](guide/structured-output.md): JSON that conforms to a schema, `validate_dialect`, `parse_json`, and
  opt-in tool coercion.
- [Streaming](guide/streaming.md): `dispatch_stream`, chunk kinds, `StreamAggregator`, `collect_stream`, and SSE bounds.
- [Models and routing](guide/models-and-routing.md): shared credentials across models, switching models during a
  conversation, `list_models()`, fail-closed routing, and `reconcile_catalog`.
- [Embeddings](guide/embeddings.md): text embeddings, input limits, and semantic similarity.
- [Transcription](guide/transcription.md): audio transcription with word timestamps and speaker diarization.
- [Images](guide/images.md): text-to-image generation and image editing.
- [Text-to-speech](guide/speech.md): speech synthesis in WAV, raw PCM, MP3, Opus, AAC or FLAC.
- [Decisions](guide/decisions.md): calibrated probabilities for yes/no, choice, and score questions about a text, JSON,
  or image state.

### Reliability and security

- [Errors](guide/errors.md): the closed `LlmProviderError` vocabulary, related error sets, and error hygiene.
- [Retries and timeouts](guide/retries-and-timeouts.md): `ClientOptions`, timeouts, attempt loop, retry policies, delay
  hints, disabled redirects, and body limits.
- [Limiters](guide/limiters.md): the `Limiter` contract, `AimdLimiter` and `AimdCore`, and custom limiters.
- [Cancellation](guide/cancellation.md): per-language cancellation primitives, retry-wait interruption, and tie rules.
- [Secrets](guide/secrets.md): redaction, safe header capture, memory wiping on close or drop, and Java off-heap
  storage.

### Testing and observability

- [Cassettes](guide/cassettes.md): `RecordingProvider`, `ReplayProvider`, and cross-language RFC 8785 digests.
- [Observer](guide/observer.md): `ClientOptions.observer`, attempt and call events, privacy rules, and failure
  containment.

### Languages

- [Names across languages](guide/names.md): public types, factories, methods, options, and errors across all six
  languages.
- [Rust](guide/rust.md): Rust 2024 idioms and runnable examples.
- [TypeScript](guide/typescript.md): TypeScript and Node 24 idioms and runnable examples.
- [Python](guide/python.md): Python 3.11 idioms and runnable examples.
- [Java and Kotlin](guide/java.md): Java 25 JPMS and Kotlin JVM 25 idioms with runnable examples.
- [Go](guide/go.md): Go 1.26 standard-library idioms and runnable examples.

## Working on llm-client

- [Architecture](developer/architecture.md): internal layers, per-language module layouts, and runtime dependencies.
- [Specification](developer/specification.md): structure and validation of `spec/v0.3.md` and `spec/schemas/`.
- [Conformance suite](developer/tck.md): Layer 1 vectors, Layer 2 wire scenarios, loopback server, and parity gate.
- [Wire adapters](developer/wire-adapters.md): adapter translation rules and every closed union affected by a new
  provider kind.
- [Changing behaviour](developer/changing-behaviour.md): mandatory spec-first change order and verification gate.
- [CI, smoke tests and releases](developer/ci-and-releases.md): toolchain matrices, opt-in live smoke tests, site
  builds, and release packaging.
