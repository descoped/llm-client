---
title: Architecture
description: Internal layering, per-language module layouts, HTTP stacks, and runtime dependencies.
order: 1
---

# Architecture

![Internal layers inside each language implementation](images/layers.svg)

Each language implementation is layered so that vendor protocol code stays decoupled from transport, validation, and
telemetry. Factories pair a validated profile with a separate credential, and preflight checks reject invalid requests
before network I/O. Shared egress owns HTTP timeouts, the attempt loop with its retry policy and limiter, cancellation,
and SSE framing.

Cassettes and observers wrap the provider boundary around the adapters. See [How it works](../how-it-works.md) for the
call flow and [Design principles](../design.md) for the invariants.

## Module layout across languages

Every implementation has the same functional modules, adapted to its native module system. `openai_compatible` and
`openrouter` share one Chat Completions adapter module with separate factory functions. `openai` uses a dedicated
Responses adapter.

| Concern | Rust (`rust/src/`) | TypeScript (`ts/src/`) | Python (`python/src/descoped_llm_client/`) | Java (`io.descoped.llm.client`) | Go (`go/`) |
|---|---|---|---|---|---|
| Facade and factories | `lib.rs`, `adapters/mod.rs` | `index.ts`, `adapters/index.ts` | `__init__.py`, `factories.py`, `adapters/__init__.py` | `LlmProviders.java` | `adapter_common.go` |
| Core types and errors | `types.rs`, `error.rs` | `types.ts`, `error.ts`, `exhaustive.ts` | `types.py`, `error.py` | Root package types, `json/`, `error/` | `types.go`, `errors.go` |
| Profile and credential | `profile.rs`, `credential.rs` | `profile.ts`, `credential.ts` | `profile.py`, `credential.py` | `ProviderProfile*.java`, `ProviderCredential.java`, `*Secret*.java` | `profile.go`, `credential.go` |
| Provider, chat and preflight | `provider.rs` | `provider.ts` | `provider.py` | `Provider.java`, `Chat.java`, `ClientOptions.java`, `Preflight.java` | `provider.go` |
| Decisions | `decision.rs` | `decision.ts` | `decision.py` | `Decision*.java`, `Question.java`, `Answer.java`, `Decisions.java` | `decision.go` |
| Model routing | `routing.rs` | `routing.ts` | `routing.py` | `routing/ModelRouter.java` | `routing.go` |
| Schema and coercion | `schema.rs` | `schema.ts` | `schema.py` | `schema/SchemaValidator.java`, `schema/ToolCoercion.java` | `schema.go` |
| Wire adapters | `adapters/openai_responses.rs`, `openai_chat.rs`, `gemini.rs`, `anthropic.rs`, `system_one.rs` | `adapters/openai_responses.ts`, `openai_chat.ts`, `gemini.ts`, `anthropic.ts`, `system_one.ts`, `shared.ts` | `adapters/openai_responses.py`, `openai_chat.py`, `gemini.py`, `anthropic.py`, `system_one.py`, `_common.py` | `internal/adapters/` (`*Provider.java`, `AdapterSupport.java`) | `adapter_openai_responses.go`, `adapter_openai_chat.go`, `adapter_gemini.go`, `adapter_anthropic.go`, `adapter_system_one.go` |
| Shared egress | `egress.rs` | `egress.ts` | `egress.py` | `egress/` (`SafeHeaders.java`), `internal/egress/HttpEgress.java` | `egress.go` |
| Retry policy | `retry.rs` | `retry.ts` | `retry.py` | `egress/` (`RetryPolicy.java`, `RateLimitRetry.java`, `ResilientRetry.java`, `NoRetry.java`) | `retry.go` |
| Limiter | `limiter.rs` | `limiter.ts` | `limiter.py` | `limiter/` (`Limiter.java`, `AimdCore.java`, `AimdLimiter.java`) | `limiter.go` |
| SSE parser | `sse.rs` | `sse.ts` | `sse.py` | `streaming/SseParser.java`, `streaming/SseEvent.java` | `sse.go` |
| Stream aggregator | `aggregator.rs` | `aggregator.ts` | `aggregator.py` | `streaming/StreamAggregator.java`, `streaming/ChunkStream.java` | `aggregator.go` |
| Cassettes | `cassette.rs` | `cassette.ts` | `cassette.py` | `cassette/` (`RecordingProvider.java`, `ReplayProvider.java`, `JcsCanonicalizer.java`) | `cassette.go` |
| Observer | `observer.rs` | `observer.ts` | `observer.py`, `observed.py` | `observer/`, `internal/observer/ObservedProvider.java` | `observer.go` |

Observers attach only through the provider factories, which wrap the constructed provider and register the per-attempt
hooks in shared egress. In Rust, TypeScript, Python, and Go, a concrete adapter constructor rejects
`ClientOptions.observer` when it is set, so telemetry is never dropped silently. In Java, `module-info.java` prevents
direct construction because no `internal.*` package is exported.

## Runtime dependencies and HTTP stacks

Every transport disables automatic HTTP redirects and enforces the same timeouts, body size limits, retry rules, and
limiter admission.

| Language | Package and toolchain | HTTP stack | Runtime dependencies |
|---|---|---|---|
| Rust | `descoped-llm-client`, Rust 2024 | `reqwest` with `rustls` and streaming on `tokio` | `reqwest`, `tokio`, `tokio-stream`, `tokio-util`, `futures-core`, `async-trait`, `serde`, `serde_json` (`float_roundtrip`, and `preserve_order` through the crate's default feature of that name), `ryu`, `zeroize`, `sha2`, `hex`, `base64`, `url`, `uuid` (`v4`, `v7`), `thiserror` |
| TypeScript | `@descoped/llm-client`, Node 24+ (ESM) | Node built-in `node:http` and `node:https` | None (Node built-ins only) |
| Python | `descoped-llm-client`, Python 3.11+ | `httpx.AsyncClient` (`follow_redirects=False`) | `httpx` only |
| Java / Kotlin | `io.descoped.llm:llm-client`, Java 25+ / Kotlin JVM 25+ (JPMS) | JDK `java.net.http.HttpClient` (HTTP/1.1 only: over HTTP/2 it opens a single connection per server and fails every call above the server's concurrent-stream limit) | `tools.jackson.core:jackson-databind` 3.x (required); `io.descoped.safe:safe-buffers` and `org.jspecify:jspecify` (optional, `requires static`) |
| Go | `github.com/descoped/llm-client/go`, Go 1.26 | Standard library `net/http` (`ForceAttemptHTTP2: true`, redirects disabled) | None (standard library only) |

TypeScript uses `node:http` and `node:https` because they give egress direct control of the connect, response-header,
and raw-byte stream-idle timers, and send request targets unmodified. Rust uses `ryu` and `serde_json`'s
`float_roundtrip` feature so that RFC 8785 cassette digests match the other languages.

## Next

- [Specification](specification.md) describes how `spec/v0.3.md` and its JSON schemas define the contract.
- [Conformance suite](tck.md) covers the shared test vectors, loopback wire scenarios, and parity gate.
- [Wire adapters](wire-adapters.md) details per-provider endpoints, authentication headers, and payload translations.
- [Changing behaviour](changing-behaviour.md) defines the spec-first change order across every implementation.
