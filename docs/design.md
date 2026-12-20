---
title: Design principles
description: Why llm-client owns one narrow wire boundary and how its core invariants shape the library.
order: 2
---

# Design principles

![What llm-client owns and what stays in your application](images/boundary.svg)

`llm-client` implements one wire boundary across six languages: Rust, TypeScript, Python, Java, Kotlin, and Go. Eight
invariants keep the five implementations (Kotlin uses the Java 25 artifact directly) small, predictable, and
interchangeable.

## One narrow wire boundary

`llm-client` translates validated parameters and credentials into native vendor HTTP requests and returns a typed
response or chunk stream. Prompt templates, chains, tool execution, memory stores, RAG pipelines, and
proxy or gateway servers stay in the host application.

Limiting the library to this boundary keeps application control flow independent of any vendor SDK or orchestration
framework. The same wire client works inside a CLI tool, a background worker, or a web service. See
[How it works](how-it-works.md) for the path a call follows through the library.

## Standalone and config-library-free

Core packages carry no configuration-file parsers and no application frameworks. They exclude YAML, TOML, dotenv,
Spring, Viper, Pydantic, and figment so the library never imposes a config format or pulls transitive framework trees.

Host applications load settings and secrets with their own tools. They pass plain typed parameters or plain maps that
`llm-client` validates while refusing unknown keys.

| Language | Toolchain | Runtime dependencies |
|---|---|---|
| Rust | Rust 2024 | `reqwest` (rustls), `tokio`, `serde`, `serde_json`, `zeroize`, and small wire/crypto crates |
| TypeScript | Node 24 | None (Node built-in `node:http`, `node:https`, `node:crypto`) |
| Python | Python 3.11 | `httpx` |
| Java | Java 25 | `jackson-databind`, optional `io.descoped.safe:safe-buffers` (`java.net.http` from the JDK) |
| Go | Go 1.26 | None (Go standard library) |

## Three-way separation

Wire protocol, endpoint configuration, and secret material live in separate types so settings can be stored, inspected,
and serialized without exposing keys.

| Type | Responsibility | Contains secrets |
|---|---|---|
| `ProviderKind` | Selects the native wire adapter (`openai`, `openai_compatible`, `gemini`, `anthropic`, `openrouter`) | No |
| `ProviderProfile` | Immutable endpoint settings (`id`, `kind`, `base_url`, optional Azure fields, `reasoning_field`, `serves`, defaults) | No |
| `ProviderCredential` | Authentication material (`api_key`, `oauth_bearer`, `gcp_adc`), passed explicitly at provider construction | Yes |
| `ProviderAuthMode` | Secret-free projection (`unspecified`, `api_key`, `oauth_bearer`, `gcp_adc`) for status and health output | No |

Multiple `ProviderProfile` instances of the same `ProviderKind` can coexist, and one `ProviderCredential` can construct
any number of providers. See [Providers](guide/providers.md) for setup and [Glossary](glossary.md) for each term.

## Closed vocabularies and fail-closed validation

Every core sum type is closed and matched exhaustively without default or wildcard branches. Rust uses `match`,
TypeScript narrows to `never`, Python calls `assert_never`, and Java uses `sealed` types in `switch`. Go enforces
exhaustive switches with compile and test canaries.

Invalid inputs fail closed before any HTTP request is sent. Profile construction refuses unknown fields, malformed or
non-loopback `http://` base URLs, incomplete Azure settings, and Azure fields on non-`openai_compatible` kinds.

Provider construction refuses incompatible credentials. Pre-flight guards refuse empty or duplicate tool names,
unadvertised capabilities, invalid structured-output schemas, and `sampling.top_k` on OpenAI-family kinds. Model routing
refuses ambiguous routes. See [Errors](guide/errors.md) for the error types and [`spec/v0.1.md`](../spec/v0.1.md) for
the rules.

## Secret isolation and wiping

Credentials never appear in string, debug, repr, JSON, log, error, or health output. Formatting a `ProviderCredential`
always emits `<redacted:kind>` (for example `<redacted:api_key>`), and serialization is forbidden or redacted.

Each concrete provider owns an independent copy of its secret bytes, wipes that copy on close or drop, and fails any
later operation with `configuration`. Closing the caller's `ProviderCredential` right after building a provider leaves
the provider working.

Rust wipes with `zeroize`, TypeScript zeros a `Uint8Array`, Python zeros a `bytearray`, and Go zeros a byte slice. Java
wipes private byte arrays by default and supports optional off-heap `safe-buffers`. See [Secrets](guide/secrets.md) for
lifecycle details and string-copy limits.

## Explicit caller budgets and streaming parity

Callers always supply `model` and `max_tokens` on every `LlmRequest`, so no adapter invents a model name or output
limit. Pre-flight checks enforce `min_output_tokens`, which is `16` for OpenAI Responses and `1` for all other adapters.

Opaque reasoning and tool tokens (`signature`, `encrypted`, and `redacted_thinking`) round-trip verbatim without
decoding or mutation. Per-provider `TokenUsage` formulas normalize vendor differences without double-counting billed
reasoning or cached tokens.

Streaming calls feed `StreamingChunk` events through one normative `StreamAggregator` state machine. Draining a stream
produces the same `LlmResponse` and `FinishReason` that `dispatch` returns, and structural stream violations map to
`parse` errors.

## Production egress and caller-owned telemetry

Every concrete provider shares one egress layer with explicit bounds. Default timeouts are 30 s for connect, 600 s for
a unary deadline, 600 s awaiting response headers, and 600 s for raw-byte stream idle. Each attempt passes through an
optional limiter and a replaceable retry policy, and only an attempt that failed before any `2xx` head can be retried.
The default `RateLimitRetry` retries a `429` rate limit up to 6 times, waiting the vendor's delay hint or equal-jitter
backoff from 0.5 s to 8 s. It does not wait for a hint longer than 60 s: the call returns at once with the hint.

Egress caps SSE lines at 32 MiB, one SSE event's data at 32 MiB, and unary response bodies at 32 MiB, those of `embed`,
`generate_image` and `generate_speech` at 256 MiB. It never follows HTTP `3xx` redirects so authorization headers cannot
leak across origins or downgrade to `http://`. Cooperative cancellation wins same-poll ties and surfaces as `cancelled`,
as detailed in [Errors](guide/errors.md).

`ClientOptions.observer` is the single telemetry hook, emitting closed, secret-free attempt and call events with a
safe diagnostic header allowlist. The client contains any observer exception or panic so telemetry cannot alter a
call. Built-in loggers, metrics, and trace exporters are omitted; see [Observer](guide/observer.md) to wire your own
stack.

## One specification and shared conformance suite

[`spec/v0.1.md`](../spec/v0.1.md) and its Draft 2020-12 JSON schemas define every rule once. The shared suite in
[`tck/`](../tck/README.md) runs pure rule vectors, loopback HTTP and SSE wire scenarios, and RFC 8785 (JCS) cassette
digests against all five implementations.

A parity gate verifies that every language passes the complete manifest, apart from the cases it lists
as not applicable to a language. See
[Conformance suite](developer/tck.md) for how the suite runs and enforces parity.
