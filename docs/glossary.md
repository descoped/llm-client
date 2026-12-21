---
title: Glossary
description: Canonical definitions of llm-client types, mechanisms, and repository terms.
order: 3
---

# Glossary

Canonical definitions for every term used across the llm-client documentation, in alphabetical order.

## Adapter

The vendor translation layer that serializes an `LlmRequest` into a vendor HTTP payload and decodes responses and errors
into typed values. Each `ProviderKind` binds to one adapter through `create_provider` or a direct vendor factory. See
[Wire adapters](developer/wire-adapters.md).

## Aggregator

The deterministic `StreamAggregator` state machine that folds `StreamingChunk` items into a single `LlmResponse`. It
validates tool-call framing, normalizes the finish reason, and matches the output of unary `dispatch`. See
[Streaming](guide/streaming.md).

## Auth mode

The secret-free `ProviderAuthMode` value reporting how a provider authenticates (`api_key`, `oauth_bearer`, `gcp_adc`,
or `unspecified`). It is safe for health checks, logs, and status output because it carries no secret material. See
[Credentials](guide/credentials.md).

## Capability

A closed `ChatCapability` value (`streaming`, `tool_use`, `structured_outputs`, `multi_turn_reasoning`,
`prompt_caching`, `web_search`, `web_fetch`, `code_execution`, `file_search`, `mcp`, `tool_search`, or `computer_use`)
advertised by a provider's chat. A plain completion needs none. Preflight rejects requests requiring an unadvertised
capability with `capability_unsupported` before any network call. See [Requests](guide/requests.md).

## Cassette

A portable JSON file (`LlmCassette`) mapping each `request_digest` to a recorded unary `LlmResponse`.
`RecordingProvider` writes successful `dispatch` exchanges to a cassette, and `ReplayProvider` replays them offline in
any of the six languages. See [Cassettes](guide/cassettes.md).

## Catalog

A caller-supplied list of `ModelSpec` entries defining canonical model IDs, aliases, provider keys, limits, and
capabilities. `resolve_model_route` matches requests against the catalog, and `reconcile_catalog` compares it with live
`list_models` results. See [Models and routing](guide/models-and-routing.md).

## Chat

The call interface a provider gives out for conversations: `chat()` returns a `Chat` with `capabilities()`,
`min_output_tokens()`, `dispatch`, and `dispatch_stream`. Every adapter but `system_one` has one. See
[Providers](guide/providers.md#provider-and-call-interfaces).

## Citation

A source attribution attached to a `text` content block: a web page (`url`) or a file (name or id), along with the cited
excerpt and character span when reported. See [Provider tools](guide/provider-tools.md#citations-and-sources).

## Computer use

A provider-defined set of screen interaction actions (`ComputerUse`) requested by the model as tool calls and executed
by the host application. See [Computer use](guide/computer-use.md).

## Credential

A closed `ProviderCredential` holding authentication material (`api_key`, `oauth_bearer`, or `gcp_adc`) separately from
`ProviderProfile`. It always formats as `<redacted:kind>`, never serializes raw secrets, and copies bytes into each
provider so the provider wipes them on close. See [Credentials](guide/credentials.md).

## Decision

Typed questions about one state, text or JSON, answered with calibrated probabilities instead of generated text. A
`system_one`, `openrouter`, or `openai` provider gives out a `Decider`, whose `decide` call returns one `Answer` per
question. See [Decisions](guide/decisions.md).

## Dialect

The cross-provider JSON Schema subset validated by `validate_dialect` before sending a `json_schema` response format. It
requires `additionalProperties: false` on every object, rejects external or cyclic `$ref` links, and caps optional
properties and `anyOf` branches. See [Structured output](guide/structured-output.md).

## Egress

The shared internal HTTP transport layer beneath every adapter (not public API). It enforces timeouts, runs each attempt
through the [limiter](#limiter) and [retry policy](#retry-policy), refuses `3xx` redirects, bounds response bodies, SSE
lines, and SSE events, and honours cooperative cancellation. See [Architecture](developer/architecture.md).

## Embedding

A dense numeric vector produced from input text by an embedding model for semantic similarity comparisons, returned by a
provider's `Embedder`. See [Embeddings](guide/embeddings.md).

## Finish reason

The closed `FinishReason` value on `LlmResponse` stating why generation stopped (`end_turn`, `max_tokens`,
`stop_sequence`, `tool_use`, `paused`, or `filtered` with a `SafetyCategory`). Both unary and streaming paths normalize
`end_turn` to `tool_use` when the response contains tool calls. See [Responses](guide/responses.md).

## Image generation

Text-to-image generation and image editing performed through a provider's `ImageGenerator`. See
[Images](guide/images.md).

## Limiter

The optional `ClientOptions.limiter` hook that gates each HTTP attempt before dispatch and receives its outcome. A
limiter may queue an attempt or reject it as `rate_limited` with reason `limiter`. The built-in `AimdLimiter` maintains
an additive-increase, multiplicative-decrease concurrency limit per profile and model, reducing only on `429` rate
limits. See [Limiters](guide/limiters.md).

## Loopback exemption

The rule allowing plain `http://` base URLs only when the host as written is `localhost` (case-insensitive),
`127.0.0.1`, or `[::1]`. A `system_one` profile, or an `openai_compatible` profile with no Azure fields, on a loopback
host may also omit a credential. See [Providers](guide/providers.md).

## North Star

The Rust implementation (`rust/`), updated first after any change to the specification and conformance fixtures.
TypeScript, Python, Java, and Go follow it and match its behaviour through the shared conformance suite. See
[Architecture](developer/architecture.md).

## Observer

An optional synchronous `LlmObserver` hook configured on `ClientOptions` to receive `AttemptEndEvent` per HTTP attempt
and `CallEndEvent` once per call. Events carry only closed, secret-free metadata, and observer failures are contained
without affecting the call. See [Observer](guide/observer.md).

## Parity

The requirement that all five implementations (Rust, TypeScript, Python, Java, and Go) pass every scenario in
`tck/manifest.json`, excluding cases explicitly marked `not_applicable` for a language. `tck/verify_parity.py` enforces
each language's report against the manifest in CI. See [TCK](developer/tck.md).

## Preflight

The local validation pass (`preflight_check`) executed before any network I/O. It validates cancellation state, `model`,
`max_tokens`, unique non-empty tool names, advertised capabilities, JSON Schema dialect rules, finite `temperature` and
`top_p`, `sampling.top_k`, `reasoning: none` on Gemini, image and PDF inputs, provider-tool options, `strict` tools on
Gemini, and computer use. See [Requests](guide/requests.md).

## Profile

A validated, immutable, secret-free `ProviderProfile` describing one configured endpoint (`id`, `kind`, optional
`base_url`, Azure fields, `reasoning_field`, `serves`, and defaults). Construction rejects unknown fields and invalid or
non-loopback `http://` URLs with `ProfileError`. See [Providers](guide/providers.md).

## Provider

The connection to one provider instance (`Provider`): its profile, credential, and egress. Apart from `list_models` it
makes no call of its own; it gives out call interfaces (`chat()`, `embedder()`, `transcriber()`, `image_generator()`,
`speech_generator()`, `decider()`), each absent when the provider does not offer that kind of call. See
[Providers](guide/providers.md#provider-and-call-interfaces).

## Provider kind

The closed `ProviderKind` enum (`openai`, `openai_compatible`, `gemini`, `anthropic`, `openrouter`, or `system_one`)
selecting a profile's wire protocol adapter. Multiple profiles may share the same provider kind with distinct endpoints
or credentials. See [Providers](guide/providers.md).

## Provider tool

A server-side tool executed by the vendor during a request (`ProviderTool`: `web_search`, `web_fetch`,
`code_execution`, `file_search`, `mcp`, or `tool_search`), in contrast to a client-executed `ToolDefinition`. See
[Provider tools](guide/provider-tools.md).

## Reasoning signature

An opaque vendor token carried on `thinking`, `tool_use`, or `redacted_thinking` blocks (`signature`, `encrypted`, or
`data`). llm-client preserves these tokens verbatim across multi-turn conversations via `to_assistant_message` without
decoding or altering them. See [Reasoning](guide/reasoning.md).

## Request digest

The lowercase hex SHA-256 hash of an `LlmRequest` serialized as RFC 8785 (JCS) canonical JSON. Identical key sorting
and number formatting make `request_digest` match cassettes across all six languages. See
[Cassettes](guide/cassettes.md).

## Retry policy

The `ClientOptions.retry_policy` hook that decides whether to retry an attempt failed before a `2xx` response head, and
computes the backoff delay. `RateLimitRetry` (default) retries `429` rate limits; `ResilientRetry` also retries `5xx`,
overload, and transport errors within a retry budget refilled by successes; `NoRetry` disables retries. See
[Retries and timeouts](guide/retries-and-timeouts.md#retry-policies).

## Safe header

A response header on the diagnostic allowlist (`retry-after`, `retry-after-ms`, `request-id`, `anthropic-request-id`,
`x-request-id`, `x-typesafe-request-id`, and prefixes `x-ratelimit` and `anthropic-ratelimit`). `capture_safe_headers`
omits all other headers and renders non-printable or non-ASCII values as `"<non-ascii>"`. See
[Secrets](guide/secrets.md).

## TCK

The shared Technology Compatibility Kit under `tck/` that verifies every implementation against the specification. It
combines pure JSON vectors (`tck/vectors/`), loopback HTTP and SSE scenarios (`tck/wire/` against `tck/server/`), and
`tck/verify_parity.py`. See [TCK](developer/tck.md).

## Text to speech

Synthesizing audio from text via a provider's `SpeechGenerator`, either as a complete buffer or as a streamed byte
sequence. See [Text to speech](guide/speech.md).

## Tool coercion

An explicit opt-in fallback (`coerce_via_tool_use` and `extract_coerced_response`) that obtains structured JSON by
forcing one tool call (`ToolChoice.tool`). It deliberately bypasses `validate_dialect` and is never invoked
automatically. See [Structured output](guide/structured-output.md).

## Transcription

Converting recorded speech audio into text via a provider's `Transcriber`. See [Transcription](guide/transcription.md).
