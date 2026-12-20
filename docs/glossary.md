---
title: Glossary
description: The terms llm-client uses, each defined once in plain language.
order: 3
---

# Glossary

Each term used across the llm-client documentation is defined once here, in alphabetical order.

## Adapter

The vendor translation layer that turns an `LlmRequest` into a vendor's HTTP payload and maps replies back into typed
values. Each `ProviderKind` binds to one adapter through `create_provider` or a direct vendor factory. See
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

A closed `ProviderCapability` value (`basic_completion`, `streaming`, `tool_use`, `structured_outputs`,
`multi_turn_reasoning`, `prompt_caching`, `web_search`, `web_fetch`, `code_execution`, `file_search`, `mcp`,
`tool_search`, or `computer_use`) advertised by a provider. Preflight rejects requests that need an unadvertised
capability with `capability_unsupported` before any network call. See [Providers](guide/providers.md).

## Cassette

A portable JSON file (`LlmCassette`) that maps each `request_digest` to a recorded unary `LlmResponse`.
`RecordingProvider` writes successful `dispatch` exchanges to a cassette, and `ReplayProvider` replays them offline in
any of the six languages. See [Cassettes](guide/cassettes.md).

## Catalog

A caller-supplied list of `ModelSpec` entries defining canonical model IDs, aliases, provider keys, limits, and
capabilities. `resolve_model_route` matches requests against the catalog, and `reconcile_catalog` compares it with live
`list_models` results. See [Models and routing](guide/models-and-routing.md).

## Citation

A source the provider gives for a `text` block of its answer: a page by its `url` or a file by its name or id, and where
reported the cited text and the part of the text it belongs to. See [Provider tools](guide/provider-tools.md#sources).

## Computer use

The provider's own set of actions on a screen (`ComputerUse`), which the model asks for as tool calls and your code
carries out. See [Computer use](guide/computer-use.md).

## Credential

A closed `ProviderCredential` holding authentication material (`api_key`, `oauth_bearer`, or `gcp_adc`) separately from
`ProviderProfile`. It always formats as `<redacted:kind>`, never serializes raw secrets, and copies bytes into each
provider so the provider wipes them on close. See [Credentials](guide/credentials.md).

## Dialect

The cross-provider JSON Schema subset checked by `validate_dialect` before sending a `json_schema` response format. It
requires `additionalProperties: false` on every object, rejects external or cyclic `$ref` links, and caps optional
properties and `anyOf` branches. See [Structured output](guide/structured-output.md).

## Egress

The shared HTTP transport layer beneath every adapter (internal, not public API). It enforces timeouts, runs each
attempt through the [limiter](#limiter) and the [retry policy](#retry-policy), refuses `3xx` redirects, bounds response
bodies, SSE lines and SSE events, and honours cooperative cancellation. See [Architecture](developer/architecture.md).

## Embedding

The vector an embedding model makes from a text, so that texts can be compared by meaning. A provider's `Embedder`
returns them. See [Embeddings](guide/embeddings.md).

## Finish reason

The closed `FinishReason` value on `LlmResponse` stating why generation stopped (`end_turn`, `max_tokens`,
`stop_sequence`, `tool_use`, `paused`, or `filtered` with a `SafetyCategory`). Both unary and streaming paths normalize
`end_turn` to `tool_use` when the response contains tool calls. See [Responses](guide/responses.md).

## Image generation

Making an image from a text, or changing images. A provider's `ImageGenerator` does it. See
[Images](guide/images.md).

## Limiter

The optional `ClientOptions.limiter` that admits each HTTP attempt before it is sent and is told how it ended. It may
make an attempt wait or refuse it as `rate_limited` with reason `limiter`. The shipped `AimdLimiter` keeps an
additive-increase, multiplicative-decrease concurrency limit per profile and model, cut only by a `429` rate limit.
See
[Limiters](guide/limiters.md).

## Loopback exemption

The rule allowing plain `http://` base URLs only when the host as written is `localhost` (case-insensitive),
`127.0.0.1`, or `[::1]`. An `openai_compatible` profile on a loopback host with no Azure fields may also omit a
credential. See [Providers](guide/providers.md).

## North Star

The Rust implementation (`rust/`), built first after any change to the specification and conformance fixtures.
TypeScript, Python, Java, and Go follow it and match its behaviour through the shared conformance suite. See
[Architecture](developer/architecture.md).

## Observer

An optional synchronous `LlmObserver` hook set on `ClientOptions` to receive `AttemptEndEvent` per HTTP attempt and
`CallEndEvent` once per call. Events carry only closed, secret-free metadata, and observer failures are contained
without affecting the call. See [Observer](guide/observer.md).

## Parity

The requirement that all five implementations (Rust, TypeScript, Python, Java, and Go) pass every scenario in
`tck/manifest.json` without a failure, apart from the cases the manifest lists as not applicable to a language.
`tck/verify_parity.py` checks each language's report file against the manifest in CI. See [TCK](developer/tck.md).

## Preflight

The local validation pass (`preflight_check`) that runs before any HTTP request leaves the client. It checks
cancellation, `model`, `max_tokens`, unique non-empty tool names, advertised capabilities, JSON Schema dialect rules,
finite `temperature` and `top_p`, `sampling.top_k`, `reasoning: none` on Gemini, images and PDFs, the options of
provider tools, `strict` tools on Gemini, and computer use. See [Requests](guide/requests.md).

## Profile

A validated, immutable, secret-free `ProviderProfile` describing one configured endpoint (`id`, `kind`, optional
`base_url`, Azure fields, `reasoning_field`, `serves`, and defaults). Construction refuses unknown fields and invalid or
non-loopback `http://` URLs with `ProfileError`. See [Providers](guide/providers.md).

## Provider kind

The closed `ProviderKind` enum (`openai`, `openai_compatible`, `gemini`, `anthropic`, or `openrouter`) selecting a
profile's wire protocol adapter. Multiple profiles may share the same provider kind with distinct endpoints or
credentials. See [Providers](guide/providers.md).

## Provider tool

A tool the provider runs on its own servers during a call (`ProviderTool`: `web_search`, `web_fetch`,
`code_execution`, `file_search`, `mcp` or `tool_search`), as opposed to a `ToolDefinition`, which your code runs. See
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

The `ClientOptions.retry_policy` that decides whether an attempt that failed before any `2xx` response head is tried
again, and after how long. The default `RateLimitRetry` retries `429` rate limits; `ResilientRetry` also retries
`5xx`, overload and transport errors, within a retry budget that successes refill; `NoRetry` retries nothing. See
[Retries and timeouts](guide/retries-and-timeouts.md#retry-policies).

## Safe header

A response header on the diagnostic allowlist (`retry-after`, `retry-after-ms`, `request-id`, `anthropic-request-id`,
`x-request-id`, and prefixes `x-ratelimit` and `anthropic-ratelimit`). `capture_safe_headers` omits all other headers
and renders non-printable or non-ASCII values as `"<non-ascii>"`. See [Secrets](guide/secrets.md).

## TCK

The shared Technology Compatibility Kit under `tck/` that verifies every implementation against the specification. It
combines pure JSON vectors (`tck/vectors/`), loopback HTTP and SSE scenarios (`tck/wire/` against `tck/server/`), and
`tck/verify_parity.py`. See [TCK](developer/tck.md).

## Text to speech

Reading a text aloud as audio. A provider's `SpeechGenerator` does it, whole or as a stream while the audio is made.
See [Text to speech](guide/speech.md).

## Tool coercion

An explicit opt-in fallback (`coerce_via_tool_use` and `extract_coerced_response`) that obtains structured JSON by
forcing one tool call (`ToolChoice.tool`). It deliberately bypasses `validate_dialect` and is never invoked
automatically. See [Structured output](guide/structured-output.md).

## Transcription

Turning a recording of speech into text. A provider's `Transcriber` does it. See
[Transcription](guide/transcription.md).
