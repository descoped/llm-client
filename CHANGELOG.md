# Changelog

All notable changes to `descoped/llm-client` are documented here.

## Unreleased

### Fixed

- **All languages:** a `2xx` Chat Completions body that holds a top-level `error` object instead of a completion is an error, not a successful empty `end_turn` response. OpenRouter sends a `200 OK` with only an `error` when the upstream provider fails after the headers went out; `dispatch` now classifies it exactly as the same error in a stream chunk, with OpenRouter's error mapping applied to `error.code` first, so `502` with `provider_name` is `transient` and `402` is `configuration`. TypeScript's stream did not apply OpenRouter's mapping to an error chunk and now does. Rust also took a stream chunk whose `error` was `null` for a failure; only an `error` object is one now, as in the other languages. The spec states the rule (§7, Chat Completions); TCK wire cases `wire/openrouter/err-200-error-body-upstream-transient`, `err-200-error-body-402-configuration`, `wire/openai-chat/err-200-error-body-server-error-transient` and `streaming-null-error-field-not-an-error`.
- **All languages:** Gemini minted call ids are stripped on replay also when the tool name contains a colon (`ns:get_weather`, which Gemini allows). The check split the id at its first colons, took `get_weather:<uuid>` for the UUID, and sent the minted id to Gemini as `functionCall.id` and `functionResponse.id`; it now takes the UUID after the last colon (spec §7, Gemini). TCK wire case `wire/gemini/replay-strips-minted-ids-tool-name-with-colon`, which also pins stripping for a name without a colon; the loopback server's `body_absent_keys` now indexes arrays with numeric path segments.
- **TypeScript, Java and Go:** OpenRouter's `settled_cost_usd` is the same string in every language. A number `usage.cost` is written as the shortest decimal that reads back as the same double, in plain notation: TypeScript wrote `2e-7` for `0.0000002`, Java wrote `0.00000020`, and Go kept the wire's own text (`1.10e-7`). A number cost that is not a finite double (`1e400`) now fails with `parse` in every language: Rust and Java already refused it, Python returned `"Infinity"`, and TypeScript and Go dropped it. The spec now defines the string (§7, OpenRouter) in place of "an exact decimal string"; TCK wire cases `wire/openrouter/settled-cost-plain-decimal-unary`, `-stream` and `err-cost-not-finite-parse`.

### Added

- **TCK:** wire cases for the two Gemini auth rows of the spec §7 table that no case dispatched: `wire/gemini/vertex-gcp-adc-streaming-path-and-bearer` (the Vertex project/location publisher path with `alt=sse`, the access token only as `Authorization: Bearer`) and `wire/gemini/developer-oauth-bearer-unary` (an `oauth_bearer` token as `Authorization: Bearer`, never `x-goog-api-key`).

## 0.1.1 - 2026-12-17

Published: Python, Go

A patch release of the Go and Python clients. Rust, TypeScript and Java have no change in this release, so they stay at
0.1.0 on their registries; from this version on, a release publishes only the packages it changes.

### Fixed

- **Go:** cancelling a stream now stops it at once. `ChunkStream.Next` and `All` check the caller's context before every chunk, so no chunk already buffered (up to 32) and no other error is delivered after a cancel, as in the other languages (spec §1.7).
- **Go:** a slow consumer no longer gets a spurious `upstream_timeout { phase: "stream_idle" }`. The idle timer is reset after a read's chunks are handed over, so only silence on the wire counts (spec §6.1).
- **Go and Python:** `RecordingProvider` and `ReplayProvider` keep their own copy of each response. A caller's change to a response it was given (a tool input, a signature) no longer changes a recording, a cassette or a later replay, as `docs/guide/cassettes.md` promises and Rust, TypeScript and Java already did.

### Added

- **Releases:** a release publishes only the packages it changes. The five packages keep one version number and one
  tag, and every package is bumped to it, so a package nothing changed in skips that version on its registry. The
  `Published:` line under each version's heading says which packages it published (`RELEASING.md`).
- **TCK:** `pause_after_first_chunk_ms` (the runner stops pulling a stream for that long after the first chunk) and `expected.max_chunks`, with the wire cases `stream-slow-consumer-not-idle` and `err-cancel-mid-stream-no-stale-chunks`. The spec now states both rules in words: no chunk after a cancel (§1.7), and time the caller takes is not wire silence (§6.1).

## 0.1.0 - 2026-12-16

Published: Rust, TypeScript, Python, Java, Go

Initial public release of `descoped/llm-client`: a direct, zero-framework LLM wire client across five native implementations bound by one shared specification (`spec/v0.1.md`) and one executable conformance suite (`tck/`).

### Packages

- **Rust:** `descoped-llm-client` (`descoped_llm_client`, edition 2024, MSRV 1.100)
- **TypeScript:** `@descoped/llm-client` (strict ESM, Node >= 24, zero runtime dependencies)
- **Python:** `descoped-llm-client` (`import descoped_llm_client`, Python >= 3.11, `asyncio`, `httpx` only)
- **Java:** `io.descoped.llm:llm-client` (Java 25+, JPMS `io.descoped.llm.client`, Kotlin JVM 25+ compatible via optional JSpecify `@NullMarked` / `@Nullable`, optional `io.descoped.safe:safe-buffers` off-heap secret storage)
- **Go:** `github.com/descoped/llm-client/go` (Go 1.26+, stdlib-only, zero external dependencies)

### Highlights

- **Five vendor adapters, one credential per platform:** OpenAI (Responses API, also accepting Responses-compatible endpoints), OpenAI-compatible (Chat Completions, Azure OpenAI, and keyless local loopback endpoints), Google Gemini (Developer API and Vertex AI via `gcp_adc`), Anthropic (Messages API with adaptive reasoning and ephemeral prompt caching), and OpenRouter.
- **Secret isolation and fail-closed validation:** `ProviderProfile` is secret-free by construction; `ProviderCredential` redacts to `<redacted:kind>` in every string, debug, repr, log, and error path; every concrete provider owns its own copy of the secret bytes, wipes them on close/drop, and fails closed afterwards. Unknown keys, incompatible credentials, malformed keys, unadvertised capabilities, non-loopback `http://` URLs, redirects, and ambiguous model routes are refused before any network call.
- **Ergonomic, thin facade:** Seven direct vendor factories (`openai`, `gemini`, `gemini_vertex`, `anthropic`, `openrouter`, `openai_compatible`, `azure_openai`), `LlmResponse` projections (`text`, `thinking`, `tool_uses`, verbatim `to_assistant_message` preserving opaque reasoning/tool signatures, strict `parse_json`), `Message` tool-result constructors, `collect_stream` / `ChunkStream.collect`, live paginated `list_models()`, and `reconcile_catalog`.
- **Production egress, streaming, observability, and testing:** Bounded WHATWG-subset SSE parser and normative `StreamAggregator` matching unary responses identically; configurable connect, unary, header, and raw-byte stream-idle timeouts; bounded `429`-only retries honouring `Retry-After` and cancellable while sleeping; closed, secret-free `ClientOptions.observer` telemetry (`AttemptEndEvent` + `CallEndEvent` with `TokenUsage`); structured-output JSON Schema dialect validation and explicit tool coercion; and cross-language RFC 8785 JCS cassette recording/replay (`RecordingProvider` / `ReplayProvider`).
