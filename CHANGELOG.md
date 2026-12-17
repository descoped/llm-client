# Changelog

All notable changes to `descoped/llm-client` are documented here.

## Unreleased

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
