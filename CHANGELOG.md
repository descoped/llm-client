# Changelog

All notable changes to `descoped/llm-client` are documented here.

## Unreleased

### Fixed

- **All languages:** a `2xx` Chat Completions body that holds a top-level `error` object instead of a completion is an error, not a successful empty `end_turn` response. OpenRouter sends a `200 OK` with only an `error` when the upstream provider fails after the headers went out; `dispatch` now classifies it exactly as the same error in a stream chunk, with OpenRouter's error mapping applied to `error.code` first, so `502` with `provider_name` is `transient` and `402` is `configuration`. TypeScript's stream did not apply OpenRouter's mapping to an error chunk and now does. Rust also took a stream chunk whose `error` was `null` for a failure; only an `error` object is one now, as in the other languages. The spec states the rule (§7, Chat Completions); TCK wire cases `wire/openrouter/err-200-error-body-upstream-transient`, `err-200-error-body-402-configuration`, `wire/openai-chat/err-200-error-body-server-error-transient` and `streaming-null-error-field-not-an-error`.
- **All languages:** Gemini minted call ids are stripped on replay also when the tool name contains a colon (`ns:get_weather`, which Gemini allows). The check split the id at its first colons, took `get_weather:<uuid>` for the UUID, and sent the minted id to Gemini as `functionCall.id` and `functionResponse.id`; it now takes the UUID after the last colon (spec §7, Gemini). TCK wire case `wire/gemini/replay-strips-minted-ids-tool-name-with-colon`, which also pins stripping for a name without a colon; the loopback server's `body_absent_keys` now indexes arrays with numeric path segments.
- **TypeScript, Java and Go:** OpenRouter's `settled_cost_usd` is the same string in every language. A number `usage.cost` is written as the shortest decimal that reads back as the same double, in plain notation: TypeScript wrote `2e-7` for `0.0000002`, Java wrote `0.00000020`, and Go kept the wire's own text (`1.10e-7`). A number cost that is not a finite double (`1e400`) now fails with `parse` in every language: Rust and Java already refused it, Python returned `"Infinity"`, and TypeScript and Go dropped it. The spec now defines the string (§7, OpenRouter) in place of "an exact decimal string"; TCK wire cases `wire/openrouter/settled-cost-plain-decimal-unary`, `-stream` and `err-cost-not-finite-parse`.
- **All languages:** `validate_dialect` walks the `properties` of every schema node, also one without `type` (`{"properties": {...}}` is valid JSON Schema). A disallowed keyword, an unsupported format or a `type: "object"` node without `additionalProperties: false` under such a node is now refused pre-flight as `configuration` instead of reaching the vendor, and its optional properties count toward `MAX_OPTIONAL_PARAMETERS` (spec §5.2).
- **Rust:** the unit variants of the tagged enums (`ToolChoice`, `ResponseFormat`, `SafetyCategory`, `FinishReason`, `StreamingChunk::ToolUseStop`, `LlmProviderError::Cancelled`) refuse unknown keys, as their struct variants already did. A request with `tool_choice: {"kind": "auto", "name": "..."}` or `response_format: {"kind": "auto", "schema": ...}` is refused instead of being read as `auto` and sent without the tool or schema (spec §1.5).
- **Go:** `ValidateDialect` and `IsStrictConformant` judge the JSON a schema marshals to. A schema whose `properties` or `$defs` are typed Go maps no longer skips the dialect gate or gets `strict: true` with optional properties, and a valid schema given as a struct, a typed map or `json.RawMessage` is no longer refused (spec §5.2, §5.3).
- **Go:** a `Message.Role` outside `system`, `user` and `assistant` (the zero value included) and a `Reasoning` outside the `ReasoningEffort` vocabulary are refused pre-flight as `configuration`. Chat Completions no longer drops such a message, the other adapters no longer send it as `user`, and Anthropic and Gemini no longer drop an unknown effort (spec §1.4, §2.4).
- **All languages:** a NaN or infinite `sampling.temperature` or `sampling.top_p` is refused pre-flight as `configuration` (spec §2.5 step 7). JSON cannot carry such a value: Rust and TypeScript sent it as `null`, Go failed when the request was sent, and Python raised a `ValueError` from the HTTP encoder.
- **TypeScript, Python, Java:** `validate_dialect` walks `properties` and root `$defs` entries in code-point order of their names, as Rust and Go already did, so a schema with more than one violation reports the same first one in every language. Python and Java walked insertion order; TypeScript sorted by UTF-16 code unit (spec §5.2).
- **Java:** `Sampling` refuses a non-finite `temperature` or `topP` and a negative `topK` with `LlmProviderException` (`configuration`) when it is built. Before, `dispatch`, `dispatchStream` and the cassette digest threw `IllegalArgumentException` for a NaN or infinite value (spec §2.6).
- **Java:** following the documented module-path setup for `SecretStorage.SAFE_BUFFERS` no longer fails closed. The library's `requires static io.descoped.safe` never resolves the optional module, so the application must also `requires io.descoped.safe;` or pass `--add-modules io.descoped.safe`; `java/README.md`, `docs/guide/secrets.md` and the Javadoc now say so, the error names that remedy instead of saying the jar is missing, and a module-path test runs the documented setup.
- **Java:** `LlmProviderException.getMessage()` names the kind and the HTTP status for `Configuration` and `Status` errors too (`configuration error: ...`, `unexpected HTTP status 302: ...`). Their `message` component accessors overrode the rendering, so a refused redirect with an empty body had an empty exception message.
- **Java:** `ClientOptions` refuses a duration the egress cannot count in `long` nanoseconds (above about 292 years, such as `ChronoUnit.FOREVER.getDuration()` or Kotlin's `Duration.INFINITE`) with `configuration`. Such a value used to build and then throw `ArithmeticException` from `dispatch`, and from a stream only after the request was sent (spec §6.1).
- **Java:** a `base_url` with an internationalized host (`exämple.com`) is stored and sent in its IDNA ASCII form (`xn--exmple-cua.com`), as the other languages' HTTP stacks send it, and a host `java.net.URI` still cannot parse as a server name (`my_host.example.com`, a percent-encoded name, `a..b`) is refused with `invalid_base_url`. Such a profile used to build, and every call then threw `IllegalArgumentException` from `java.net.http`.
- **TypeScript:** a timeout or retry wait above `2^31 - 1` ms no longer fires after 1 ms. Node.js clamps such a `setTimeout` to 1 ms, so a very long `streamIdleMs`, `unaryDeadlineMs` or `awaitingResponseMs` failed every call with `upstream_timeout`; timers are now armed at most `2^31 - 1` ms. TCK wire cases `unary-deadline-above-32-bit-ms` and `stream-timeouts-above-32-bit-ms` pin it in every language.
- **All languages:** one SSE event's data is now bounded. `data:` lines that never reach a blank line used to grow one event without limit (no chunk reached the caller and `stream_idle` never fired, since bytes kept arriving); the parser now fails with `parse` as soon as an event's data passes `MAX_SSE_EVENT_BYTES` (33,554,432 bytes, the unary body cap, so a stream accepts every response `dispatch` accepts). `SseParseError` gains the variant `event_too_large` (Go: `ErrSSEEventTooLarge`) (spec §3).
- **All languages:** an OpenAI Responses stream that the content filter cuts in the middle of a tool call now ends like `dispatch` of the same reply: the text with `filtered { safety }`. It failed with `parse` ("unterminated tool_use block"), because the stream had already sent the cut call's start and only `max_tokens` let the aggregator drop it. The `openai` stream now holds each `function_call` until the vendor finishes it and drops one that is incomplete, so its tool chunks arrive when the call ends rather than as the arguments stream. Spec §7 now states the incomplete-reason mapping (`content_filter` is `filtered { safety }`) that the code and docs already followed.

### Added

- **TCK:** wire cases for the two Gemini auth rows of the spec §7 table that no case dispatched: `wire/gemini/vertex-gcp-adc-streaming-path-and-bearer` (the Vertex project/location publisher path with `alt=sse`, the access token only as `Authorization: Bearer`) and `wire/gemini/developer-oauth-bearer-unary` (an `oauth_bearer` token as `Authorization: Bearer`, never `x-goog-api-key`).
- **TCK:** `validate_dialect` vectors for each disallowed keyword, an unsupported format, an external and an unresolved `$ref`, `minItems: 2`, both limits and their boundaries, and `properties` under a node without `type`; the `$ref` cycle vector now pins its path, and three vectors pin which violation comes first (property names written out of order, a name outside the BMP, `$defs` names). Wire cases `err-blank-tool-name`, `err-compat-unsupported-top-k` and `err-openrouter-unsupported-top-k`. `request-decoding.json`, a new vector file: a request whose `tool_choice` or `response_format` carries a key its kind does not define is refused, unit variants included. `model-routing.json` cases take an `operation` (default `resolve_model_route`), with two `refuse_ambiguous_routes` cases, as spec §8.1 already said the file covers.
- **Spec:** §1.5 lists whitespace-only tool names and `prompt_caching` as §2.5 already did. §2.5 step 7 refuses a non-finite `temperature` or `top_p`; §5.2 states the walk order (code-point order of property and `$defs` names).
- **TCK:** `sse-parser.json` cases built by a `generated` field (fed in 64 KiB pushes, with an expected error required to come from a push): an oversized line that never ends, so the 1 MiB line cap must hold while a line is read and not only at its terminator or EOF, and the 32 MiB event cap from both sides (spec §8.1).
- **TCK:** `wire/openai-responses/err-request-deadline-slow-body` pins that `unary_deadline` bounds the full body read and not only the wait for headers: the headers arrive at once and the body stalls halfway (spec §6.1).
- **TCK:** `wire/openai-responses/unary-incomplete-content-filter-tool` and `streaming-incomplete-content-filter-tool`, the same incomplete reply cut by `content_filter` in unary and streaming mode.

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
