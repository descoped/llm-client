---
title: Wire adapters
description: >-
  Wire adapter responsibilities, error mapping, shared invariants, and the checklist for adding a new ProviderKind.
order: 4
---

# Wire adapters

Wire adapters implement `Provider` and its call interfaces, and translate between the typed client contract and vendor
HTTP APIs. Five concrete adapters cover every `ProviderKind` value: `OpenAiResponsesProvider` serves `openai`,
`OpenAiChatProvider` serves `openai_compatible` and `openrouter`, `GeminiProvider` serves `gemini`, `AnthropicProvider`
serves `anthropic`, and `SystemOneProvider` serves `system_one`.

`SystemOneProvider` exposes a `Decider` and no `Chat`. `OpenAiChatProvider` exposes a `Decider` for `openrouter`, with
the same request and response body format as `SystemOneProvider`. `OpenAiResponsesProvider` exposes a `Decider` for
OpenAI's `/v1/decisions` endpoint.

See [Architecture](architecture.md) for module layering and [Providers and endpoints](../guide/providers.md) for
caller-facing profile rules.

## Adapter responsibilities

Each adapter owns protocol-specific wire translation and delegates preflight checks, retries, and SSE framing to shared
layers.

| Responsibility | What each concrete adapter implements |
|---|---|
| Request construction | Extracts system text and maps messages, images and PDFs, tools, provider tools, computer use, JSON Schema format, reasoning controls, and sampling fields into vendor JSON and endpoint URLs. |
| Auth injection | Validates credential compatibility at construction, owns a copy of the secret that is wiped on close, and injects auth headers per request (`Authorization: Bearer`, `api-key`, `x-goog-api-key`, or `x-api-key` plus `anthropic-version` and OAuth `anthropic-beta`). |
| Unary and stream translation | Parses unary JSON into `LlmResponse`, emits an initial `ModelId` chunk on streams, and maps vendor SSE frames into `StreamingChunk` events without double-counting reasoning tokens. `OpenAiChatProvider` also extracts OpenRouter `UpstreamRoute`. |
| Error mapping | Maps vendor HTTP error bodies and mid-stream SSE errors, and falls back to the HTTP status (`402` and `429` to `RateLimited` with its reason, `408` and `5xx` to `Transient`, others to `Status`). Extracts delay hints from non-`2xx` responses. |
| Embeddings | Exposes an `Embedder` where supported: request serialization, float and base64 vector decoding, and HTTP `400` oversized-input classification. Absent on `AnthropicProvider`, `SystemOneProvider`, and Gemini with `gcp_adc`. |
| Transcription | Exposes a `Transcriber` on the same providers: multipart (OpenAI dialect) or JSON requests, unsupported-field handling, and decoding of text, word timestamps, speaker diarization, and usage. |
| Images | Exposes an `ImageGenerator` on the same providers: JSON request serialization, unsupported-field handling, image and media-type decoding, usage accounting, and content-policy error classification. |
| Model listing | Implements `list_models` and populates each `ModelInfo` only from vendor-published metadata, without hardcoded fallbacks. |

Adapters classify vendor-specific failures identically on the unary and streaming paths:

- Context overflow maps HTTP `400` vendor codes and phrases to `ContextExceeded` across OpenAI-family, Gemini
  (`INVALID_ARGUMENT`), and Anthropic (`invalid_request_error`) responses.
- Output that the vendor reports as malformed maps to `FinishReason::MalformedOutput`, never to `Filtered`.
- Refusals and safety blocks map to `FinishReason::Filtered` with the matching `SafetyCategory`. OpenRouter HTTP `403`
  moderation responses with a non-null `metadata.reasons` map to `LlmProviderError::Filtered`, as do responses whose
  `metadata.error_type` is `content_policy_violation` or `refusal` (`null` fields count as absent).
- The reason of a `429` comes from the error body: `quota` for exhausted credit, spend, or billing limits, `rate`
  otherwise. A `402` maps to `quota`, except OpenRouter's in-flight budget rejection, which maps to `rate`.
- Delay hints come from the `retry-after-ms` or `Retry-After` header of any non-`2xx` response. Gemini and OpenRouter
  `429` responses fall back to a hint in the body.
- Content-policy rejections map from `error.code` to `Filtered` in every operation of the OpenAI dialect. OpenRouter
  maps `metadata.error_type` `context_length_exceeded` to `ContextExceeded`.
- An `error` object received after `2xx` response headers passes through the operation's HTTP error classifier. Its
  status is the one in the object, or the one its error code or type maps to. One function handles unary bodies, model
  list pages, and stream events: `error` events on Responses and Anthropic, `response.failed` on Responses, and `error`
  objects in Chat Completions and Gemini chunks.

`list_models` reads a single `{ data }` page for OpenAI, OpenAI-compatible, Azure, and OpenRouter, and extracts the
per-model metadata that OpenRouter publishes.

Gemini Developer API (`nextPageToken`, stripping the `models/` prefix) and Anthropic (`has_more` with `last_id`) follow
cursor pagination up to `MAX_MODEL_LIST_PAGES` (20 pages). Both fail with `Parse` on a repeated cursor or more than 20
pages, and Anthropic also on a missing `last_id`. Gemini Vertex (`gcp_adc`) rejects `list_models` with `Configuration`.

## Shared adapter invariants

Every concrete adapter enforces the same invariants in all implementations:

- **Path-segment encoding**: `encode_path_segment` percent-encodes `model` in Gemini URLs and `deployment` in Azure Chat
  Completions URLs using RFC 3986 unreserved bytes. It encodes `.` as `%2E` and `..` as `%2E%2E`, and profile validation
  also rejects `.` and `..` for Azure `deployment`.
- **Minimum output tokens**: the chat of `openai` enforces `min_output_tokens` of `16`, while `openai_compatible`,
  `openrouter`, `gemini`, and `anthropic` enforce `1`. Preflight compares `request.max_tokens` against this minimum
  before any HTTP request.
- **Default capability sets**: every `Chat` advertises `streaming`, `tool_use`, `structured_outputs`, and
  `multiple_opening_system_messages`. The kinds add:
  - `openai`, `gemini`, and `anthropic`: `prompt_caching`, `code_execution`, `computer_use`, and `mcp` (`gemini` omits
    `mcp` with `gcp_adc`)
  - `openai`, `gemini`, `anthropic`, and `openrouter`: `web_search`
  - `gemini`, `anthropic`, and `openrouter`: `web_fetch`
  - `openai` and `gemini`: `file_search`
  - `openai` and `anthropic`: `tool_search`
  - every kind except `gemini`: `later_system_message`
- **Capability override**: `ClientOptions.chat_capabilities_override` replaces the default set. Provider tools, computer
  use, and a later `system` message remain rejected when the kind has no wire representation for them.
- **Adapter capabilities vs. model metadata**: `Chat.capabilities()` reports what the wire adapter supports, and
  `preflight_check` validates requests against it. Per-model limits and features come only from `list_models`.
- **Delegation to `HttpEgress`**: concrete adapters delegate HTTP transport, disabled redirects, every timeout, and the
  attempt loop with its retry policy and limiter to shared `HttpEgress`. `HttpEgress` also sends
  `Accept-Encoding: identity` on every request, captures safe diagnostic headers, and invokes the attempt-level observer
  hooks. It limits a unary response body to 32 MiB, or 256 MiB for `embed`, `generate_image`, and `generate_speech`, and
  truncates an error body at 1 MiB.
- **Observer attachment in factories only**: `create_provider` (Java `LlmProviders.create`) and the direct factories
  wrap the adapter for call-level observation. In Rust, TypeScript, Python, and Go, a concrete constructor fails with a
  configuration error when `ClientOptions.observer` is set. Java keeps concrete adapters in the unexported
  `io.descoped.llm.client.internal.adapters` package.

## Adding a new provider kind

Every match on `ProviderKind` is exhaustive, with no wildcard branch. Follow the change order in
[Changing behaviour](changing-behaviour.md) and verify parity with [Conformance suite](tck.md) when adding a kind:

1. **Specification and JSON schemas**: update `spec/v0.3.md` and `spec/schemas/provider-profile.schema.json`
   (`$defs/ProviderKind`, plus `$defs/ModelSpec.properties.provider` if adding a catalog key).
   `spec/schemas/tck-wire-scenario.schema.json` references `ProviderKind` from the profile schema.
2. **Conformance suite and parity tooling**: add a wire suite under `tck/wire/` and update profile, credential,
   routing, and reconciliation vectors under `tck/vectors/`. Register new cases in `tck/manifest.json` and add the kind
   to `VALID_PROVIDER_KINDS` in `tck/verify_parity.py`. Add a self-test scenario to
   `tck/smoke-selftest/smoke-scenarios.json` and update `tck/server/src/main.rs`.
3. **Closed `ProviderKind` types in every implementation**: add the variant to `ProviderKind`, its `ALL` list, and its
   wire and JSON parser (`isProviderKind`, `fromWireValue`, `IsValid`). Add its `catalog_provider` branch, which
   `resolve_model_route` and `reconcile_catalog` use.
4. **Profile validation and preflight matches in every implementation**: update the `ProviderProfile` rules for base URL
   requirements, kind-specific fields, and credential-free loopback access. Update the exhaustive `ProviderKind` matches
   in `preflight_check` (Java `Preflight.check`) for sampling fields, reasoning `none`, media, provider tools, `strict`,
   and computer use. Update the extractors of the `429` reason and the body delay hint.
5. **Adapter, factory dispatch, and direct factory in every implementation**: implement the concrete adapter (credential
   checks, auth headers, request/response/stream/error translation, `list_models`, the `chat` with its capabilities and
   `min_output_tokens`, plus `embedder`, `transcriber`, `image_generator`, `speech_generator`, and `decider` where
   supported). Wire it into `create_provider` (Java `LlmProviders.create`), add a direct factory helper, and export
   public symbols.
6. **Test and smoke harnesses in every implementation**: update explicit kind switches in TCK runners (such as Go
   `tck_test.go`). Add the new target to the loopback self-test and live smoke harnesses (`live_smoke` /
   `LiveSmokeTest`).
