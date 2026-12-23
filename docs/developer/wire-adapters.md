---
title: Wire adapters
description: >-
  Wire adapter responsibilities, error mapping, shared invariants, and the checklist for adding a new ProviderKind.
order: 4
---

# Wire adapters

Wire adapters sit behind `Provider` and its `Chat` and translate between the typed client contract and vendor HTTP APIs.
Five concrete adapters cover every `ProviderKind` value: `OpenAiResponsesProvider` serves `openai`, `OpenAiChatProvider`
serves `openai_compatible` and `openrouter`, `GeminiProvider` serves `gemini`, `AnthropicProvider` serves `anthropic`,
and `SystemOneProvider` serves `system_one` with a `Decider` and no `Chat`. `OpenAiChatProvider` gives out a `Decider`
for `openrouter`, which writes and reads the same body as `SystemOneProvider`, and `OpenAiResponsesProvider` gives out
one for OpenAI's own decision route.

See [Architecture](architecture.md) for module layering and [Providers and endpoints](../guide/providers.md) for
caller-facing profile rules.

## Adapter responsibilities

Each adapter owns protocol-specific wire translation while delegating pre-flight checks, retries, and SSE framing to
shared layers.

| Responsibility | What each concrete adapter implements |
|---|---|
| Request construction | Extracts system text and maps messages, images and PDFs, tools, provider tools, computer use, JSON Schema format, reasoning controls, and sampling fields into vendor JSON and endpoint URLs. |
| Auth injection | Validates credential compatibility eagerly, owns a secret copy wiped on close, and injects auth headers per request (`Authorization: Bearer`, `api-key`, `x-goog-api-key`, or `x-api-key` plus `anthropic-version` and OAuth `anthropic-beta`). |
| Unary and stream translation | Parses unary JSON into `LlmResponse`, emits an initial `ModelId` chunk on streams, and maps vendor SSE frames into `StreamingChunk` events without double-counting reasoning tokens. `OpenAiChatProvider` also extracts OpenRouter `UpstreamRoute`. |
| Error mapping | Maps vendor HTTP error bodies and mid-stream SSE errors before falling back to generic status handling (`402` and `429` to `RateLimited` with its reason, `408` and `5xx` to `Transient`, others to `Status`), and extracts delay hints from non-`2xx` responses. |
| Embeddings | Exposes an `Embedder` where supported: request serialization, float and base64 vector decoding, and HTTP `400` oversized-input classification. Absent on `AnthropicProvider` and Gemini with `gcp_adc`. |
| Transcription | Exposes a `Transcriber` on the same providers: multipart (OpenAI dialect) or JSON requests, unsupported-field handling, and decoding text, word timestamps, speaker diarization, and usage. |
| Images | Exposes an `ImageGenerator` on the same providers: JSON request serialization, unsupported-field handling, image and media-type decoding, usage accounting, and refused-prompt classification. |
| Model listing | Implements `list_models`, populating each `ModelInfo` strictly from vendor-published metadata without hardcoded fallbacks. |

Error translation covers vendor-specific failure classes across unary and streaming paths:

- Context overflow maps HTTP `400` vendor codes and phrases to `ContextExceeded` across OpenAI-family, Gemini
  (`INVALID_ARGUMENT`), and Anthropic (`invalid_request_error`) responses.
- Output that the vendor reports as malformed maps to `FinishReason::MalformedOutput`, not to `Filtered`.
- Refusals and safety blocks map to `FinishReason::Filtered` with the matching `SafetyCategory`. OpenRouter HTTP `403`
  moderation responses with a non-null `metadata.reasons` map to `LlmProviderError::Filtered`, as do responses whose
  `metadata.error_type` is `content_policy_violation` or `refusal` (`null` fields count as absent).
- Rate limits (`429`) classify the reason from the error body (`quota` for exhausted credit, spend, or billing limits;
  `rate` otherwise), and every non-`2xx` response extracts delay hints from `retry-after-ms` or `Retry-After` (falling
  back to body hints on Gemini and OpenRouter `429` responses). A `402` has reason `quota`, except OpenRouter's for a
  full in-flight budget, which has `rate`.
- A prompt refused by the content policy maps from its `error.code` to `Filtered` in every operation of the OpenAI
  dialect. OpenRouter maps `metadata.error_type` `context_length_exceeded` to `ContextExceeded`.
- An `error` object after a `2xx` head goes through the classifier that the operation uses for HTTP errors, with the
  status the object states or names. One function does this for unary bodies, model list pages and stream events. It
  covers `error` events on Responses and Anthropic, `response.failed` on Responses, and `error` objects in Chat
  Completions and Gemini chunks.

`list_models` reads a single `{ data }` page for OpenAI, OpenAI-compatible, Azure, and OpenRouter, extracting
OpenRouter's published per-model metadata.

Gemini Developer API (`nextPageToken`, stripping the `models/` prefix) and Anthropic (`has_more` with `last_id`) follow
cursor pagination up to `MAX_MODEL_LIST_PAGES` (20 pages). Both fail with `Parse` on repeated cursors, missing
`last_id`, or exceeding 20 pages. Gemini Vertex (`gcp_adc`) rejects `list_models` with `Configuration`.

## Shared adapter invariants

Every concrete adapter enforces identical safety, capability, and transport invariants across all implementations:

- **Path-segment encoding**: `encode_path_segment` percent-encodes `model` in Gemini URLs and `deployment` in Azure Chat
  Completions URLs using RFC 3986 unreserved bytes. It encodes `.` as `%2E` and `..` as `%2E%2E`, and profile validation
  also rejects `.` and `..` for Azure `deployment`.
- **Minimum output tokens**: the chat of `openai` enforces `min_output_tokens` of `16`, while `openai_compatible`,
  `openrouter`, `gemini`, and `anthropic` enforce `1`. Pre-flight checks compare `request.max_tokens` against this floor
  before any HTTP request.
- **Default capability sets**: every kind's chat advertises `streaming`, `tool_use`, `structured_outputs`, and
  `multiple_opening_system_messages`. `openai`, `gemini`, and `anthropic` add `prompt_caching`; those three and
  `openrouter` add `web_search`; `gemini`, `anthropic`, and `openrouter` add `web_fetch`; `openai`, `gemini`, and
  `anthropic` add `code_execution`; `openai` and `gemini` add `file_search`; `openai`, `gemini`, and `anthropic` add
  `mcp` and `computer_use`; `openai` and `anthropic` add `tool_search`; every kind but `gemini` adds
  `later_system_message`. Callers can override defaults via `ClientOptions.chat_capabilities_override`, though provider
  tools, computer use and a later `system` message with no wire representation on that kind remain rejected.
- **Adapter capabilities vs. model metadata**: the chat's `capabilities()` reports what the wire adapter supports and
  is checked by `preflight_check`. Per-model limits and features come exclusively from `list_models`.
- **Delegation to `HttpEgress`**: concrete adapters delegate HTTP transport, no-redirect policy, every timeout, and the
  attempt loop with its retry policy and limiter to shared `HttpEgress`. `HttpEgress` also enforces body caps (32 MiB
  unary response, 256 MiB for `embed`, `generate_image`, and `generate_speech`, 1 MiB error body),
  `Accept-Encoding: identity` on every request, safe diagnostic header capture, and attempt-level observer hooks.
- **Observer attachment in factories only**: call-level observation wraps the adapter inside `create_provider` (Java
  `LlmProviders.create`) and direct factories. Concrete adapter constructors never accept `ClientOptions.observer`
  directly. Rust, TypeScript, Python, and Go fail closed with a configuration error if `observer` is set on a concrete
  constructor; Java keeps concrete adapters inside the unexported `io.descoped.llm.client.internal.adapters` package.

## Adding a new provider kind

Every closed union on `ProviderKind` uses exhaustive matching with no wildcard fallback. Follow the change order in
[Changing behaviour](changing-behaviour.md) and verify parity with [Conformance suite](tck.md) when adding a kind:

1. **Specification and JSON schemas**: update `spec/v0.3.md` and `spec/schemas/provider-profile.schema.json`
   (`$defs/ProviderKind`, plus `$defs/ModelSpec.properties.provider` if adding a catalog key).
   `spec/schemas/tck-wire-scenario.schema.json` references `ProviderKind` from the profile schema.
2. **Conformance suite and parity tooling**: add a wire suite under `tck/wire/` and update profile, credential,
   routing, and reconciliation vectors under `tck/vectors/`. Register new cases in `tck/manifest.json` and add the kind
   to `VALID_PROVIDER_KINDS` in `tck/verify_parity.py`. Add a selftest scenario in
   `tck/smoke-selftest/smoke-scenarios.json` and update `tck/server/src/main.rs`.
3. **Closed `ProviderKind` types in every implementation**: add the variant to `ProviderKind`, its `ALL` list, and its
   wire and JSON parser (`isProviderKind`, `fromWireValue`, `IsValid`). Add its `catalog_provider` branch used by
   `resolve_model_route` and `reconcile_catalog`.
4. **Profile validation and pre-flight matches in every implementation**: update `ProviderProfile` rules for base URL
   requirements, kind-specific fields, and authless eligibility. Update exhaustive `ProviderKind` matches in
   `preflight_check` (Java `Preflight.check`)—gating sampling fields, reasoning `none`, media, provider tools,
   `strict`, and computer use—plus `429` rate-limit reason and body delay-hint extractors.
5. **Adapter, factory dispatch, and direct factory in every implementation**: implement the concrete adapter (credential
   checks, auth headers, request/response/stream/error translation, `list_models`, the `chat` with its capabilities and
   `min_output_tokens`, plus `embedder`, `transcriber`, `image_generator`, `speech_generator`, and `decider` where
   supported). Wire it into `create_provider` (Java `LlmProviders.create`), add a direct factory helper, and export
   public symbols.
6. **Test and smoke harnesses in every implementation**: update explicit kind switches in TCK runners (such as Go
   `tck_test.go`). Add the new target to the loopback selftest and live smoke harnesses (`live_smoke` /
   `LiveSmokeTest`).
