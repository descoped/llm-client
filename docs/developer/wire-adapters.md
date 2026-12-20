---
title: Wire adapters
description: How each adapter translates requests, responses, streams and errors, and every closed union touched by a new provider kind.
order: 4
---

# Wire adapters

Wire adapters sit behind `LlmProvider` and translate between the typed client contract and vendor HTTP APIs. Four
concrete adapters cover all five `ProviderKind` values. `OpenAiResponsesProvider` serves `openai`, `OpenAiChatProvider`
serves `openai_compatible` and `openrouter`, `GeminiProvider` serves `gemini`, and `AnthropicProvider` serves
`anthropic`.

See [Architecture](architecture.md) for module layering and [Providers and endpoints](../guide/providers.md) for
caller-facing profile rules.

## Adapter responsibilities

Each adapter owns protocol-specific wire translation while sharing pre-flight checks, retries, and SSE framing.

| Responsibility | What each concrete adapter implements |
|---|---|
| Request construction | Extracts system text and maps messages, images and PDFs, tools, provider tools, computer use, JSON Schema format, reasoning controls, and sampling fields into vendor JSON and endpoint URLs. |
| Auth injection | Checks credential compatibility eagerly, owns a secret copy wiped on close, and injects auth headers per request (`Authorization: Bearer`, `api-key`, `x-goog-api-key`, or `x-api-key` plus `anthropic-version` and OAuth `anthropic-beta`). |
| Unary and stream translation | Parses unary JSON into `LlmResponse`, emits an initial `ModelId` chunk on streams, and maps vendor SSE frames into `StreamingChunk` events without double-counting reasoning tokens. `OpenAiChatProvider` also extracts OpenRouter `UpstreamRoute`. |
| Error mapping | Maps vendor HTTP error bodies and mid-stream SSE errors before falling back to generic status handling (`429` to `RateLimited` with its reason, `5xx` to `Transient`, others to `Status`), and reads each non-`2xx` response's delay hint. |
| Embeddings | Gives out an `Embedder` where the vendor has embeddings: the request body, reading the vectors (a list of numbers or base64), and which `400` means that a text is too long. `AnthropicProvider` and Gemini with `gcp_adc` have none. |
| Transcription | Gives out a `Transcriber` at the same providers: the request body (multipart in OpenAI's dialect, JSON elsewhere), the fields the provider has none for, and reading text, times, speakers and usage. |
| Images | Gives out an `ImageGenerator` at the same providers: the JSON body, the fields the provider has none for, reading the images, their types and usage, and telling a refused prompt apart. |
| Model listing | Implements `list_models` and fills each `ModelInfo` entry from the facts the vendor publishes, and from nothing else. |

Error translation covers four vendor-specific failure classes across unary and streaming paths.

- Context overflow maps HTTP `400` vendor codes and phrases to `ContextExceeded`. This applies to OpenAI-family, Gemini
  (`INVALID_ARGUMENT`), and Anthropic (`invalid_request_error`) responses.
- Refusals and safety blocks map to `FinishReason::Filtered` with the matching `SafetyCategory`. OpenRouter HTTP `403`
  moderation responses containing a non-null `metadata.reasons` map to `LlmProviderError::Filtered`, as do those whose
  `metadata.error_type` is `content_policy_violation` or `refusal`; a `null` field counts as absent.
- Rate limits (`429`) read the reason from the error body (`quota` for a spent credit, spend or billing limit, else
  `rate`), and every non-`2xx` response reads its delay hint from `retry-after-ms` or `Retry-After`; a Gemini
  or OpenRouter `429` without either may give it in the body. OpenRouter also
  maps `402` to `Configuration`, `408` to `Transient`, and `metadata.error_type` `context_length_exceeded` to
  `ContextExceeded`.
- Mid-stream SSE errors return typed stream errors (`ContextExceeded`, `RateLimited`, `Transient`, or `Status`; on
  OpenRouter also `Configuration` and `Filtered`). This covers `error` events on Responses and Anthropic,
  `response.failed` on Responses, and an `error` object in a chunk on Chat Completions and Gemini.

`list_models` reads a single `{ data }` page for OpenAI, OpenAI-compatible, Azure, and OpenRouter. For OpenRouter, it
also reads the facts published about each model.

Gemini Developer API (`nextPageToken`, stripping the `models/` prefix) and Anthropic (`has_more` with `last_id`) follow
cursor pagination up to `MAX_MODEL_LIST_PAGES` (20 pages). Both fail with `Parse` on repeated cursors, missing
`last_id`, or exceeding 20 pages. Gemini Vertex (`gcp_adc`) refuses `list_models` with `Configuration`.

## Shared adapter invariants

All four concrete adapters enforce the same safety, capability, and transport invariants across all five
implementations.

- **Path-segment encoding**: `encode_path_segment` percent-encodes `model` in Gemini URLs and `deployment` in Azure
  Chat Completions URLs using RFC 3986 unreserved bytes. It encodes `.` as `%2E` and `..` as `%2E%2E`, and profile
  validation also refuses `.` and `..` for Azure `deployment`.
- **Minimum output tokens**: `openai` enforces `min_output_tokens` of `16`, while `openai_compatible`, `openrouter`,
  `gemini`, and `anthropic` enforce `1`. Pre-flight checks compare `request.max_tokens` against this floor before any
  HTTP request.
- **Default capability sets**: every kind advertises `basic_completion`, `streaming`, `tool_use`, `structured_outputs`
  and `multi_turn_reasoning`. `openai`, `gemini` and `anthropic` add `prompt_caching`; those three and `openrouter` add
  `web_search`; `gemini`, `anthropic` and `openrouter` add `web_fetch`; `openai`, `gemini` and `anthropic` add
  `code_execution`; `openai` and `gemini` add `file_search`; `openai`, `gemini` and `anthropic` add `mcp` and
  `computer_use`; `openai` and `anthropic` add `tool_search`.
  Callers can replace defaults through `ClientOptions.capabilities_override`, but a provider tool or computer use
  without a form on the kind's wire stays refused.
- **Capabilities are the adapter's, not a model's**: `capabilities()` says what the adapter can send, and
  `preflight_check` reads it. Facts about a model come only from the vendor's list, through `list_models`.
- **Delegation to `HttpEgress`**: concrete adapters delegate HTTP transport, no-redirect policy, all four timeouts, and
  the attempt loop with its retry policy and limiter to shared `HttpEgress`. `HttpEgress` also enforces body caps (32
  MiB unary response, 256 MiB for `embed`, `generate_image` and `generate_speech`, 1 MiB error body), streaming
  `Accept-Encoding: identity`, safe diagnostic header capture, and attempt-level observer hooks.
- **Observer attachment in factories only**: call-level observation wraps the adapter inside `create_provider` (Java
  `LlmProviders.create`) and direct factories. Concrete adapter constructors never accept `ClientOptions.observer`
  directly. Rust, TypeScript, Python, and Go fail closed with a configuration error if `observer` is set on a concrete
  constructor. Java keeps concrete adapters inside the non-exported `io.descoped.llm.client.internal.adapters` package.

## Adding a new provider kind

Every closed union on `ProviderKind` uses exhaustive matching with no wildcard fallback. Follow the change order in
[Changing behaviour](changing-behaviour.md) and verify parity with [Conformance suite](tck.md) when adding a kind.

1. **Specification and JSON schemas**: update `spec/v0.1.md` and `spec/schemas/provider-profile.schema.json`
   (`$defs/ProviderKind`, plus `$defs/ModelSpec.properties.provider` if adding a catalog key).
   `spec/schemas/tck-wire-scenario.schema.json` references `ProviderKind` from the profile schema.
2. **Conformance suite and parity tooling**: add a wire suite under `tck/wire/` and update profile, credential,
   routing, and reconciliation vectors under `tck/vectors/`. Register new cases in `tck/manifest.json` and add the kind
   to `VALID_PROVIDER_KINDS` in `tck/verify_parity.py`. Add a selftest scenario in
   `tck/smoke-selftest/smoke-scenarios.json` and update `tck/server/src/main.rs`.
3. **Closed `ProviderKind` types in all five implementations**: add the variant to `ProviderKind`, its `ALL` list, and
   its wire and JSON parser (`isProviderKind`, `fromWireValue`, `IsValid`). Add its `catalog_provider` branch used by
   `resolve_model_route` and `reconcile_catalog`.
4. **Profile validation and pre-flight matches in all five implementations**: update `ProviderProfile` rules for base
   URL requirements, kind-specific fields, and authless eligibility. Update the exhaustive `ProviderKind` matches of
   `preflight_check` (Java `Preflight.check`), which gate `sampling.top_k`, reasoning `none`, media, provider tools,
   `strict` and computer use, and those that read a `429`: the rate limit reason and the delay hint in the body.
5. **Adapter, factory dispatch, and direct factory in all five implementations**: implement the concrete adapter
   (credential checks, auth headers, request/response/stream/error translation, `list_models`, capabilities,
   `min_output_tokens`, and `embedder`, `transcriber`, `image_generator` and `speech_generator`, or none). Wire it into
   `create_provider` (Java `LlmProviders.create`), add a direct factory helper, and export public symbols.
6. **Test and smoke harnesses in all five implementations**: update explicit kind switches in TCK runners, such as Go
   `tck_test.go`. Add the new target to the loopback selftest and live smoke harnesses (`live_smoke` /
   `LiveSmokeTest`).
