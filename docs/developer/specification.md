---
title: Specification
description: Structure and validation of spec/v0.3.md and the Draft 2020-12 JSON schemas in spec/schemas/.
order: 2
---

# Specification

[`spec/v0.3.md`](../../spec/v0.3.md) is the single normative contract shared by the Rust, TypeScript, Python, Java, and
Go implementations of `llm-client`. Every behavioural rule is defined there before any language implements it.

One language-agnostic specification prevents divergence across wire payloads, pre-flight validation, and error mapping.
When an implementation disagrees with `spec/v0.3.md`, the implementation is fixed unless the specification is updated
first.

## Sections of `spec/v0.3.md`

Each major section specifies one layer of the contract.

| Section | Defines |
|---|---|
| [1. Non-negotiable design invariants](../../spec/v0.3.md#1-non-negotiable-design-invariants) | Narrow wire boundary, config-free packages, three-way separation, closed types, fail-closed guards, secret wiping, and cancellation. |
| [2. Core domain vocabulary](../../spec/v0.3.md#2-core-domain-vocabulary) | `ProviderKind`, `ProviderAuthMode`, `ProviderCredential`, `ProviderProfile`, request and response types, `Provider` and `Chat`, pre-flight guards, and `LlmProviderError`. |
| [3. Bounded SSE parser contract](../../spec/v0.3.md#3-bounded-sse-parser-contract) | Shared WHATWG-subset `text/event-stream` line parsing, line-length cap, EOF flushing, and idle timeout mapping. |
| [4. `StreamingChunk` and `StreamAggregator`](../../spec/v0.3.md#4-streamingchunk-and-normative-streamaggregator-state-machine) | `StreamingChunk` variants, normative `StreamAggregator` folding and `finalize()` rules, response projections, message helpers, direct factories, and `collect_stream`. |
| [5. Model routing, structured output, and fallback](../../spec/v0.3.md#5-model-routing-structured-output-validation--explicit-fallback) | `resolve_model_route`, `refuse_ambiguous_routes`, `reconcile_catalog`, `validate_dialect`, `is_strict_conformant`, and tool-coercion helpers. |
| [6. Egress, retries, limiter, headers, cassettes, and observer](../../spec/v0.3.md#6-egress-timeouts-retry-policy-and-limiter-diagnostic-headers--cross-language-cassette) | `ClientOptions` timeouts, redirect refusal, the attempt loop, `RetryPolicy` and the shipped policies, delay hints and `429` reasons, `Limiter` and `AimdLimiter`, safe diagnostic headers, JCS cassette format, and `LlmObserver` events. |
| [7. Normative wire adapter contracts](../../spec/v0.3.md#7-normative-wire-adapter-contracts) | Vendor endpoints, authentication headers, per-adapter request and response rules, error classification, live HTTP `list_models()`, and the embedding, transcription, image, speech, and decision contracts. |
| [8. Shared executable conformance TCK](../../spec/v0.3.md#8-shared-executable-conformance-tck-tck) | Pure vector layer, loopback HTTP and SSE wire layer, and cross-language parity enforcement. |

## JSON schemas in `spec/schemas/`

Draft 2020-12 JSON Schema files under `spec/schemas/` formalize closed data shapes and TCK fixture formats. Each schema
declares an `https://` `$id` so cross-schema `$ref` links resolve locally without network access.

| File | Validates and defines |
|---|---|
| [`error.schema.json`](../../spec/schemas/error.schema.json) | Validates `LlmProviderError` objects and defines `ProfileErrorKind`, `ModelRouteErrorKind`, `AggregatorErrorKind`, `UpstreamTimeoutPhase`, and `ChatCapability`. |
| [`provider-profile.schema.json`](../../spec/schemas/provider-profile.schema.json) | Validates `ProviderProfile` objects and defines `ProviderKind`, `ProviderAuthMode`, `ReasoningEffort`, `ReasoningField`, `ChatCapability`, and `ModelSpec`. |
| [`streaming-chunk.schema.json`](../../spec/schemas/streaming-chunk.schema.json) | Validates `StreamingChunk` objects and defines `Citation`, `FinishReason`, `SafetyCategory`, `TokenUsage`, and `UpstreamRoute`. |
| [`tck-manifest.schema.json`](../../spec/schemas/tck-manifest.schema.json) | Validates `tck/manifest.json` suite entries and defines the `TckReport` shape emitted by each language runner. |
| [`tck-rules.schema.json`](../../spec/schemas/tck-rules.schema.json) | Validates `tck/rules.json`, the map from each rule of the specification to its cases and tests. |
| [`tck-wire-scenario.schema.json`](../../spec/schemas/tck-wire-scenario.schema.json) | Validates every `tck/wire/*.json` suite, referencing `provider-profile.schema.json` for provider kinds and capabilities and `streaming-chunk.schema.json` for expected chunks and usage. |

`just check` runs `just tck-validate`, which invokes `tck/verify_parity.py`. The verifier checks that every schema in
`spec/schemas/` is valid JSON declaring Draft 2020-12 and an `https://` `$id`.

When Python's `jsonschema` package is installed, `tck/verify_parity.py` checks every schema with
`Draft202012Validator.check_schema`, registers them locally, and validates `tck/manifest.json`,
`tck/rules.json` and every `tck/wire/*.json` file against them. CI installs `jsonschema` and passes
`--require-jsonschema` so schema validation cannot be skipped.

```sh
just tck-validate
uv run --with jsonschema python3 tck/verify_parity.py \
  --manifest tck/manifest.json --repo-root . --require-jsonschema
```

## Spec, TCK, and Rust workflow

Each artifact answers a distinct question during implementation and review:

- Read [`spec/v0.3.md`](../../spec/v0.3.md) for the normative contract, closed type shapes, and required error mappings.
- Read matching fixtures under `tck/` for concrete inputs, wire frames, and expected outcomes; see
  [Conformance suite](tck.md) for how the TCK layers execute.
- Read the Rust crate (`rust/`) as the North Star implementation before porting a rule to TypeScript, Python, Java, and
  Go; see [Changing behaviour](changing-behaviour.md) for the mandatory change order.
