---
title: Models and routing
description: Multi-model dispatch, live model discovery, fail-closed catalog routing, and catalog reconciliation.
order: 12
section: Core
---

# Models and routing

A single configured provider serves every model accepted by its endpoint, while routing resolves a model ID or alias
fail-closed to exactly one profile. Callers supply their own [catalog](../glossary.md#catalog) and can reconcile it
against live model metadata from `list_models`.

## Multi-model dispatch

Every `LlmRequest` carries an explicit `model`, so one provider's chat dispatches any model accepted by its endpoint.
Callers never repeat credentials or profiles per model. See [Providers and endpoints](providers.md) and
[Credentials](credentials.md).

Each `ProviderKind` maps to a catalog key via `catalog_provider()`. Both `openai` and `openai_compatible` map to
`"openai"`, while `gemini`, `anthropic`, `openrouter`, and `system_one` map to their own names. A `ProviderProfile` with
empty `serves` acts as a wildcard for every catalog entry matching its key, so one OpenRouter credential and profile can
route `anthropic/...`, `openai/...`, and `google/...` models.

## Live model discovery

`provider.list_models(cancel)` queries the platform's models endpoint and returns `ModelInfo` records containing `id`
and vendor-published metadata. Gemini's leading `models/` prefix is stripped from `id`.

| Field | Anthropic | Gemini | OpenRouter | OpenAI and compatible |
|---|---|---|---|---|
| `display_name` | yes | yes | yes | — |
| `context_window` | yes | yes | yes | vLLM and SGLang |
| `max_output` | yes | yes | yes | — |
| `input_modalities` | yes | — | yes | — |
| `output_modalities` | — | — | yes | — |
| `reasoning_efforts` | yes | — | yes | — |
| `tool_use` | — | — | yes | — |
| `structured_outputs` | yes | — | yes | — |
| `web_search`, `code_execution` | yes | — | — | — |

Unpublished fields are absent (`None`), which indicates unknown metadata rather than `false`: OpenAI's endpoint returns
only model IDs, so every other field remains `None`. vLLM and SGLang also publish the length they serve a model with
(`max_model_len`), which is its `context_window`. `llm-client` never infers metadata from model names.

`input_modalities` and `output_modalities` normalize standard values to `text`, `image`, `audio`, `video`, and
`document` (PDFs map to `document`); unrecognized vendor values pass through verbatim. `reasoning_efforts` lists the
`LlmRequest.reasoning` levels supported by the model, with `none` indicating reasoning can be disabled.

`ModelInfo` metadata is informational only and never triggers client-side preflight rejections. For request inputs,
`llm-client` supports text, [images, and PDFs](requests.md#images-and-pdfs); audio and video inputs have no completion
block type.

OpenRouter lists only text-capable models. Its reported metadata aggregates capabilities across all upstream hosts
serving a model, so an individual upstream host may still reject a specific feature.

Anthropic (`GET /v1/models?limit=1000`) paginates via `has_more` and `last_id` (`after_id`). Gemini Developer API
(`GET /v1beta/models?pageSize=1000`) paginates via `nextPageToken` (`pageToken`). Both cap pagination at
`MAX_MODEL_LIST_PAGES` (20 pages) and fail with `LlmProviderError.parse` on a repeated cursor, exceeded page cap, or
(for Anthropic) `has_more` without `last_id`.

OpenAI, `openai_compatible` (including Azure), and OpenRouter return a single `data` array. `system_one` reads the
`models` array of a single page for `id` only; see [Decisions](decisions.md#servers-and-credentials). Gemini Vertex
(`gcp_adc`) and `ReplayProvider` reject `list_models` with `LlmProviderError.configuration` after checking cancellation.

## Caller-supplied catalog

`llm-client` bundles no built-in model catalog because model IDs, limits, and deprecations change independently of
library releases. Each `ModelSpec` holds `provider`, `id`, `aliases`, `display_name`, `context_window`, `max_output`,
`capabilities`, and `supported_reasoning`.

`ModelSpec.capabilities` and `ModelSpec.supported_reasoning` are caller metadata, which routing and the wire adapters do
not read. Deserializing a `ModelSpec` from a map or JSON rejects values outside the closed enums.

## Fail-closed routing

`resolve_model_route(model, catalog, profiles)` resolves a canonical ID or alias to a single
`ResolvedModelRoute(profile_id, canonical_model)`. Explicit `serves` matches beat wildcard profiles, and multiple
surviving profiles fail closed with no tie-breaker.

```mermaid
flowchart TD
    A["Look up model by spec.id or spec.aliases"] --> B{"Any catalog match?"}
    B -- No --> E1["Error: not_in_catalog"]
    B -- Yes --> C["Find profiles where kind.catalog_provider() == spec.provider"]
    C --> D{"Any explicit serves match?"}
    D -- Yes --> F["Keep explicit matches; drop wildcards"]
    D -- No --> G["Keep wildcard matches (empty serves)"]
    F --> H{"Surviving profiles?"}
    G --> H
    H -- "0" --> E2["Error: no_configured_provider"]
    H -- ">1" --> E3["Error: ambiguous_provider"]
    H -- "1" --> I{"Single canonical model ID?"}
    I -- Yes --> OK["Return ResolvedModelRoute(profile_id, canonical_model)"]
    I -- No --> E3
```

`refuse_ambiguous_routes(catalog, profiles)` checks every unique canonical `spec.id` in sorted order and fails on the
first `ambiguous_provider`. Unserved models (`no_configured_provider`) are allowed so one shared catalog can span
deployments with different active providers.

`ModelRouteError` is a closed error with these kinds (see [Errors](errors.md)):

- `not_in_catalog` (`model`): no `ModelSpec` matches `model` by `id` or `aliases`.
- `no_configured_provider` (`model`, `providers`): catalog entries match, but zero configured profiles serve them.
- `ambiguous_provider` (`model`, `profiles`): multiple profiles survive, or one profile matches multiple canonical IDs.
  Duplicate profiles sharing an `id` still count as distinct candidates, with `profiles` listing that `id` once.

## Catalog reconciliation

`reconcile_catalog(kind, catalog, listed)` is a pure function with no network calls. It compares `list_models()` output
against catalog entries where `spec.provider == kind.catalog_provider()`, matching exact `id` values without aliases.
It returns `CatalogReconciliation` with sorted, deduplicated `uncataloged` (listed by the platform, absent from the
catalog) and `unlisted` (in the catalog, absent from the platform list) IDs.

## Example

This Python example pairs one wildcard OpenRouter profile with an explicit `serves` override, checks ambiguity, resolves
an alias, and reconciles `ModelInfo` results. See [Names across languages](names.md) for Rust, TypeScript, Java, and Go
names.

```python
from descoped_llm_client import (
    ChatCapability, ModelInfo, ModelSpec, ProviderKind,
    ProviderProfile, ProviderProfileParams,
    reconcile_catalog, refuse_ambiguous_routes, resolve_model_route,
)

caps = frozenset({ChatCapability.STREAMING})
profiles = [
    ProviderProfile.create(
        ProviderProfileParams(id="openrouter-main", kind=ProviderKind.OPENROUTER)
    ),
    ProviderProfile.create(
        ProviderProfileParams(
            id="openrouter-priority",
            kind=ProviderKind.OPENROUTER,
            serves=("anthropic/claude-sonnet-4-6",),
        )
    ),
]
catalog = [
    ModelSpec("openrouter", "anthropic/claude-sonnet-4-6", 200_000, 16_384, caps),
    ModelSpec("openrouter", "openai/gpt-5", 400_000, 32_768, caps, aliases=("default",)),
    ModelSpec("openrouter", "google/gemini-2.5-pro", 1_000_000, 65_536, caps),
]

refuse_ambiguous_routes(catalog, profiles)

for requested in ("anthropic/claude-sonnet-4-6", "default"):
    route = resolve_model_route(requested, catalog, profiles)
    print(f"{requested} -> {route.profile_id} ({route.canonical_model})")

listed = [
    ModelInfo(id="anthropic/claude-sonnet-4-6"),
    ModelInfo(id="openai/gpt-5"),
    ModelInfo(id="meta-llama/llama-4-scout"),
]
diff = reconcile_catalog(ProviderKind.OPENROUTER, catalog, listed)
print(f"uncataloged={diff.uncataloged}")
print(f"unlisted={diff.unlisted}")
```

Observed output:

```text
anthropic/claude-sonnet-4-6 -> openrouter-priority (anthropic/claude-sonnet-4-6)
default -> openrouter-main (openai/gpt-5)
uncataloged=('meta-llama/llama-4-scout',)
unlisted=('google/gemini-2.5-pro',)
```
