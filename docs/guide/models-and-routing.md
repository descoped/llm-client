---
title: Models and routing
description: Use one provider credential across many models, discover models live, route fail-closed and reconcile catalogs.
order: 12
section: Core
---

# Models and routing

One configured provider can serve every model on its platform, while routing resolves a model ID or alias fail-closed
to a single profile. Callers supply their own [catalog](../glossary.md#catalog) and can compare it with live models
from `list_models`.

## One credential across many models

Every `LlmRequest` carries an explicit `model`, so one `LlmProvider` dispatches any model accepted by its endpoint.
Callers never repeat credentials or profiles per model. See [Providers and endpoints](providers.md) and
[Credentials](credentials.md).

Each `ProviderKind` maps to a catalog key via `catalog_provider()`. Both `openai` and `openai_compatible` map to
`"openai"`, while `gemini`, `anthropic`, and `openrouter` map to their own names. A `ProviderProfile` with empty
`serves` acts as a wildcard for every catalog entry matching its key, so one OpenRouter credential and profile can
route `anthropic/...`, `openai/...`, and `google/...` models.

## Live model discovery

`provider.list_models(cancel)` queries the platform's models endpoint and returns `ModelInfo` records: the `id` and what
the platform publishes about the model. Gemini's leading `models/` is stripped from `id`.

| Field | Anthropic | Gemini | OpenRouter | OpenAI and compatible |
|---|---|---|---|---|
| `display_name` | yes | yes | yes | — |
| `context_window`, `max_output` | yes | yes | yes | — |
| `input_modalities` | yes | — | yes | — |
| `output_modalities` | — | — | yes | — |
| `reasoning_efforts` | yes | — | yes | — |
| `tool_use` | — | — | yes | — |
| `structured_outputs` | yes | — | yes | — |
| `web_search`, `code_execution` | yes | — | — | — |

A field the platform does not publish is absent (`None`), which is not the same as `false`: OpenAI's list says nothing
about a model but its id, so nothing is known about its tools. llm-client never fills a field from the model's name.

`input_modalities` and `output_modalities` use the names `text`, `image`, `audio`, `video` and `document` (a PDF is a
`document`). A platform's value outside these keeps its own name. `reasoning_efforts` lists the levels
`LlmRequest.reasoning` can set on the model; `none` means its reasoning can be turned off.

These facts describe the model and not your request, and llm-client refuses no call because of them. It sends text,
[images and PDFs](requests.md#images-and-pdfs); audio and video input have no request type.

OpenRouter lists only models that give text. Its values are those of all hosts behind a model together, so the host that
answers can still refuse one of them.

Anthropic (`GET /v1/models?limit=1000`) follows `has_more` and `last_id` via `after_id`. Gemini Developer API
(`GET /v1beta/models?pageSize=1000`) follows `nextPageToken` via `pageToken`. Both cap pagination at
`MAX_MODEL_LIST_PAGES` (20 pages) and fail with `LlmProviderError.parse` on a repeated cursor or an
exceeded limit, and Anthropic also when `has_more` comes without a `last_id`.

OpenAI, `openai_compatible` (including Azure), and OpenRouter read a single `data` list. Gemini Vertex (`gcp_adc`
credentials) and `ReplayProvider` refuse `list_models` with `LlmProviderError.configuration` after checking
cancellation.

## Caller-supplied catalog

llm-client ships no built-in model catalog, because model IDs, limits, and retirements change outside library releases.
Each `ModelSpec` holds `provider`, `id`, `aliases`, `display_name`, `context_window`, `max_output`, `capabilities`,
and `supported_reasoning`.

`ModelSpec.capabilities`, `ModelSpec.supported_reasoning`, `ProviderProfile.default_model`, and
`ProviderProfile.default_reasoning` are stored without being read by routing or wire adapters today. Reading a
`ModelSpec` from a map or JSON refuses values outside the closed sets. Application code inspects those fields directly
when needed.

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

`ModelRouteError` is a closed error with three kinds (see [Errors](errors.md)):

- `not_in_catalog` (`model`): no `ModelSpec` matches `model` by `id` or `aliases`.
- `no_configured_provider` (`model`, `providers`): catalog entries match, but zero configured profiles serve them.
- `ambiguous_provider` (`model`, `profiles`): multiple profiles survive, or one profile matches multiple canonical IDs.
  Two profiles that share an id still count as two, and `profiles` lists that id once.

## Reconciling catalogs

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
    ModelInfo, ModelSpec, ProviderCapability, ProviderKind,
    ProviderProfile, ProviderProfileParams,
    reconcile_catalog, refuse_ambiguous_routes, resolve_model_route,
)

caps = frozenset({ProviderCapability.BASIC_COMPLETION, ProviderCapability.STREAMING})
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
