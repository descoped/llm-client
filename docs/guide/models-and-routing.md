---
title: Models and routing
description: >-
  Multi-model dispatch, switching models during a conversation, live model discovery, fail-closed routing, and catalog
  reconciliation.
order: 12
section: Core
---

# Models and routing

A single configured provider serves every model accepted by its endpoint, while routing resolves a model ID or alias
fail-closed to exactly one profile. Callers supply their own [catalog](../glossary.md#catalog) and can reconcile it
against live model metadata from `list_models`.

## Multi-model dispatch

Every `LlmRequest` carries an explicit `model`, so one provider's chat dispatches requests for any model its endpoint
accepts. Credentials and profiles are not repeated per model. See [Providers and endpoints](providers.md) and
[Credentials](credentials.md).

Each `ProviderKind` maps to a catalog key via `catalog_provider()`. Both `openai` and `openai_compatible` map to
`"openai"`, while `gemini`, `anthropic`, `openrouter`, and `system_one` map to their own names. A `ProviderProfile` with
empty `serves` acts as a wildcard for every catalog entry matching its key, so one OpenRouter credential and profile can
route `anthropic/...`, `openai/...`, and `google/...` models.

## Switch models during a conversation

A conversation can change model or provider at any turn. The new model continues with the same history, including tool
calls and their results; reasoning that only the previous provider can read is omitted. Typical uses:

- **Cost and capability.** Handle routine turns with a small model and send a difficult turn to a larger one.
- **Fallback.** Continue with another provider after `rate_limited` or `transient`. A failed call does not modify
  `messages`, so the same list can be sent again.
- **Agent loops.** Plan with one model and let another request the tool calls and process their results.
- **Comparison and review.** Send the same history to several models, or let one model review the output of another.

The application owns the conversation history as `messages`, and every request replays it
([multi-turn replay](reasoning.md#multi-turn-replay)), so any request can continue the conversation with another model.
Append each response with `to_assistant_message()`, then change `model`, or dispatch the same `messages` through another
provider's chat. This example starts a conversation with Claude and continues it with Gemini:

```python
import asyncio
import os

from descoped_llm_client import LlmRequest, Message, anthropic, gemini


async def main() -> None:
    messages: list[Message] = []
    async with (
        anthropic(os.environ["ANTHROPIC_API_KEY"]) as first,
        gemini(os.environ["GEMINI_API_KEY"]) as second,
    ):
        turns = [
            (first, "claude-haiku-5-5", "My ship Aurora sails from Bergen. Which country is that? One word."),
            (second, "gemini-3.8-flash", "What is my ship called? One word."),
        ]
        for provider, model, question in turns:
            chat = provider.chat()
            assert chat is not None
            messages.append(Message.user(question))
            response = await chat.dispatch(LlmRequest(model=model, messages=messages, max_tokens=1024))
            messages.append(response.to_assistant_message())
            print(f"{provider.name()}: {response.text.strip()}")


asyncio.run(main())
```

Observed output:

```text
anthropic: Norway
gemini: Aurora
```

- **Another model of the same provider kind** receives the complete history. The adapter replays
  reasoning blocks by the same rules as without a switch.
- **A provider of another kind** receives text, tool calls, tool results, and unsigned reasoning where its API supports
  it. Signed and encrypted reasoning and the blocks of provider-executed tools are omitted, because only the issuing
  provider can process them. See
  [Continue with another provider](reasoning.md#continue-with-another-provider) for the rule of each block.
- **Context window.** The history is never truncated. When it exceeds the new model's context window, the call fails
  with `context_exceeded`.
- **System messages.** `gemini` does not support a later [`system` message](requests.md#system-messages), so preflight
  rejects such a history with `capability_unsupported`.
- **Prompt cache.** Vendor prompt caches are not shared between models. The first request after a switch usually has no
  cache hits.

A switch takes effect at the next request, never within a response. llm-client has no automatic failover: the
application selects the model for each request.

## Live model discovery

`provider.list_models(cancel)` queries the platform's models endpoint and returns `ModelInfo` records containing `id`
and vendor-published metadata. Gemini's leading `models/` prefix is stripped from `id`.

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

Unpublished fields are absent (`None`), which indicates unknown metadata rather than `false`. OpenAI's endpoint returns
only model IDs, so every other field is `None`. `llm-client` never infers metadata from model names.

`input_modalities` and `output_modalities` normalize standard values to `text`, `image`, `audio`, `video`, and
`document` (PDFs map to `document`); unrecognized vendor values pass through verbatim. `reasoning_efforts` lists the
`LlmRequest.reasoning` levels supported by the model, with `none` indicating reasoning can be disabled.

`ModelInfo` metadata is informational only and never triggers client-side preflight rejections. For request inputs,
`llm-client` supports text, [images, and PDFs](requests.md#images-and-pdfs); audio and video inputs have no content
block type.

OpenRouter's list contains only models with text output. Its reported metadata aggregates capabilities across all
upstream hosts serving a model, so an individual upstream host may still reject a specific feature.

Anthropic (`GET /v1/models?limit=1000`) paginates via `has_more` and `last_id` (`after_id`). Gemini Developer API
(`GET /v1beta/models?pageSize=1000`) paginates via `nextPageToken` (`pageToken`). Both cap pagination at
`MAX_MODEL_LIST_PAGES` (20 pages) and fail with `LlmProviderError.parse` on a repeated cursor, exceeded page cap, or
(for Anthropic) `has_more` without `last_id`.

OpenAI, `openai_compatible` (including Azure), and OpenRouter return a single `data` array. `system_one` reads the
`models` array of a single page for `id` only; see [Decisions](decisions.md#servers-and-credentials). Gemini Vertex
(`gcp_adc`) and `ReplayProvider` reject `list_models` with `LlmProviderError.configuration` after the cancellation
check.

## Caller-supplied catalog

`llm-client` bundles no built-in model catalog because model IDs, limits, and deprecations change independently of
library releases. Each `ModelSpec` holds `provider`, `id`, `aliases`, `display_name`, `context_window`, `max_output`,
`capabilities`, and `supported_reasoning`.

`ModelSpec.capabilities` and `ModelSpec.supported_reasoning` are caller metadata; routing and the wire adapters ignore
them. Deserializing a `ModelSpec` from a map or JSON rejects values outside the closed enums.

## Fail-closed routing

`resolve_model_route(model, catalog, profiles)` resolves a canonical ID or alias to a single
`ResolvedModelRoute(profile_id, canonical_model)`. Explicit `serves` matches take precedence over wildcard profiles, and
multiple surviving profiles fail closed with no tie-breaker.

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
