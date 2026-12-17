---
title: Providers and endpoints
description: The five provider kinds, profile endpoint rules, direct factories and choosing Responses or Chat Completions.
order: 2
section: Core
---

# Providers and endpoints

llm-client separates wire protocol selection, endpoint configuration, and secret material into three types.
`ProviderKind` selects the adapter, `ProviderProfile` holds secret-free endpoint settings, and `ProviderCredential`
holds the secret. See [Provider kind](../glossary.md#provider-kind) and [Credentials](credentials.md).

![The five provider kinds, their wires and what builds them](images/provider-kinds.svg)

## The five provider kinds

Each `ProviderKind` binds to one wire adapter, default endpoint, and set of accepted credentials. Passing an
incompatible credential to `create_provider` fails closed with a configuration error.

| Kind | Wire API | Default endpoint | Accepted credentials |
|---|---|---|---|
| `openai` | OpenAI Responses (`POST /v1/responses`) | `https://api.openai.com` | `api_key` (`Authorization: Bearer`) |
| `openai_compatible` | Chat Completions (`POST /v1/chat/completions`, or Azure deployment URL) | None (`base_url` required) | `api_key` (`Bearer`, or `api-key` for Azure); omitted on loopback non-Azure |
| `gemini` | Gemini Generative Language (`:generateContent`, `:streamGenerateContent?alt=sse`) | `https://generativelanguage.googleapis.com`; Vertex uses `https://{location}-aiplatform.googleapis.com` or `https://aiplatform.googleapis.com` for `global` | `api_key` (`x-goog-api-key`), `oauth_bearer`, or `gcp_adc` (Vertex AI) |
| `anthropic` | Anthropic Messages (`POST /v1/messages`) | `https://api.anthropic.com` | `api_key` (`x-api-key`) or `oauth_bearer` |
| `openrouter` | OpenRouter Chat Completions (`POST /chat/completions`) | `https://openrouter.ai/api/v1` (resolves to `/api/v1/chat/completions`) | `api_key` (`Authorization: Bearer`) |

The `openai` adapter enforces `min_output_tokens` of 16, while the other four kinds enforce 1. All five kinds append
their wire paths to `base_url` after stripping trailing slashes.

## Profiles and endpoint rules

`ProviderProfile` is immutable and secret-free. Its fields are `id`, `kind`, `base_url`, `deployment`, `api_version`,
`serves`, `default_model`, and `default_reasoning`.

Validation enforces these rules at construction and refuses violations with `ProfileError`:

- `id` matches `^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`.
- `base_url` is required for `openai_compatible` and optional for the other four kinds.
- `base_url` must use `https://`, or `http://` only on exact loopback hosts (`localhost` case-insensitive, `127.0.0.1`,
  or `[::1]`) judged on the host as written. A plain `http://` request is always sent direct, never through a proxy.
- `base_url` must be written `scheme://authority` with a non-empty authority, so `http:localhost`, `http:/host`,
  `https:///host`, and `http:evil.example/://localhost` are refused as `invalid_base_url`.
- `base_url` rejects whitespace (Unicode `White_Space`) and control characters anywhere, userinfo (`@`), query
  strings (`?`), and fragments (`#`). The authority must be ASCII and must not hold `\` or `%`, so the host checked
  is the host the request goes to: write an internationalized host in its IDNA ASCII form (`xn--exmple-cua.com`, not
  `exämple.com`). Path prefixes are preserved, and trailing `/` characters are stripped.
- `deployment` and `api_version` are valid only on `openai_compatible` and must both be set or both be omitted. Both
  must be non-blank (not empty or only Unicode `White_Space`), and `deployment` cannot be `.` or `..`.
- `serves` stores deduplicated canonical model IDs in first-seen order for [Models and routing](models-and-routing.md).
- JSON and map parsers refuse any unknown key with `ProfileError`.

`default_model` and `default_reasoning` are stored on the profile for caller convenience. Neither `dispatch` nor
`dispatch_stream` applies them automatically, because every `LlmRequest` sets `model` explicitly.

## Direct factories and create_provider

Direct factories build a single provider with a fixed profile ID and inline credential parameters. The seven factories
are `openai`, `anthropic`, `gemini`, `gemini_vertex`, `openrouter`, `openai_compatible`, and `azure_openai`.

Use `create_provider(profile, credential, options)` to load profiles from config, set `serves`, run multiple profiles
of one kind, or share a credential. Each provider copies secret bytes on construction and wipes its copy on close, so
closing the caller's credential immediately is safe. See [Secrets](secrets.md) and
[Names across languages](names.md).

## Chat Completions or Responses

Both `openai` and `openai_compatible` can talk to custom endpoints by setting `base_url`. Pick the kind that matches
the server's wire protocol and your authentication requirements.

Use `openai` (Responses API) for vendor OpenAI, stateless Responses servers such as Ollama or vLLM, or Azure OpenAI's
v1 route. Leave `/v1` off `base_url`, because the adapter appends `/v1/responses` and `/v1/models` and always sends
`store: false`.

The Responses adapter surfaces reasoning summaries and encrypted reasoning blocks. It requires an `api_key` credential,
so a keyless local server takes any placeholder ASCII key. Among custom Responses endpoints, only Ollama has been
tested live here, while Azure OpenAI's v1 route follows vendor documentation.

Use `openai_compatible` (Chat Completions) for keyless loopback servers, Chat Completions endpoints, and Azure OpenAI
deployments configured with `deployment` and `api_version`. Setting both Azure fields switches the adapter to the
deployment URL, sends `api-key` and `max_completion_tokens`, and requires a credential even on loopback. The Chat
Completions adapter ignores `reasoning` and `reasoning_content` fields in responses and streams.

## Example

The Python example below validates an Azure OpenAI profile, constructs a provider with `create_provider`, closes the
credential immediately, and dispatches one request.

```python
import asyncio
import os

from descoped_llm_client import (
    ApiKeyCredential,
    LlmRequest,
    Message,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    create_provider,
)


async def main() -> None:
    profile = ProviderProfile.create(
        ProviderProfileParams(
            id="azure-eu",
            kind=ProviderKind.OPENAI_COMPATIBLE,
            base_url=os.environ["AZURE_OPENAI_ENDPOINT"],
            deployment="gpt-prod",
            api_version="2025-04-01-preview",
            serves=("gpt-6.2-sol",),
        )
    )
    cred = ApiKeyCredential(os.environ["AZURE_OPENAI_API_KEY"])
    provider = create_provider(profile, cred)
    cred.close()

    async with provider:
        response = await provider.dispatch(
            LlmRequest(
                model="gpt-6.2-sol",
                messages=[Message.user("Azure ping")],
                max_tokens=100,
            )
        )
        print(
            f"provider={provider.name()} kind={provider.kind().value} "
            f"auth={provider.auth_mode().value}"
        )
        print(response.text)


asyncio.run(main())
```

Observed output when run against the local loopback test server (`tck/server`):

```text
provider=azure-eu kind=openai_compatible auth=api_key
Azure pong
```
