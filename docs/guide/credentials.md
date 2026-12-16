---
title: Credentials
description: Credential variants, provider compatibility rules, auth mode projections and reusing one credential across models.
order: 3
section: Core
---

# Credentials

`ProviderCredential` holds outbound authentication material separately from `ProviderProfile`. Separating credentials
from [profiles](providers.md) keeps profile configuration secret-free and serializable while credentials stay opaque
and fail closed on formatting or serialization. See [Secrets](secrets.md) for redaction, wiping, and memory storage
details, and [Glossary](../glossary.md#credential) for the term definition.

## Credential variants and input rules

`ProviderCredential` is a closed sum type with three variants. Each language exposes these variants under native
constructor names listed in [Names across languages](names.md).

- `api_key` holds an API key string (`key`).
- `oauth_bearer` holds an OAuth bearer token string (`token`).
- `gcp_adc` holds GCP `project`, `location`, and an optional `access_token`.

Constructors validate all inputs immediately and fail with `LlmProviderError.configuration` when an input is malformed.
Header secrets (`api_key`, `oauth_bearer`, and `gcp_adc.access_token` when present) must be non-empty, use only ASCII
bytes `0x20` to `0x7E`, and have no leading or trailing spaces. Empty strings, whitespace-only strings, newlines,
control characters, and non-ASCII bytes are refused upfront so a malformed key never reaches an HTTP client (see
[transport error sanitization](secrets.md#safe-headers-transport-errors-and-redirects)).

`gcp_adc` validates `project` and `location` against `^[a-z0-9][a-z0-9-]{0,62}$`. Each value must be 1 to 63 lowercase
ASCII letters, digits, or hyphens and start with a letter or digit.

## Provider compatibility and outbound headers

`create_provider` checks credential compatibility against the profile's `ProviderKind` before any network call. Passing
an incompatible variant, omitting a required credential, passing a closed credential, or passing `gcp_adc` without an
`access_token` fails with `LlmProviderError.configuration`.

| Provider kind | Accepted credentials | Outbound HTTP headers | Rejected (`configuration`) |
| --- | --- | --- | --- |
| `openai` | `api_key` | `Authorization: Bearer <key>` | `None`, `oauth_bearer`, `gcp_adc` |
| `openai_compatible` (standard) | `api_key`, or `None` on exact loopback (`localhost`, `127.0.0.1`, `[::1]`) | `Authorization: Bearer <key>` (omitted when `None`) | `None` on non-loopback hosts, `oauth_bearer`, `gcp_adc` |
| `openai_compatible` (Azure: `deployment` and `api_version` set) | `api_key` | `api-key: <key>` | `None` (even on loopback), `oauth_bearer`, `gcp_adc` |
| `openrouter` | `api_key` | `Authorization: Bearer <key>` | `None`, `oauth_bearer`, `gcp_adc` |
| `anthropic` | `api_key`, `oauth_bearer` | Always `anthropic-version: 2023-06-01`; `x-api-key: <key>` for `api_key`, or `Authorization: Bearer <token>` and `anthropic-beta: oauth-2025-04-20` for `oauth_bearer` | `None`, `gcp_adc` |
| `gemini` | `api_key`, `oauth_bearer`, `gcp_adc` (with `access_token`) | `x-goog-api-key: <key>` for `api_key`; `Authorization: Bearer <token>` for `oauth_bearer`; `Authorization: Bearer <access_token>` to Vertex AI for `gcp_adc` | `None`, `gcp_adc` without `access_token` |

For `gemini`, `api_key` and `oauth_bearer` target the Gemini Developer API. `gcp_adc` targets Vertex AI using the
credential's `project` and `location`, and requires a non-empty `access_token` at provider construction.

## Auth mode projections

`ProviderAuthMode` is a closed, secret-free enum with four variants: `unspecified`, `api_key`, `oauth_bearer`, and
`gcp_adc`. Calling `auth_mode()` on a `ProviderCredential` returns its variant.

Calling `auth_mode()` on an `LlmProvider` returns `unspecified` for a keyless loopback `openai_compatible` provider,
and the credential's mode for all other providers. Because `ProviderAuthMode` carries no secret bytes, it is safe for
health checks, logs, and status endpoints.

## Reusing one credential across providers and models

Each provider constructed with `create_provider` owns an independent copy of its credential bytes. In Rust, callers
pass `.clone()` to reuse one credential across multiple profiles. TypeScript, Python, Java, and Go clone the secret
buffer inside `create_provider`.

Closing the caller's `ProviderCredential` after building one or more providers does not affect those providers. Direct
factories such as `openai`, `anthropic`, and `gemini` wrap a raw key in a credential for `create_provider` and close
any temporary copy before returning.

A single provider serves any model accepted by its endpoint, so callers do not need one credential per model. See
[Models and routing](models-and-routing.md) for routing multiple models to one provider, and [Secrets](secrets.md) for
credential closing and wiping behaviour.

## Example

This Python example constructs an `ApiKeyCredential`, reads `auth_mode()`, builds a provider with `create_provider`,
closes the caller's credential, and verifies `repr(cred)` emits `<redacted:api_key>`.

```python
import asyncio

from descoped_llm_client import (
    ApiKeyCredential,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    create_provider,
)


async def main() -> None:
    profile = ProviderProfile.create(
        ProviderProfileParams(id="anthropic-main", kind=ProviderKind.ANTHROPIC)
    )
    cred = ApiKeyCredential("sk-ant-example-key")
    print(f"credential auth_mode={cred.auth_mode().value} repr={repr(cred)}")

    async with create_provider(profile, cred) as provider:
        cred.close()
        print(f"after close: closed={cred.is_closed} repr={repr(cred)}")
        print(f"provider={provider.name()} auth_mode={provider.auth_mode().value}")


asyncio.run(main())
```

Running the script prints the following output.

```text
credential auth_mode=api_key repr=<redacted:api_key>
after close: closed=True repr=<redacted:api_key>
provider=anthropic-main auth_mode=api_key
```

## Next

- [Providers](providers.md) covers `ProviderKind`, `ProviderProfile`, and endpoint validation.
- [Secrets](secrets.md) covers redaction, secret wiping, safe headers, and Java storage backends.
- [Models and routing](models-and-routing.md) covers catalogs and routing multiple models to one provider.
- [Names across languages](names.md) maps credential constructors and methods across all five languages.
