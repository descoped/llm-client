---
title: Secrets
description: Credential isolation, redaction, safe-header allowlisting, transport error sanitization, and memory wiping.
order: 21
section: Reliability and security
---

# Secrets

`llm-client` keeps authentication material isolated inside `ProviderCredential` and provider-owned memory buffers.
Credentials never enter profiles, formatted output, JSON payloads, observer events, or transport error messages. See
[Credentials](credentials.md) for credential variants and provider compatibility rules.

![Secret lifecycle from credential creation to memory wiping](images/secret-lifecycle.svg)

## Redaction invariant

Every `ProviderCredential` formats as `<redacted:api_key>`, `<redacted:oauth_bearer>`, or `<redacted:gcp_adc>`. That
marker applies to string, debug, `repr`, format, and `util.inspect` output across all six languages. Serialization to
JSON, text, dict, or pickle either fails closed or emits only `<redacted:kind>`.

For health checks, logs, and status endpoints, read `auth_mode()` on a credential or provider. `ProviderAuthMode`
exposes only `unspecified`, `api_key`, `oauth_bearer`, or `gcp_adc` with no secret bytes. Events sent to
[LlmObserver](observer.md) omit credentials, request URLs, and request or response bodies.

The private key of a [client certificate](providers.md#certificates-of-one-provider) follows the same rules.
`ClientIdentity` formats as `<redacted:client_identity>` and wipes its copy on close or drop. The provider reads the key
once, at construction, and retains no copy of the PEM text. The TLS library holds the parsed key until the provider's
connections are released, and `llm-client` cannot wipe that copy.

Python's TLS library reads the key only from a path. On Linux and macOS the key passes through a pipe and never reaches
a file. On Windows it is written to a temporary file in a folder of its own, which is overwritten and deleted before the
constructor returns.

## Safe headers, transport errors and redirects

`capture_safe_headers` (`SafeHeaders.capture` in Java) filters response headers through an explicit allowlist. Exact
allowed names are `retry-after`, `retry-after-ms`, `request-id`, `anthropic-request-id`, `x-request-id`, and
`x-typesafe-request-id`. Allowed prefixes are `x-ratelimit` and `anthropic-ratelimit`.

Header names match case-insensitively and are reported lowercase, while all other headers are omitted. That excludes
`authorization`, `x-api-key`, `x-goog-api-key`, `api-key`, `cookie`, and `set-cookie`. Repeated values for one header
join with `, ` in arrival order, and values with non-ASCII or control characters other than horizontal tab render as
`<non-ascii>`. See [Safe header](../glossary.md#safe-header).

Transport layers sanitize failures before raising [errors](errors.md). Rust strips request URLs with
`reqwest::Error::without_url`, and Go unwraps `*url.Error` to drop request URLs. Python replaces
`httpx.LocalProtocolError` with a fixed message so rejected header values are never echoed, and constructors reject
malformed keys (leading or trailing spaces, newlines, control bytes, and non-ASCII) before they reach the HTTP stack.

Automatic redirects are disabled in every language's HTTP client. Any `3xx` response fails closed as
`LlmProviderError.status`, so outbound authentication headers never cross origins or downgrade to `http://`.

## Provider-owned copy and memory wiping

`create_provider` copies secret bytes into an independent buffer owned by the provider. Callers may close their
`ProviderCredential` immediately after constructing a provider without affecting that provider. Closing or dropping the
provider wipes its owned buffer.

| Language | At-rest secret buffer | Wiping trigger | Post-close call behaviour |
| --- | --- | --- | --- |
| Rust | `zeroize::Zeroizing<String>` (outbound headers marked sensitive) | Automatic on `Drop` of the last handle | Not applicable: Rust has no `close` |
| TypeScript | Private `Uint8Array` | `close()` or `[Symbol.dispose]()` | Fails closed with `configuration` |
| Python | Private `bytearray` | `aclose()` / `async with` (credential: `close()` / `with`) | Fails closed with `configuration` |
| Java | Private mutable `byte[]` (`SecretStorage.HEAP` default) | `close()` (`AutoCloseable`); `char[]` inputs wiped in place | Fails closed with `configuration` |
| Go | Private `[]byte` slices | `Close()` (`io.Closer`) zeroes slices via `clear` | Fails closed with `configuration` |

In TypeScript, Python, Java, and Go, calling a closed provider fails with `LlmProviderError.configuration` after
cancellation checks and before preflight. [Closing a provider](providers.md#closing-a-provider) specifies the effect on
in-flight calls. Each in-flight call holds its own copy of the secret to redact it from errors, and wipes that copy when
the call ends. Passing a closed credential to `create_provider` also fails with `configuration`.

`llm-client` cannot wipe an immutable string held by the caller, or the temporary header string that HTTP stacks
materialize per request.

## Java optional off-heap storage

Java defaults to `SecretStorage.HEAP`, storing secret bytes in a private mutable `byte[]` wiped on `close()`. That
default requires no optional dependencies or JVM flags. Callers that require guarded off-heap native memory can opt into
`SecretStorage.SAFE_BUFFERS` by adding the optional `io.descoped.safe:safe-buffers` dependency.

Select `SecretStorage.SAFE_BUFFERS` per credential with `ProviderCredential.apiKey(key, SecretStorage.SAFE_BUFFERS)`
(and matching `char[]`, `oauthBearer`, or `gcpAdc` overloads). To switch default factories globally, pass
`-Dio.descoped.llm.client.safeBuffers=true`. `LlmProviders.create` preserves the credential's `SecretStorage` backend on
the provider's owned copy.

On JDK 25+, grant native access via `--enable-native-access=io.descoped.safe` (module path) or
`--enable-native-access=ALL-UNNAMED` (classpath). On the module path, the application must explicitly resolve the
optional module via `requires io.descoped.safe;` in `module-info.java` or `--add-modules io.descoped.safe`, because the
library's `requires static io.descoped.safe` does not resolve it automatically. Missing dependencies, denied native
access, or guarded allocation failures fail closed with `LlmProviderError.Configuration`. See
[Java and Kotlin](java.md) for setup details.

## Example

This Python script verifies redaction, credential and provider closing, the `configuration` error after close, and safe
header filtering.

```python
import asyncio
from descoped_llm_client import (
    ApiKeyCredential, LlmProviderError, LlmRequest, Message, ProviderKind,
    ProviderProfile, ProviderProfileParams, capture_safe_headers, create_provider,
)


async def main() -> None:
    cred = ApiKeyCredential("sk-secret-example-key")
    print(f"str={cred} repr={cred!r} auth_mode={cred.auth_mode().value}")

    profile = ProviderProfile.create(
        ProviderProfileParams(id="openai-main", kind=ProviderKind.OPENAI)
    )
    provider = create_provider(profile, cred)
    cred.close()
    print(f"credential closed={cred.is_closed}")

    chat = provider.chat()
    assert chat is not None
    await provider.aclose()
    try:
        await chat.dispatch(
            LlmRequest(model="gpt-5.4", messages=[Message.user("hi")], max_tokens=16)
        )
    except LlmProviderError as exc:
        print(f"post-close error: {exc}")

    safe = capture_safe_headers({
        "Authorization": "Bearer sk-secret-example-key",
        "X-Request-Id": "req-42",
        "Retry-After": "5",
        "X-RateLimit-Remaining-Requests": "10",
        "Request-Id": "caf\u00e9",
    })
    print(f"safe_headers={safe}")


asyncio.run(main())
```

Observed output:

```text
str=<redacted:api_key> repr=<redacted:api_key> auth_mode=api_key
credential closed=True
post-close error: configuration error: provider has been closed
safe_headers={'x-request-id': 'req-42', 'retry-after': '5', 'x-ratelimit-remaining-requests': '10', 'request-id': '<non-ascii>'}
```

## Next

- [Credentials](credentials.md) documents credential variants, input validation, and provider compatibility.
- [Observer](observer.md) covers `LlmObserver` events and how safe headers are reported per attempt.
- [Errors](errors.md) lists every `LlmProviderError` variant, including `configuration` and `status`.
- [Java and Kotlin](java.md) covers `SecretStorage`, `char[]` overloads, Kotlin JVM 25 interop, and module setup.
- [Names across languages](names.md) maps credential, safe-header, and closing names across all six languages.
