---
title: Providers and endpoints
description: >-
  The provider and its call interfaces, provider kinds, endpoint validation, factories, local servers, and proxies.
order: 2
section: Core
---

# Providers and endpoints

`llm-client` separates wire protocol selection, endpoint configuration, and secret material into three distinct types.
`ProviderKind` selects the wire adapter, `ProviderProfile` stores secret-free endpoint configuration, and
`ProviderCredential` holds authentication secrets. See [Provider kind](../glossary.md#provider-kind) and
[Credentials](credentials.md).

![Provider kinds, wire protocols, and factory constructors](images/provider-kinds.svg)

## Provider and call interfaces

A `Provider` is the connection to one configured endpoint. It holds the profile, the credential, and the HTTP client.
Apart from `list_models` it sends no requests itself. Each operation belongs to a call interface that the provider
exposes:

| Accessor | Interface | Methods | Guide |
|---|---|---|---|
| `chat()` | `Chat` | `dispatch`, `dispatch_stream`, `capabilities()`, `min_output_tokens()` | [Requests](requests.md), [Streaming](streaming.md) |
| `embedder()` | `Embedder` | `embed` | [Embeddings](embeddings.md) |
| `transcriber()` | `Transcriber` | `transcribe` | [Transcription](transcription.md) |
| `image_generator()` | `ImageGenerator` | `generate_image` | [Images](images.md) |
| `speech_generator()` | `SpeechGenerator` | `generate_speech`, `generate_speech_stream` | [Text-to-speech](speech.md) |
| `decider()` | `Decider` | `decide`, `capabilities()` | [Decisions](decisions.md) |

An absent interface means the provider does not support the operation. The provider kind and its credential determine
this, never a model name. Every adapter except `system_one` exposes a `Chat`. `system_one` exposes only a `Decider`, and
`openrouter` and `openai` expose a `Decider` in addition to their `Chat`. A call interface shares the provider's
credential, limiter, retry policy, timeouts, and observer, and has no `close` method.
[Names across languages](names.md#core-call-interface) lists the names in each language.

## Closing a provider

Closing a provider returns immediately. It wipes the provider's copy of the secret and sends no further requests.
In-flight requests run to completion, because the vendor may already have processed and billed them:

| State when the provider closes | Result |
| --- | --- |
| Call started after the close | Fails with `configuration`, `provider has been closed` |
| Call waiting for [limiter](limiters.md) admission or a retry delay, and `list_models` between two pages | Fails immediately with the same error |
| Request in flight, including one whose body or stream is still being received | Completes with its response or its own error, under its own timeouts |
| Request in flight that fails and is eligible for retry | Fails with the same `configuration` error; the request is not sent again |

A function can therefore close its provider and return an open stream for the caller to consume. To stop an in-flight
call, [cancel it](cancellation.md) or close its stream. The provider's connections are released when the last call or
stream ends, so consume every stream to its end or close it.

Rust has no `close`. A `Chat` or other call interface remains usable after the provider is dropped, and a stream
requires neither. The secret is wiped when the last of them is dropped.

## Provider kinds

Each `ProviderKind` binds to one wire adapter, default endpoint, and accepted credential set. Passing an incompatible
credential to `create_provider` fails closed with a configuration error.

| Kind | Wire API | Default endpoint | Accepted credentials |
|---|---|---|---|
| `openai` | OpenAI Responses (`POST /v1/responses`), and decisions (`POST /v1/decisions`) | `https://api.openai.com` | `api_key` (`Authorization: Bearer`) |
| `openai_compatible` | Chat Completions (`POST /v1/chat/completions`, or Azure deployment URL) | None (`base_url` required) | `api_key` (`Bearer`, or `api-key` for Azure); omitted on loopback non-Azure |
| `gemini` | Gemini Generative Language (`:generateContent`, `:streamGenerateContent?alt=sse`) | `https://generativelanguage.googleapis.com`; Vertex uses `https://{location}-aiplatform.googleapis.com` or `https://aiplatform.googleapis.com` for `global` | `api_key` (`x-goog-api-key`), `oauth_bearer`, or `gcp_adc` (Vertex AI) |
| `anthropic` | Anthropic Messages (`POST /v1/messages`) | `https://api.anthropic.com` | `api_key` (`x-api-key`) or `oauth_bearer` |
| `openrouter` | OpenRouter Chat Completions (`POST /chat/completions`), and decisions (`POST /decisions`) | `https://openrouter.ai/api/v1` (resolves to `/api/v1/chat/completions` and `/api/v1/decisions`) | `api_key` (`Authorization: Bearer`) |
| `system_one` | System One decisions (`POST /v1/systemone`), no chat | `https://api.typesafe.ai` | `api_key` or `oauth_bearer` (`Authorization: Bearer`); omitted on loopback |

`min_output_tokens()` returns 16 for the `openai` chat and 1 for the chat of every other kind. Every adapter strips
trailing slashes from `base_url` before appending its wire path.

## Profiles and endpoint rules

`ProviderProfile` is immutable and secret-free. Its fields are `id`, `kind`, `base_url`, `deployment`, `api_version`,
`reasoning_field`, and `serves`.

Validation enforces these rules at construction and rejects violations with `ProfileError`:

- `id` matches `^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`.
- `base_url` is required for `openai_compatible` and optional for the other kinds.
- `base_url` must use `https://`, or `http://` only on exact loopback hosts (`localhost` case-insensitive, `127.0.0.1`,
  or `[::1]`) evaluated on the host as written. Plain `http://` requests always connect directly and bypass proxies.
- `base_url` must use `scheme://authority` with a non-empty authority, so `http:localhost`, `http:/host`,
  `https:///host`, and `http:evil.example/://localhost` are rejected as `invalid_base_url`.
- `base_url` rejects whitespace (Unicode `White_Space`) and control characters anywhere, userinfo (`@`), query
  strings (`?`), and fragments (`#`). The authority must be ASCII without `\` or `%`, ensuring the validated host
  matches the dialed host; encode internationalized hostnames in IDNA ASCII (`xn--exmple-cua.com`, not `exämple.com`).
- The host in `base_url` is a bracketed IPv6 address, an IPv4 address of four decimal octets, or a DNS name whose labels
  contain only letters, digits, `-` and `_`. A name whose last label is numeric (`1.2.3.999`, `gateway.1`), an `xn--`
  label that is not valid Punycode, and a port outside 1 to 65535 are rejected. Java also rejects a host that
  `java.net.URI` cannot represent, such as one containing `_`.
- The path in `base_url` is preserved verbatim, except that trailing `/` characters are stripped. It may contain only
  RFC 3986 path characters; percent-encode all others (`caf%C3%A9`, not `café`).
- `deployment` and `api_version` are valid only on `openai_compatible` and must be set or omitted together. Both must be
  non-blank (not empty or only Unicode `White_Space`), and `deployment` cannot be `.` or `..`.
- `reasoning_field` (`reasoning_content`, `reasoning` or `content`) is valid only on `openai_compatible` without Azure
  fields. It names the message field used to replay [reasoning](reasoning.md) to the server; when unset, reasoning is
  omitted on replay.
- `serves` stores deduplicated canonical model IDs in first-seen order for [Models and routing](models-and-routing.md).
- JSON and map parsers reject any unknown key with `ProfileError`.

## Direct factories and create_provider

Direct factories construct a single provider with a fixed profile ID and inline credential parameters: `openai`,
`anthropic`, `gemini`, `gemini_vertex`, `openrouter`, `openai_compatible`, `azure_openai`, and `system_one`.

Use `create_provider(profile, credential, options)` to load profiles from configuration, specify `serves`, run multiple
profiles of one kind, or reuse a credential. Each provider copies secret bytes on construction and wipes its copy on
close, so closing the caller's credential immediately is safe. See [Secrets](secrets.md) and
[Names across languages](names.md).

## Responses API vs. Chat Completions

Both `openai` and `openai_compatible` support custom endpoints via `base_url`. Select the kind matching the server's
wire protocol and authentication scheme.

Use `openai` (Responses API) for vendor OpenAI, stateless Responses servers such as Ollama or vLLM, or Azure OpenAI's
v1 route. Omit `/v1` from `base_url`; the adapter appends `/v1/responses` and `/v1/models` and always sends
`store: false`.

The Responses adapter surfaces reasoning summaries and encrypted reasoning blocks. It requires an `api_key` credential,
so a keyless local server requires a placeholder ASCII key. Among custom Responses endpoints, only Ollama has been
tested live; Azure OpenAI's v1 route is implemented from the vendor documentation.

Use `openai_compatible` (Chat Completions) for keyless loopback servers, Chat Completions endpoints, and Azure OpenAI
deployments configured with `deployment` and `api_version`. Setting both Azure fields switches the adapter to the
deployment URL, sends `api-key` and `max_completion_tokens`, and requires a credential even on loopback. The Chat
Completions adapter maps a server's `reasoning_content` or `reasoning` text to `thinking` blocks; see
[Reasoning](reasoning.md).

## Local servers

Ollama, LM Studio, and llama.cpp's `llama-server` expose loopback Chat Completions endpoints reachable via
`openai_compatible` with only `base_url` (omit `/v1`, e.g., `http://localhost:11434` for Ollama). Text generation,
streaming, JSON schemas, tool calls, and cancellation work across all three, with the following server-specific
behaviours:

- **`tool_choice`.** Only `llama-server` enforces `tool_choice`. Ollama ignores it, so the model may call tools under
  `none` or call a tool other than the named one. LM Studio rejects named tools with HTTP `400` and does not enforce
  `required`. Inspect `tool_uses` on the response rather than assuming compliance, and omit `tools` to prohibit tool
  calls.
- **Unknown model.** Ollama returns HTTP `404`. LM Studio and `llama-server` fall back to the currently loaded model;
  check `response.model_id` to identify the serving model.
- **Images and PDFs.** Image inputs work with vision-capable models. All three servers reject PDF inputs with HTTP
  `400`.
- **Reasoning.** Ollama emits reasoning in the `reasoning` field, mapped to `thinking` blocks. Set `reasoning_field` on
  the profile to replay reasoning on subsequent turns.
- **Unsupported inputs as HTTP `500`.** `llama-server` rejects unsupported images with HTTP `500`, which maps to
  `transient` and is retried by `ResilientRetry`.

Support for other operations on local servers:

| Operation | Ollama | `llama-server` | LM Studio |
|---|---|---|---|
| [Embeddings](embeddings.md) | Supported | Supported (requires `--embedding`) | Supported |
| `dimensions` | Truncates output vector | Ignored (`parse` error on length mismatch) | Ignored (`parse` error on length mismatch) |
| Oversized input text | Silently truncated | `context_exceeded` | Silently truncated |
| [Transcription](transcription.md) | Supported (audio-capable model) | Supported (audio-capable model) | Unsupported (`415` -> `status`) |
| `word_timestamps` | Omitted (`parse` error) | `400` -> `status` | Unsupported |
| [Images](images.md) | Unsupported (`404` -> `status`) | Unsupported (`404` -> `status`) | Unsupported (`parse`) |
| [Text-to-speech](speech.md) | No tested model produced audio | Supported with speech model (`wav`, `pcm`) | Untested |
| [Decisions](decisions.md) | Supported through `system_one` with a decision model | Untested | Untested |

## Proxies and certificates

For `https://` requests, proxy and CA settings come from the runtime's native configuration and apply process-wide:

| Language | Proxy | Custom CA bundle |
|---|---|---|
| Rust | `HTTPS_PROXY`, `NO_PROXY` | Linux: `SSL_CERT_FILE` or `SSL_CERT_DIR`. macOS and Windows: system certificate store |
| TypeScript | `NODE_USE_ENV_PROXY=1` with `HTTPS_PROXY`, `NO_PROXY` | `NODE_EXTRA_CA_CERTS` |
| Python | `HTTPS_PROXY`, `NO_PROXY` | `SSL_CERT_FILE` or `SSL_CERT_DIR` |
| Java | `-Dhttps.proxyHost`, `-Dhttps.proxyPort`, `-Dhttp.nonProxyHosts`, or a default `ProxySelector` | `-Djavax.net.ssl.trustStore` and `-Djavax.net.ssl.trustStorePassword` |
| Go | `HTTPS_PROXY`, `NO_PROXY` | Linux: `SSL_CERT_FILE` or `SSL_CERT_DIR`, also on macOS and Windows with `go 1.27` or later in the main module's `go.mod`. Otherwise: system certificate store |

Java ignores `HTTPS_PROXY`, and Node.js reads it only when `NODE_USE_ENV_PROXY=1` is set. `SSL_CERT_FILE` (Rust,
Python) and `trustStore` (Java) replace the default trust store, so include public root CAs when calling hosted
vendors; `NODE_EXTRA_CA_CERTS` appends to Node's defaults. Untrusted certificates and unreachable proxies fail with
`http`.

### Certificates of one provider

Two `ClientOptions` fields configure TLS for a single provider: `trust_anchors_pem` for a private certificate authority
(CA), and `client_identity` for mutual TLS (mTLS). This example connects to a gateway that requires both:

```python
import os
from pathlib import Path

from descoped_llm_client import ClientIdentity, ClientOptions, openai_compatible

pem = Path("/etc/gateway")
with ClientIdentity((pem / "client.pem").read_text(), (pem / "client.key").read_text()) as identity:
    provider = openai_compatible(
        "https://gateway.example",
        api_key=os.environ["GATEWAY_API_KEY"],
        options=ClientOptions(
            trust_anchors_pem=(pem / "ca.pem").read_text(),
            client_identity=identity,
        ),
    )
```

- **`trust_anchors_pem`** contains one or more root or intermediate CA certificates in PEM form. They replace the
  default trust store for this provider. To trust public CAs as well, include their root certificates.
- **`client_identity`** contains the certificate chain, starting with the client certificate, and its private key. The
  key is unencrypted PEM in PKCS#8, PKCS#1 or SEC1 form. Every language supports RSA keys of at least 2048 bits and EC
  keys on P-256 and P-384.
- **Validation at construction.** PEM text without a valid certificate or key, an encrypted key, a key that does not
  match the client certificate, and either option with an `http://` base URL fail with `configuration` before any
  network call.
- **Mandatory server verification.** The server's certificate chain and host name are verified on every connection. No
  option disables verification.
- **Rotation.** Certificates are fixed when the provider is constructed. To rotate them, create a new provider and close
  the old one. In-flight requests run to completion.
- **Private key handling.** `ClientIdentity` formats as `<redacted:client_identity>` and wipes its copy of the key on
  close. Closing it is safe as soon as the provider is constructed. See [Secrets](secrets.md).

Both options apply to the TLS connection with the `base_url` host, including through a proxy tunnel. The certificate of
an `https://` proxy is verified against the same trust anchors in Rust and Go, and against the default trust store in
TypeScript and Python.

## Gemini capacity and 503 handling

Google's Gemini Developer API returns HTTP `503 UNAVAILABLE` during transient shared-capacity shortages regardless of
account quota. Google recommends retrying these errors with backoff.

- **Retry `503` with `ResilientRetry`.** The default `RateLimitRetry` retries only HTTP `429` rate limits, so Gemini
  `503` responses return `transient` after one attempt. Configure `ResilientRetry` to retry `503` with backoff; its
  retry budget stops retries promptly during sustained outages. See
  [Retries and timeouts](retries-and-timeouts.md#retry-policies).
- **Distinguish `429` reasons.** Per-minute limits map to `rate_limited` with reason `rate` and retry after the delay in
  Gemini's error body. Exhausted daily quotas, zero-quota models and exhausted prepaid credit (`402`) map to reason
  `quota` and fail immediately without retrying.
- **Concurrency limits do not prevent `503`.** Because `503` reflects shared vendor capacity rather than caller
  concurrency, `AimdLimiter` ignores `503` and backs off only on `429` (`rate`). See [Limiters](limiters.md).
- **Long reasoning latency.** Reasoning models may spend minutes on reasoning before emitting output. Default
  `unary_deadline` is `600 s`; streaming uses `stream_idle` between wire bytes, and Gemini may emit no bytes during
  thinking unless thought summaries are enabled via `reasoning`.
- **Mid-stream errors.** Gemini can terminate an active stream with an error event such as `503`. The stream fails with
  the mapped typed error; no retry occurs after `2xx` response headers arrive.

## Example

The Python example below validates an Azure OpenAI profile, constructs a provider with `create_provider`, closes the
credential immediately, and dispatches one request through the provider's chat.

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
        chat = provider.chat()
        if chat is None:
            raise RuntimeError("the provider has no chat")
        response = await chat.dispatch(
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
