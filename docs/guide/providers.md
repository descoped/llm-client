---
title: Providers and endpoints
description: The provider and its call interfaces, provider kinds, endpoint validation, factories, local servers, and proxies.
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

A `Provider` is the connection to one provider instance: its profile, its credential, and the HTTP client. Apart from
`list_models` it makes no call of its own. Each kind of call goes through a call interface the provider gives out:

| Accessor | Interface | Calls | Guide |
|---|---|---|---|
| `chat()` | `Chat` | `dispatch`, `dispatch_stream`, `capabilities()`, `min_output_tokens()` | [Requests](requests.md), [Streaming](streaming.md) |
| `embedder()` | `Embedder` | `embed` | [Embeddings](embeddings.md) |
| `transcriber()` | `Transcriber` | `transcribe` | [Transcription](transcription.md) |
| `image_generator()` | `ImageGenerator` | `generate_image` | [Images](images.md) |
| `speech_generator()` | `SpeechGenerator` | `generate_speech`, `generate_speech_stream` | [Text to speech](speech.md) |
| `decider()` | `Decider` | `decide`, `capabilities()` | [Decisions](decisions.md) |

An absent accessor means the provider does not offer that kind of call; the provider kind and its credential decide it,
never a model name. Every adapter but `system_one` gives out a chat; `system_one` gives out only a decider, and
`openrouter` and `openai` have one beside their chat. A call interface shares the provider's credential, limiter, retry
policy, timeouts, and observer, and has no close of its own. [Names across languages](names.md#core-call-interface)
gives each language's spelling.

## Closing a provider

Closing a provider returns at once. It wipes the provider's copy of the secret and sends nothing new, and what was
already sent finishes, because the vendor may have run and billed it:

| At the close | What happens |
| --- | --- |
| A later call | Fails with `configuration`, `provider has been closed` |
| A call waiting in the [limiter](retries-and-timeouts.md) or for a retry, and `list_models` between two pages | Ends at once with the same error |
| A request already sent, also when its body or stream is still arriving | Runs to its answer or its own error, under its own timeouts |
| A request already sent that fails and would be retried | Ends with the same `configuration` error; nothing is sent again |

A stream can therefore be returned out of the block that closes its provider and read afterwards. To stop a call that
was sent, [cancel it](cancellation.md) or close its stream. The connections go when the last call or stream ends, so
read every stream to its end or close it.

Rust has no close. A chat or another call interface keeps working after the provider is dropped, a stream needs
neither, and the secret is wiped when the last of them is dropped.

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

The chat of the `openai` adapter has a `min_output_tokens()` of 16; all other kinds have 1. Every adapter strips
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
- The host in `base_url` is an IPv6 address in brackets, an IPv4 address of four octets, or a name of letters, digits,
  `-` and `_` between dots. A name whose last part is a number (`1.2.3.999`, `gateway.1`) is refused, as are an `xn--`
  part that is not Punycode and a port outside 1 to 65535. Java's HTTP client cannot reach a host with `_`, so Java
  refuses one.
- The path in `base_url` is kept as written, without its trailing `/` characters. It holds only the characters of an
  RFC 3986 path; write any other percent-encoded (`caf%C3%A9`, not `café`).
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
live-tested; Azure OpenAI's v1 route is implemented per vendor documentation.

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

- **`tool_choice`.** Only `llama-server` enforces `tool_choice`. Ollama ignores it (tools may fire under `none` or
  ignore named selection). LM Studio rejects named tools with HTTP `400` and does not enforce `required`. Inspect
  `tool_uses` on the response rather than assuming compliance, and omit `tools` to prohibit tool calls.
- **Unknown model.** Ollama returns HTTP `404`. LM Studio and `llama-server` fall back to the currently loaded model;
  check `response.model_id` to identify the serving model.
- **Images and PDFs.** Images work with vision-capable models. All three servers reject PDF inputs with HTTP `400`.
- **Reasoning.** Ollama emits reasoning in the `reasoning` field, mapped to `thinking` blocks. Set `reasoning_field` on
  the profile to replay reasoning on subsequent turns.
- **Unsupported inputs as HTTP `500`.** `llama-server` rejects unsupported images with HTTP `500`, which maps to
  `transient` and is retried by `ResilientRetry`.

Additional endpoint support on local servers:

| Call | Ollama | `llama-server` | LM Studio |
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

Each runtime uses its native platform settings for `https://` requests, for every provider of the process:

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

Two `ClientOptions` set certificates for a single provider, such as a gateway with a private certificate authority (CA)
that accepts only callers with a certificate of their own (mutual TLS):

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

- **`trust_anchors_pem`** holds the CA certificates the provider trusts, one or more, root or intermediate. They replace
  the default trust store for this provider. To trust public servers too, add the public root certificates to the text.
- **`client_identity`** holds the certificate chain, the client's own certificate first, and its private key. The key is
  unencrypted PEM in PKCS#8, PKCS#1 or SEC1 form. RSA keys from 2048 bits and EC keys on P-256 and P-384 work in every
  language.
- **Checked first.** Text that is no certificate or key, an encrypted key, a key of another certificate, and either
  option on an `http://` base URL fail with `configuration` before any call.
- **Always verified.** The server's certificate and host name are checked on every connection. No option turns that off.
- **Rotation.** A provider keeps the certificates it was built with. To rotate them, build a new provider and close the
  old one. Requests already sent finish.
- **The key is a secret.** `ClientIdentity` prints redacted and wipes its copy when it is closed, which is safe as soon
  as the provider is built. See [Secrets](secrets.md).

Both options are for the server of the base URL, also when the request goes through a proxy. A proxy whose own URL is
`https://` is checked with the same trust anchors in Rust and Go, and with the default trust store in TypeScript and
Python.

## Gemini capacity and 503 handling

Google's Gemini Developer API returns HTTP `503 UNAVAILABLE` during transient shared-capacity shortages regardless of
account quota. Google documents these errors as quota-independent and recommends retrying with backoff.

- **Retry `503` with `ResilientRetry`.** The default `RateLimitRetry` retries only HTTP `429` rate limits, so Gemini
  `503` responses return `transient` after one attempt. Configure `ResilientRetry` to retry `503` with backoff; its
  retry budget stops retries promptly during sustained outages. See
  [Retries and timeouts](retries-and-timeouts.md#retry-policies).
- **Distinguish `429` reasons.** Per-minute limits map to `rate_limited` with reason `rate` and retry after the delay in
  Gemini's error body. Exhausted daily quotas, zero-quota models and spent prepaid credit (`402`) map to reason `quota`
  and fail immediately without retrying.
- **Concurrency limits do not prevent `503`.** Because `503` reflects shared vendor capacity rather than caller
  concurrency, `AimdLimiter` ignores `503` and backs off only on `429` (`rate`). See [Limiters](limiters.md).
- **Long reasoning latency.** Reasoning models may spend minutes generating internal thoughts before emitting output.
  Default `unary_deadline` is `600 s`; streaming uses `stream_idle` between wire bytes, and Gemini may emit no bytes
  during thinking unless thought summaries are enabled via `reasoning`.
- **Mid-stream errors.** Gemini can terminate an active stream with an error event such as `503`. The stream fails with
  the mapped typed error; no retry occurs after a `2xx` response head.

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
