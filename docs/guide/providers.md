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
`reasoning_field`, `serves`, `default_model`, and `default_reasoning`.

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
- `reasoning_field` (`reasoning_content` or `reasoning`) is valid only on `openai_compatible` without the Azure fields.
  It names the message field in which the server takes [reasoning](reasoning.md) back; unset, none is sent.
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
Completions adapter returns a server's `reasoning_content` or `reasoning` text as `thinking` blocks; see
[Reasoning](reasoning.md).

## Local servers

Ollama, LM Studio and llama.cpp's `llama-server` speak Chat Completions on loopback, so `openai_compatible` with only
a `base_url` reaches them. Leave `/v1` off the address: `http://localhost:11434` for Ollama. Text, streaming, JSON
schemas, tool calls and cancellation work against all three. They differ from a hosted vendor, and from each other,
in what they do with a request:

- **`tool_choice`.** Only `llama-server` holds the model to it. Ollama ignores it, so the model may call a tool under
  `none` or another tool than the one named. LM Studio refuses a tool name with a `400` and does not enforce
  `required`. Read `tool_uses` on the response instead of relying on the choice, and leave `tools` empty when the model
  must not call any.
- **An unknown model.** Ollama answers `404`. LM Studio and `llama-server` answer with the model they have loaded, so
  read `model_id` on the response to see which model replied.
- **Images and PDFs.** An image works where the loaded model reads images. A PDF is refused by all three with a `400`.
- **Reasoning.** Ollama returns the model's thinking as `reasoning`, which arrives as `thinking` blocks. Set
  `reasoning_field` on the profile to send it back on the next turn.
- **A refusal may be a `500`.** `llama-server` answers an image it cannot read with `500`, which is `transient`, and
  `ResilientRetry` tries it again.

They also do more than chat:

| Call | Ollama | `llama-server` | LM Studio |
|---|---|---|---|
| [Embeddings](embeddings.md) | yes | yes, started with `--embedding` | yes |
| `dimensions` | shortens the vector | ignored, so `parse` | ignored, so `parse` |
| A text that is too long | cut without a word | `context_exceeded` | cut without a word |
| [Speech to text](transcription.md) | yes, with a model that hears | yes, with a model that hears | no: `415`, as `status` |
| `word_timestamps` | no times come back, so `parse` | `400`, as `status` | no |
| [Images](images.md) | no: `404`, as `status` | no: `404`, as `status` | no: `parse` |
| [Text to speech](speech.md) | no model tried made sound | yes, with a speech model: `wav` and `pcm` | not tried |

## Proxies and certificates

Each client uses its platform's own settings for `https://` requests, so a company proxy or a private certificate
authority needs no option in llm-client:

| Language | Proxy | Extra certificate authority |
|---|---|---|
| Rust | `HTTPS_PROXY`, `NO_PROXY` | Linux: `SSL_CERT_FILE` or `SSL_CERT_DIR`. macOS and Windows: the system's certificate store |
| TypeScript | `NODE_USE_ENV_PROXY=1` with `HTTPS_PROXY`, `NO_PROXY` | `NODE_EXTRA_CA_CERTS` |
| Python | `HTTPS_PROXY`, `NO_PROXY` | `SSL_CERT_FILE` or `SSL_CERT_DIR` |
| Java | `-Dhttps.proxyHost`, `-Dhttps.proxyPort`, `-Dhttp.nonProxyHosts`, or a default `ProxySelector` | `-Djavax.net.ssl.trustStore` and `-Djavax.net.ssl.trustStorePassword` |
| Go | `HTTPS_PROXY`, `NO_PROXY` | Linux: `SSL_CERT_FILE` or `SSL_CERT_DIR`. macOS and Windows: the system's certificate store |

Java does not read `HTTPS_PROXY`, and Node reads it only with `NODE_USE_ENV_PROXY`. `SSL_CERT_FILE` in Rust and Python,
and `trustStore` in Java, replace the default certificates: point them at a bundle that also holds the public ones if
you call public vendors. Node adds yours to its own. An untrusted certificate or an unreachable proxy fails as `http`.

## Gemini under load

Google's Gemini Developer API answers a share of requests with `503 UNAVAILABLE` when its shared capacity for a model
runs short, also while it serves most requests and whatever your own quota. Google states that these are unrelated to
your quota and asks callers to retry with backoff.

- **Retry the `503`s with `ResilientRetry`.** The default `RateLimitRetry` retries only `429` rate limits, the same for
  every vendor, so a Gemini `503` returns as `transient` after one attempt. Pass `ResilientRetry` to retry it with
  backoff; its retry budget makes calls fail at once in a real outage. See
  [Retries and timeouts](retries-and-timeouts.md#retry-policies).
- **A `429` says which limit it is.** A per-minute rate limit is `rate_limited` with reason `rate` and is retried
  after the delay Gemini gives in its body. A spent daily quota, or a model without quota on your tier, is reason
  `quota` and returns at once: waiting minutes does not cure it.
- **A limiter does not prevent `503`s.** Your concurrency does not cause them, so `AimdLimiter` does not count them; it
  lowers its limit only on a `429` rate limit. See [Limiters](limiters.md).
- **Thinking takes time.** A model that thinks before it writes may take minutes over one answer. The default
  `unary_deadline` is `600 s`; a stream is bounded by `stream_idle` between bytes instead, and Gemini may stay silent
  while it thinks unless you ask for thought summaries (`reasoning`).
- **An error can arrive mid-stream.** Gemini may end a stream it has started with an error event, such as a `503`.
  The stream fails with that typed error, and nothing is retried after the `2xx` head.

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
