---
title: "llm-client"
description: >-
  A direct LLM client for Rust, TypeScript, Python, Java, Kotlin and Go: validated parameters and credentials in, the
  vendor's own wire request out, a typed response or a stream of typed chunks back.
eyebrow: "A direct LLM client for Rust, TypeScript, Python, Java, Kotlin and Go"
headline: "One call to every model vendor, the same in six languages"
subline: >-
  llm-client turns validated parameters and credentials into the vendor's own wire request, and returns a typed
  response or a stream of typed chunks. Anthropic, OpenAI, Gemini, OpenRouter and any OpenAI-compatible endpoint, with
  no framework in between.
primary-label: "Get started"
primary-href: "/docs/guide/getting-started/"
secondary-label: "See how it works"
secondary-href: "/docs/how-it-works/"
---

## One call that works with every vendor

Build one `LlmRequest` and call `dispatch` for a single response, or `dispatch_stream` for typed chunks. Every
[provider kind](/docs/glossary/#provider-kind) speaks its vendor's own HTTP wire format through one shared interface.

- **Five native wire dialects**\
  `openai` speaks Responses, `anthropic` speaks Messages, `gemini` speaks the Gemini API and Vertex AI, `openrouter`
  speaks OpenRouter Chat Completions, and `openai_compatible` reaches Azure OpenAI deployments and local loopback
  servers
- **One credential per platform**\
  Pass one key or token for a provider, choose `model` and `max_tokens` per request, and route every model that
  platform serves without repeating credentials
- **Seven direct factories**\
  Start with `openai`, `anthropic`, `gemini`, `gemini_vertex`, `openrouter`, `openai_compatible`, or `azure_openai`,
  or construct from a secret-free [profile](/docs/glossary/#profile) with `create_provider`

[Read providers and endpoints](/docs/guide/providers/)

```rust
use descoped_llm_client::{
    CancellationToken, LlmRequest, Message, openai,
};

async fn ask() -> Result<(), Box<dyn std::error::Error>> {
    let provider = openai(std::env::var("OPENAI_API_KEY")?)?;
    let request = LlmRequest::new(
        "gpt-6-luna",
        vec![Message::user("Explain RFC 8785 in one sentence.")],
        256,
    );
    let reply = provider
        .dispatch(request, &CancellationToken::new())
        .await?;
    println!("{}", reply.text());
    Ok(())
}
```

## How a call travels from your code to the vendor

Every call passes through four layers inside `llm-client`. The provider validates the request and holds an isolated
copy of the credential. The adapter builds the vendor's payload, egress sends it over HTTP under timeouts and a retry
policy, and the answer returns as one typed `LlmResponse`.

Two optional wrappers sit at the edge. Cassettes record and replay unary calls offline, and an
[observer](/docs/glossary/#observer) receives attempt and call events without touching the payload.

[Read how it works](/docs/how-it-works/)

## The same library in six languages

Five independent implementations serve six languages (Kotlin uses the Java 25 artifact directly with optional JSpecify
nullability annotations and exhaustive `when` over sealed interfaces). Each builds independently with minimal or zero
runtime dependencies and passes the same shared conformance suite.

[See every name across all six languages](/docs/guide/names/)

| Language | Toolchain | Runtime dependencies | Call style | Secret cleanup |
|---|---|---|---|---|
| [Rust](/docs/guide/rust/) | Rust 2024 | `reqwest` (rustls), `tokio`, `serde`, `zeroize` and small utility crates | `async` | Wiped on drop |
| [TypeScript](/docs/guide/typescript/) | Node 24+ | None (`node:http`, `node:https`) | `Promise` | `close()` / `using` |
| [Python](/docs/guide/python/) | Python 3.11+ | `httpx` | `async`/`await` | `aclose()` / `async with` |
| [Java & Kotlin](/docs/guide/java/) | Java 25+ / Kotlin JVM 25+ | `jackson-databind`; optional `safe-buffers` & `jspecify` | Blocking | `close()` / try-with-resources / `.use` |
| [Go](/docs/guide/go/) | Go 1.26 | None (Go standard library) | Blocking + `context` | `Close()` |

## What comes back is typed

`LlmResponse` returns ordered content blocks (`text`, `thinking`, `redacted_thinking`, `tool_use`, `provider_tool`), a closed
[finish reason](/docs/glossary/#finish-reason), and token usage. On OpenAI dialects, `output_tokens` already includes
reasoning tokens and is never added twice.

Opaque vendor [reasoning signatures](/docs/glossary/#reasoning-signature), encrypted blocks, and redacted thinking stay
verbatim. Calling `to_assistant_message()` replays the whole turn unchanged, `Message.tool_results()` sends tool
outputs back, and `parse_json()` parses structured JSON strictly without stripping code fences.

[Read responses and projections](/docs/guide/responses/)

```python
import asyncio, os
from descoped_llm_client import LlmRequest, Message, openai

async def main() -> None:
    async with openai(
        os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL"),
    ) as provider:
        reply = await provider.dispatch(LlmRequest(
            model="gpt-6.2-sol",
            messages=[Message.user("Say hello.")],
            max_tokens=64,
        ))
    print("text:", reply.text)
    print("thinking:", reply.thinking)
    print(
        "finish:", reply.finish_reason.kind,
        "out:", reply.usage.output_tokens,
    )
    next_msg = reply.to_assistant_message()
    print("replay blocks:", len(next_msg.content))

asyncio.run(main())
```

<!-- label: Observed against the loopback test server -->
```text
text: Hello!
thinking: Short greeting.
finish: end_turn out: 42
replay blocks: 2
```

## Streaming ends in the same response as a plain call

`dispatch_stream` yields fifteen closed chunk kinds parsed through a bounded server-sent-events parser with a 32 MiB line
limit. One normative [aggregator](/docs/glossary/#aggregator) folds those chunks into the exact `LlmResponse` that
`dispatch` returns, including finish reason normalization and truncated tool-call handling.

`collect_stream` pushes each chunk into the aggregator before invoking your callback and always closes the stream when
done or when your callback fails.

[Read streaming](/docs/guide/streaming/)

```python
async with openai_compatible(
    os.environ["LLM_BASE_URL"],
    api_key=os.environ["LLM_API_KEY"],
) as provider:
    stream = await provider.dispatch_stream(req)
    reply = await collect_stream(
        stream,
        lambda c: print(c.text, end="", flush=True)
        if isinstance(c, TextDeltaChunk) else None,
    )
print("\n" + reply.text, reply.finish_reason.kind)
```

<!-- label: Observed against the loopback test server -->
```text
Hello
Hello end_turn
```

## Checked before anything is sent

`llm-client` runs [preflight](/docs/glossary/#preflight) checks and isolates credentials before opening a socket, so
configuration mistakes fail immediately with a typed error.

### Parameters and capabilities

Unknown configuration keys, empty or duplicate tool names, `max_tokens` below the provider minimum (16 on OpenAI
Responses, 1 elsewhere), `top_k` on the OpenAI family, and invalid JSON Schema dialects are refused locally. Requests
needing tool use, structured outputs, or streaming fail with `capability_unsupported` when the provider does not
advertise them.

[Read requests and preflight](/docs/guide/requests/)

### Credentials and secrets

Secrets never appear in logs, errors, formatted strings, or JSON. Every credential redacts to `<redacted:kind>`, and
incompatible auth kinds fail closed as `configuration`. Malformed keys (newlines, control characters, non-ASCII bytes,
or leading/trailing spaces) are rejected upfront before they can reach an HTTP stack. Each provider owns its own copy of
the secret bytes, wipes them on close or drop, and refuses subsequent calls.

[Read secrets handling](/docs/guide/secrets/)

### Endpoints and routes

Plain `http://` URLs are refused everywhere except exact loopback addresses, and URLs with userinfo, queries, or
fragments are rejected. Azure fields on non-compatible providers fail closed. Model routing refuses ambiguous matches
with `ambiguous_provider` instead of picking a hidden winner.

[Read models and routing](/docs/guide/models-and-routing/)

## Retries, timeouts and cancellation

Production HTTP [egress](/docs/glossary/#egress) rules are built into every adapter so callers do not reimplement them
per vendor.

### Four bounded timeouts

Every call runs under configurable positive timeouts: `30 s` to connect, `600 s` unary deadline, `600 s` awaiting
stream headers, and `600 s` raw-byte stream idle (reset by SSE keep-alive comments). Redirects are never followed, so
credentials never leave their origin. Unary responses cap at 32 MiB and error bodies truncate at 1 MiB.

[Read retries and timeouts](/docs/guide/retries-and-timeouts/)

### Retries follow a policy you choose

By default only a `429` rate limit is retried, up to 6 times. Each wait is the vendor's delay hint, or a
jittered backoff from `0.5 s` to `8 s`. When the vendor asks for more than `60 s`, the call returns at once and tells
you how long to wait.

Opting in to `ResilientRetry` also retries `5xx`, overload and transport errors, only before the vendor answers
`2xx`. Such a request may already have run at the vendor and been billed, so it is a choice you make. An optional [limiter](/docs/guide/limiters/) admits each attempt,
and the shipped one holds back while a vendor is busy.

[Read retry policies](/docs/guide/retries-and-timeouts/#retry-policies)

### One cancellation error

Every language accepts its native cancellation primitive: `CancellationToken` in Rust, Python, and Java, `AbortSignal`
in TypeScript, and `context.Context` in Go. Cancellation interrupts retry sleeps and active streams, wins ties against
transport errors, and surfaces as `cancelled`.

[Read cancellation](/docs/guide/cancellation/)

## Watch every attempt with one hook

Attach one optional `observer` in `ClientOptions` when building a provider. `on_attempt_end` fires after each HTTP
attempt with the status, duration, [safe headers](/docs/glossary/#safe-header) from an explicit allowlist, and the
retry delay when the attempt is retried. `on_call_end` fires once per call with the outcome (`ok`, `error`, or `abandoned`), attempt count,
duration, time to first output chunk, and error kind.

Events hold numbers and short names only: no bodies, URLs, credentials, or model output. An observer that throws or
panics is swallowed so it never alters a call. There is no built-in logging or global hook; callers wire metrics,
traces, and logs on top.

[Read observer](/docs/guide/observer/)

```ts
import {
  createRequest, openai, userMessage, type LlmObserver,
} from "@descoped/llm-client";

const observer: LlmObserver = {
  onAttemptEnd(e) {
    console.log("attempt", e.attempt, e.http_status,
      e.retry?.source ?? "ok");
  },
  onCallEnd(e) {
    console.log("call", e.outcome, "attempts:", e.attempts);
  },
};

using provider = openai(process.env.OPENAI_API_KEY!, {
  base_url: process.env.OPENAI_BASE_URL
    ?? "https://api.openai.com",
  observer,
});

await provider.dispatch(createRequest({
  model: "gpt-6.2-sol",
  max_tokens: 32,
  messages: [userMessage("Ping")],
}));
```

<!-- label: Observed against a 429-then-200 test server -->
```text
attempt 1 429 retry_after
attempt 2 200 ok
call ok attempts: 2
```

## Test your code without a network

Wrap any provider in `RecordingProvider` to capture successful unary exchanges into an `LlmCassette`, then replay them
offline with `ReplayProvider`. Every entry is keyed by the SHA-256 hash of the RFC 8785 canonical JSON request, so a
[cassette](/docs/glossary/#cassette) recorded in one language replays in all six.

Replay serves matching digests in FIFO order and fails closed with `internal` on a miss. Cassettes cover unary calls
only; `ReplayProvider` refuses `dispatch_stream` with `capability_unsupported` and `list_models` with `configuration`.

[Read cassettes](/docs/guide/cassettes/)

```python
import asyncio, json, os
from descoped_llm_client import (
    LlmCassette, LlmRequest, Message, ProviderKind,
    RecordingProvider, ReplayProvider, openai_compatible,
)

async def main() -> None:
    req = LlmRequest(
        model="local-model",
        messages=[Message.user("Hi")],
        max_tokens=32,
    )
    async with openai_compatible(os.environ["LLM_BASE_URL"]) as live:
        rec = RecordingProvider(live)
        recorded = await rec.dispatch(req)
    saved = json.dumps(rec.into_cassette("greeting").to_dict())

    cassette = LlmCassette.from_dict(json.loads(saved))
    kind = ProviderKind.OPENAI_COMPATIBLE
    async with ReplayProvider.from_cassette(kind, cassette) as r:
        replayed = await r.dispatch(req)
    print("equal:", recorded.text == replayed.text, repr(replayed.text))

asyncio.run(main())
```

<!-- label: Observed against the loopback test server -->
```text
equal: True 'Hi from local!'
```

## One specification and one test suite for five implementations

Every change in behaviour follows one order: the normative specification in `spec/v0.1.md`, the shared
[TCK](/docs/glossary/#tck) vectors and wire scenarios, the Rust reference implementation, then TypeScript, Python,
Java, and Go.

Layer 1 checks pure rules (profiles, redaction, routing, schema dialect, SSE, aggregation, retries, safe headers,
digests). Layer 2 runs each language's real HTTP and SSE stack against a shared loopback server. The
[parity](/docs/glossary/#parity) gate requires every language to pass every case in `tck/manifest.json`. Hosted vendor
wire shapes are proven by these shared scenarios; live vendor smoke tests are opt-in with caller credentials.

[Read conformance suite](/docs/developer/tck/)

## What llm-client leaves out on purpose

`llm-client` owns one boundary: validated parameters and credentials in, the vendor's wire request out, a typed
response or chunk stream back. Everything outside that boundary belongs to your application.
[Read design principles](/docs/design/)

### No framework layer

There are no chains, prompt templates, memory stores, or retrieval pipelines. Application control flow
stays plain code in your own language without inheriting a framework lifecycle.

### No configuration loader or proxy

Core packages never read YAML, TOML, `.env`, or environment files and never embed an HTTP gateway or proxy server.
Your application loads configuration and secrets with its own tools and passes plain typed values in.

### No tool runner or hidden state

There is no automatic tool executor, hidden retry of non-`429` failures, automatic schema coercion, or bundled model
catalog. Your code runs tools, decides fallback policy, and supplies the catalog it trusts.

## Written for developers and AI assistants

Every documentation page carries a one-sentence description indexed in [`/llms.txt`](/llms.txt), stable GitHub
heading anchors, complete closed vocabularies, and examples run against the repository's own toolchains. Concept pages
stay language-neutral and link to one authoritative name table plus dedicated guides for all six languages.

[Browse the documentation](/docs/)

| Resource | What it gives a reader |
|---|---|
| [`/llms.txt`](/llms.txt) | Machine-readable index of every page and its one-sentence description |
| [Concept guides](/docs/guide/providers/) | One page per topic with closed tables, diagrams, and a runnable example |
| [Names table](/docs/guide/names/) | Every type, factory, method, option, and error mapped across six languages |
| [Language pages](/docs/guide/rust/) | Native idioms and compiled examples for Rust, TypeScript, Python, Java, Kotlin, and Go |
| [Glossary](/docs/glossary/) | Every library term defined once at a stable heading anchor |
| [Specification guide](/docs/developer/specification/) | Map of `spec/v0.1.md` and every JSON Schema in `spec/schemas/` |

## Add it to your project

`llm-client` is published on [crates.io](https://crates.io/crates/descoped-llm-client),
[npm](https://www.npmjs.com/package/@descoped/llm-client), [PyPI](https://pypi.org/project/descoped-llm-client/),
[Maven Central](https://central.sonatype.com/artifact/io.descoped.llm/llm-client) (Java 25+ and Kotlin on JVM 25+), and
the Go module proxy ([pkg.go.dev](https://pkg.go.dev/github.com/descoped/llm-client/go)). Development Java `-SNAPSHOT`
builds are also published to `https://maven.descoped.io/`.

Read [Getting started](/docs/guide/getting-started/), jump to your language
([Rust](/docs/guide/rust/), [TypeScript](/docs/guide/typescript/), [Python](/docs/guide/python/),
[Java & Kotlin](/docs/guide/java/), [Go](/docs/guide/go/)), or read the
[specification guide](/docs/developer/specification/).

<!-- label: Install llm-client in your language -->
```sh
# Rust (Rust 2024)
cargo add descoped-llm-client

# TypeScript (Node 24+, pnpm)
pnpm add @descoped/llm-client

# Python (Python 3.11+, uv)
uv add descoped-llm-client

# Java / Kotlin (Java 25+, Maven Central)
# io.descoped.llm:llm-client (see Java guide for Maven / Gradle)

# Go (Go 1.26)
go get github.com/descoped/llm-client/go@latest
```
