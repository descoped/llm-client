---
title: "llm-client"
description: >-
  One typed LLM client with the wire complexity hidden. Reach OpenAI, Anthropic, Gemini, OpenRouter, Azure OpenAI and
  local servers from Rust, TypeScript, Python, Java, Kotlin and Go with wiped secrets, pluggable resilience and one
  shared conformance suite.
eyebrow: "Direct LLM client · Zero framework lock-in"
headline: "One typed client for every LLM, with the wire complexity hidden"
subline: >-
  Configure one credential per provider and reach OpenAI, Anthropic, Gemini, OpenRouter, Azure OpenAI and local servers
  (Ollama, LM Studio, llama.cpp). Chat, streaming, reasoning, tools, vision, embeddings, speech and images with
  memory-wiped secrets, pluggable resilience, OpenTelemetry and minimal dependencies across Rust, TypeScript, Python,
  Java, Kotlin and Go.
primary-label: "Get started"
primary-href: "/docs/guide/getting-started/"
secondary-label: "See how it works"
secondary-href: "/docs/how-it-works/"
---

## One unified API across every vendor

Build an `LlmRequest` and call `dispatch` for a complete response, or `dispatch_stream` to consume typed chunks as they
arrive. The same request runs against every vendor, translated to each provider's native wire protocol.

- **One credential per platform**\
  Configure an API key or OAuth credential once on the provider, then select any model and modality per request
- **Hosted APIs and local servers**\
  OpenAI, Anthropic, Gemini (AI Studio and Vertex AI), OpenRouter, Azure OpenAI, plus local OpenAI-compatible servers
  including Ollama, LM Studio and llama.cpp
- **Native escape hatch when needed**\
  `provider_options` merges raw vendor-specific fields into the wire payload and rejects any key that conflicts with
  the typed request

[Providers and endpoints](/docs/guide/providers/)

```rust
use descoped_llm_client::{
    CancellationToken, LlmRequest, Message, openai,
};

async fn ask() -> Result<(), Box<dyn std::error::Error>> {
    let provider = openai(std::env::var("OPENAI_API_KEY")?)?;
    let chat = provider.chat().ok_or("the provider has no chat")?;
    let request = LlmRequest::new(
        "gpt-6-luna",
        vec![Message::user("Explain RFC 8785 in one sentence.")],
        256,
    );
    let reply = chat
        .dispatch(request, &CancellationToken::new())
        .await?;
    println!("{}", reply.text());
    Ok(())
}
```

## Request lifecycle and architecture

Every call validates the request locally, translates it into the vendor's wire format, executes it under configurable
timeouts, retry policies and limiters, and decodes the vendor's response into one typed `LlmResponse`.

Cassettes wrap the provider for offline replay, and an [observer](/docs/glossary/#observer) receives an event for every
HTTP attempt and call. Observer events exclude prompts, responses and credentials.

[How it works](/docs/how-it-works/)

## Preflight validation and secret safety

Invalid requests, unadvertised capabilities and unsafe endpoints fail locally with a typed error, before a socket is
opened. A request that fails [preflight](/docs/glossary/#preflight) transmits no credential and incurs no cost.

### Credentials and secret hygiene

Credentials format as `<redacted:kind>` in logs, errors, JSON and debug output. Each provider owns an isolated copy of
the secret bytes and wipes it on close. HTTP redirects are never followed, so a credential cannot reach another
origin.

[Secrets handling](/docs/guide/secrets/)

### Strict request and capability checks

Unknown fields, empty or duplicate tool names, non-ASCII credentials and token limits below the vendor minimum are
rejected during preflight. A request for a capability the provider does not advertise fails with
`capability_unsupported`.

[Requests and preflight](/docs/guide/requests/)

### Strict endpoints and unambiguous routing

Plain `http://` is permitted only on loopback hosts. Custom trust anchors and client certificates configure private
certificate authorities and mutual TLS (mTLS) per provider. An ambiguous model route fails closed with
`ambiguous_provider`.

[Providers and endpoints](/docs/guide/providers/) and [models and routing](/docs/guide/models-and-routing/)

## Typed responses and verbatim multi-turn replay

`LlmResponse` returns structured text, reasoning, tool calls, the [finish reason](/docs/glossary/#finish-reason) and
normalized token usage. Usage follows each vendor's accounting rules, so reasoning tokens are never double-counted, and
a count the vendor did not report is absent.

Opaque vendor state required across turns, including Anthropic and Gemini
[reasoning signatures](/docs/glossary/#reasoning-signature), OpenAI encrypted thinking and hosted tool blocks, is
preserved verbatim. `to_assistant_message()` appends the turn back into history, `Message.tool_results()` returns tool
outputs, and `parse_json()` parses structured output strictly.

[Responses and projections](/docs/guide/responses/) and [reasoning](/docs/guide/reasoning/)

```python
import asyncio, os
from descoped_llm_client import LlmRequest, Message, openai

async def main() -> None:
    async with openai(
        os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL"),
    ) as provider:
        chat = provider.chat()
        assert chat is not None
        reply = await chat.dispatch(LlmRequest(
            model="gpt-6.2-sol",
            messages=[Message.user("Say hello.")],
            max_tokens=64,
        ))
    print("text:", reply.text)
    print("thinking:", reply.thinking)
    print("finish:", reply.finish_reason.kind)
    if reply.usage is not None:
        print("out:", reply.usage.output_tokens)
    next_msg = reply.to_assistant_message()
    print("replay blocks:", len(next_msg.content))

asyncio.run(main())
```

<!-- label: Observed against the loopback test server -->
```text
text: Hello!
thinking: Short greeting.
finish: end_turn
out: 42
replay blocks: 2
```

## Switch models mid-conversation

You can change model or provider between any two requests. The new model gets the messages, tool calls and tool results
so far, and continues from there.

Use a small model for simple questions and a larger model for difficult ones, or continue with another provider when you
hit a rate limit. Your code keeps the conversation and chooses the model for each request.

Reasoning that only the previous provider can read is left out of the request. The messages you have stored stay
unchanged.

[Switch models during a conversation](/docs/guide/models-and-routing/#switch-models-during-a-conversation)

```python
import asyncio, os
from descoped_llm_client import LlmRequest, Message, anthropic, gemini

async def main() -> None:
    async with (
        anthropic(os.environ["ANTHROPIC_API_KEY"]) as first,
        gemini(os.environ["GEMINI_API_KEY"]) as second,
    ):
        claude, google = first.chat(), second.chat()
        assert claude is not None and google is not None

        messages = [Message.user(
            "My ship Aurora sails from Bergen. "
            "Which country is that? One word."
        )]
        reply = await claude.dispatch(LlmRequest(
            model="claude-haiku-5-5", messages=messages, max_tokens=1024,
        ))
        print("claude:", reply.text)

        messages.append(reply.to_assistant_message())
        messages.append(Message.user("What is my ship called? One word."))
        reply = await google.dispatch(LlmRequest(
            model="gemini-3.8-flash", messages=messages, max_tokens=1024,
        ))
        print("gemini:", reply.text)

asyncio.run(main())
```

<!-- label: Observed with the hosted APIs -->
```text
claude: Norway
gemini: Aurora
```

## Streaming with unary parity

`dispatch_stream` emits typed chunks as events arrive. The normative [aggregator](/docs/glossary/#aggregator) folds
the stream into the exact `LlmResponse` that `dispatch` returns, including cut-off tool calls and finish reasons.

`collect_stream` drives the aggregator, invokes your callback for each valid chunk, and closes the stream on every exit
path, including an exception in the callback and cancellation.

[Streaming](/docs/guide/streaming/)

```python
async with openai_compatible(
    os.environ["LLM_BASE_URL"],
    api_key=os.environ["LLM_API_KEY"],
) as provider:
    chat = provider.chat()
    assert chat is not None
    stream = await chat.dispatch_stream(req)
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

## Embeddings, transcription, speech and images

A provider exposes `embedder()`, `transcriber()`, `speech_generator()`, `image_generator()` and `decider()` for the
operations its vendor supports. Every operation shares the provider's credential, timeouts, retry policy, limiter,
observer and preflight validation.

Image generation also supports local diffusion models such as FLUX, served by stable-diffusion.cpp `sd-server`. A
decider evaluates yes/no, choice and score questions against a text or JSON state, and on OpenAI against images, and
returns the probability of each answer.

[Embeddings](/docs/guide/embeddings/), [transcription](/docs/guide/transcription/),
[speech](/docs/guide/speech/), [images](/docs/guide/images/) and [decisions](/docs/guide/decisions/)

| Accessor | Capability | Hosted vendors | Local servers |
|---|---|---|---|
| `embedder()` | Vector embeddings | OpenAI, Gemini, OpenRouter, Azure OpenAI | Ollama, LM Studio, llama.cpp |
| `transcriber()` | Speech-to-text with word timestamps and diarization | OpenAI, Gemini, OpenRouter | OpenAI-compatible servers |
| `speech_generator()` | Unary and streaming text-to-speech; WAV, PCM, MP3, Opus, AAC or FLAC, depending on the model | Gemini, OpenRouter | llama.cpp with Qwen3-TTS |
| `image_generator()` | Image generation and editing | OpenAI, Gemini, OpenRouter | Diffusion models in stable-diffusion.cpp |
| `decider()` | Probabilities for yes/no, choice and score questions | OpenAI, OpenRouter, TypeSafe | Ollama |

## Provider-hosted tools and computer use

`provider_tools` enables server-side tools executed by the vendor inside the same turn: web search, web fetch,
sandboxed code execution, file search, remote MCP servers and large-catalog tool search. Tool results and citations
return as typed blocks.

`computer_use` exposes the vendors' computer-control tools: the model requests UI actions, and your application executes
them and returns screenshots. User messages and tool results support images and PDFs, and tool definitions accept an
explicit `strict` flag.

[Provider tools](/docs/guide/provider-tools/) and [computer use](/docs/guide/computer-use/)

| Tool | Capability | Vendors |
|---|---|---|
| `web_search` | Grounded web search with citations | Anthropic, OpenAI, Gemini, OpenRouter |
| `web_fetch` | Server-side URL fetching | Anthropic, Gemini, OpenRouter |
| `code_execution` | Sandboxed code execution with reusable containers | Anthropic, OpenAI, Gemini |
| `file_search` | Vendor-hosted vector store and file search | OpenAI, Gemini |
| `mcp` | Remote MCP server calls with per-server OAuth tokens | Anthropic, OpenAI, Gemini |
| `tool_search` | Deferred loading and search over large tool catalogs | Anthropic, OpenAI |

## Pluggable retries, timeouts and limiters

Timeouts, retries, concurrency limits and cancellation behave identically across vendors and languages.
`ClientOptions` configures them per provider, and `RetryPolicy` and `Limiter` are interfaces you can implement.

### Per-phase timeouts

Separate timeouts bound the connection setup, the unary call, the wait for streaming response headers and the idle time
between raw stream bytes. A slow consumer does not trigger the idle timeout while buffered bytes are pending.

[Retries and timeouts](/docs/guide/retries-and-timeouts/)

### Configurable retry policies and limiters

The default `RateLimitRetry` retries only `429` rate limits. It honours `Retry-After` up to `max_retry_after` and
stops on an exhausted quota.
`ResilientRetry` is opt-in: it also retries `5xx` and transport errors within a shared retry budget, where duplicate
execution is acceptable. `AimdLimiter` adapts concurrency to `429` responses.

[Retry policies](/docs/guide/retries-and-timeouts/#retry-policies) and [limiters](/docs/guide/limiters/)

### Native cancellation

Cancellation uses each language's native primitive: `CancellationToken` in Rust, Python and Java, `AbortSignal` in
TypeScript and `context.Context` in Go. It interrupts retry waits, limiter queues and in-flight I/O, and surfaces as
`cancelled`.

[Cancellation](/docs/guide/cancellation/)

## Observability with hooks and OpenTelemetry

Attach an `LlmObserver` to receive structured events for every HTTP attempt and finished call, including status codes,
latencies, time to first chunk, retries, limiter queue times, token usage and error kinds. Events never contain
prompts, completions, URLs or secrets.

An optional OpenTelemetry package per language emits spans and metrics that follow the GenAI semantic conventions, with
a Grafana dashboard. `trace_context` propagates the W3C `traceparent` and `tracestate` headers on every HTTP attempt. An
exception in an observer is contained and does not affect the call.

[Observer](/docs/guide/observer/) and [OpenTelemetry](/docs/guide/observer/#opentelemetry)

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

const chat = provider.chat;
if (chat === undefined) throw new Error("no chat");
await chat.dispatch(createRequest({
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

## Native clients for six languages

llm-client is implemented natively in Rust, TypeScript, Python, Java and Go, and Kotlin consumes the Java artifact
directly with optional JSpecify nullability annotations. Each implementation is idiomatic, minimizes runtime
dependencies and passes the same conformance suite. Requests, responses and stream chunks serialize to the same JSON in
every language.

[Cross-language names](/docs/guide/names/)

| Language | Toolchain | Runtime dependencies | Call style | Secret cleanup |
|---|---|---|---|---|
| [Rust](/docs/guide/rust/) | Rust 2024 | `reqwest` (rustls), `tokio`, `serde`, `zeroize` and small utility crates | `async` | Wiped on drop |
| [TypeScript](/docs/guide/typescript/) | Node 24+ | None (`node:http`, `node:https`) | `Promise` | `close()` / `using` |
| [Python](/docs/guide/python/) | Python 3.11+ | `httpx` | `async`/`await` | `aclose()` / `async with` |
| [Java & Kotlin](/docs/guide/java/) | Java 25+ / Kotlin JVM 25+ | `jackson-databind`; optional `safe-buffers` & `jspecify` | Blocking | `close()` / try-with-resources / `.use` |
| [Go](/docs/guide/go/) | Go 1.26 | None (Go standard library) | Blocking + `context` | `Close()` |

## Offline testing with cross-language cassettes

Wrap any provider in `RecordingProvider` to record responses into a [cassette](/docs/glossary/#cassette), then replay
them deterministically with `ReplayProvider` without network access. Requests match by RFC 8785 canonical digest, so a
cassette recorded in one language replays in all six.

An unmatched request fails closed without a network call. Cassettes record unary `dispatch` responses.

[Cassettes](/docs/guide/cassettes/)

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
        chat = rec.chat()
        assert chat is not None
        recorded = await chat.dispatch(req)
    saved = json.dumps(rec.into_cassette("greeting").to_dict())

    cassette = LlmCassette.from_dict(json.loads(saved))
    kind = ProviderKind.OPENAI_COMPATIBLE
    async with ReplayProvider.from_cassette(kind, cassette) as r:
        replayed = await r.chat().dispatch(req)
    print("equal:", recorded.text == replayed.text, repr(replayed.text))

asyncio.run(main())
```

<!-- label: Observed against the loopback test server -->
```text
equal: True 'Hi from local!'
```

## One specification, one conformance suite

Every contract change starts in the normative specification, gets executable test cases in the shared
[TCK](/docs/glossary/#tck), and is then implemented across Rust, TypeScript, Python, Java and Go.

The TCK combines pure conformance vectors with HTTP and SSE scenarios that run each language's production HTTP stack
against a shared loopback server. Every language must pass 100% of the manifest. Live vendor smoke tests are opt-in and
use your own credentials.

[Conformance suite](/docs/developer/tck/)

## Strict scope, zero framework lock-in

You own the prompts, the agent loop, the model catalog and the configuration. llm-client owns the wire, the
credentials and the failure modes. [Design principles](/docs/design/)

### No framework layer

No chains, prompt templates, memory stores or retrieval pipelines. Your application calls the model API through typed
requests and responses, with no framework abstractions in between.

### No config loader or proxy

No YAML, TOML or `.env` parsing and no proxy server. Your application loads configuration and secrets and passes them as
typed parameters.

### No hidden runner or model table

No implicit tool execution, no automatic failover and no hard-coded model registry. Your code executes local tools,
selects the fallback provider and maintains the model catalog.

## Documentation for developers and AI assistants

Every documentation page starts with a single-sentence summary indexed in [`/llms.txt`](/llms.txt) for AI coding
assistants. Each topic has one canonical guide, paired with per-language pages and verified examples.

[Browse documentation](/docs/)

| Resource | What it covers |
|---|---|
| [`/llms.txt`](/llms.txt) | Complete documentation index for AI assistants |
| [Topic guides](/docs/guide/providers/) | Canonical guides with diagrams and verified examples |
| [Names table](/docs/guide/names/) | Exact symbol names across all six languages |
| [Language guides](/docs/guide/rust/) | Idiomatic guides for Rust, TypeScript, Python, Java, Kotlin and Go |
| [Glossary](/docs/glossary/) | Canonical definitions for library terms |
| [Specification guide](/docs/developer/specification/) | Normative specification and JSON Schemas |

## Add it to your project

`llm-client` is published on [crates.io](https://crates.io/crates/descoped-llm-client),
[npm](https://www.npmjs.com/package/@descoped/llm-client), [PyPI](https://pypi.org/project/descoped-llm-client/),
[Maven Central](https://central.sonatype.com/artifact/io.descoped.llm/llm-client) (Java 25+ and Kotlin on JVM 25+), and
the Go module proxy ([pkg.go.dev](https://pkg.go.dev/github.com/descoped/llm-client/go)). Java development `SNAPSHOT`
builds are published to `https://maven.descoped.io/`.

Start with [Getting started](/docs/guide/getting-started/), jump to your language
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
