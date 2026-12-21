---
title: "llm-client"
description: >-
  One typed API for frontier and open-weight models in Rust, TypeScript, Python, Java, Kotlin and Go, with chat,
  streaming, tools, reasoning, embeddings, speech and images, held to one shared test suite.
eyebrow: "An LLM client library for Rust, TypeScript, Python, Java, Kotlin and Go"
headline: "One API for frontier and open-weight models, in six languages"
subline: >-
  llm-client gives your code the same typed API to Anthropic, OpenAI, Gemini, OpenRouter and Azure OpenAI, and to the
  open-weight models you run yourself with Ollama, vLLM or llama.cpp. Chat, streaming, tools, reasoning, embeddings,
  speech and images work the same way in every language, because every implementation passes one shared test suite.
primary-label: "Get started"
primary-href: "/docs/guide/getting-started/"
secondary-label: "See how it works"
secondary-href: "/docs/how-it-works/"
---

## One call that works with every vendor

Build an `LlmRequest` and call `dispatch` for the whole answer, or `dispatch_stream` to read it as it arrives. The
same request works with every vendor, and the library writes it in that vendor's own format.

- **The major vendors and your own servers**\
  OpenAI, Anthropic, Gemini on Google AI Studio and Vertex AI, OpenRouter, Azure OpenAI, and servers on your own
  machine such as Ollama, LM Studio and llama.cpp
- **One key per platform**\
  Give the key once when you create the provider, then choose the model and the token limit on each request
- **Vendor fields when you need them**\
  `provider_options` passes a field the shared request does not have, and refuses one that clashes with it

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

The provider checks your request first and keeps its own copy of the key. The library then writes the request for
the vendor, sends it with timeouts and retries, and turns the answer into one typed response.

At the edge you can add cassettes, which record calls and play them back without a network, and an
[observer](/docs/glossary/#observer), which hears about every attempt without seeing the prompt or the answer.

[Read how it works](/docs/how-it-works/)

## The same library in six languages

llm-client is written natively in Rust, TypeScript, Python, Java and Go, and Kotlin uses the Java library as it is.
Each one follows its own language's habits, keeps its dependencies few, and passes the same shared test suite.

[See every name across all six languages](/docs/guide/names/)

| Language | Toolchain | Runtime dependencies | Call style | Secret cleanup |
|---|---|---|---|---|
| [Rust](/docs/guide/rust/) | Rust 2024 | `reqwest` (rustls), `tokio`, `serde`, `zeroize` and small utility crates | `async` | Wiped on drop |
| [TypeScript](/docs/guide/typescript/) | Node 24+ | None (`node:http`, `node:https`) | `Promise` | `close()` / `using` |
| [Python](/docs/guide/python/) | Python 3.11+ | `httpx` | `async`/`await` | `aclose()` / `async with` |
| [Java & Kotlin](/docs/guide/java/) | Java 25+ / Kotlin JVM 25+ | `jackson-databind`; optional `safe-buffers` & `jspecify` | Blocking | `close()` / try-with-resources / `.use` |
| [Go](/docs/guide/go/) | Go 1.26 | None (Go standard library) | Blocking + `context` | `Close()` |

## What comes back is typed

An `LlmResponse` holds the text, the model's reasoning, its tool calls, the
[reason it stopped](/docs/glossary/#finish-reason) and the tokens it used. Tokens are counted by each vendor's own
rules, so reasoning is never counted twice.

Vendor data that has to go back unchanged, such as [reasoning signatures](/docs/glossary/#reasoning-signature), is
kept exactly as it came. `to_assistant_message()` puts the whole turn back into the conversation,
`Message.tool_results()` answers the tool calls, and `parse_json()` reads a structured answer strictly.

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

`dispatch_stream` gives you typed pieces of the answer as they arrive. When the stream ends, the
[aggregator](/docs/glossary/#aggregator) folds the pieces into exactly the response `dispatch` would have returned,
down to the reason it stopped.

`collect_stream` does the folding for you and calls your function with each piece. It always closes the stream, also
when your function fails.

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

## Embeddings, transcription, speech and images from the same provider

The provider you use for chat also gives out an embedder, a transcriber, a speech generator and an image generator,
wherever its vendor offers one. Each uses the provider's key, timeouts, retries and observer, and each request is
checked before it is sent, as a chat request is.

Image generation reaches diffusion models on your own machine too, such as FLUX in the `sd-server` of
stable-diffusion.cpp.

[Read embeddings](/docs/guide/embeddings/), [transcription](/docs/guide/transcription/),
[speech](/docs/guide/speech/) and [images](/docs/guide/images/)

| Call | What it does | Hosted vendors | On your own machine |
|---|---|---|---|
| `embedder()` | Turns texts into vectors | OpenAI, Gemini, OpenRouter, Azure OpenAI | Ollama, LM Studio, llama.cpp |
| `transcriber()` | Turns a recording into text, with word times, and speakers where the vendor has them | OpenAI, Gemini, OpenRouter | OpenAI-compatible servers |
| `speech_generator()` | Reads a text aloud, whole or as a stream | Gemini, OpenRouter | llama.cpp with Qwen3-TTS |
| `image_generator()` | Makes images from a text and changes images you have | OpenAI, Gemini, OpenRouter | Diffusion models in stable-diffusion.cpp |

## Tools the vendor runs during a call

`provider_tools` lets the model use tools that run at the vendor. It can search the web, read a page, run code in a
container, search files you gave the vendor, call remote MCP servers and find the right tool among many of your own.
The tool calls and their results come back as typed blocks in the response.

With computer use, the model sees your screenshots and asks for clicks and typing that your code carries out. Tool
results can hold images and PDFs, and a tool can require strict arguments.

[Read provider tools](/docs/guide/provider-tools/) and [computer use](/docs/guide/computer-use/)

| Tool | What it does | Vendors |
|---|---|---|
| `web_search` | Searches the web | Anthropic, OpenAI, Gemini, OpenRouter |
| `web_fetch` | Reads a page named in the conversation | Anthropic, Gemini, OpenRouter |
| `code_execution` | Runs code the model writes, in a container | Anthropic, OpenAI, Gemini |
| `file_search` | Searches files you gave the vendor | OpenAI, Gemini |
| `mcp` | Calls the tools of remote MCP servers | Anthropic, OpenAI, Gemini |
| `tool_search` | Finds your own tools when there are many and loads them | Anthropic, OpenAI |

## Checked before anything is sent

Mistakes in a request are caught on your machine before any connection opens, and come back as a typed error. These
[preflight](/docs/glossary/#preflight) checks mean a bad call costs nothing.

### Parameters and capabilities

Unknown settings, missing or repeated tool names and a token limit below the vendor's minimum are refused. A request
for something the provider does not offer, such as tools or structured output, fails with `capability_unsupported`.

[Read requests and preflight](/docs/guide/requests/)

### Credentials and secrets

Keys never show up in logs, errors or printed values, which show `<redacted:kind>` instead. A malformed key is
refused before it reaches HTTP. Each provider keeps its own copy of the key and wipes it when it is closed.

[Read secrets handling](/docs/guide/secrets/)

### Endpoints and routes

Plain `http://` is allowed only to your own machine, and an address with a user name, a query or a fragment is
refused. When more than one provider could serve a model, the call fails with `ambiguous_provider` and picks none.

[Read models and routing](/docs/guide/models-and-routing/)

## Retries, timeouts and cancellation

Timeouts, retries and cancellation work the same way for every vendor, so you do not write them yourself.

### A timeout for every wait

Connecting, waiting for an answer and waiting between parts of a stream each have their own limit, and you can change
each one. Redirects are never followed, so a key never leaves the address you gave it.

[Read retries and timeouts](/docs/guide/retries-and-timeouts/)

### Retries follow a policy you choose

By default only a `429` rate limit is retried. The library waits as long as the vendor asks, or a short pause that
grows each time. If the vendor asks for more than a minute, the call returns and tells you how long to wait.

`ResilientRetry` also retries server errors and dropped connections. Such a call may already have run at the vendor
and been billed, so you choose it yourself. A [limiter](/docs/guide/limiters/) can hold calls back while a vendor is
busy.

[Read retry policies](/docs/guide/retries-and-timeouts/#retry-policies)

### One cancellation error

Cancel with your language's own tool: `CancellationToken` in Rust, Python and Java, `AbortSignal` in TypeScript and
`context.Context` in Go. It stops a wait or a stream at once, and the call always ends as `cancelled`.

[Read cancellation](/docs/guide/cancellation/)

## Watch every attempt with one hook

Give a provider an `observer` and it hears about every HTTP attempt and every finished call: the status, the time
taken, the retries, the tokens used and the kind of error. It never sees the prompt, the answer, the address or the
key.

An observer that fails cannot break a call. The library logs nothing of its own, so the events go where you send them,
into your logs, metrics or traces.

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

Wrap a provider in `RecordingProvider` to save its answers in a [cassette](/docs/glossary/#cassette), then play them
back with `ReplayProvider` without a network. Answers are matched to the request that asked for them, so a cassette
recorded in one language plays back in all six.

A request the cassette does not hold fails at once and never reaches a vendor. Cassettes hold whole answers, not
streams.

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

## One specification and one test suite for every language

Every change in behaviour starts in the specification, gets its shared test cases, and is then built in Rust and the
other languages. That is why a call behaves the same whichever language you use.

The shared test suite, the [TCK](/docs/glossary/#tck), checks the rules on their own and runs each language's real
HTTP code against a shared test server. A language is done only when it passes every case. Live tests against the
vendors run with your own keys, and only when you ask for them.

[Read conformance suite](/docs/developer/tck/)

## What llm-client leaves out on purpose

llm-client sends your request to a vendor and brings back the answer. Everything around that belongs to your
application.
[Read design principles](/docs/design/)

### No framework layer

There are no chains, prompt templates, memory stores or retrieval pipelines. Your program stays plain code in your
own language.

### No configuration loader or proxy

The library never reads YAML, TOML or `.env` files and runs no proxy server. You load settings and keys your own way
and pass them in.

### No tool runner or hidden state

The library runs no tools for you, retries nothing you did not choose and ships no list of models. Your code runs the
tools, decides what happens when a call fails, and keeps the list of models it trusts.

## Written for developers and AI assistants

Every page starts with one sentence that says what it covers, and [`/llms.txt`](/llms.txt) collects them for AI
assistants. A topic is explained once, and each language has its own page with examples that were run.

[Browse the documentation](/docs/)

| Resource | What it gives a reader |
|---|---|
| [`/llms.txt`](/llms.txt) | Every page and what it covers, in one file |
| [Topic guides](/docs/guide/providers/) | One page per topic, with a diagram where it helps and an example that runs |
| [Names table](/docs/guide/names/) | Every name in the library, in all six languages |
| [Language pages](/docs/guide/rust/) | How to use it in Rust, TypeScript, Python, Java, Kotlin and Go |
| [Glossary](/docs/glossary/) | Every word of the library, explained once |
| [Specification guide](/docs/developer/specification/) | A map of the specification and its JSON Schemas |

## Add it to your project

`llm-client` is published on [crates.io](https://crates.io/crates/descoped-llm-client),
[npm](https://www.npmjs.com/package/@descoped/llm-client), [PyPI](https://pypi.org/project/descoped-llm-client/),
[Maven Central](https://central.sonatype.com/artifact/io.descoped.llm/llm-client) (Java 25+ and Kotlin on JVM 25+), and
the Go module proxy ([pkg.go.dev](https://pkg.go.dev/github.com/descoped/llm-client/go)). Development builds of the
Java library are at `https://maven.descoped.io/`.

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
