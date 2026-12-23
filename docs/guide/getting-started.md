---
title: Getting started
description: Install llm-client and dispatch a first request against a hosted vendor or local server.
order: 1
---

# Getting started

`llm-client` is published for six languages (Kotlin uses the Java 25 artifact directly) on
[crates.io](https://crates.io/crates/descoped-llm-client), [npm](https://www.npmjs.com/package/@descoped/llm-client),
[PyPI](https://pypi.org/project/descoped-llm-client/), and
[Maven Central](https://central.sonatype.com/artifact/io.descoped.llm/llm-client), plus the Go module proxy
([pkg.go.dev](https://pkg.go.dev/github.com/descoped/llm-client/go)).

## Installation

| Language | Package | Toolchain | Install command | Guide |
|---|---|---|---|---|
| Rust | [`descoped-llm-client`](https://crates.io/crates/descoped-llm-client) | Rust 2024 | `cargo add descoped-llm-client` | [Rust](rust.md) |
| TypeScript | [`@descoped/llm-client`](https://www.npmjs.com/package/@descoped/llm-client) | Node 24+, pnpm | `pnpm add @descoped/llm-client` | [TypeScript](typescript.md) |
| Python | [`descoped-llm-client`](https://pypi.org/project/descoped-llm-client/) | Python 3.11+, uv | `uv add descoped-llm-client` (or `pip install descoped-llm-client`) | [Python](python.md) |
| Java / Kotlin | [`io.descoped.llm:llm-client`](https://central.sonatype.com/artifact/io.descoped.llm/llm-client) | Java 25+ / Kotlin JVM 25+ | Add `io.descoped.llm:llm-client` from Maven Central | [Java and Kotlin](java.md) |
| Go | [`github.com/descoped/llm-client/go`](https://pkg.go.dev/github.com/descoped/llm-client/go) | Go 1.26 | `go get github.com/descoped/llm-client/go@latest` | [Go](go.md) |

The Java module (`io.descoped.llm.client`) requires `tools.jackson.core:jackson-databind` 3.x on the module path or
classpath. Secrets default to private heap byte arrays wiped on close. Optional off-heap native storage via
`io.descoped.safe:safe-buffers` is documented in [Java and Kotlin](java.md).

## First request

The example below uses the Python package. Every request explicitly specifies `model`, `messages`, and `max_tokens`. The
`openai` factory builds a provider from the API key, and `dispatch` sends `POST /v1/responses`. Leaving the `async with`
block closes the provider and wipes its copy of the key.

```python
import asyncio
import os

from descoped_llm_client import LlmRequest, Message, openai


async def main() -> None:
    api_key = os.environ["OPENAI_API_KEY"]
    base_url = os.environ.get("OPENAI_BASE_URL")
    request = LlmRequest(
        model="gpt-6-luna",
        messages=[
            Message.system("Be concise."),
            Message.user("Explain RFC 8785 in one sentence."),
        ],
        max_tokens=128,
    )
    async with openai(api_key, base_url=base_url) as provider:
        chat = provider.chat()
        assert chat is not None
        response = await chat.dispatch(request)
        print(response.text)
        print(f"model={response.model_id} finish={response.finish_reason.kind}")
        if response.usage is not None:
            print(f"in={response.usage.input_tokens} out={response.usage.output_tokens}")


asyncio.run(main())
```

Leave `OPENAI_BASE_URL` unset to target `https://api.openai.com`. Set it to a session URL of the repository's loopback
test server (`tck/server`) to run the example without a vendor key.

Observed output from `tck/server` with `OPENAI_API_KEY=test-key` and `OPENAI_BASE_URL` set to the session URL:

```text
RFC 8785 defines canonical JSON serialization for deterministic hashing.
model=gpt-6-luna finish=end_turn
in=18 out=12
```

## Keyless local loopback requests

The `openai_compatible` factory accepts a missing `api_key` only on exact loopback hosts (`localhost`, `127.0.0.1`, or
`[::1]`). Pass the server origin without `/v1`; the adapter appends `/v1/chat/completions` automatically.

```python
async with openai_compatible("http://127.0.0.1:11434") as provider:
    request = LlmRequest(model="qwen3-coder", messages=[Message.user("Hello local.")], max_tokens=64)
    chat = provider.chat()
    assert chat is not None
    response = await chat.dispatch(request)
    print(response.text)
```

For Anthropic, Gemini, Vertex AI, OpenRouter, Azure OpenAI, and credential rules, see
[Providers and endpoints](providers.md).

## Next

- [How it works](../how-it-works.md) traces request lifecycle, egress, and response flow.
- [Providers and endpoints](providers.md) covers provider kinds, profiles, and endpoint validation.
- [Streaming](streaming.md) covers chunk streams and `collect_stream`.
- [Models and routing](models-and-routing.md#switch-models-during-a-conversation) covers switching models during a
  conversation.
- Language guides cover native idioms for [Rust](rust.md), [TypeScript](typescript.md), [Python](python.md),
  [Java and Kotlin](java.md), and [Go](go.md).
