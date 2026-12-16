---
title: Getting started
description: Add llm-client from source and run a first call against a vendor or local test server.
order: 1
---

# Getting started

Java `0.1.0-SNAPSHOT` artifacts are published from `main` to `https://maven.descoped.io/`. Rust, TypeScript, Python,
and Go are pre-release and not yet published to crates.io, npm, PyPI, or a Go module tag; clone the repository and
depend on the directory for your language.

```sh
git clone https://github.com/descoped/llm-client.git
```

## Add llm-client to your project

Every language builds independently with its own toolchain. Java consumers can pull `0.1.0-SNAPSHOT` directly from
`https://maven.descoped.io/` without cloning; for the other languages, run the command from your project directory
beside the `llm-client` clone.

| Language | Toolchain | Add to your project | Guide |
|---|---|---|---|
| Rust | Rust 2024 | `cargo add --path ../llm-client/rust` | [Rust](rust.md) |
| TypeScript | Node 24+, pnpm | `pnpm --dir ../llm-client/ts install --frozen-lockfile && pnpm --dir ../llm-client/ts build`, then `pnpm add file:../llm-client/ts` | [TypeScript](typescript.md) |
| Python | Python 3.11+, uv | `uv add ../llm-client/python` | [Python](python.md) |
| Java | Java 25 (`./mvnw`) | Depend on `io.descoped.llm:llm-client:0.1.0-SNAPSHOT` from `https://maven.descoped.io/` (or `./mvnw -f ../llm-client/java/pom.xml install -DskipTests`) | [Java](java.md) |
| Go | Go 1.26 | `go mod edit -require github.com/descoped/llm-client/go@v0.0.0 -replace github.com/descoped/llm-client/go=../llm-client/go` | [Go](go.md) |

The Java module (`io.descoped.llm.client`) requires `tools.jackson.core:jackson-databind` 3.x on the module or
classpath. It stores secrets in private heap byte arrays by default and wipes them on close. Optional off-heap native
storage through `io.descoped.safe:safe-buffers` is described in [Java](java.md).

## Run a first call

The example below uses the Python package. Every request sets `model`, `messages`, and `max_tokens`. The `openai`
factory reads your key, calls `/v1/responses`, and wipes its copy of the key on exit.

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
        response = await provider.dispatch(request)
        print(response.text)
        print(
            f"model={response.model_id} finish={response.finish_reason.kind} "
            f"in={response.usage.input_tokens} out={response.usage.output_tokens}"
        )


asyncio.run(main())
```

Leave `OPENAI_BASE_URL` unset to call `https://api.openai.com`. Set `OPENAI_BASE_URL` to a loopback session URL to test
against the repository's local loopback test server (`tck/server`).

This output was recorded against a local loopback test server (`tck/server`). The run set `OPENAI_API_KEY=test-key` and
pointed `OPENAI_BASE_URL` at the session URL.

```text
RFC 8785 defines canonical JSON serialization for deterministic hashing.
model=gpt-6-luna finish=end_turn in=18 out=12
```

## Call a local loopback server without a key

The `openai_compatible` factory allows omitting `api_key` only for exact loopback hosts (`localhost`, `127.0.0.1`, or
`[::1]`). Pass the server origin without `/v1`, because the adapter appends `/v1/chat/completions` automatically.

```python
async with openai_compatible("http://127.0.0.1:11434") as provider:
    request = LlmRequest(model="qwen3-coder", messages=[Message.user("Hello local.")], max_tokens=64)
    response = await provider.dispatch(request)
    print(response.text)
```

For Anthropic, Gemini, Vertex AI, OpenRouter, Azure OpenAI, and credential rules, see [Providers](providers.md).

## Next

- [How it works](../how-it-works.md) traces a call from your code through egress and back.
- [Providers](providers.md) covers all five provider kinds, profiles, and credentials.
- [Streaming](streaming.md) shows chunk streams and `collect_stream`.
- Language guides show each concept in native idioms for [Rust](rust.md), [TypeScript](typescript.md),
  [Python](python.md), [Java](java.md), and [Go](go.md).
