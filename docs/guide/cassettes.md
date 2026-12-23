---
title: Cassettes
description: Record unary exchanges with RecordingProvider and replay them deterministically across all six languages.
order: 22
section: Testing and observability
---

# Cassettes

A [cassette](../glossary.md#cassette) (`LlmCassette`) stores recorded unary `LlmResponse` values keyed by a
cross-language SHA-256 digest of each `LlmRequest`. `RecordingProvider` captures the chat exchanges of any `Provider`,
and `ReplayProvider` serves them offline without network access. Because every implementation hashes the same canonical
JSON representation, a cassette recorded in one language replays in every other language.

```python
import asyncio
import json
import os

from descoped_llm_client import (
    LlmCassette,
    LlmProviderError,
    LlmRequest,
    Message,
    ProviderKind,
    RecordingProvider,
    ReplayProvider,
    Sampling,
    openai_compatible,
)


async def main() -> None:
    request = LlmRequest(
        model="qwen3-coder",
        messages=[Message.user("Hello local")],
        max_tokens=64,
        sampling=Sampling(temperature=0.2),
    )

    async with RecordingProvider(openai_compatible(os.environ["LLM_BASE_URL"])) as recorder:
        chat = recorder.chat()
        assert chat is not None
        recorded = await chat.dispatch(request)
        cassette = recorder.into_cassette("local-greeting")

    payload = json.dumps(cassette.to_dict(), indent=2)
    loaded = LlmCassette.from_dict(json.loads(payload))

    async with ReplayProvider.from_cassette(ProviderKind.OPENAI_COMPATIBLE, loaded) as replay:
        replayed = await replay.chat().dispatch(request)
        print(f"digest={loaded.entries[0].request_digest}")
        print(f"recorded={recorded.text!r} replayed={replayed.text!r} equal={replayed == recorded}")

        try:
            await replay.chat().dispatch(request)
        except LlmProviderError as err:
            print(f"miss_kind={err.kind} error={err}")


asyncio.run(main())
```

Running this script against the local loopback test server (`tck/server`, scenario
`wire/openai-chat/loopback-authless-unary`) with `LLM_BASE_URL` pointing at the session URL produces this output.

```text
digest=4b03dbf35f1960b41b083ac718a4f37c94ef4bd7ce18443e1bad2b9faeebe60e
recorded='Hi from local!' replayed='Hi from local!' equal=True
miss_kind=internal error=internal invariant error: cassette miss for request digest 4b03dbf35f1960b41b083ac718a4f37c94ef4bd7ce18443e1bad2b9faeebe60e
```

## Recording and replaying

`RecordingProvider` wraps any `Provider`, forwards all metadata and close calls to it, and exposes the same call
interfaces. It records only the `Chat`. Each successful unary `dispatch` appends a `CassetteEntry` containing the
computed digest and a copy of the `LlmResponse`. Failed or cancelled `dispatch` calls are not recorded.

A request with a non-finite number or ill-formed Unicode text has no canonical JSON form and therefore no digest. Every
built-in provider rejects such a request. If a custom `Chat` returns a response for one, `RecordingProvider` fails with
`internal` after the call.

Calling `into_cassette(scenario)` (or `toCassette` in TypeScript and Java) snapshots the scenario label, the inner
chat's `capabilities()`, and all recorded entries into an `LlmCassette`. Each cassette serializes to a JSON object
with three fields (`scenario`, `capabilities`, and `entries`). Deserialization is strict: unknown fields, invalid
capabilities, or invalid `LlmResponse` values (such as unknown finish reasons or negative token counts) reject the
entire cassette. See [Names across languages](names.md#cassettes) for exact method names in all six languages.

`ReplayProvider` loads an `LlmCassette` with a caller-supplied `ProviderKind` and indexes entries into a FIFO queue per
digest. It exposes a `Chat` and no other call interface. Calling `dispatch` with the same request multiple times returns
each recorded response in capture order. When a digest is absent or its queue is exhausted, `ReplayProvider` fails
closed with `internal`.

`ReplayProvider` reports `name` as `"cassette-replay"` and `auth_mode` as `unspecified`; its chat reports
`min_output_tokens` as `1` and `capabilities` from the cassette. Every method checks cancellation first and returns
`cancelled` if triggered. Calling any method after `close` or `aclose` fails with `configuration` in TypeScript, Python,
Java, and Go (Rust uses `Drop`; see [Errors](errors.md)).

## Cross-language request digest

The [request digest](../glossary.md#request-digest) (`request_digest`) computes the 64-character lowercase hex SHA-256
hash of `LlmRequest` serialized via `jcs_canonicalize` (RFC 8785). Canonicalization sorts object keys by UTF-16 code
units, omits insignificant whitespace, and formats IEEE 754 numbers with ECMAScript `Number::toString`. Negative zero
normalizes to `0`, whole numbers drop `.0`, and non-finite numbers fail with `internal`.

Every field of `LlmRequest` participates in the digest, except the `authorization` of an MCP server, which is never
serialized.

- **Always included.** `model`, `messages`, `max_tokens`, `tools`, `response_format`, and `sampling`.
- **Included only when set.** `tool_choice`, `reasoning`, `prompt_caching` (when true), `provider_tools` (when not
  empty), `computer_use`, `provider_options` (when not empty), `strict` and `defer_loading` on `ToolDefinition`,
  `sampling` fields (`temperature`, `top_p`, `top_k`), and optional content block fields (`citations` and `phase` on
  `text`, `signature` on `text`, `tool_use` and `thinking`, `toolset` and `namespace` on `tool_use`, `media` and `data`
  on `tool_result`, `encrypted` and `provider` on `thinking`, `filename` on `document`).

Profile IDs, base URLs, credentials, `ClientOptions`, and `ProviderKind` are outside `LlmRequest` and do not affect the
digest.

## Limits

Cassettes record unary `dispatch` exchanges only.

| Method | `RecordingProvider` | `ReplayProvider` |
| --- | --- | --- |
| `dispatch` | Forwards to inner provider and records successful responses | Pops next response for request digest, or fails `internal` |
| `dispatch_stream` | Forwards to inner provider without recording | Fails `capability_unsupported` (`streaming`) |
| `embedder`, `transcriber`, `image_generator`, `speech_generator`, `decider` | Delegates to inner provider without recording | Absent |
| `list_models` | Forwards to inner provider without recording | Fails `configuration` |

`ReplayProvider` rejects `dispatch_stream` with `capability_unsupported` even when the cassette's `capabilities` list
includes `streaming`. For streaming contracts and `StreamAggregator`, see [Streaming](streaming.md).
