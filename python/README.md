# descoped-llm-client

Direct, zero-framework multi-provider LLM client for Python 3.11+ (`httpx` as the sole runtime dependency).

`descoped-llm-client` owns a single boundary: **validated parameters & credentials -> vendor wire request -> typed response or chunk stream**. There are no prompt template engines, chains, agent loops, memory stores, RAG pipelines, or configuration-file loaders.

## Supported providers

- **`ProviderKind.OPENAI`** — OpenAI Responses API (`/v1/responses`, `min_output_tokens = 16`)
- **`ProviderKind.OPENAI_COMPATIBLE`** — Chat Completions (automatically appends `/v1/chat/completions` to `base_url`), Azure OpenAI deployments (`api_version` + `deployment`), and authless local loopback endpoints (`http://localhost`, `http://127.0.0.1`, `http://[::1]`)
- **`ProviderKind.GEMINI`** — Google Gemini Generative Language API and Vertex AI (`GcpAdcCredential`)
- **`ProviderKind.ANTHROPIC`** — Anthropic Messages API (`/v1/messages`, `ApiKeyCredential` or `OauthBearerCredential`)
- **`ProviderKind.OPENROUTER`** — OpenRouter Chat Completions dialect (`/api/v1/chat/completions`)

> **Note (`openai_compatible`):** Pass the server origin/prefix as `base_url` (for example `http://127.0.0.1:11434` or `https://gateway.example.com`). The adapter automatically appends `/v1/chat/completions`, so do not include `/v1/chat/completions` in `base_url`.

## Installation

```sh
uv add descoped-llm-client
# or
pip install descoped-llm-client
```

## Quickstart

### Unary completion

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
    TextBlock,
    create_provider,
)


async def main() -> None:
    profile = ProviderProfile.create(
        ProviderProfileParams(
            id="openai-main",
            kind=ProviderKind.OPENAI,
            credential_ref="openai-key",
        )
    )
    credential = ApiKeyCredential(os.environ["OPENAI_API_KEY"])

    request = LlmRequest(
        model="gpt-4.1-mini",
        messages=[
            Message.system("Be concise."),
            Message.user("Say hello in one sentence."),
        ],
        max_tokens=64,
    )

    with credential:
        async with create_provider(profile, credential) as provider:
            response = await provider.dispatch(request)
            for block in response.content:
                if isinstance(block, TextBlock):
                    print(block.text)


asyncio.run(main())
```

### Streaming with `StreamAggregator`

`dispatch_stream` returns a `ChunkStream` async context manager / async iterator that owns the underlying HTTP response and closes it cleanly even on early exit or uniterated `aclose()`.

```python
from descoped_llm_client import StreamAggregator, TextDeltaChunk

agg = StreamAggregator()
async with await provider.dispatch_stream(request) as stream:
    async for chunk in stream:
        agg.push(chunk)
        if isinstance(chunk, TextDeltaChunk):
            print(chunk.text, end="", flush=True)

response = agg.finalize()
```

### Tool calling

```python
from descoped_llm_client import (
    LlmRequest,
    Message,
    ToolChoiceAuto,
    ToolDefinition,
    ToolUseBlock,
)

weather_tool = ToolDefinition(
    name="get_weather",
    description="Look up the current weather for a city.",
    input_schema={
        "type": "object",
        "additionalProperties": False,
        "required": ["city"],
        "properties": {"city": {"type": "string"}},
    },
)

request = LlmRequest(
    model="gpt-4.1-mini",
    messages=[Message.user("What is the weather in Oslo?")],
    max_tokens=128,
    tools=[weather_tool],
    tool_choice=ToolChoiceAuto(),
)

response = await provider.dispatch(request)
for block in response.content:
    if isinstance(block, ToolUseBlock):
        print(block.id, block.name, block.input)
```

### Structured outputs

```python
from descoped_llm_client import LlmRequest, Message, ResponseFormatJsonSchema

request = LlmRequest(
    model="gpt-4.1-mini",
    messages=[Message.user("Extract the city and country from: Oslo, Norway.")],
    max_tokens=128,
    response_format=ResponseFormatJsonSchema(
        name="location",
        schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["city", "country"],
            "properties": {
                "city": {"type": "string"},
                "country": {"type": "string"},
            },
        },
    ),
)
```

### Timeouts and structured concurrency (`asyncio.timeout` & `CancellationToken`)

`descoped-llm-client` separates Python 3.11+ structured concurrency from cooperative cancellation:

- **`asyncio.timeout` / `asyncio.wait_for` / `asyncio.TaskGroup`:** Native `asyncio.CancelledError` aborts in-flight HTTP I/O cleanly and propagates verbatim, so `asyncio.timeout` and `asyncio.wait_for` raise `TimeoutError` and `TaskGroup` cancellation works as expected.
- **`CancellationToken`:** Cooperative, thread-safe cancellation (`token.cancel()` may be called from another thread) wins same-poll ties and raises `LlmProviderError` with `err.kind == "cancelled"`.

```python
import asyncio
from descoped_llm_client import CancellationToken, LlmProviderError

# Structured timeout via asyncio.timeout
async with asyncio.timeout(15.0):
    response = await provider.dispatch(request)

# Explicit cooperative cancellation
token = CancellationToken()
try:
    response = await provider.dispatch(request, cancel=token)
except LlmProviderError as err:
    if err.kind == "cancelled":
        print("Cancelled cooperatively")
```

### Cassette recording and deterministic replay

`RecordingProvider` and `ReplayProvider` key entries by RFC 8785 (JCS) SHA-256 request digests for deterministic offline tests across languages:

```python
from descoped_llm_client import (
    LlmCassette,
    ProviderKind,
    RecordingProvider,
    ReplayProvider,
)

# Record live responses
recorder = RecordingProvider(provider)
async with recorder:
    await recorder.dispatch(request)
cassette = recorder.into_cassette("my-scenario")

# Serialize to JSON-safe dict and replay deterministically offline
reloaded = LlmCassette.from_dict(cassette.to_dict())
replayer = ReplayProvider.from_cassette(ProviderKind.OPENAI, reloaded)
response = await replayer.dispatch(request)
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
