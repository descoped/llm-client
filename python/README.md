# descoped-llm-client

Direct, zero-framework multi-provider LLM client for Python 3.11+ (`httpx` as the sole runtime dependency).

`descoped-llm-client` owns a single boundary: **validated parameters & credentials -> vendor wire request -> typed
response or chunk stream**. It contains no prompt template engines, chains, memory stores, RAG pipelines, or
configuration-file loaders.

## Supported providers

- **`openai(...)` / `ProviderKind.OPENAI`**: OpenAI Responses API (`/v1/responses`, `min_output_tokens = 16`, live
  `GET /v1/models`) and its decision route (`/v1/decisions`) through `decider()`
- **`openai_compatible(...)` / `azure_openai(...)` / `ProviderKind.OPENAI_COMPATIBLE`**: Chat Completions (appends
  `/v1/chat/completions` and `/v1/models` to `base_url`), Azure OpenAI deployments (`api_version` + `deployment`, live
  `GET /openai/models`), and keyless local loopback endpoints (`http://localhost`, `http://127.0.0.1`, `http://[::1]`)
- **`gemini(...)` / `gemini_vertex(...)` / `ProviderKind.GEMINI`**: Google Gemini Developer API (paginated
  `GET /v1beta/models`) and Vertex AI (`gemini_vertex(project, location, access_token)` requires a caller-supplied
  bearer token; `list_models()` fails with `configuration` on Vertex)
- **`anthropic(...)` / `ProviderKind.ANTHROPIC`**: Anthropic Messages API (`/v1/messages`, `ApiKeyCredential` or
  `OauthBearerCredential`, paginated `GET /v1/models`)
- **`openrouter(...)` / `ProviderKind.OPENROUTER`**: OpenRouter Chat Completions (`/api/v1/chat/completions`, live
  `GET /api/v1/models`) and OpenRouter's decision models (`/api/v1/decisions`) through `decider()`
- **`system_one(...)` / `ProviderKind.SYSTEM_ONE`**: TypeSafe's System One decision protocol (`POST /v1/systemone`, live
  `GET /v1/models`) at `https://api.typesafe.ai`, or at any compatible server (`base_url`; keyless on loopback only). It
  supports decisions through `decider()` but not chat

> **Note (`openai_compatible`):** Pass the server origin/prefix as `base_url` (for example `http://127.0.0.1:11434` or
> `https://gateway.example.com`). The adapter appends `/v1/chat/completions`, so do not include `/v1/chat/completions`
> in `base_url`.

## Providers and call interfaces

A provider is the connection to one configured endpoint. It holds the profile, the credential and the HTTP client.
`list_models()` is a method of the provider itself; every other operation belongs to a call interface that the provider
exposes:

- `provider.chat()` returns a `Chat` with `capabilities()`, `min_output_tokens()`, `dispatch` and `dispatch_stream`.
- `provider.decider()` returns a `Decider` with `capabilities()` and `decide`.
- `embedder()`, `transcriber()`, `image_generator()` and `speech_generator()` return the embedding and media interfaces.

Each accessor returns `None` when the provider does not support the operation. Every adapter except `system_one` exposes
a `Chat`, and only `system_one`, `openrouter` and `openai` expose a `Decider`.

## Credentials and cleanup

Each provider owns a copy of the secret bytes and zeroes it on `await provider.aclose()` (or on leaving `async with`).
Every later call on the provider or its call interfaces fails with `configuration`. The factories accept the API key as
a Python `str`, which remains in caller memory; the library cannot wipe it.

## Installation

```sh
uv add descoped-llm-client
# or
pip install descoped-llm-client
```

## Quickstart

The main snippets below (quickstart, multi-turn tool replay, cassettes, multi-provider routing, decisions) are copied
verbatim from `tests/test_readme_quickstart.py`, which is type-checked (`ty`), linted (`ruff`) and executed. The
remaining fragments (local loopback, timeouts) are illustrative.

### Direct factory, unary `response.text`, `collect_stream`, structured `parse_json()`, and `list_models()`

```python
from typing import Any

from descoped_llm_client import (
    LlmRequest,
    Message,
    ResponseFormatJsonSchema,
    StreamingChunk,
    TextDeltaChunk,
    collect_stream,
    openai,
)


async def quickstart_unary_stream_and_json(
    api_key: str,
    base_url: str | None = None,
) -> tuple[str, str, dict[str, Any], list[str]]:
    request = LlmRequest(
        model="gpt-6-luna",
        messages=[
            Message.system("Be concise."),
            Message.user("Say hello in one sentence."),
        ],
        max_tokens=64,
    )

    async with openai(api_key, base_url=base_url) as provider:
        chat = provider.chat()
        if chat is None:
            raise RuntimeError("the provider has no chat")

        # Unary completion
        response = await chat.dispatch(request)

        # Streaming with collect_stream
        deltas: list[str] = []

        def on_chunk(chunk: StreamingChunk) -> None:
            if isinstance(chunk, TextDeltaChunk):
                deltas.append(chunk.text)

        stream = await chat.dispatch_stream(request)
        streamed = await collect_stream(stream, on_chunk)

        # Structured JSON output
        json_request = LlmRequest(
            model="gpt-6-luna",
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
        json_response = await chat.dispatch(json_request)
        data: dict[str, Any] = json_response.parse_json()

        # Live model listing
        models = await provider.list_models()
        return response.text, streamed.text, data, [m.id for m in models]
```

### Multi-turn tool replay

Use `response.to_assistant_message()` to preserve `ThinkingBlock` (with `signature` and `encrypted`),
`RedactedThinkingBlock`, and `ToolUseBlock` signatures verbatim across turns, paired with `Message.tool_result`,
`Message.tool_error`, or `Message.tool_results` for parallel calls:

```python
from descoped_llm_client import (
    Chat,
    LlmRequest,
    LlmResponse,
    Message,
    ToolChoiceAuto,
    ToolDefinition,
    ToolResultBlock,
)


async def multi_turn_tool_replay(chat: Chat) -> LlmResponse:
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

    messages: list[Message] = [Message.user("What is the weather in Oslo?")]
    turn_1 = await chat.dispatch(
        LlmRequest(
            model="claude-sonnet-4-6",
            messages=messages,
            max_tokens=256,
            tools=[weather_tool],
            tool_choice=ToolChoiceAuto(),
        )
    )

    if not turn_1.tool_uses:
        return turn_1

    # Preserve thinking blocks, signatures, and tool_use blocks verbatim on replay.
    messages.append(turn_1.to_assistant_message())
    if len(turn_1.tool_uses) == 1:
        call = turn_1.tool_uses[0]
        messages.append(Message.tool_result(call, '{"city":"Oslo","temp_c":2}'))
    elif turn_1.tool_uses:
        messages.append(
            Message.tool_results(
                [
                    ToolResultBlock(
                        tool_use_id=call.id,
                        output='{"city":"Oslo","temp_c":2}',
                        is_error=False,
                    )
                    for call in turn_1.tool_uses
                ]
            )
        )

    return await chat.dispatch(
        LlmRequest(
            model="claude-sonnet-4-6",
            messages=messages,
            max_tokens=256,
            tools=[weather_tool],
        )
    )
```

### Local loopback (`openai_compatible`)

```python
from descoped_llm_client import LlmRequest, Message, openai_compatible

async with openai_compatible("http://127.0.0.1:11434") as local:
    chat = local.chat()
    if chat is None:
        raise RuntimeError("the provider has no chat")
    resp = await chat.dispatch(
        LlmRequest(
            model="local-model",
            messages=[Message.user("Hi")],
            max_tokens=32,
        )
    )
    print(resp.text)
```

### Retries and limiters (`ClientOptions.retry_policy`, `ClientOptions.limiter`)

Every HTTP attempt runs through one loop. An optional `limiter` admits the attempt, and `retry_policy` decides whether
to retry a failed attempt and after what delay. Nothing is retried after `2xx` response headers arrive.

- `RateLimitRetry()` (default) retries only a `429` with `reason` `rate`; a `quota` `429` is never retried. It honours
  `retry-after-ms` / `Retry-After` and otherwise applies equal-jitter backoff. A delay hint longer than
  `max_retry_after` (60 s) ends the call immediately.
- `ResilientRetry()` also retries `transient` and `http` failures within `max_elapsed`. Each such retry consumes tokens
  from a retry budget shared by every call that uses the instance (`budget_capacity=500`, `budget_retry_cost=5`,
  `budget_success_credit=1`). Successes refill the budget, and `budget_retry_cost=0` disables it.
- `NoRetry()` never retries.
- `AimdLimiter(AimdParams(...))` limits concurrent attempts per profile and model. The limit starts at `initial_limit`
  (64 by default; a `max_limit` below 64 requires a lower `initial_limit` too). A `429` rate limit reduces it, and a
  delay hint pauses admission.

`RetryPolicy` and `Limiter` are protocols, so custom implementations require no base class. Implement
`RetryPolicy.decide` or `Limiter.acquire`. A policy may also define `on_success(info)`, invoked once per attempt that
receives `2xx` response headers.

### Observing calls (`ClientOptions.observer`)

Pass an object with synchronous `on_attempt_end(event)` and `on_call_end(event)` methods as
`ClientOptions(observer=...)`.

- `on_attempt_end` receives one `AttemptEndEvent` after every HTTP attempt: status, safe headers, duration, the delay
  before a retry, and the time queued in a `Limiter` when one is configured.
- `on_call_end` receives one `CallEndEvent` per call of any operation, including `list_models` and `decide`: outcome,
  attempts, time to first output chunk (`ttft_ms`), and error kind.

An `Exception` inside a callback is contained and never affects the call; `asyncio.CancelledError` still propagates.

### Trust anchors, client certificates and trace context

These `ClientOptions` fields configure TLS and trace context for one provider:

- `trust_anchors_pem` contains PEM CA certificates that replace the default roots and `SSL_CERT_FILE` / `SSL_CERT_DIR`.
- `client_identity=ClientIdentity(chain_pem, key_pem)` supplies the client certificate and private key for mutual TLS
  (mTLS). The key must be unencrypted. The identity may be closed as soon as the provider is constructed.
- `trace_context` accepts a synchronous function that returns a `TraceContext(traceparent, tracestate)` or `None`. It is
  invoked before each HTTP attempt in the caller's context, and supplies the W3C `traceparent` and `tracestate` headers.

### Cassette recording and deterministic replay

`RecordingProvider` and `ReplayProvider` key entries by RFC 8785 (JCS) SHA-256 request digests for deterministic offline
tests across languages:

```python
from descoped_llm_client import (
    LlmCassette,
    LlmRequest,
    LlmResponse,
    Provider,
    ProviderKind,
    RecordingProvider,
    ReplayProvider,
)


async def cassette_roundtrip(provider: Provider, request: LlmRequest) -> LlmResponse:
    recorder = RecordingProvider(provider)
    async with recorder:
        chat = recorder.chat()
        if chat is None:
            raise RuntimeError("the provider has no chat")
        live_response = await chat.dispatch(request)
    cassette = recorder.into_cassette("quickstart-demo")

    # Serialize to JSON-safe dict and replay deterministically offline
    reloaded = LlmCassette.from_dict(cassette.to_dict())
    async with ReplayProvider.from_cassette(ProviderKind.OPENAI, reloaded) as replayer:
        replay_response = await replayer.chat().dispatch(request)
    assert replay_response == live_response
    return replay_response
```

### Multi-provider routing (`ProviderProfile` + `resolve_model_route`)

For multi-provider applications, keep secret-free `ProviderProfile` objects separate from `ProviderCredential`, and
route models deterministically with `refuse_ambiguous_routes` and `resolve_model_route`:

```python
from descoped_llm_client import (
    ApiKeyCredential,
    ChatCapability,
    ModelSpec,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    create_provider,
    refuse_ambiguous_routes,
    resolve_model_route,
)


async def multi_provider_routing_example() -> tuple[str, str]:
    caps = frozenset(
        {
            ChatCapability.STREAMING,
            ChatCapability.TOOL_USE,
            ChatCapability.STRUCTURED_OUTPUTS,
        }
    )
    catalog = [
        ModelSpec(
            provider="openai",
            id="gpt-6-luna",
            context_window=200_000,
            max_output=16_384,
            capabilities=caps,
        ),
        ModelSpec(
            provider="gemini",
            id="gemini-3.5-flash-lite",
            context_window=1_048_576,
            max_output=65_536,
            capabilities=caps,
        ),
        ModelSpec(
            provider="anthropic",
            id="claude-sonnet-4-6",
            aliases=("sonnet",),
            context_window=200_000,
            max_output=16_384,
            capabilities=caps,
        ),
    ]
    profiles = [
        ProviderProfile.create(
            ProviderProfileParams(
                id="openai-main",
                kind=ProviderKind.OPENAI,
            )
        ),
        ProviderProfile.create(
            ProviderProfileParams(
                id="gemini-main",
                kind=ProviderKind.GEMINI,
            )
        ),
        ProviderProfile.create(
            ProviderProfileParams(
                id="anthropic-main",
                kind=ProviderKind.ANTHROPIC,
            )
        ),
    ]

    refuse_ambiguous_routes(catalog, profiles)
    route = resolve_model_route("sonnet", catalog, profiles)
    selected_profile = next(p for p in profiles if p.id == route.profile_id)
    with ApiKeyCredential("sk-ant-example") as cred:
        provider = create_provider(selected_profile, cred)
    async with provider:
        assert provider.kind() is ProviderKind.ANTHROPIC
    return route.profile_id, route.canonical_model
```

To detect drift between the catalog and a vendor's live model list, pass the output of `list_models()` to
`reconcile_catalog(kind, catalog, listed)`. This pure function returns `CatalogReconciliation(uncataloged, unlisted)`:
`uncataloged` holds listed model IDs missing from the catalog, and `unlisted` holds cataloged model IDs missing from the
vendor's list.

### Decisions (`system_one`, `openrouter`, `openai`)

`decide` evaluates every question of a `DecisionRequest` about one state in one call. The state is a `TextState`, a
`JsonState` (a JSON object or array) or, on `openai`, a `PartsState`. The question types are:

- `YesNoQuestion`: set the optional `true_means` and `false_means` when the boundary between yes and no is ambiguous.
- `ChoiceQuestion`: `options`, in order.
- `ScoreQuestion`: `levels`, lowest first.

`check_decision_request` validates the request before any network call. Each answer is a `YesNoAnswer`, `ChoiceAnswer`,
`ScoreAnswer` or `RefusedAnswer` with values exactly as the provider sent them; `vendor` preserves response fields
without a typed equivalent. Cassettes do not record decisions.

`openrouter` and `openai` providers also expose a `Decider`:

- `openrouter` uses OpenRouter's `/decisions` route and reports `settled_cost_usd` and `provider_receipt` in
  `upstream_route`.
- `openai` uses OpenAI's `/v1/decisions` route. Its yes/no questions do not support `true_means` and `false_means`, and
  JSON must be an object or an array of objects. A `PartsState` is an ordered list of texts, JSON values and images:
  `TextPart`, `JsonPart`, and `ImagePart`, whose `source` is a `Base64Source` or a `UrlSource`. Send a single image as
  one part.

```python
from descoped_llm_client import (
    ChoiceOption,
    ChoiceQuestion,
    DecisionRequest,
    DecisionResponse,
    ScoreQuestion,
    TextState,
    YesNoAnswer,
    YesNoQuestion,
    system_one,
)


async def decide_example(base_url: str) -> DecisionResponse:
    # Keyless on a loopback server; system_one("<key>") calls TypeSafe's hosted API.
    async with system_one(base_url=base_url) as provider:
        decider = provider.decider()
        if decider is None:
            raise RuntimeError("the provider has no decider")
        response = await decider.decide(
            DecisionRequest(
                model="laya",
                state=TextState("A customer writes: my parcel never arrived."),
                questions=[
                    ChoiceQuestion(
                        id="topic",
                        instructions="What is the message about?",
                        options=[ChoiceOption("delivery"), ChoiceOption("billing")],
                    ),
                    YesNoQuestion(id="refund", instructions="Does the customer ask for a refund?"),
                    ScoreQuestion(
                        id="urgency",
                        instructions="How urgent is the message?",
                        levels=["low", "medium", "high"],
                    ),
                ],
            )
        )
    refund = response.answer("refund")
    if isinstance(refund, YesNoAnswer):
        print(refund.probability)  # the provider's probability of yes, from 0 to 1
    return response
```

### Timeouts and structured concurrency (`asyncio.timeout` & `CancellationToken`)

`descoped-llm-client` separates Python 3.11+ structured concurrency from cooperative cancellation:

- **`asyncio.timeout` / `asyncio.wait_for` / `asyncio.TaskGroup`:** Native `asyncio.CancelledError` aborts in-flight
  HTTP I/O and propagates verbatim, so `asyncio.timeout` and `asyncio.wait_for` raise `TimeoutError` and `TaskGroup`
  cancellation works as expected.
- **`CancellationToken`:** Cooperative, thread-safe cancellation (`token.cancel()` may be called from another thread)
  wins same-poll ties and raises `LlmProviderError` with `err.kind == "cancelled"`.

```python
import asyncio
from descoped_llm_client import CancellationToken, LlmProviderError

# Structured timeout via asyncio.timeout
async with asyncio.timeout(15.0):
    response = await chat.dispatch(request)

# Explicit cooperative cancellation
token = CancellationToken()
try:
    response = await chat.dispatch(request, cancel=token)
except LlmProviderError as err:
    if err.kind == "cancelled":
        print("Cancelled cooperatively")
```

### Environment proxies and certificates

The transport is `httpx` with its default `trust_env`, so the standard environment variables apply to every `https://`
request. `HTTPS_PROXY` / `ALL_PROXY` / `NO_PROXY` control proxying, and `SSL_CERT_FILE` / `SSL_CERT_DIR` select the CA
bundle. Plain `http://` requests, which are allowed only for a loopback `base_url`, always bypass proxies, so the key
and prompt never leave the machine in clear text.

The other languages follow the same rule and use their platform defaults for `https://`: Go and Rust read the proxy
variables, Java uses its default `ProxySelector`, and Node reads them only under `NODE_USE_ENV_PROXY`.

## Live smoke test

The test suite includes a smoke harness in `tests/test_live_smoke.py`. For every chat target it runs `unary_text`,
`stream_text`, `tool_roundtrip`, `structured_output`, `prompt_cache` (Anthropic, OpenAI and Gemini) and `list_models`,
then the Anthropic, OpenAI and Gemini edge checks. The live test also runs the OpenRouter edge checks. The `system_one`
target runs only the `decisions` check.

- **Loopback self-test (skipped in CI):** `uv run pytest` runs `test_smoke_harness_loopback_selftest` against the shared
  loopback TCK server for every target (`openai`, `gemini`, `anthropic`, `openrouter`, `azure`, keyless `compat`, and
  `system_one`). It builds `tck/server`, which requires a Rust toolchain.
- **Live vendor smoke test (opt-in):** Set `LLM_CLIENT_LIVE_SMOKE=1` along with credentials for one or more targets:

```sh
LLM_CLIENT_LIVE_SMOKE=1 uv run pytest -s tests/test_live_smoke.py -k test_live_vendor_smoke
# or from the repository root:
just smoke-python
```

| Target | Required environment variables | Optional overrides |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | `SMOKE_OPENAI_MODEL` (default `gpt-6-luna`), `SMOKE_OPENAI_BASE_URL` |
| `gemini` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | `SMOKE_GEMINI_MODEL` (default `gemini-3.5-flash-lite`), `SMOKE_GEMINI_BASE_URL` |
| `anthropic` | `ANTHROPIC_API_KEY` | `SMOKE_ANTHROPIC_MODEL` (default `claude-haiku-5-5`), `SMOKE_ANTHROPIC_BASE_URL` |
| `openrouter` | `OPENROUTER_API_KEY` | `SMOKE_OPENROUTER_MODEL` (default `openai/gpt-6-luna`), `SMOKE_OPENROUTER_BASE_URL` |
| `azure` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` | `SMOKE_AZURE_API_VERSION` (default `2025-04-01-preview`), `SMOKE_AZURE_MODEL` (default deployment) |
| `compat` | `SMOKE_COMPAT_BASE_URL`, `SMOKE_COMPAT_MODEL` | `SMOKE_COMPAT_API_KEY`, `SMOKE_COMPAT_EMBEDDING_MODEL`, `SMOKE_COMPAT_TRANSCRIPTION_MODEL`, `SMOKE_COMPAT_SPEECH_MODEL` |
| `system_one` | `SMOKE_SYSTEM_ONE_BASE_URL`, `SMOKE_SYSTEM_ONE_MODEL` | `SMOKE_SYSTEM_ONE_API_KEY` |

Set `SMOKE_REQUIRE_ANY=1` (or `true`) to fail when no target environment variables are configured; `just smoke-python`
sets it.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
