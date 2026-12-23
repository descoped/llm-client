# `@descoped/llm-client`

Direct, zero-framework TypeScript LLM client library for Node.js (`>= 24.0.0`) with **zero runtime dependencies**.

Implements the `spec/v0.3.md` contract across six wire adapters:

- `openai`: OpenAI Responses API (`/v1/responses`, `/v1/models`)
- `openai_compatible`: OpenAI Chat Completions. Generic and loopback endpoints use `/v1/chat/completions` and
  `/v1/models`. Azure profiles with `deployment` + `api_version` use
  `/openai/deployments/{deployment}/chat/completions?api-version={api_version}` and
  `/openai/models?api-version={api_version}`
- `openrouter`: OpenRouter Chat Completions (`https://openrouter.ai/api/v1/chat/completions`, `/models`)
- `gemini`: Google Gemini Developer API (`/v1beta/models`) & Vertex AI (`gcp_adc`)
- `anthropic`: Anthropic Messages API (`/v1/messages`, `/v1/models`, API key and OAuth Bearer)
- `system_one`: TypeSafe's System One decision protocol (`/v1/systemone`, `/v1/models`), for TypeSafe's hosted API and
  local decision servers. It supports decisions but not chat

## Install

```bash
pnpm add @descoped/llm-client
```

## Quickstart (unary)

Direct vendor factories (`openai`, `gemini`, `geminiVertex`, `anthropic`, `openrouter`, `openaiCompatible`,
`azureOpenai`, `systemOne`) validate credentials and profiles at construction. They return a `Provider` that wipes its
owned secret bytes on `close()` / `[Symbol.dispose]()`. An API key passed as a JavaScript `string` remains in caller
memory, and the library cannot wipe it.

Apart from `listModels()`, a provider sends no requests itself. It exposes one call interface per operation type: `chat`
(`dispatch`, `dispatchStream`), `embedder`, `transcriber`, `imageGenerator`, `speechGenerator` and `decider`. A property
is `undefined` when the provider does not support the operation. Every adapter except `system_one` exposes a `chat`, and
only `system_one`, `openrouter` and `openai` expose a `decider`.

The `using` declarations below require TypeScript 5.2+ and a runtime with `Symbol.dispose` (included in Node 24).
Otherwise, call `close()` explicitly.

```ts
import {
  createRequest,
  openai,
  responseText,
  systemMessage,
  userMessage,
} from "@descoped/llm-client";

using provider = openai(process.env["OPENAI_API_KEY"]!);
const chat = provider.chat;
if (chat === undefined) {
  throw new Error("the provider has no chat");
}

const response = await chat.dispatch(
  createRequest({
    model: "gpt-6-luna",
    max_tokens: 256,
    messages: [
      systemMessage("Be concise."),
      userMessage("Explain RFC 8785 in one sentence."),
    ],
  }),
);

console.log(responseText(response), response.usage);
```

> **Note on `openai_compatible` base URLs:** `openaiCompatible(baseUrl, apiKey?)` appends `/v1/chat/completions` (and
> `/v1/models`) to `baseUrl` (for example, `"http://localhost:11434"` posts to
> `http://localhost:11434/v1/chat/completions`). Pass the origin/prefix without `/v1/chat/completions`. Loopback
> `http://` endpoints (`localhost`, `127.0.0.1`, `[::1]`) may omit `apiKey`.

## Streaming with `collectStream`

```ts
import {
  anthropic,
  collectStream,
  createRequest,
  userMessage,
} from "@descoped/llm-client";

using provider = anthropic(process.env["ANTHROPIC_API_KEY"]!);
const chat = provider.chat;
if (chat === undefined) {
  throw new Error("the provider has no chat");
}

const controller = new AbortController();
const stream = await chat.dispatchStream(
  createRequest({
    model: "claude-sonnet-4-6",
    max_tokens: 512,
    messages: [userMessage("Write a haiku about deterministic tests.")],
  }),
  controller.signal,
);

const finalResponse = await collectStream(stream, (chunk) => {
  if (chunk.kind === "text_delta") {
    process.stdout.write(chunk.text);
  }
});

console.log("\nFinish:", finalResponse.finish_reason, "Usage:", finalResponse.usage);
```

## Multi-turn tool replay

`toAssistantMessage(response)` preserves `thinking` signatures, encrypted reasoning payloads, `redacted_thinking`, and
`tool_use.signature` verbatim across turns. Use `toolResultMessage` / `toolErrorMessage` for single tool calls or
`toolResultsMessage` + `toolResultBlock` to bundle parallel tool results in one `user` turn.

```ts
import {
  createRequest,
  openai,
  responseText,
  responseToolUses,
  toAssistantMessage,
  toolResultBlock,
  toolResultsMessage,
  userMessage,
  type ToolDefinition,
} from "@descoped/llm-client";

using provider = openai(process.env["OPENAI_API_KEY"]!);
const chat = provider.chat;
if (chat === undefined) {
  throw new Error("the provider has no chat");
}

const getWeather: ToolDefinition = {
  name: "get_weather",
  description: "Fetch current weather for a city",
  input_schema: {
    type: "object",
    additionalProperties: false,
    required: ["city"],
    properties: {
      city: { type: "string" },
    },
  },
};

const prompt = userMessage("What is the weather in Oslo?");
const firstTurn = await chat.dispatch(
  createRequest({
    model: "gpt-6-luna",
    max_tokens: 256,
    messages: [prompt],
    tools: [getWeather],
    tool_choice: { kind: "auto" },
  }),
);

const toolCalls = responseToolUses(firstTurn);
if (toolCalls.length > 0) {
  const results = toolCalls.map((call) =>
    toolResultBlock(call, JSON.stringify({ temp_c: 4, condition: "clear" })),
  );
  const followUp = await chat.dispatch(
    createRequest({
      model: "gpt-6-luna",
      max_tokens: 256,
      messages: [prompt, toAssistantMessage(firstTurn), toolResultsMessage(results)],
      tools: [getWeather],
    }),
  );
  console.log(responseText(followUp));
}
```

## Structured outputs

The schema is serialized unchanged. A provider that does not support it returns HTTP `400`, which maps to a `status`
error. To check a schema against the cross-provider dialect before sending it, call `validateDialect(schema)`.
`responseParseJson` parses the text of the final answer strictly as JSON, without stripping markdown fences.

```ts
import {
  createRequest,
  gemini,
  responseParseJson,
  userMessage,
} from "@descoped/llm-client";

using provider = gemini(process.env["GEMINI_API_KEY"]!);
const chat = provider.chat;
if (chat === undefined) {
  throw new Error("the provider has no chat");
}

const response = await chat.dispatch(
  createRequest({
    model: "gemini-3.5-flash-lite",
    max_tokens: 256,
    messages: [userMessage("Return the capital and ISO code of Norway.")],
    response_format: {
      kind: "json_schema",
      name: "country_info",
      schema: {
        type: "object",
        additionalProperties: false,
        required: ["capital", "iso2"],
        properties: {
          capital: { type: "string" },
          iso2: { type: "string" },
        },
      },
    },
  }),
);

const parsed = responseParseJson(response);
console.log(parsed);
```

## Decisions

A `Decider` evaluates typed questions about one state in one call and returns the probabilities reported by the model.
The state is text, or a JSON object or array. The question kinds are:

- `yes_no`: the probability of yes, with optional `true_means` and `false_means`
- `choice`: 2 to 255 options, in order
- `score`: 2 to 10 levels, lowest first

An invalid request is rejected with `configuration` before any network call. Three provider kinds expose a `decider`:

- `system_one`: `systemOne(apiKey)` calls TypeSafe at `https://api.typesafe.ai`. With a `base_url` it calls any server
  that implements the protocol, and a loopback address requires no key.
- `openrouter`: uses OpenRouter's `/decisions` route and reports `settled_cost_usd` and `provider_receipt` in
  `upstream_route`.
- `openai`: uses OpenAI's `/v1/decisions` route. Its `yes_no` questions do not support `true_means` and `false_means`,
  and a JSON array may contain only objects. The state can also be `{ kind: "parts", parts }`, an ordered list of texts,
  JSON values and images (`StatePart`). Send a single image as one part.

```ts
import { decisionAnswer, systemOne } from "@descoped/llm-client";

// A local Ollama server with a decision model.
using provider = systemOne(undefined, { base_url: "http://localhost:11434" });
const decider = provider.decider;
if (decider === undefined) {
  throw new Error("the provider has no decider");
}

const response = await decider.decide({
  model: "hf.co/ggml-org/Laya-GGUF:latest",
  state: {
    kind: "text",
    text: "A customer writes: my parcel never arrived and I want my money back.",
  },
  questions: [
    { kind: "yes_no", id: "refund", instructions: "Does the customer ask for a refund?" },
    {
      kind: "choice",
      id: "topic",
      instructions: "What is the message about?",
      options: [
        { name: "delivery", description: "Shipping and delivery" },
        { name: "billing" },
        { name: "other" },
      ],
    },
    {
      kind: "score",
      id: "urgency",
      instructions: "How urgent is the message?",
      levels: ["low", "medium", "high"],
    },
  ],
});

const topic = decisionAnswer(response, "topic");
if (topic?.kind === "choice") {
  console.log(topic.choice, topic.probabilities);
}
```

The response contains one answer per question, in request order, with values exactly as the provider sent them.
`probability`, `choice`, `score`, `probabilities` and `confidence` are absent when the provider omits them. A declined
question is `{ kind: "refused" }`. Response fields without a typed equivalent are preserved under `vendor`.

`decide` fails with `parse` when a question has no answer, when an answer matches no question, or when probabilities do
not sum to 1 within 0.02. Cassettes do not record decisions, and a `ReplayProvider` has no `decider`.

## Retries and limits

Every operation, and each `listModels` page, runs through one attempt loop with two pluggable hooks in `ClientOptions`:
`retryPolicy` and `limiter`.

- `retryPolicy` decides whether to retry a failed attempt. Nothing is retried after `2xx` response headers arrive.
  - `RateLimitRetry` (default) retries only a `429` whose `rate_limited.reason` is `"rate"`. It waits for the vendor's
    `retry-after-ms` or `Retry-After` delay, or else applies equal-jitter backoff. A delay hint longer than
    `maxRetryAfterMs` (60 s) ends the call immediately.
  - `ResilientRetry` also retries `transient` (`5xx`, overload) and `http` failures within `maxElapsedMs`. Each such
    retry consumes tokens from a retry budget shared by every call that uses the instance: `budgetCapacity` 500 tokens,
    `budgetRetryCost` 5 per retry, `budgetSuccessCredit` 1 credited per `2xx` response. During a vendor outage the
    budget runs out and calls fail immediately instead of multiplying the load.
  - `NoRetry` never retries.
- `limiter` admits each attempt (absent by default). `AimdLimiter` maintains an additive-increase,
  multiplicative-decrease concurrency limit per profile and model, and pauses a key for the delay hint of a `429`. It
  rejects an attempt that would wait past `maxQueueWaitMs` as `rate_limited` with `reason: "limiter"`. Pass one instance
  to several providers to share its limits.

An exhausted quota or spend limit is `rate_limited` with `reason: "quota"` and is never retried. It applies to a `402`,
and to a `429` whose body reports the exhausted limit. The exception is OpenRouter's `402` for its in-flight budget,
which has `reason: "rate"`.

```ts
import { AimdLimiter, anthropic, ResilientRetry } from "@descoped/llm-client";

const limiter = new AimdLimiter({ initialLimit: 8, maxQueueWaitMs: 30_000 });

using provider = anthropic(process.env["ANTHROPIC_API_KEY"]!, {
  retryPolicy: new ResilientRetry({ maxRetries: 3, maxElapsedMs: 60_000 }),
  limiter,
});
```

A custom retry policy implements a synchronous `decide(context)` that returns `{ kind: "stop" }` or
`{ kind: "retry", delay_ms, source }`. Its optional `onSuccess(info)` is invoked once per attempt that receives `2xx`
response headers. A custom limiter implements `acquire(info, signal)`, which resolves to a permit. The permit's
`release(outcome)` is called exactly once per admitted attempt.

## TLS and trace context

These `ClientOptions` fields configure TLS and trace context for one provider:

- `trustAnchorsPem` contains PEM CA certificates that replace the default trust store, for servers with a certificate
  from a private certificate authority (CA).
- `clientIdentity: ClientIdentity.fromPem(certificateChainPem, privateKeyPem)` supplies the client certificate and
  private key for mutual TLS (mTLS). Close the identity once the provider is constructed.
- `traceContext: () => ({ traceparent, tracestate })` supplies the [W3C Trace
  Context](https://www.w3.org/TR/trace-context/) headers of each HTTP attempt. It runs in the async context of the call,
  must not block, and may return `undefined` to send no headers.

## Observing calls

Pass `observer: { onAttemptEnd(event) {}, onCallEnd(event) {} }` in `ClientOptions`.

- `onAttemptEnd` receives one `AttemptEndEvent` after every HTTP attempt: status, safe headers, duration, the delay
  before a retry, and the time queued in a `Limiter` when one is configured.
- `onCallEnd` receives one `CallEndEvent` per call of any operation, including `listModels` and `decide`: outcome,
  attempts, time to first output chunk (`ttft_ms`), and error kind.

A throw or a rejected promise inside a callback is swallowed and never affects the call.

## Cassette recording & deterministic replay

`RecordingProvider` wraps a provider and exposes the same call interfaces; its `chat` records each successful unary
`dispatch`. The `chat` of a `ReplayProvider` serves the recorded responses without network access.

```ts
import {
  createRequest,
  openai,
  RecordingProvider,
  ReplayProvider,
  responseText,
  userMessage,
} from "@descoped/llm-client";

using live = openai(process.env["OPENAI_API_KEY"]!);
using recorder = new RecordingProvider(live);

const request = createRequest({
  model: "gpt-6-luna",
  max_tokens: 128,
  messages: [userMessage("Say hello.")],
});

const recordingChat = recorder.chat;
if (recordingChat === undefined) {
  throw new Error("the recorded provider has no chat");
}
const liveResponse = await recordingChat.dispatch(request);
const cassette = recorder.toCassette("hello-turn-1");

// Replay offline in tests using RFC 8785 JCS + SHA-256 request digests:
using replayer = ReplayProvider.fromCassette("openai", cassette);
const replayedResponse = await replayer.chat.dispatch(request);
console.log(responseText(liveResponse) === responseText(replayedResponse));
```

## Multi-provider routing & `listModels()`

For config-driven applications with multiple profiles, keep profiles secret-free (`ProviderProfile`) and store
credentials separately (`ProviderCredential`). Validate the routes with `refuseAmbiguousRoutes`, resolve a model name
with `resolveModelRoute`, and construct providers with `createProvider`.

```ts
import {
  createProvider,
  parseModelSpec,
  ProviderCredential,
  ProviderProfile,
  refuseAmbiguousRoutes,
  resolveModelRoute,
} from "@descoped/llm-client";

const profiles = [
  ProviderProfile.create({
    id: "openai-main",
    kind: "openai",
    serves: ["gpt-6-luna"],
  }),
  ProviderProfile.create({
    id: "gemini-main",
    kind: "gemini",
    serves: ["gemini-3.5-flash-lite"],
  }),
  ProviderProfile.create({
    id: "anthropic-main",
    kind: "anthropic",
    serves: ["claude-sonnet-4-6"],
  }),
];

const catalog = [
  parseModelSpec({
    provider: "openai",
    id: "gpt-6-luna",
    aliases: ["luna"],
    context_window: 200_000,
    max_output: 16_384,
    capabilities: ["streaming", "tool_use", "structured_outputs"],
  }),
  parseModelSpec({
    provider: "gemini",
    id: "gemini-3.5-flash-lite",
    aliases: ["flash-lite"],
    context_window: 1_048_576,
    max_output: 65_536,
    capabilities: ["streaming", "tool_use", "structured_outputs"],
  }),
  parseModelSpec({
    provider: "anthropic",
    id: "claude-sonnet-4-6",
    aliases: ["sonnet"],
    context_window: 200_000,
    max_output: 16_384,
    capabilities: ["streaming", "tool_use", "structured_outputs"],
  }),
];

refuseAmbiguousRoutes(catalog, profiles);
const route = resolveModelRoute("sonnet", catalog, profiles);
const selected = profiles.find((p) => p.id === route.profile_id)!;

using credential = ProviderCredential.apiKey(process.env["ANTHROPIC_API_KEY"]!);
using provider = createProvider(selected, credential);
const models = await provider.listModels();
console.log(route.canonical_model, models.map((m) => m.id));
```

To detect drift between the catalog and a vendor's live model list, pass the output of `listModels()` to
`reconcileCatalog(kind, catalog, listed)`. This pure function returns `{ uncataloged, unlisted }`: `uncataloged` holds
listed model IDs missing from the catalog, and `unlisted` holds cataloged model IDs missing from the vendor's list.

## Live smoke test

The test suite includes a deterministic loopback self-test (`tests/live-smoke.test.ts`) against `tck/server`. It runs
with every local `pnpm test` and is skipped in CI. For every chat target it runs `unary_text`, `stream_text`,
`tool_roundtrip`, `structured_output`, `prompt_cache` (Anthropic, OpenAI and Gemini) and `list_models`, then the
Anthropic, OpenAI and Gemini edge checks. The `system_one` target runs only the `decisions` check.

To run the same checks, and the OpenRouter edge checks, against live vendor endpoints, set `LLM_CLIENT_LIVE_SMOKE=1`
together with credentials for one or more providers:

```bash
LLM_CLIENT_LIVE_SMOKE=1 OPENAI_API_KEY=... \
  pnpm --dir ts exec vitest run tests/live-smoke.test.ts -t "live vendor smoke"
```

Supported environment variables:

| Target | Required | Optional (defaults) |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | `SMOKE_OPENAI_MODEL` (`gpt-6-luna`), `SMOKE_OPENAI_BASE_URL` |
| `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `SMOKE_GEMINI_MODEL` (`gemini-3.5-flash-lite`), `SMOKE_GEMINI_BASE_URL` |
| `anthropic` | `ANTHROPIC_API_KEY` | `SMOKE_ANTHROPIC_MODEL` (`claude-haiku-5-5`), `SMOKE_ANTHROPIC_BASE_URL` |
| `openrouter` | `OPENROUTER_API_KEY` | `SMOKE_OPENROUTER_MODEL` (`openai/gpt-6-luna`), `SMOKE_OPENROUTER_BASE_URL` |
| `azure` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` | `SMOKE_AZURE_API_VERSION` (`2025-04-01-preview`), `SMOKE_AZURE_MODEL` (deployment) |
| `compat` | `SMOKE_COMPAT_BASE_URL`, `SMOKE_COMPAT_MODEL` | `SMOKE_COMPAT_API_KEY`, `SMOKE_COMPAT_EMBEDDING_MODEL`, `SMOKE_COMPAT_TRANSCRIPTION_MODEL`, `SMOKE_COMPAT_SPEECH_MODEL` |
| `system_one` | `SMOKE_SYSTEM_ONE_BASE_URL`, `SMOKE_SYSTEM_ONE_MODEL` | `SMOKE_SYSTEM_ONE_API_KEY` |

Set `SMOKE_REQUIRE_ANY=1` (or `true`) to fail instead of exiting cleanly when no vendor environment variables are
configured; `just smoke-ts` sets it.

## Development

```bash
pnpm --dir ts install --frozen-lockfile
pnpm --dir ts run typecheck
pnpm --dir ts run build
# The tests build tck/server with cargo and run tck/verify_parity.py with python3,
# so a Rust toolchain and Python 3 must be installed.
pnpm --dir ts test
```
