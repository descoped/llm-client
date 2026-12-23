# `@descoped/llm-client`

Direct, zero-framework TypeScript LLM client library for Node.js (`>= 24.0.0`) with **zero runtime dependencies**.

Implements the `spec/v0.3.md` contract across six wire adapters:

- `openai` — OpenAI Responses API (`/v1/responses`, `/v1/models`)
- `openai_compatible` — OpenAI Chat Completions (generic/loopback uses `/v1/chat/completions` and `/v1/models`; Azure profiles with `deployment` + `api_version` use `/openai/deployments/{deployment}/chat/completions?api-version={api_version}` and `/openai/models?api-version={api_version}`)
- `openrouter` — OpenRouter Chat Completions (`https://openrouter.ai/api/v1/chat/completions`, `/models`)
- `gemini` — Google Gemini Developer API (`/v1beta/models`) & Vertex AI (`gcp_adc`)
- `anthropic` — Anthropic Messages API (`/v1/messages`, `/v1/models`, API key and OAuth Bearer)
- `system_one` — TypeSafe's System One decision protocol (`/v1/systemone`, `/v1/models`), as TypeSafe and local decision servers speak it: decisions, no chat

## Install

```bash
pnpm add @descoped/llm-client
```

## Quickstart (Unary)

Direct vendor factories (`openai`, `gemini`, `geminiVertex`, `anthropic`, `openrouter`, `openaiCompatible`, `azureOpenai`, `systemOne`) validate credentials and profiles eagerly and return a `Provider` that wipes its owned secret bytes on `close()` / `[Symbol.dispose]()`. A provider makes no call of its own apart from `listModels()`: each kind of call goes through an interface it gives out, `chat` for conversations (`dispatch`, `dispatchStream`), and `embedder`, `transcriber`, `imageGenerator`, `speechGenerator` and `decider` where the provider has them. A property left out means the provider does not offer that kind of call; every adapter but `system_one` has a `chat`, and only `system_one`, `openrouter` and `openai` have a `decider`. A key you pass as a JavaScript `string` is your copy, and the library cannot wipe it. The `using` declarations below need TypeScript 5.2+ and a runtime with `Symbol.dispose` (Node 24 has it); call `close()` yourself otherwise.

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

> **Note on `openai_compatible` base URLs:** `openaiCompatible(baseUrl, apiKey?)` appends `/v1/chat/completions` (and `/v1/models`) to `baseUrl` (for example, `"http://localhost:11434"` posts to `http://localhost:11434/v1/chat/completions`). Pass the origin/prefix without `/v1/chat/completions`. Loopback `http://` endpoints (`localhost`, `127.0.0.1`, `[::1]`) may omit `apiKey`.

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

## Multi-Turn Tool Replay

`toAssistantMessage(response)` preserves `thinking` signatures, encrypted reasoning payloads, `redacted_thinking`, and `tool_use.signature` verbatim across turns. Use `toolResultMessage` / `toolErrorMessage` for single tool calls or `toolResultsMessage` + `toolResultBlock` to bundle parallel tool results in one `user` turn.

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

## Structured Outputs

The schema goes out as you wrote it, and a provider that does not take it answers with its own `400`. `validateDialect(schema)` checks a schema meant for several providers. `responseParseJson` strictly parses the text of the final answer without stripping markdown fences.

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

A `system_one` provider's `decider` answers typed questions about one state, a text or a JSON object or array, in one call, with the probabilities the model gives: `yes_no` (the probability of yes, with optional `true_means` and `false_means`), `choice` (2 to 255 options, in order) and `score` (2 to 10 levels, lowest first). `systemOne(apiKey)` calls TypeSafe at `https://api.typesafe.ai`; with a `base_url` it calls any server that speaks the protocol, and on a loopback address it needs no key. A request that breaks a rule is refused with `configuration` before any call. An `openrouter` provider has a `decider` too, over OpenRouter's `/decisions` route, with its settled cost and receipt in `upstream_route`, and so does an `openai` provider, over OpenAI's `/v1/decisions` route, whose `yes_no` questions take no `true_means` or `false_means` and whose JSON array may hold only objects. On `openai` the state may also be `{ kind: "parts", parts }`: texts, JSON values and images (`StatePart`) in the order given; an image alone is one part.

```ts
import { decisionAnswer, systemOne } from "@descoped/llm-client";

// Ollama on this machine, serving a decision model.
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

Answers come back one per question, in the order asked, each as the provider sent it: `probability`, `choice`, `score`, `probabilities` and `confidence` are absent when the provider sent none, a declined question is `{ kind: "refused" }`, and fields llm-client has no name for are under `vendor`. An answer that leaves out a question, answers one not asked, or has probabilities that do not add up to 1 fails as `parse`. A cassette does not record decisions, and a `ReplayProvider` has no `decider`.

## Retries and Limits

Every `dispatch`, `dispatchStream` and `listModels` page runs through one attempt loop with two replaceable parts in `ClientOptions`:

- `retryPolicy` decides whether a failed attempt is tried again. The default `RateLimitRetry` retries only a `429` whose `rate_limited.reason` is `"rate"`, waiting the vendor's `retry-after-ms` or `Retry-After` (a hint longer than `maxRetryAfterMs`, 60 s, ends the call at once), else an equal-jitter backoff. `ResilientRetry` also retries `transient` (`5xx`, overload) and `http` failures within `maxElapsedMs`, paying each such retry from a retry budget shared by every call that uses the instance (`budgetCapacity` 500 tokens, `budgetRetryCost` 5 per retry, `budgetSuccessCredit` 1 back per `2xx` answer), so that a vendor's outage fails calls at once instead of multiplying the load; `NoRetry` never retries. A `402`, or a `429` that says the account's quota or spend limit is reached, has `reason: "quota"` and is never retried. Nothing is retried after a `2xx` head arrived.
- `limiter` admits each attempt (absent by default). `AimdLimiter` keeps an additive-increase, multiplicative-decrease concurrency limit per profile and model, pauses a key for a `429`'s delay hint, and refuses an attempt that would wait past `maxQueueWaitMs` as `rate_limited` with `reason: "limiter"`. Pass one instance to several providers to share its limits.

```ts
import { AimdLimiter, anthropic, ResilientRetry } from "@descoped/llm-client";

const limiter = new AimdLimiter({ initialLimit: 8, maxQueueWaitMs: 30_000 });

using provider = anthropic(process.env["ANTHROPIC_API_KEY"]!, {
  retryPolicy: new ResilientRetry({ maxRetries: 3, maxElapsedMs: 60_000 }),
  limiter,
});
```

A caller's own policy implements `decide(context)` (synchronous, returning `{ kind: "stop" }` or `{ kind: "retry", delay_ms, source }`) and, optionally, `onSuccess(info)`, called once for each attempt that gets a `2xx` head; and its own limiter implements `acquire(info, signal)`, resolving to a permit whose `release(outcome)` is called exactly once per admitted attempt.

## TLS and Trace Context

For a server with a certificate from a private authority, `trustAnchorsPem` in `ClientOptions` is PEM text with the only authorities the provider trusts, and `clientIdentity: ClientIdentity.fromPem(certificateChainPem, privateKeyPem)` is the certificate it presents to a server that asks for one; close the identity once the provider is built. `traceContext: () => ({ traceparent, tracestate })` gives each HTTP attempt its [W3C Trace Context](https://www.w3.org/TR/trace-context/) headers; it runs in the async context of the call, must not block, and may return `undefined` for none.

## Observing Calls

Pass `observer: { onAttemptEnd(event) {}, onCallEnd(event) {} }` in `ClientOptions`. `onAttemptEnd` fires after every HTTP attempt (status, safe headers, duration, the wait the retry policy chose before a retry, and the time queued in a `Limiter` when one is set); `onCallEnd` fires once per call: `dispatch`, `dispatchStream`, `listModels`, and the calls of the other interfaces a provider gives out, `decide` among them (outcome, attempts, time to first output chunk, error kind). A throw or a rejected promise inside a callback is swallowed and never changes the call.

## Cassette Recording & Deterministic Replay

`RecordingProvider` gives out what the provider it wraps gives out; its `chat` records each successful unary `dispatch`. The `chat` of a `ReplayProvider` serves the recorded answers with no network access.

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

## Multi-Provider Routing & `listModels()`

For config-driven applications with multiple profiles, keep profiles secret-free (`ProviderProfile`), store credentials separately (`ProviderCredential`), validate unambiguous routes with `refuseAmbiguousRoutes` / `resolveModelRoute`, and construct providers via `createProvider`.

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

To keep the catalog in step with a platform, compare the output of `listModels()` with it: `reconcileCatalog(kind, catalog, listed)` is pure and returns `{ uncataloged, unlisted }`, the listed models your catalog lacks and the cataloged models the platform did not list.

## Live Smoke Test

The test suite includes a deterministic loopback self-test (`tests/live-smoke.test.ts`, skipped in CI) that exercises every smoke check (`unary_text`, `stream_text`, `tool_roundtrip`, `structured_output`, `prompt_cache` for Anthropic, OpenAI and Gemini, `list_models`, then the Anthropic, OpenAI and Gemini edge checks) across all provider configurations against `tck/server` during every `pnpm test` run.

To run the same checks against live vendor endpoints, set `LLM_CLIENT_LIVE_SMOKE=1` together with credentials for one or more providers:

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
| `compat` | `SMOKE_COMPAT_BASE_URL`, `SMOKE_COMPAT_MODEL` | `SMOKE_COMPAT_API_KEY` |
| `system_one` | `SMOKE_SYSTEM_ONE_BASE_URL`, `SMOKE_SYSTEM_ONE_MODEL` | `SMOKE_SYSTEM_ONE_API_KEY` |

Set `SMOKE_REQUIRE_ANY=1` (or `true`) to fail instead of exiting cleanly when no vendor environment variables are configured; `just smoke-ts` sets it for you.

## Development

```bash
pnpm --dir ts install --frozen-lockfile
pnpm --dir ts run typecheck
pnpm --dir ts run build
# The tests build tck/server with cargo and run tck/verify_parity.py with python3,
# so a Rust toolchain and Python 3 must be installed.
pnpm --dir ts test
```
