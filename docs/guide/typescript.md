---
title: TypeScript
description: >-
  TypeScript and Node 24 idioms and runnable examples for providers, requests, tools, media endpoints, streaming,
  errors, retries, limiters, cancellation, and observers.
order: 26
section: Languages
---

# TypeScript

`@descoped/llm-client` is an ESM TypeScript package targeting Node 24+ with zero runtime dependencies. It builds on
Node built-in `node:http`/`node:https`, `AbortSignal`, `AsyncIterable`, and `Symbol.dispose`.

## Installation

`@descoped/llm-client` is published on [npm](https://www.npmjs.com/package/@descoped/llm-client) and requires Node 24
or later.

```sh
pnpm add @descoped/llm-client
```

The published package emits `"type": "module"` JavaScript and `.d.ts` declarations under `dist/` with zero runtime
dependencies.

## Provider lifecycle

See [Providers and endpoints](providers.md), [Credentials](credentials.md), and [Secrets](secrets.md) for wire adapters,
profile validation, and secret zeroing.

Direct factories (`openai`, `gemini`, `geminiVertex`, `anthropic`, `openrouter`, `openaiCompatible`, `azureOpenai`,
`systemOne`) and `createProvider` return a `Provider` implementing `close()` and `[Symbol.dispose]()`. Use `using` in
TypeScript 5.2+ on Node 24+, or close the provider inside `try / finally`.

Apart from `listModels()`, a [provider](providers.md) sends no requests itself. Chat requests go through
`provider.chat`, a `Chat` with `capabilities()`, `minOutputTokens()`, `dispatch` and `dispatchStream`. `chat` is an
optional property, defined for every adapter except `system_one`. Read it once and narrow it, as the examples below do.

`ProviderCredential` implements the same disposal contract. `createProvider` clones the credential into a provider-owned
`Uint8Array`, so closing the input credential does not affect the provider.

Data payloads (`ProviderProfileParams`, `LlmRequest`, `LlmResponse`, observer events) and
`DirectFactoryOptions.base_url` use `snake_case`, while `ClientOptions` uses `camelCase` with `Ms` suffixes.
`openaiCompatible` and `azureOpenai` take the endpoint as a positional argument and accept `ClientOptions` directly.

```ts
import {
  createProvider,
  openai,
  ProviderCredential,
  ProviderProfile,
  type DirectFactoryOptions,
} from "@descoped/llm-client";

const apiKey = process.env["OPENAI_API_KEY"]!;
const baseUrl = process.env["OPENAI_BASE_URL"] ?? "https://api.openai.com";

const directOpts: DirectFactoryOptions = {
  base_url: baseUrl,
  unaryDeadlineMs: 30_000,
};

{
  using provider = openai(apiKey, directOpts);
  console.log(provider.name(), provider.kind(), provider.authMode());
}

const profile = ProviderProfile.create({
  id: "openai-main",
  kind: "openai",
  base_url: baseUrl,
});

const provider = (() => {
  using credential = ProviderCredential.apiKey(apiKey);
  return createProvider(profile, credential, { connectTimeoutMs: 10_000 });
})();

try {
  const chat = provider.chat;
  if (chat === undefined) {
    throw new Error("the provider has no chat");
  }
  console.log(provider.name(), chat.minOutputTokens());
} finally {
  provider.close();
}
```

Observed local output:

```text
openai openai api_key
openai-main 16
```

## Requests and responses

See [Requests](requests.md) and [Responses](responses.md) for request fields and content blocks.

`createRequest` accepts `LlmRequestInput` and supplies empty defaults for `tools`, `response_format`, and `sampling`.
Build messages with `systemMessage`, `userMessage`, `assistantMessage`, `toolResultMessage`, `toolErrorMessage`, or
`toolResultsMessage` paired with `toolResultBlock`. Read plain `LlmResponse` values with the free helpers
`responseText`, `responseThinking`, `responseToolUses`, `toAssistantMessage`, and `responseParseJson`.

Every type has a serializer for its [JSON form](responses.md#json-form) (`requestToJson`, `responseToJson`,
`embeddingResponseToJson`) and a parser (`parseLlmRequest`, `parseLlmResponse`, `parseEmbeddingResponse`). Pass the
result of `JSON.parse` to the parser, and pass the serializer's result to `JSON.stringify`. Calling `JSON.stringify`
directly on a value that contains a `Uint8Array`, a `Float32Array` or a `Set` does not produce its JSON form.

```ts
import {
  createRequest,
  openai,
  responseText,
  responseThinking,
  responseToolUses,
  systemMessage,
  toAssistantMessage,
  userMessage,
} from "@descoped/llm-client";

const apiKey = process.env["OPENAI_API_KEY"]!;
const baseUrl = process.env["OPENAI_BASE_URL"] ?? "https://api.openai.com";

using provider = openai(apiKey, { base_url: baseUrl });
const chat = provider.chat;
if (chat === undefined) {
  throw new Error("the provider has no chat");
}
const response = await chat.dispatch(
  createRequest({
    model: "gpt-6.2-sol",
    max_tokens: 64,
    reasoning: "low",
    messages: [systemMessage("Be concise."), userMessage("Hi")],
  }),
);

const assistantTurn = toAssistantMessage(response);
console.log("text:", responseText(response));
console.log("thinking:", responseThinking(response));
console.log("tools:", responseToolUses(response).length);
console.log("replay blocks:", assistantTurn.content.length);
```

Observed output against `tck/server` (`wire/openai-responses/unary-chat-no-reasoning-double-count`):

```text
text: Hello!
thinking: Short greeting.
tools: 0
replay blocks: 2
```

## Tool use

See [Tool use](tool-use.md) for tool choice, multi-turn loops, and preflight validation.

A `ToolDefinition` is a plain object with `name`, `description`, and `input_schema`. `tool_choice` is a `ToolChoice`
object: `{ kind: "auto" }`, `{ kind: "none" }`, `{ kind: "required" }`, or `{ kind: "tool", name }`.
`responseToolUses(response)` returns all `tool_use` blocks; their `input` is a `JsonObject`, so narrow fields before
use. `toolResultBlock(call, output, isError, media, data)` accepts the call block or its ID, with only the first two
arguments required. `toolResultsMessage` bundles result blocks into one `user` message and throws `LlmClientError`
(`configuration`) for an empty list.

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
  type Message,
  type ToolDefinition,
} from "@descoped/llm-client";

const weather: ToolDefinition = {
  name: "get_weather",
  description: "Return current weather for a city.",
  input_schema: {
    type: "object",
    additionalProperties: false,
    required: ["city"],
    properties: { city: { type: "string" } },
  },
};

const apiKey = process.env["OPENAI_API_KEY"]!;
const baseUrl = process.env["OPENAI_BASE_URL"] ?? "https://api.openai.com";

using provider = openai(apiKey, { base_url: baseUrl });
const chat = provider.chat;
if (chat === undefined) {
  throw new Error("the provider has no chat");
}
const messages: Message[] = [userMessage("What is the weather in Oslo?")];
for (let round = 0; round < 5; round++) {
  const response = await chat.dispatch(
    createRequest({
      model: "gpt-6-luna",
      max_tokens: 128,
      messages,
      tools: [weather],
      tool_choice: { kind: "auto" },
    }),
  );
  const calls = responseToolUses(response);
  if (calls.length === 0) {
    console.log(responseText(response), response.finish_reason.kind);
    break;
  }
  messages.push(toAssistantMessage(response));
  messages.push(
    toolResultsMessage(
      calls.map((call) => {
        console.log("tool call:", call.name, call.id, call.input);
        return toolResultBlock(call, `${String(call.input["city"])}: 14 C, clear`);
      }),
    ),
  );
}
```

## Provider tools

See [Provider tools](provider-tools.md) for tool semantics, options, and provider support.

Each `ProviderTool` entry in `provider_tools` is a plain object tagged by `kind`: `web_search`, `web_fetch`,
`code_execution`, `file_search`, `mcp`, or `tool_search`, with `snake_case` options such as `max_uses` and
`allowed_domains`. `McpServer` accepts `authorization: ProviderCredential.oauthBearer(token)`; the caller retains
ownership of the credential and closes it after the call. `responseContainerId(response)` returns the container ID to
pass as `container` on follow-up `code_execution` calls. Provider-executed tool events arrive as `provider_tool` blocks
carrying provider-specific JSON in `data`.

Citation `start` and `end` offsets count Unicode code points, whereas JavaScript strings index UTF-16 code units. Slice
`[...block.text]` so surrogate pairs stay aligned.

```ts
import { createRequest, openai, userMessage } from "@descoped/llm-client";

const apiKey = process.env["OPENAI_API_KEY"]!;
const baseUrl = process.env["OPENAI_BASE_URL"] ?? "https://api.openai.com";

using provider = openai(apiKey, { base_url: baseUrl });
const chat = provider.chat;
if (chat === undefined) {
  throw new Error("the provider has no chat");
}
const response = await chat.dispatch(
  createRequest({
    model: "gpt-6-luna",
    max_tokens: 1024,
    messages: [userMessage("What is the newest stable Rust?")],
    provider_tools: [
      {
        kind: "web_search",
        max_uses: 3,
        blocked_domains: ["example.com"],
        user_location: { country: "NO" },
      },
    ],
  }),
);

for (const block of response.content) {
  if (block.kind === "provider_tool") {
    console.log("tool:", block.data["type"]);
  } else if (block.kind === "text") {
    for (const source of block.citations ?? []) {
      const cited = [...block.text].slice(source.start, source.end).join("");
      console.log("source:", source.url, cited);
    }
  }
}
```

Observed output against `tck/server` (`wire/openai-responses/web-search-unary`). Because the block starts with an emoji
(one code point, two UTF-16 code units), `block.text.slice(start, end)` would be off by one.

```text
tool: web_search_call
source: https://blog.rust-lang.org/ ([blog](https://blog.rust-lang.org/))
```

## Computer use

See [Computer use](computer-use.md) for supported environments, provider action schemas, and safety acknowledgements.

Set `computer_use` to a `ComputerUse` object with `environment` (`"browser"`, `"mobile"`, or `"desktop"`) and optional
`excluded_actions`. Actions arrive as `tool_use` blocks; on `openai` and `anthropic`, `toolset` distinguishes them from
custom tool calls. Return screenshots via `toolResultBlock(call, "", false, [screenshot], data)`, passing `imageBlock`
entries in the fourth argument and provider-specific fields such as `acknowledged_safety_checks` in the fifth
(`JsonObject`). The example below shows one turn.

```ts
import { readFile } from "node:fs/promises";
import {
  createRequest,
  imageBlock,
  openai,
  responseToolUses,
  toAssistantMessage,
  toolResultBlock,
  toolResultsMessage,
  userMessage,
  type Message,
} from "@descoped/llm-client";

const apiKey = process.env["OPENAI_API_KEY"]!;
const baseUrl = process.env["OPENAI_BASE_URL"] ?? "https://api.openai.com";

using provider = openai(apiKey, { base_url: baseUrl });
const chat = provider.chat;
if (chat === undefined) {
  throw new Error("the provider has no chat");
}
const messages: Message[] = [userMessage("Click the green button.")];
const reply = await chat.dispatch(
  createRequest({
    model: "gpt-6-luna",
    max_tokens: 1024,
    messages,
    computer_use: { environment: "browser" },
  }),
);

const results = [];
for (const call of responseToolUses(reply)) {
  console.log(call.toolset, call.name, JSON.stringify(call.input));
  // Execute the actions in your browser here, then capture the screenshot.
  const png = await readFile("screen.png", "base64");
  const screenshot = imageBlock({ kind: "base64", media_type: "image/png", data: png });
  results.push(toolResultBlock(call, "", false, [screenshot]));
}
messages.push(toAssistantMessage(reply), toolResultsMessage(results));
```

Observed output against `tck/server` (`wire/openai-responses/computer-use-no-actions-unary`, an action list with zero
entries):

```text
computer_call computer {"actions":[]}
```

## Reasoning

See [Reasoning](reasoning.md) for effort mapping and thinking-block replay across provider kinds.

`reasoning` accepts a `ReasoningEffort` string (`"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`, or
`"max"`). Use `isReasoningEffort(value)` to narrow configuration strings and `ALL_REASONING_EFFORTS` to enumerate valid
values. Reasoning is returned as `thinking` blocks (`text`, optional `signature`, `encrypted` and `provider`) and
`redacted_thinking` blocks (`data`); `responseThinking(response)` concatenates thinking text, and
`toAssistantMessage(response)` preserves every block for replay. For `openai_compatible`, set `reasoning_field` in
`ProviderProfile.create` and construct the provider with `createProvider`.

```ts
import { createRequest, gemini, systemMessage, userMessage } from "@descoped/llm-client";

const apiKey = process.env["GEMINI_API_KEY"]!;
const baseUrl = process.env["GEMINI_BASE_URL"] ?? "https://generativelanguage.googleapis.com";

using provider = gemini(apiKey, { base_url: baseUrl });
const chat = provider.chat;
if (chat === undefined) {
  throw new Error("the provider has no chat");
}
const response = await chat.dispatch(
  createRequest({
    model: "gemini-3.8-flash",
    max_tokens: 128,
    reasoning: "low",
    sampling: { temperature: 0.1, top_k: 40 },
    messages: [systemMessage("Answer in one word."), userMessage("Capital of Norway?")],
  }),
);

for (const block of response.content) {
  if (block.kind === "thinking") {
    console.log("thinking:", block.text, "signed:", block.signature !== undefined);
  } else if (block.kind === "text") {
    console.log("text:", block.text);
  }
}
```

Observed output against `tck/server` (`wire/gemini/unary-thinking-and-usage-rollout`):

```text
thinking: Norway capital is Oslo. signed: true
text: Oslo
```

## Structured output

See [Structured output](structured-output.md) for the schema dialect, strict parsing, and tool coercion.

Set `response_format` to `{ kind: "json_schema", name, schema }`. `validateDialect(schema)` checks a schema against the
cross-provider dialect and throws `SchemaDialectError` (exposing `violation.path` and `violation.reason`); requests
never run it implicitly. `responseParseJson(response)` returns a `JsonValue` or throws `LlmClientError` (`parse`).

For tool coercion, `coerceViaToolUse(name, description, schema)` returns `[ToolDefinition, ToolChoice]`, and
`extractCoercedResponse(response, name)` returns the `JsonObject` or throws `ToolCoercionError` (`no_tool_use_block`,
`tool_name_mismatch`, or `malformed_output`).

```ts
import {
  anthropic,
  createRequest,
  responseParseJson,
  userMessage,
  validateDialect,
} from "@descoped/llm-client";

const schema = {
  type: "object",
  additionalProperties: false,
  required: ["ok"],
  properties: { ok: { type: "boolean" } },
};
validateDialect(schema);

const apiKey = process.env["ANTHROPIC_API_KEY"]!;
const baseUrl = process.env["ANTHROPIC_BASE_URL"] ?? "https://api.anthropic.com";

using provider = anthropic(apiKey, { base_url: baseUrl });
const chat = provider.chat;
if (chat === undefined) {
  throw new Error("the provider has no chat");
}
const response = await chat.dispatch(
  createRequest({
    model: "claude-opus-4-8",
    max_tokens: 4096,
    reasoning: "medium",
    messages: [userMessage("Think about it")],
    response_format: { kind: "json_schema", name: "Ok", schema },
  }),
);

console.log(responseParseJson(response));
```

Observed output against `tck/server` (`wire/anthropic/reasoning-merges-with-json-schema`):

```text
{ ok: true }
```

## Embeddings

See [Embeddings](embeddings.md) for request parameters, truncation limits, and vector comparison.

`provider.embedder` is an optional property (`undefined` when the provider does not support embeddings). Each vector is
a `Float32Array`.

```ts
import { openai } from "@descoped/llm-client";

using provider = openai(process.env.OPENAI_API_KEY!);
const reply = await provider.embedder?.embed({
  model: "text-embedding-3-small",
  inputs: ["red", "crimson", "a lake"],
});
console.log(`vectors: ${reply?.embeddings.length} of ${reply?.embeddings[0]?.length} numbers`);
```

```text
vectors: 3 of 1536 numbers
```

## Transcription

See [Transcription](transcription.md) for request parameters, supported media types, and provider support.

`provider.transcriber` is an optional property (`undefined` when the provider does not support transcription).

```ts
import { readFile } from "node:fs/promises";
import { openai } from "@descoped/llm-client";

using provider = openai(process.env.OPENAI_API_KEY!);
const reply = await provider.transcriber?.transcribe({
  model: "gpt-transcribe",
  audio: {
    kind: "base64",
    media_type: "audio/wav",
    data: await readFile("fox.wav", "base64"),
  },
  languages: ["en"],
});
console.log(reply?.text);
```

```text
The quick brown fox jumps.
```

## Images

See [Images](images.md) for request options, provider support, image editing, and refusal handling.

`provider.imageGenerator` is an optional property (`undefined` when the provider does not support image generation).

```ts
import { writeFile } from "node:fs/promises";
import { openai } from "@descoped/llm-client";

using provider = openai(process.env.OPENAI_API_KEY!);
const reply = await provider.imageGenerator?.generateImage({
  model: "gpt-image-2.5-flare",
  prompt: "A red bicycle against a white wall",
  quality: "low",
  output_format: "jpeg",
});
const image = reply?.images[0];
if (image) {
  await writeFile("bicycle.jpg", image.data);
  console.log(image.media_type);
}
```

```text
image/jpeg
```

## Text-to-speech

See [Text-to-speech](speech.md) for request options, provider support, and audio output formats.

`provider.speechGenerator` is an optional property (`undefined` when the provider does not support text-to-speech).

```ts
import { writeFile } from "node:fs/promises";
import { gemini } from "@descoped/llm-client";

using provider = gemini(process.env.GEMINI_API_KEY!);
const speech = await provider.speechGenerator?.generateSpeech({
  model: "gemini-3.8-flash-lite-tts",
  input: "Your order has shipped.",
  format: "wav",
  voice: "Kore",
});
if (speech) {
  await writeFile("shipped.wav", speech.audio);
  console.log(speech.media_type);
}
```

```text
audio/wav
```

`generateSpeechStream` streams audio progressively as an `AsyncIterable<SpeechChunk>`. Breaking out of the `for await`
loop cancels the in-flight request.

```ts
import { writeFile } from "node:fs/promises";
import { gemini } from "@descoped/llm-client";

using provider = gemini(process.env.GEMINI_API_KEY!);
const stream = await provider.speechGenerator?.generateSpeechStream({
  model: "gemini-3.8-flash-lite-tts",
  input: "Your order has shipped.",
  format: "pcm",
});
const pieces: Uint8Array[] = [];
for await (const chunk of stream ?? []) {
  if (chunk.kind === "audio") {
    pieces.push(chunk.data);
  } else {
    console.log(`${pieces.reduce((n, p) => n + p.length, 0)} bytes`, chunk.usage);
  }
}
await writeFile("shipped.pcm", Buffer.concat(pieces));
```

```text
66720 bytes { input_tokens: 6, output_tokens: 35 }
```

## Decisions

See [Decisions](decisions.md) for question kinds, answers, preflight validation, and errors.

`provider.decider` is an optional property, defined only on `system_one`, `openrouter`, and `openai` providers.
`systemOne(undefined, { base_url })` constructs a provider for a keyless local server. States, questions, and answers
are plain objects discriminated on `kind`, and `decisionAnswer(response, id)` returns the answer with that `id`, or
`undefined`.

```ts
import { systemOne } from "@descoped/llm-client";

using provider = systemOne(undefined, { base_url: "http://localhost:11434" });
const response = await provider.decider?.decide({
  model: "hf.co/ggml-org/Laya-GGUF:latest",
  state: { kind: "text", text: "My parcel arrived with the screen cracked. I need a replacement before Friday." },
  questions: [
    { kind: "yes_no", id: "complaint", instructions: "The customer is complaining." },
    {
      kind: "choice",
      id: "team",
      instructions: "Which team should handle this ticket?",
      options: [{ name: "billing" }, { name: "shipping" }, { name: "returns" }],
    },
  ],
});
for (const answer of response?.answers ?? []) {
  switch (answer.kind) {
    case "yes_no":
      console.log(`${answer.id}: yes ${answer.probability}`);
      break;
    case "choice":
      console.log(`${answer.id}: ${answer.choice}`);
      break;
    case "score":
      console.log(`${answer.id}: ${answer.score}`);
      break;
    case "refused":
      console.log(`${answer.id}: refused`);
      break;
  }
}
```

Output from a local Ollama server:

```text
complaint: yes 0.583586157210414
team: shipping
```

## Streaming

See [Streaming](streaming.md) for chunk semantics and `StreamAggregator` invariants.

`dispatchStream` returns `Promise<ChunkStream>`, where `ChunkStream` is `AsyncIterable<StreamingChunk>`. Iterate chunks
with `for await`, or pass the stream to `collectStream(stream, onChunk)` to aggregate the final `LlmResponse` and close
the iterator.

```ts
import {
  collectStream,
  createRequest,
  openaiCompatible,
  responseText,
  userMessage,
} from "@descoped/llm-client";

const baseUrl = process.env["COMPAT_BASE_URL"] ?? "http://127.0.0.1:11434";
const apiKey = process.env["COMPAT_API_KEY"];

using provider = openaiCompatible(baseUrl, apiKey);
const chat = provider.chat;
if (chat === undefined) {
  throw new Error("the provider has no chat");
}
const stream = await chat.dispatchStream(
  createRequest({
    model: "gpt-6-luna",
    max_tokens: 64,
    messages: [userMessage("Stream")],
  }),
);

let streamed = "";
const finalResponse = await collectStream(stream, (chunk) => {
  if (chunk.kind === "text_delta") {
    streamed += chunk.text;
  }
});

console.log("streamed:", streamed);
console.log("final:", responseText(finalResponse), finalResponse.finish_reason.kind);
```

Observed output against `tck/server` (`wire/openai-chat/streaming-usage-and-done`):

```text
streamed: Hello
final: Hello end_turn
```

## Errors

See [Errors](errors.md) for the error taxonomy and retryability rules.

Provider calls throw `LlmClientError` carrying a closed `LlmProviderError` union on `.error` (with `.kind` as a
shorthand). Narrow with `err instanceof LlmClientError`, switch on `err.error.kind`, and end the `default` branch with
`assertNever(err.error)`. Domain helpers throw matching wrapper classes (`ProfileValidationError`, `ModelRoutingError`,
`StreamAggregatorError`, `ToolCoercionError`, `SseParserError`, `SchemaDialectError`).

```ts
import {
  assertNever,
  createRequest,
  LlmClientError,
  openai,
  userMessage,
} from "@descoped/llm-client";

const apiKey = process.env["OPENAI_API_KEY"]!;
const baseUrl = process.env["OPENAI_BASE_URL"] ?? "https://api.openai.com";

using provider = openai(apiKey, { base_url: baseUrl });
const chat = provider.chat;
if (chat === undefined) {
  throw new Error("the provider has no chat");
}
try {
  await chat.dispatch(
    createRequest({
      model: "gpt-6.2-sol",
      max_tokens: 32,
      messages: [userMessage("Too long")],
    }),
  );
} catch (err) {
  if (!(err instanceof LlmClientError)) {
    throw err;
  }
  switch (err.error.kind) {
    case "cancelled":
      console.log("cancelled");
      break;
    case "configuration":
      console.log("configuration:", err.error.message);
      break;
    case "capability_unsupported":
      console.log("unsupported:", err.error.capability);
      break;
    case "context_exceeded":
      console.log("context_exceeded:", err.error.model);
      break;
    case "filtered":
      console.log("filtered:", err.error.reason.kind);
      break;
    case "rate_limited":
      console.log("rate_limited:", err.error.reason, err.error.retry_after_seconds, err.error.message);
      break;
    case "transient":
      console.log("transient:", err.error.status);
      break;
    case "upstream_timeout":
      console.log("timeout:", err.error.phase);
      break;
    case "status":
      console.log("status:", err.error.status);
      break;
    case "parse":
    case "http":
    case "internal":
      console.log(err.error.kind, err.error.detail);
      break;
    default:
      assertNever(err.error);
  }
}
```

Observed output against `tck/server` (`wire/openai-responses/err-context-exceeded-400`):

```text
context_exceeded: gpt-6.2-sol
```

## Retries and limiters

See [Retry policies](retries-and-timeouts.md#retry-policies) and [Limiters](limiters.md) for retry rules and
`AimdLimiter` admission control.

Set `retryPolicy` in `ClientOptions` or `DirectFactoryOptions` to `new RateLimitRetry(params)` (the default),
`new ResilientRetry(params)`, or `new NoRetry()`. Parameters use `camelCase` with millisecond durations: `maxRetries`,
`backoffBaseMs`, `backoffCeilingMs`, `maxRetryAfterMs`, and `random`, plus `maxElapsedMs`, `budgetCapacity`,
`budgetRetryCost`, and `budgetSuccessCredit` on `ResilientRetry`. Unknown keys throw `LlmClientError`
(`configuration`). Custom retry policies implement a synchronous `decide(context)` returning `{ kind: "stop" }` or
`{ kind: "retry", delay_ms, source }`, plus an optional `onSuccess(info)`.

Set `limiter` to `new AimdLimiter(params)` using `key`, `initialLimit`, `minLimit`, `maxLimit`, `decreaseFactor`,
`hintedDecreaseFactor`, `maxPauseMs`, and `maxQueueWaitMs`; call `snapshot(info)` to inspect a key's state. Custom
`Limiter` implementations expose `acquire(info, signal)` resolving to a `Permit` with `release(outcome)`.

`RateLimitRetry`, `ResilientRetry`, and `AimdLimiter` expose their configured parameters, defaults included, in
`params`. Pass the same policy or limiter instance to multiple providers to share budgets or limits.

```ts
import {
  AimdLimiter,
  createRequest,
  openai,
  ResilientRetry,
  responseText,
  userMessage,
} from "@descoped/llm-client";

const apiKey = process.env["OPENAI_API_KEY"]!;
const baseUrl = process.env["OPENAI_BASE_URL"] ?? "https://api.openai.com";

const retryPolicy = new ResilientRetry({ maxRetries: 3, maxElapsedMs: 30_000 });
const limiter = new AimdLimiter({ initialLimit: 16, maxLimit: 16 });

using provider = openai(apiKey, { base_url: baseUrl, retryPolicy, limiter });
const chat = provider.chat;
if (chat === undefined) {
  throw new Error("the provider has no chat");
}
const response = await chat.dispatch(
  createRequest({ model: "gpt-6.2-sol", max_tokens: 32, messages: [userMessage("Ping")] }),
);

console.log(responseText(response));
console.log(
  limiter.snapshot({
    operation: "dispatch",
    provider: "openai",
    provider_kind: "openai",
    model: "gpt-6.2-sol",
  }),
);
```

Observed output against `tck/server` (`wire/openai-responses/retry-429-then-ok`: `429` with `Retry-After: 0`, then
`200`). Because the `429` included a delay hint, `hintedDecreaseFactor` reduced the limit from `16` to `8`.

```text
Pong
{ limit: 8, in_flight: 0, waiting: 0 }
```

## Cancellation

See [Cancellation](cancellation.md) for lifecycle checkpoints across unary calls, streams, and retry waits.

Every call accepts an optional `AbortSignal` as its final argument. When the caller's signal aborts (`AbortController`
or `AbortSignal.timeout`), the call rejects with `LlmClientError` where `err.error.kind === "cancelled"`.

```ts
import {
  createRequest,
  LlmClientError,
  openai,
  userMessage,
} from "@descoped/llm-client";

const apiKey = process.env["OPENAI_API_KEY"]!;
const baseUrl = process.env["OPENAI_BASE_URL"] ?? "https://api.openai.com";

using provider = openai(apiKey, { base_url: baseUrl });
const chat = provider.chat;
if (chat === undefined) {
  throw new Error("the provider has no chat");
}
const controller = new AbortController();
controller.abort();

try {
  await chat.dispatch(
    createRequest({
      model: "gpt-6.2-sol",
      max_tokens: 64,
      messages: [userMessage("Hi")],
    }),
    controller.signal,
  );
} catch (err) {
  if (err instanceof LlmClientError) {
    console.log("error kind:", err.error.kind);
  }
}
```

Observed local output:

```text
error kind: cancelled
```

## Certificates and trace context

See [Trust anchors and mutual TLS](providers.md#certificates-of-one-provider) and
[Trace context propagation](observer.md#trace-context-propagation) for validation rules and header semantics.

`ClientIdentity.fromPem` validates the certificate chain and private key. `using` closes the identity at the end of the
block, which is safe once the provider is constructed. `traceContext` runs in the async context of the call, so
`AsyncLocalStorage` values are visible.

```ts
import { readFileSync } from "node:fs";
import { ClientIdentity, openaiCompatible, type Provider } from "@descoped/llm-client";

function gateway(apiKey: string, folder: string, traceparent: () => string | undefined): Provider {
  const pem = (name: string) => readFileSync(`${folder}/${name}`, "utf8");
  using identity = ClientIdentity.fromPem(pem("client.pem"), pem("client.key"));
  return openaiCompatible("https://gateway.example", apiKey, {
    trustAnchorsPem: pem("ca.pem"),
    clientIdentity: identity,
    traceContext: () => {
      const value = traceparent();
      return value === undefined ? undefined : { traceparent: value };
    },
  });
}
```

## Observer and cassettes

See [Observer](observer.md) and [Cassettes](cassettes.md) for event schemas and deterministic replay rules.

Pass `{ observer: { onAttemptEnd, onCallEnd } }` in `ClientOptions` or `DirectFactoryOptions`. Both callbacks are
required synchronous functions, and any throw or rejected promise is swallowed without affecting the call.

`new RecordingProvider(live)` wraps a provider; its `chat` records each successful unary `dispatch`. Export an
`LlmCassette` with `toCassette(scenario)` and replay it offline with `ReplayProvider.fromCassette(kind, cassette)`,
whose `chat` is always defined.

```ts
import {
  createRequest,
  openai,
  RecordingProvider,
  ReplayProvider,
  responseText,
  systemMessage,
  userMessage,
  type AttemptEndEvent,
  type CallEndEvent,
} from "@descoped/llm-client";

const apiKey = process.env["OPENAI_API_KEY"]!;
const baseUrl = process.env["OPENAI_BASE_URL"] ?? "https://api.openai.com";

const observer = {
  onAttemptEnd(event: AttemptEndEvent): void {
    console.log("attempt:", event.operation, event.attempt, event.http_status);
  },
  onCallEnd(event: CallEndEvent): void {
    console.log("call:", event.operation, event.outcome, event.attempts);
  },
};

const request = createRequest({
  model: "gpt-6.2-sol",
  max_tokens: 64,
  reasoning: "low",
  messages: [systemMessage("Be concise."), userMessage("Hi")],
});

using live = openai(apiKey, { base_url: baseUrl, observer });
using recorder = new RecordingProvider(live);

const recordingChat = recorder.chat;
if (recordingChat === undefined) {
  throw new Error("the recorded provider has no chat");
}
const liveResponse = await recordingChat.dispatch(request);
const cassette = recorder.toCassette("greeting");

using replayer = ReplayProvider.fromCassette("openai", cassette);
const replayedResponse = await replayer.chat.dispatch(request);
console.log("replay match:", responseText(liveResponse) === responseText(replayedResponse));
```

Observed output against `tck/server` (`wire/openai-responses/unary-chat-no-reasoning-double-count`):

```text
attempt: dispatch 1 200
call: dispatch ok 1
replay match: true
```

## Next

- [Names across languages](names.md) maps the main TypeScript names to Rust, Python, Java, and Go.
- [Getting started](getting-started.md) covers installing the package in every language and running a first call.
