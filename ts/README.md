# `@descoped/llm-client`

Direct, zero-framework TypeScript LLM client library for Node.js (`>= 24.0.0`) with **zero runtime dependencies**.

Implements the `spec/v0.1.md` contract across five wire adapters:

- `openai` — OpenAI Responses API (`/v1/responses`)
- `openai_compatible` — OpenAI Chat Completions (generic/loopback appends `/v1/chat/completions` to `base_url`; Azure profiles with `deployment` + `api_version` use `/openai/deployments/{deployment}/chat/completions?api-version={api_version}`)
- `openrouter` — OpenRouter Chat Completions (`https://openrouter.ai/api/v1/chat/completions`)
- `gemini` — Google Gemini API & Vertex AI (`gcp_adc`)
- `anthropic` — Anthropic Messages API (`/v1/messages`, API key and OAuth Bearer)

## Install

```bash
pnpm add @descoped/llm-client
```

## Quickstart (Unary)

```ts
import {
  createProvider,
  createRequest,
  ProviderCredential,
  ProviderProfile,
  systemMessage,
  userMessage,
} from "@descoped/llm-client";

const profile = ProviderProfile.create({
  id: "openai-main",
  kind: "openai",
  credential_ref: "openai-key",
});

using credential = ProviderCredential.apiKey(process.env["OPENAI_API_KEY"]!);
const provider = createProvider(profile, credential);

const response = await provider.dispatch(
  createRequest({
    model: "gpt-6.2-sol",
    max_tokens: 256,
    messages: [
      systemMessage("Be concise."),
      userMessage("Explain RFC 8785 in one sentence."),
    ],
  }),
);

console.log(response.content, response.usage);
```

> **Note on `openai_compatible` base URLs:** `openai_compatible` appends `/v1/chat/completions` to `base_url` (for example, `base_url: "http://localhost:11434"` posts to `http://localhost:11434/v1/chat/completions`). Pass the origin/prefix without `/v1/chat/completions`. Loopback `http://` profiles (`localhost`, `127.0.0.1`, `[::1]`) may omit `credential_ref` and pass `null` as the credential.

## Streaming with `StreamAggregator`

```ts
import {
  createProvider,
  createRequest,
  ProviderCredential,
  ProviderProfile,
  StreamAggregator,
  userMessage,
} from "@descoped/llm-client";

const profile = ProviderProfile.create({
  id: "anthropic-main",
  kind: "anthropic",
  credential_ref: "anthropic-key",
});

using credential = ProviderCredential.apiKey(process.env["ANTHROPIC_API_KEY"]!);
const provider = createProvider(profile, credential);

const controller = new AbortController();
const stream = await provider.dispatchStream(
  createRequest({
    model: "claude-sonnet-4-5",
    max_tokens: 512,
    messages: [userMessage("Write a haiku about deterministic tests.")],
  }),
  controller.signal,
);

const aggregator = new StreamAggregator();
for await (const chunk of stream) {
  if (chunk.kind === "text_delta") {
    process.stdout.write(chunk.text);
  }
  aggregator.push(chunk);
}

const finalResponse = aggregator.finalize();
console.log("\nFinish:", finalResponse.finish_reason, "Usage:", finalResponse.usage);
```

## Tool Use

```ts
import {
  createRequest,
  toolResultMessage,
  userMessage,
  type ToolDefinition,
} from "@descoped/llm-client";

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

const firstTurn = await provider.dispatch(
  createRequest({
    model: "gpt-6.2-sol",
    max_tokens: 256,
    messages: [userMessage("What is the weather in Oslo?")],
    tools: [getWeather],
    tool_choice: { kind: "auto" },
  }),
);

const toolCall = firstTurn.content.find((b) => b.kind === "tool_use");
if (toolCall?.kind === "tool_use") {
  const followUp = await provider.dispatch(
    createRequest({
      model: "gpt-6.2-sol",
      max_tokens: 256,
      messages: [
        userMessage("What is the weather in Oslo?"),
        { role: "assistant", content: firstTurn.content },
        toolResultMessage(toolCall.id, JSON.stringify({ temp_c: 4, condition: "clear" })),
      ],
      tools: [getWeather],
    }),
  );
  console.log(followUp.content);
}
```

## Structured Outputs

```ts
import { createRequest, userMessage } from "@descoped/llm-client";

const response = await provider.dispatch(
  createRequest({
    model: "gpt-6.2-sol",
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
```

Schemas are validated against the cross-provider portable JSON Schema dialect before any outbound network call (`validateDialect`).

## Cassette Recording & Deterministic Replay

```ts
import { RecordingProvider, ReplayProvider } from "@descoped/llm-client";

const recorder = new RecordingProvider(provider);
const liveResponse = await recorder.dispatch(request);
const cassette = recorder.toCassette("weather-turn-1");

// Replay offline in tests using RFC 8785 JCS + SHA-256 request digests:
const replayer = ReplayProvider.fromCassette("openai", cassette);
const replayedResponse = await replayer.dispatch(request);
```

## Live Smoke Test

The test suite includes a deterministic loopback self-test (`tests/live-smoke.test.ts`) that exercises all four smoke checks (`unary_text`, `stream_text`, `tool_roundtrip`, `structured_output`) across all six provider configurations against `tck/server` during every `pnpm test` run.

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
| `anthropic` | `ANTHROPIC_API_KEY` | `SMOKE_ANTHROPIC_MODEL` (`claude-sonnet-4-6`), `SMOKE_ANTHROPIC_BASE_URL` |
| `openrouter` | `OPENROUTER_API_KEY` | `SMOKE_OPENROUTER_MODEL` (`openai/gpt-6-luna`), `SMOKE_OPENROUTER_BASE_URL` |
| `azure` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` | `SMOKE_AZURE_API_VERSION` (`2025-04-01-preview`), `SMOKE_AZURE_MODEL` (deployment) |
| `compat` | `SMOKE_COMPAT_BASE_URL`, `SMOKE_COMPAT_MODEL` | `SMOKE_COMPAT_API_KEY` |

Set `SMOKE_REQUIRE_ANY=1` (or `true`) to fail instead of exiting cleanly when no vendor environment variables are configured.

## Development

```bash
pnpm --dir ts install --frozen-lockfile
pnpm --dir ts run typecheck
pnpm --dir ts run build
pnpm --dir ts test
```
