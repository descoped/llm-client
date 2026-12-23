# `llm-client` (Go)

Zero-dependency Go 1.26+ client implementing the `llm-client` v0.3 specification across six wire protocols (`openai`, `openai_compatible` / Azure / local loopback, `gemini` / Vertex AI, `anthropic`, `openrouter`, and `system_one` for calibrated decisions).

- **Module:** `github.com/descoped/llm-client/go`
- **Dependencies:** Standard library only (zero external runtime dependencies)
- **Safety:** Closed sum types, fail-closed strict JSON decoding, non-loopback `http://` refusal, no automatic HTTP redirect following, secret redaction across `String`/`GoString`/`Format`/`LogValue`/`MarshalJSON`/`MarshalText`, and in-place secret zeroing on `Close()`.

## Installation

```bash
go get github.com/descoped/llm-client/go
```

```go
import llmclient "github.com/descoped/llm-client/go"
```

## Quickstart

### Unary completion

```go
prov, err := llmclient.OpenAI(os.Getenv("OPENAI_API_KEY"))
if err != nil {
	return err
}
defer prov.Close()

chat, ok := prov.Chat()
if !ok {
	return errors.New("the provider has no chat")
}
resp, err := chat.Dispatch(ctx, llmclient.LlmRequest{
	Model: "gpt-6-luna",
	Messages: []llmclient.Message{
		llmclient.SystemMessage("Answer concisely."),
		llmclient.UserMessage("What is the capital of Norway?"),
	},
	MaxTokens: 64,
})
if err != nil {
	return err
}
fmt.Println(resp.Text())
```

A `Provider` is the connection to one provider instance: its profile, its credential and the egress. Apart from `ListModels` it makes no call of its own; each kind of call goes through a call interface it gives out: `Chat()` (every adapter but `system_one` has one), `Embedder()`, `Transcriber()`, `ImageGenerator()`, `SpeechGenerator()` and `Decider()`, each with a `false` second value when the provider does not offer it. They share the provider's credential, limiter, retry policy and observer, and closing the provider ends them.

All eight direct vendor factories (`OpenAI`, `Gemini`, `GeminiVertex`, `Anthropic`, `OpenRouter`, `SystemOne`, `OpenAICompatible`, `AzureOpenAI`) validate a real `ProviderProfile` and `ProviderCredential` internally and accept the optional `WithClientOptions(...)` option. `WithBaseURL(...)` applies to the six factories that have a vendor default (`OpenAI`, `Gemini`, `GeminiVertex`, `Anthropic`, `OpenRouter`, `SystemOne`); `OpenAICompatible` and `AzureOpenAI` take their URL positionally and refuse `WithBaseURL` with a `configuration` error. The API key is passed as a Go `string`, which is your copy: the library wipes only its own copy of the secret on `Close()`.

The snippets below are illustrative and shortened (they omit imports and `main`); the compile-checked versions live in `readme_quickstart_test.go`.

```go
// Local Ollama / vLLM keyless loopback (pass "" as apiKey):
local, err := llmclient.OpenAICompatible("http://127.0.0.1:11434", "")

// Gemini Developer API or Anthropic:
gemini, err := llmclient.Gemini(os.Getenv("GEMINI_API_KEY"))
claude, err := llmclient.Anthropic(os.Getenv("ANTHROPIC_API_KEY"))
```

### Streaming with `CollectStream`

`CollectStream` drains a `*ChunkStream` through the normative `StreamAggregator`, calls `onChunk` only for valid chunks, and always closes the stream on return or error:

```go
stream, err := chat.DispatchStream(ctx, llmclient.LlmRequest{
	Model:     "gemini-3.5-flash-lite",
	Messages:  []llmclient.Message{llmclient.UserMessage("Stream a haiku about Oslo.")},
	MaxTokens: 128,
})
if err != nil {
	return err
}

resp, err := llmclient.CollectStream(stream, func(chunk llmclient.StreamingChunk) {
	if td, ok := chunk.(llmclient.TextDeltaChunk); ok {
		fmt.Print(td.Text)
	}
})
if err != nil {
	return err
}
if u := resp.Usage; u != nil && u.InputTokens != nil && u.OutputTokens != nil {
	fmt.Printf("\nusage: in=%d out=%d\n", *u.InputTokens, *u.OutputTokens)
}
```

### Multi-turn tool calling & verbatim replay

Use `resp.ToAssistantMessage()` to replay every assistant block verbatim (including opaque thinking signatures, redacted thinking, and tool call signatures), and `ToolResultMessage` / `ToolResultsMessage` to return results in a single `user` turn:

```go
messages := []llmclient.Message{
	llmclient.UserMessage("Weather in Oslo and Bergen?"),
}
tools := []llmclient.ToolDefinition{
	{
		Name:        "get_weather",
		Description: "Fetch current weather for a city",
		InputSchema: map[string]any{
			"type":                 "object",
			"additionalProperties": false,
			"required":             []string{"city"},
			"properties": map[string]any{
				"city": map[string]any{"type": "string"},
			},
		},
	},
}

turn1, err := chat.Dispatch(ctx, llmclient.LlmRequest{
	Model:      "claude-sonnet-4-6",
	Messages:   messages,
	MaxTokens:  256,
	Tools:      tools,
	ToolChoice: llmclient.ToolChoiceAuto{},
})
if err != nil {
	return err
}

messages = append(messages, turn1.ToAssistantMessage())
if uses := turn1.ToolUses(); len(uses) > 0 {
	results := make([]llmclient.ToolResultBlock, 0, len(uses))
	for _, call := range uses {
		results = append(results, llmclient.ToolResultBlock{
			ToolUseID: call.ID,
			Output:    `{"temp_c":4}`,
			IsError:   false,
		})
	}
	toolTurn, err := llmclient.ToolResultsMessage(results...)
	if err != nil {
		return err
	}
	messages = append(messages, toolTurn)

	turn2, err := chat.Dispatch(ctx, llmclient.LlmRequest{
		Model:     "claude-sonnet-4-6",
		Messages:  messages,
		MaxTokens: 256,
		Tools:     tools,
	})
	if err != nil {
		return err
	}
	fmt.Println(turn2.Text())
}
```

### Structured outputs (`json_schema`) & `DecodeJSON`

```go
type Location struct {
	City    string `json:"city"`
	Country string `json:"country"`
}

schema := map[string]any{
	"type":                 "object",
	"additionalProperties": false,
	"required":             []string{"city", "country"},
	"properties": map[string]any{
		"city":    map[string]any{"type": "string"},
		"country": map[string]any{"type": "string"},
	},
}

resp, err := chat.Dispatch(ctx, llmclient.LlmRequest{
	Model:     "gpt-6-luna",
	Messages:  []llmclient.Message{llmclient.UserMessage("Return Oslo as JSON.")},
	MaxTokens: 128,
	ResponseFormat: llmclient.ResponseFormatJSONSchema{
		Name:   "location",
		Schema: schema,
	},
})
if err != nil {
	return err
}

var loc Location
if err := resp.DecodeJSON(&loc); err != nil {
	return err
}
fmt.Printf("%s, %s\n", loc.City, loc.Country)
```

`DecodeJSON` reads the text of the final answer and is strict about it (empty, markdown-fenced or malformed JSON fails with a `parse` error; fences are never stripped) and then decodes into your value with `encoding/json`, so unknown fields are ignored and keys match case-insensitively. Constrain the shape with `additionalProperties: false` in the schema.

### Listing available models (`ListModels`)

```go
models, err := prov.ListModels(ctx)
if err != nil {
	return err
}
for _, m := range models {
	fmt.Println(m.ID, m.InputModalities, m.ReasoningEfforts) // nil: not published
}
```

### Calibrated decisions (`Decider`)

A `system_one` provider answers typed questions about one state with probabilities (TypeSafe's System One protocol, or a local server that speaks it). Pass `""` as the key for a keyless server on a loopback address. An `openrouter` provider gives out a `Decider` too, over OpenRouter's `/decisions` route, with its cost and receipt in `resp.UpstreamRoute`, and so does an `openai` provider, over OpenAI's `/v1/decisions` route, whose yes/no questions take no definitions of yes and no. On `openai` the state may also be a `PartsState`: texts, JSON values and images (`TextPart`, `JSONPart`, `ImagePart`) in the order given; an image alone is one part.

```go
prov, err := llmclient.SystemOne(os.Getenv("TYPESAFE_API_KEY"))
if err != nil {
	return err
}
defer prov.Close()

decider, ok := prov.Decider()
if !ok {
	return errors.New("the provider has no decider")
}
resp, err := decider.Decide(ctx, llmclient.DecisionRequest{
	Model: "laya",
	State: llmclient.TextState{Text: "My parcel arrived broken and I want my money back."},
	Questions: []llmclient.Question{
		llmclient.YesNoQuestion{ID: "refund", Instructions: "Does the customer ask for a refund?"},
		llmclient.ChoiceQuestion{ID: "topic", Instructions: "What is the message about?",
			Options: []llmclient.ChoiceOption{{Name: "delivery"}, {Name: "billing"}, {Name: "other"}}},
		llmclient.ScoreQuestion{ID: "urgency", Instructions: "How urgent is it?",
			Levels: []string{"low", "medium", "high"}},
	},
})
if err != nil {
	return err
}
for _, answer := range resp.Answers {
	switch a := answer.(type) {
	case llmclient.YesNoAnswer:
		if a.Probability != nil {
			fmt.Println(a.ID, *a.Probability)
		}
	case llmclient.ChoiceAnswer:
		if a.Choice != nil {
			fmt.Println(a.ID, *a.Choice, a.Probabilities)
		}
	case llmclient.ScoreAnswer:
		if a.Score != nil {
			fmt.Println(a.ID, *a.Score, a.Probabilities)
		}
	case llmclient.RefusedAnswer:
		fmt.Println(a.ID, "refused")
	}
}
```

Every field of an answer is what the provider sent (`nil` when it sent none); llm-client computes no probability of its own. A request is checked before any call: question ids, options, levels and the state's shape break the request as `configuration`.

### Cross-language cassette recording and replay

```go
recorder := llmclient.NewRecordingProvider(prov) // Close() on the recorder closes the wrapped provider too
defer recorder.Close()

recorded, _ := recorder.Chat() // prov's chat, whose unary replies the recorder keeps
liveResp, err := recorded.Dispatch(ctx, req)
if err != nil {
	return err
}
cassette := recorder.IntoCassette("weather-check")

// Replay deterministically offline using RFC 8785 (JCS) SHA-256 request digests:
replayer := llmclient.NewReplayProvider(llmclient.ProviderKindOpenAI, cassette)
defer replayer.Close()
replay, _ := replayer.Chat() // a ReplayProvider always has one
replayed, err := replay.Dispatch(ctx, req)
if err != nil {
	return err
}
fmt.Println(liveResp.Text(), replayed.Text())
```

### Multi-provider routing (`ProviderProfile` + `ResolveModelRoute`)

For applications with multiple provider profiles and a model catalog, use the canonical config-driven `ProviderProfile` + `ResolveModelRoute` + `CreateProvider` path:

```go
openaiProfile, err := llmclient.NewProviderProfile(llmclient.ProviderProfileParams{
	ID:   "openai-prod",
	Kind: llmclient.ProviderKindOpenAI,
})
if err != nil {
	return err
}

anthropicProfile, err := llmclient.NewProviderProfile(llmclient.ProviderProfileParams{
	ID:   "anthropic-prod",
	Kind: llmclient.ProviderKindAnthropic,
})
if err != nil {
	return err
}

catalog := []llmclient.ModelSpec{
	{
		Provider:      "openai",
		ID:            "gpt-6-luna",
		ContextWindow: 200000,
		MaxOutput:     16384,
		Capabilities:  llmclient.NewChatCapabilitySet(llmclient.CapabilityStreaming, llmclient.CapabilityToolUse),
	},
	{
		Provider:      "anthropic",
		ID:            "claude-sonnet-4-6",
		ContextWindow: 200000,
		MaxOutput:     16384,
		Capabilities:  llmclient.NewChatCapabilitySet(llmclient.CapabilityStreaming, llmclient.CapabilityToolUse),
	},
}

profiles := []*llmclient.ProviderProfile{openaiProfile, anthropicProfile}
if err := llmclient.RefuseAmbiguousRoutes(catalog, profiles); err != nil {
	return err
}

route, err := llmclient.ResolveModelRoute("claude-sonnet-4-6", catalog, profiles)
if err != nil {
	return err
}

cred, err := llmclient.NewAPIKeyCredential(os.Getenv("ANTHROPIC_API_KEY"))
if err != nil {
	return err
}
defer cred.Close()

routedProv, err := llmclient.CreateProvider(anthropicProfile, cred, llmclient.DefaultClientOptions())
if err != nil {
	return err
}
defer routedProv.Close()
fmt.Println(route.ProfileID, route.CanonicalModel, routedProv.Name())
```

To keep the catalog in step with a platform, compare the output of `list_models()` with it: `llmclient.ReconcileCatalog(kind, catalog, listed)` is pure and returns `CatalogReconciliation{Uncataloged, Unlisted}`, the listed models your catalog lacks and the cataloged models the platform did not list.

### Base URLs and `openai_compatible`

- `openai_compatible` (generic / local loopback) **appends `/v1/chat/completions`** (and `/v1/models` for `ListModels`) to `base_url` (e.g., `base_url: "http://127.0.0.1:11434"` dispatches to `POST http://127.0.0.1:11434/v1/chat/completions`).
- `openai_compatible` with `api_version` + `deployment` (Azure OpenAI) dispatches to `POST {base_url}/openai/deployments/{deployment}/chat/completions?api-version={api_version}` (and `GET {base_url}/openai/models?api-version={api_version}`).
- `openai` defaults to `https://api.openai.com` and appends `/v1/responses` and `/v1/models`.
- `anthropic` defaults to `https://api.anthropic.com` and appends `/v1/messages` and `/v1/models?limit=1000`.
- `gemini` defaults to `https://generativelanguage.googleapis.com` (or `https://{location}-aiplatform.googleapis.com` / `https://aiplatform.googleapis.com` for Vertex `location: "global"`). `ListModels` uses `/v1beta/models?pageSize=1000` on Gemini Developer API and fails closed with `ErrKindConfiguration` on Gemini Vertex (`gcp_adc`).
- `openrouter` defaults to `https://openrouter.ai/api/v1` and appends `/chat/completions` and `/models`.

### Lifecycle and observability

- Always call `defer prov.Close()` (and `defer cred.Close()` when constructing `ProviderCredential` directly) to wipe secret byte slices in-place and release idle connections.
- Failed attempts go through `ClientOptions.RetryPolicy`. Left `nil` it is `RateLimitRetry` with its defaults (`DefaultRetryParams()`): only a `429` with `RateLimitReason` `rate` is retried, at most 6 times, waiting the vendor's `retry-after-ms` or `Retry-After` hint (a hint over 60 s ends the call at once), else equal-jitter backoff from 0.5 s to 8 s. `NewResilientRetry` also retries `5xx`, overload and transport errors before a `2xx` head (opt-in: a request ended by a `5xx` or a connection reset may already have run at the vendor, and been billed, and it is sent again), within `MaxElapsed` (`DefaultMaxElapsed`, 120 s) and a retry budget (`DefaultRetryBudgetParams()`: 500 tokens, 5 taken by each retry of a `5xx`, overload or transport error, 1 given back by each `2xx` head, never above 500; a `429` rate limit retry takes nothing; `RetryCost` 0 turns it off), so that an outage makes calls fail at once instead of multiplying the load; the budget belongs to the policy value and is shared by every call and provider that uses it. `NoRetry{}` never retries; a type with a `Decide(RetryContext) RetryDecision` method is your own policy, and it also gets an `OnSuccess(CallInfo)` call for each attempt with a `2xx` head when it implements `SuccessRecorder`. A `429` for spent credit or a spend limit ends at once as `rate_limited` with `RateLimitReason` `quota`. Unlike a `ClientOptions` timeout, a zero `RetryParams` or `RetryBudgetParams` field is a real value, not the default: `MaxRetries` 0 makes one attempt and `MaxRetryAfter` 0 stops on every vendor delay hint above 0. Start from `DefaultRetryParams()` and change the fields you need:

  ```go
  params := llmclient.DefaultRetryParams()
  params.MaxRetries = 2
  policy, err := llmclient.NewRateLimitRetry(params)
  if err != nil {
  	return err
  }
  opts := llmclient.DefaultClientOptions()
  opts.RetryPolicy = policy
  prov, err := llmclient.OpenAI(os.Getenv("OPENAI_API_KEY"), llmclient.WithClientOptions(opts))
  ```
- Set `ClientOptions.Limiter` to admit each attempt: `NewAimdLimiter(DefaultAimdParams())` keeps an additive-increase, multiplicative-decrease concurrency limit per profile and model, starting at its maximum (64), cuts it only on a `429` rate limit (a `5xx` or overload answer only frees its place) and pauses for a vendor's delay hint; its refusal is `rate_limited` with `RateLimitReason` `limiter`. One limiter may be shared by several providers. Its rules are the clock-driven `AimdCore`.
- Set `ClientOptions.Observer` to an `LlmObserver` to see every HTTP attempt (status, duration, safe response headers, the wait the retry policy chose before a retry, the time queued in a `Limiter`) and how each call ended (outcome, duration, attempts, time to first output chunk, error kind); both methods are synchronous, must not block, and a panic in one is recovered and never changes the call. With no observer the client emits nothing and never touches `slog.Default()`.
- For a server with a certificate from a private authority, `ClientOptions.TrustAnchorsPEM` is PEM text with the only authorities the provider trusts, and `ClientOptions.ClientIdentity` (`NewClientIdentity(certificateChainPEM, privateKeyPEM)`) is what it presents to a server that asks for a client certificate; close the identity once the provider is built. `ClientOptions.TraceContext` gives each HTTP attempt its W3C `traceparent` and `tracestate` headers from the `context.Context` of the call; it must not block.

## Verification

```bash
gofmt -l .
go vet ./...
go test -v -race -count=1 ./...
```

## Live Smoke Test

The smoke harness in `live_smoke_test.go` runs its checks in order (`unary_text`, `stream_text`, `tool_roundtrip`, `structured_output`, `prompt_cache` for Anthropic, OpenAI and Gemini, `list_models`, then the Anthropic, OpenAI and Gemini edge checks, and OpenRouter's in the live test) against every configured provider:

- **Offline loopback self-test (`TestSmokeHarnessLoopbackSelfTest`):** Runs during `go test -race ./...` outside CI (it is skipped when `CI` is set), verifying all six vendor protocols (`openai`, `gemini`, `anthropic`, `openrouter`, `azure`, `compat`) against `tck/server` using `tck/smoke-selftest`.
- **Opt-in live vendor test (`TestLiveVendorSmoke`):** Skipped unless `LLM_CLIENT_LIVE_SMOKE=1` is set (for example via `just smoke-go`).

```bash
LLM_CLIENT_LIVE_SMOKE=1 go test -v -race -count=1 -run TestLiveVendorSmoke ./...
```

Configure one or more vendors via environment variables (set `SMOKE_REQUIRE_ANY=1` to fail when none are configured; `just smoke-go` sets it for you):

| Target | Required env vars | Optional env vars |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | `SMOKE_OPENAI_MODEL` (`gpt-6-luna`), `SMOKE_OPENAI_BASE_URL` |
| `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `SMOKE_GEMINI_MODEL` (`gemini-3.5-flash-lite`), `SMOKE_GEMINI_BASE_URL` |
| `anthropic` | `ANTHROPIC_API_KEY` | `SMOKE_ANTHROPIC_MODEL` (`claude-haiku-5-5`), `SMOKE_ANTHROPIC_BASE_URL` |
| `openrouter` | `OPENROUTER_API_KEY` | `SMOKE_OPENROUTER_MODEL` (`openai/gpt-6-luna`), `SMOKE_OPENROUTER_BASE_URL` |
| `azure` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` | `SMOKE_AZURE_API_VERSION` (`2025-04-01-preview`), `SMOKE_AZURE_MODEL` (deployment) |
| `compat` | `SMOKE_COMPAT_BASE_URL`, `SMOKE_COMPAT_MODEL` | `SMOKE_COMPAT_API_KEY` |
