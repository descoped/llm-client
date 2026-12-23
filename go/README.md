# `llm-client` (Go)

Zero-dependency Go 1.26+ client implementing the `llm-client` v0.3 specification for six provider kinds: `openai`,
`openai_compatible` (including Azure OpenAI and local servers), `gemini` (including Vertex AI), `anthropic`,
`openrouter`, and `system_one` (decisions only).

- **Module:** `github.com/descoped/llm-client/go`
- **Dependencies:** Standard library only (zero external runtime dependencies)
- **Safety:** Closed sum types, strict JSON decoding that fails closed, rejection of non-loopback `http://` base URLs,
  no HTTP redirects, secret redaction in `String`, `GoString`, `Format` and `LogValue`, `MarshalJSON` and `MarshalText`
  that always return an error, and in-place secret zeroing on `Close()`.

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

A `Provider` is the connection to one configured endpoint: its profile, its credential and the HTTP egress. Apart from
`ListModels` it sends no requests itself. It exposes its call interfaces through `Chat()`, `Embedder()`,
`Transcriber()`, `ImageGenerator()`, `SpeechGenerator()` and `Decider()`. Each accessor returns `false` as its second
value when the provider does not support the operation; every adapter except `system_one` exposes a `Chat`. The call
interfaces share the provider's credential, limiter, retry policy, timeouts and observer. After the provider is closed,
new calls through them fail with `configuration`.

All eight direct vendor factories (`OpenAI`, `Gemini`, `GeminiVertex`, `Anthropic`, `OpenRouter`, `SystemOne`,
`OpenAICompatible`, `AzureOpenAI`) construct a validated `ProviderProfile` and `ProviderCredential` internally and
accept `WithClientOptions(...)`. `WithBaseURL(...)` applies to the six factories with a default vendor endpoint
(`OpenAI`, `Gemini`, `GeminiVertex`, `Anthropic`, `OpenRouter`, `SystemOne`); `OpenAICompatible` and `AzureOpenAI`
accept their URL as a positional argument and reject `WithBaseURL` with a `configuration` error. The API key is a Go
`string` that remains in caller memory; `Close()` wipes only the library's copy of the secret.

The snippets below are abridged (they omit imports and `main`); the compile-checked versions are in
`readme_quickstart_test.go`.

```go
// Keyless local server such as Ollama or vLLM (pass "" as apiKey):
local, err := llmclient.OpenAICompatible("http://127.0.0.1:11434", "")

// Gemini Developer API or Anthropic:
gemini, err := llmclient.Gemini(os.Getenv("GEMINI_API_KEY"))
claude, err := llmclient.Anthropic(os.Getenv("ANTHROPIC_API_KEY"))
```

### Streaming with `CollectStream`

`CollectStream` drains a `*ChunkStream` through the normative `StreamAggregator`, invokes `onChunk` only after the
aggregator accepts a chunk, and always closes the stream, also on error:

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

`resp.ToAssistantMessage()` replays every assistant block verbatim, including opaque thinking signatures, redacted
thinking and tool call signatures. Return the results in a single `user` turn with `ToolResultMessage` or
`ToolResultsMessage`:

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

`DecodeJSON` strictly parses the text of the final answer: empty, Markdown-fenced or malformed JSON fails with a `parse`
error, and fences are never stripped. It then decodes into the destination with `encoding/json`, which ignores unknown
fields and matches keys case-insensitively. Set `additionalProperties: false` in the schema to exclude unknown fields.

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

`Decide` evaluates typed questions about one state and returns probabilities. Three provider kinds expose a `Decider`:

- `system_one` implements TypeSafe's System One decision protocol, at TypeSafe or on a local server. Pass `""` as the
  key for a keyless server on a loopback address.
- `openrouter` uses OpenRouter's `/decisions` route and reports the settled cost and receipt in `resp.UpstreamRoute`.
- `openai` uses OpenAI's `/v1/decisions` route. Its yes/no questions do not support definitions of yes and no. It also
  accepts a `parts` state (`PartsState`): text, JSON and image parts (`TextPart`, `JSONPart`, `ImagePart`) in the given
  order. To send a single image, use a `parts` state with one part.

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

Every field of an `Answer` holds the value the provider reported, or `nil` when it is absent; llm-client derives no
probabilities. Preflight validates question ids, options, levels and the state before any network call and fails with
`configuration`.

### Cross-language cassette recording and replay

```go
recorder := llmclient.NewRecordingProvider(prov) // recorder.Close() also closes the wrapped provider
defer recorder.Close()

recorded, _ := recorder.Chat() // prov's chat; the recorder stores its successful unary responses
liveResp, err := recorded.Dispatch(ctx, req)
if err != nil {
	return err
}
cassette := recorder.IntoCassette("weather-check")

// Replay offline, matched by RFC 8785 (JCS) SHA-256 request digest:
replayer := llmclient.NewReplayProvider(llmclient.ProviderKindOpenAI, cassette)
defer replayer.Close()
replay, _ := replayer.Chat() // a ReplayProvider always exposes a Chat
replayed, err := replay.Dispatch(ctx, req)
if err != nil {
	return err
}
fmt.Println(liveResp.Text(), replayed.Text())
```

### Multi-provider routing (`ProviderProfile` + `ResolveModelRoute`)

For applications with multiple provider profiles and a model catalog, resolve the route with `ResolveModelRoute` and
construct the provider from its `ProviderProfile` with `CreateProvider`:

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

`llmclient.ReconcileCatalog(kind, catalog, listed)` compares the catalog with the output of `ListModels`. It is a pure
function and returns `CatalogReconciliation{Uncataloged, Unlisted}`: the listed models missing from the catalog, and the
cataloged models missing from the list.

### Base URLs and `openai_compatible`

- `openai_compatible` (generic endpoints and local servers) **appends `/v1/chat/completions`** (and `/v1/models` for
  `ListModels`) to `base_url`. For example, `http://127.0.0.1:11434` dispatches to
  `POST http://127.0.0.1:11434/v1/chat/completions`.
- `openai_compatible` with `api_version` and `deployment` (Azure OpenAI) dispatches to
  `POST {base_url}/openai/deployments/{deployment}/chat/completions?api-version={api_version}` (and
  `GET {base_url}/openai/models?api-version={api_version}`).
- `openai` defaults to `https://api.openai.com` and appends `/v1/responses` and `/v1/models`.
- `anthropic` defaults to `https://api.anthropic.com` and appends `/v1/messages` and `/v1/models?limit=1000`.
- `gemini` defaults to `https://generativelanguage.googleapis.com` (or `https://{location}-aiplatform.googleapis.com` /
  `https://aiplatform.googleapis.com` for Vertex `location: "global"`). `ListModels` uses `/v1beta/models?pageSize=1000`
  on the Gemini Developer API and fails closed with `ErrKindConfiguration` on Vertex AI (`gcp_adc`).
- `openrouter` defaults to `https://openrouter.ai/api/v1` and appends `/chat/completions` and `/models`.

### Lifecycle and observability

- Always call `defer prov.Close()` (and `defer cred.Close()` when constructing `ProviderCredential` directly) to zero
  the secret byte slices in place and release idle connections.
- `ClientOptions.RetryPolicy` decides whether a failed attempt is retried; see [Retry policies](#retry-policies).
- `ClientOptions.Limiter` admits each attempt. `NewAimdLimiter(DefaultAimdParams())` maintains an additive-increase,
  multiplicative-decrease (AIMD) concurrency limit per profile and model, with an initial and maximum limit of 64. It
  decreases the limit only on a `429` rate limit and pauses admission for a vendor delay hint; a `5xx` or overload
  response only releases the permit. A rejected attempt fails as `rate_limited` with `RateLimitReason` `limiter`.
  Several providers can share one limiter. `AimdCore` exposes the same algorithm as a state machine driven by a
  caller-supplied clock.
- `ClientOptions.Observer` accepts an `LlmObserver`. `OnAttemptEnd` reports every HTTP attempt: status, duration, safe
  response headers, the retry delay chosen by the policy, and the time queued in a `Limiter`. `OnCallEnd` reports the
  outcome, duration, attempts, time to first output chunk and error kind of each call. Both methods are synchronous and
  must not block. A panic in either is recovered and never affects the call. Without an observer the client emits no
  telemetry and never writes to `slog.Default()`.
- `ClientOptions.TrustAnchorsPEM` replaces the default root certificates with the given CA certificates in PEM form, for
  a server with a certificate from a private CA. `ClientOptions.ClientIdentity`
  (`NewClientIdentity(certificateChainPEM, privateKeyPEM)`) configures the client certificate for mutual TLS (mTLS);
  close the identity after the provider is constructed.
- `ClientOptions.TraceContext` propagates W3C Trace Context. The callback receives the `context.Context` of the call,
  runs once per HTTP attempt, and supplies the `traceparent` and `tracestate` headers. It must not block.

### Retry policies

- `RateLimitRetry` is the default when `ClientOptions.RetryPolicy` is `nil`, with `DefaultRetryParams()`. It retries
  only a `429` with `RateLimitReason` `rate`, at most 6 times. It waits for the vendor's `retry-after-ms` or
  `Retry-After` hint, or applies equal-jitter backoff from 0.5 s to 8 s when there is no hint. A hint over 60 s fails
  the call immediately.
- `NewResilientRetry` also retries `5xx`, overload and transport errors before `2xx` response headers arrive, within
  `MaxElapsed` (`DefaultMaxElapsed`, 120 s) and a retry budget. It is opt-in because the vendor may already have
  executed and billed a request that ended in a `5xx` or a connection reset, and the policy sends it again.
- `NoRetry{}` never retries.
- A custom policy implements `Decide(RetryContext) RetryDecision`. If it also implements `SuccessRecorder`, it receives
  `OnSuccess(CallInfo)` for each attempt that receives `2xx` response headers.

A `429` that reports exhausted credit or a spend limit is never retried and surfaces as `rate_limited` with
`RateLimitReason` `quota`.

The retry budget (`DefaultRetryBudgetParams()`) starts at its capacity of 500 tokens. Each retry of a `5xx`, overload or
transport error consumes 5 tokens, and each attempt that receives `2xx` response headers adds 1, up to the capacity. A
retry of a `429` rate limit consumes none, and `RetryCost` 0 disables the budget. During an outage, calls fail
immediately once the budget is exhausted instead of multiplying the load. The budget belongs to the policy value and is
shared by every call and provider that uses it.

Unlike a `ClientOptions` timeout, a zero `RetryParams` or `RetryBudgetParams` field is a literal value, not the default:
`MaxRetries` 0 makes one attempt, and `MaxRetryAfter` 0 stops on every vendor delay hint above 0. Start from
`DefaultRetryParams()` and override specific fields:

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

## Verification

```bash
gofmt -l .
go vet ./...
go test -v -race -count=1 ./...
```

## Live smoke test

For each target except `system_one`, the smoke harness in `live_smoke_test.go` runs these checks in order: `unary_text`,
`stream_text`, `tool_roundtrip`, `structured_output`, `prompt_cache` (Anthropic, OpenAI and Gemini) and `list_models`.
The edge checks for Anthropic, OpenAI and Gemini follow, and in the live test also those for OpenRouter. The
`system_one` target runs a decisions check only.

- **Offline loopback self-test (`TestSmokeHarnessLoopbackSelfTest`):** Runs during `go test -race ./...` outside CI (it
  is skipped when `CI` is set), covering every target in the table below against `tck/server` with the scenarios in
  `tck/smoke-selftest`.
- **Opt-in live vendor test (`TestLiveVendorSmoke`):** Skipped unless `LLM_CLIENT_LIVE_SMOKE=1` is set (for example via
  `just smoke-go`).

```bash
LLM_CLIENT_LIVE_SMOKE=1 go test -v -race -count=1 -run TestLiveVendorSmoke ./...
```

Configure one or more vendors via environment variables (set `SMOKE_REQUIRE_ANY=1` to fail when none are configured;
`just smoke-go` sets it automatically):

| Target | Required environment variables | Optional environment variables |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | `SMOKE_OPENAI_MODEL` (`gpt-6-luna`), `SMOKE_OPENAI_BASE_URL` |
| `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `SMOKE_GEMINI_MODEL` (`gemini-3.5-flash-lite`), `SMOKE_GEMINI_BASE_URL` |
| `anthropic` | `ANTHROPIC_API_KEY` | `SMOKE_ANTHROPIC_MODEL` (`claude-haiku-5-5`), `SMOKE_ANTHROPIC_BASE_URL` |
| `openrouter` | `OPENROUTER_API_KEY` | `SMOKE_OPENROUTER_MODEL` (`openai/gpt-6-luna`), `SMOKE_OPENROUTER_BASE_URL` |
| `azure` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` | `SMOKE_AZURE_API_VERSION` (`2025-04-01-preview`), `SMOKE_AZURE_MODEL` (deployment) |
| `compat` | `SMOKE_COMPAT_BASE_URL`, `SMOKE_COMPAT_MODEL` | `SMOKE_COMPAT_API_KEY`, `SMOKE_COMPAT_EMBEDDING_MODEL`, `SMOKE_COMPAT_TRANSCRIPTION_MODEL`, `SMOKE_COMPAT_SPEECH_MODEL` |
| `system_one` | `SMOKE_SYSTEM_ONE_BASE_URL`, `SMOKE_SYSTEM_ONE_MODEL` | `SMOKE_SYSTEM_ONE_API_KEY` |
