# `llm-client` (Go)

Zero-dependency Go 1.26+ client implementing the `llm-client` v0.1 specification across five wire protocols (`openai`, `openai_compatible` / Azure / local loopback, `gemini` / Vertex AI, `anthropic`, and `openrouter`).

- **Module:** `github.com/descoped/llm-client/go`
- **Dependencies:** Standard library only (zero external runtime dependencies)
- **Safety:** Closed sum types, fail-closed strict JSON decoding, non-loopback `http://` refusal, no automatic HTTP redirect following, secret redaction across `String`/`GoString`/`Format`/`LogValue`/`MarshalJSON`/`MarshalText`, and in-place secret zeroing on `Close()`.

## Quickstart

### Unary completion

```go
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	llmclient "github.com/descoped/llm-client/go"
)

func main() {
	credRef := "openai-key"
	profile, err := llmclient.NewProviderProfile(llmclient.ProviderProfileParams{
		ID:            "openai-prod",
		Kind:          llmclient.ProviderKindOpenAI,
		CredentialRef: &credRef,
	})
	if err != nil {
		log.Fatal(err)
	}

	cred, err := llmclient.NewAPIKeyCredential(os.Getenv("OPENAI_API_KEY"))
	if err != nil {
		log.Fatal(err)
	}
	defer cred.Close()

	prov, err := llmclient.CreateProvider(profile, cred, llmclient.DefaultClientOptions())
	if err != nil {
		log.Fatal(err)
	}
	defer prov.Close()

	resp, err := prov.Dispatch(context.Background(), llmclient.LlmRequest{
		Model: "gpt-5.4",
		Messages: []llmclient.Message{
			llmclient.SystemMessage("Answer concisely."),
			llmclient.UserMessage("What is the capital of Norway?"),
		},
		MaxTokens: 64,
	})
	if err != nil {
		log.Fatal(err)
	}
	for _, block := range resp.Content {
		if tb, ok := block.(llmclient.TextBlock); ok {
			fmt.Println(tb.Text)
		}
	}
}
```

### Streaming with `iter.Seq2` and `StreamAggregator`

```go
stream, err := prov.DispatchStream(ctx, req)
if err != nil {
	return err
}
defer stream.Close()

agg := llmclient.NewStreamAggregator()
for chunk, err := range stream.All() {
	if err != nil {
		return err
	}
	if td, ok := chunk.(llmclient.TextDeltaChunk); ok {
		fmt.Print(td.Text)
	}
	if err := agg.Push(chunk); err != nil {
		return err
	}
}
resp, err := agg.Finalize()
```

### Tool calling

```go
req := llmclient.LlmRequest{
	Model:     "gpt-5.4",
	Messages:  []llmclient.Message{llmclient.UserMessage("Weather in Oslo?")},
	MaxTokens: 128,
	Tools: []llmclient.ToolDefinition{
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
	},
	ToolChoice: llmclient.ToolChoiceAuto{},
}
```

### Structured outputs (`json_schema`)

```go
schema := map[string]any{
	"type":                 "object",
	"additionalProperties": false,
	"required":             []string{"city", "country"},
	"properties": map[string]any{
		"city":    map[string]any{"type": "string"},
		"country": map[string]any{"type": "string"},
	},
}

req := llmclient.LlmRequest{
	Model:     "gpt-5.4",
	Messages:  []llmclient.Message{llmclient.UserMessage("Return Oslo as JSON.")},
	MaxTokens: 128,
	ResponseFormat: llmclient.ResponseFormatJSONSchema{
		Name:   "location",
		Schema: schema,
	},
}
```

### Cross-language cassette recording and replay

```go
recorder := llmclient.NewRecordingProvider(prov)
defer recorder.Close()

resp, err := recorder.Dispatch(ctx, req)
if err != nil {
	return err
}
cassette := recorder.IntoCassette("weather-check")

// Replay deterministically offline using RFC 8785 (JCS) SHA-256 request digests:
replayer := llmclient.NewReplayProvider(llmclient.ProviderKindOpenAI, cassette)
defer replayer.Close()
replayed, err := replayer.Dispatch(ctx, req)
```

### Base URLs and `openai_compatible`

- `openai_compatible` (generic / local loopback) **appends `/v1/chat/completions`** to `base_url` (e.g., `base_url: "http://127.0.0.1:11434"` dispatches to `POST http://127.0.0.1:11434/v1/chat/completions`).
- `openai_compatible` with `api_version` + `deployment` (Azure OpenAI) dispatches to `POST {base_url}/openai/deployments/{deployment}/chat/completions?api-version={api_version}`.
- `openai` defaults to `https://api.openai.com` and appends `/v1/responses`.
- `anthropic` defaults to `https://api.anthropic.com` and appends `/v1/messages`.
- `gemini` defaults to `https://generativelanguage.googleapis.com` (or `https://{location}-aiplatform.googleapis.com` / `https://aiplatform.googleapis.com` for Vertex `location: "global"`).
- `openrouter` defaults to `https://openrouter.ai/api/v1` and appends `/chat/completions`.

### Lifecycle and logging

- Always call `defer prov.Close()` and `defer cred.Close()` to wipe secret byte slices in-place and release idle connections.
- Pass an optional `*slog.Logger` in `ClientOptions.Logger` to log safe diagnostic response headers (`retry-after`, `request-id`, `x-request-id`, `anthropic-request-id`, `x-ratelimit*`, `anthropic-ratelimit*`) at `slog.LevelDebug`. When `Logger` is `nil`, the client emits no logs and never accesses `slog.Default()`.

## Verification

```bash
gofmt -l .
go vet ./...
go test -v -race -count=1 ./...
```

## Live Smoke Test

The smoke harness in `live_smoke_test.go` runs four sequential checks (`unary_text`, `stream_text`, `tool_roundtrip`, `structured_output`) against every configured provider:

- **Offline loopback self-test (`TestSmokeHarnessLoopbackSelfTest`):** Always runs during `go test -race ./...`, verifying all six vendor protocols (`openai`, `gemini`, `anthropic`, `openrouter`, `azure`, `compat`) against `tck/server` using `tck/smoke-selftest`.
- **Opt-in live vendor test (`TestLiveVendorSmoke`):** Skipped unless `LLM_CLIENT_LIVE_SMOKE=1` is set (for example via `just smoke-go`).

```bash
LLM_CLIENT_LIVE_SMOKE=1 go test -v -race -count=1 -run TestLiveVendorSmoke ./...
```

Configure one or more vendors via environment variables (set `SMOKE_REQUIRE_ANY=1` to fail when none are configured):

| Target | Required env vars | Optional env vars |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | `SMOKE_OPENAI_MODEL` (`gpt-6-luna`), `SMOKE_OPENAI_BASE_URL` |
| `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `SMOKE_GEMINI_MODEL` (`gemini-3.5-flash-lite`), `SMOKE_GEMINI_BASE_URL` |
| `anthropic` | `ANTHROPIC_API_KEY` | `SMOKE_ANTHROPIC_MODEL` (`claude-sonnet-4-6`), `SMOKE_ANTHROPIC_BASE_URL` |
| `openrouter` | `OPENROUTER_API_KEY` | `SMOKE_OPENROUTER_MODEL` (`openai/gpt-6-luna`), `SMOKE_OPENROUTER_BASE_URL` |
| `azure` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` | `SMOKE_AZURE_API_VERSION` (`2025-04-01-preview`), `SMOKE_AZURE_MODEL` (deployment) |
| `compat` | `SMOKE_COMPAT_BASE_URL`, `SMOKE_COMPAT_MODEL` | `SMOKE_COMPAT_API_KEY` |
