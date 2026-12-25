---
title: Go
description: >-
  Go 1.26 idioms and runnable examples for providers, requests, tools, reasoning, structured output, streaming,
  errors, retries, limiters, cancellation, and observers.
order: 29
section: Languages
---

# Go

The Go module (`github.com/descoped/llm-client/go`) targets Go 1.26 and uses the standard library with zero external
runtime dependencies.

## Installation

`github.com/descoped/llm-client/go` is served through the Go module proxy and indexed on
[pkg.go.dev](https://pkg.go.dev/github.com/descoped/llm-client/go).

```sh
go get github.com/descoped/llm-client/go@latest
```

Import the package as `llmclient`.

```go
import llmclient "github.com/descoped/llm-client/go"
```

## Provider lifecycle

See [Providers](providers.md), [Credentials](credentials.md), and [Secrets](secrets.md) for wire protocols, profile
validation, and credential rules.

Direct factories (`OpenAI`, `Gemini`, `GeminiVertex`, `Anthropic`, `OpenRouter`, `OpenAICompatible`, `AzureOpenAI`, and
`SystemOne`) accept variadic `DirectOption` functions (`WithBaseURL` and `WithClientOptions`). `OpenAICompatible` and
`AzureOpenAI` accept their endpoint as a positional argument and reject `WithBaseURL` with `ErrKindConfiguration`.

Always call `defer provider.Close()`, and `defer cred.Close()` on standalone credentials. `Close` zeroes the library's
`[]byte` copy of the secret in place with `clear`, and a provider also closes its idle connections. The original Go
`string` remains in caller memory. Both `ProviderCredential` and concrete providers emit redacted forms through
`String`, `GoString`, `Format`, and `LogValue`, and reject `MarshalJSON` and `MarshalText`.

```go
prov, err := llmclient.OpenAI(
    os.Getenv("OPENAI_API_KEY"),
    llmclient.WithBaseURL(baseURL),
    llmclient.WithClientOptions(llmclient.ClientOptions{
        UnaryDeadline: 30 * time.Second,
    }),
)
if err != nil {
    return err
}
defer prov.Close()
```

For config-driven setup, pass the results of `NewProviderProfile` and a credential constructor to `CreateProvider`.

```go
profile, err := llmclient.NewProviderProfile(llmclient.ProviderProfileParams{
    ID:   "openai-prod",
    Kind: llmclient.ProviderKindOpenAI,
})
if err != nil {
    return err
}
cred, err := llmclient.NewAPIKeyCredential(os.Getenv("OPENAI_API_KEY"))
if err != nil {
    return err
}
defer cred.Close()

prov, err := llmclient.CreateProvider(profile, cred, llmclient.DefaultClientOptions())
if err != nil {
    return err
}
defer prov.Close()
```

## ClientOptions zero-value semantics

See [Retries and timeouts](retries-and-timeouts.md) for default durations and retry rules.

`ClientOptions` uses `time.Duration` fields (`ConnectTimeout`, `UnaryDeadline`, `AwaitingResponse`, and `StreamIdle`).
Zero durations fall back to their normative defaults; negative durations fail with `ErrKindConfiguration`. A nil
`RetryPolicy` defaults to `RateLimitRetry`, and a nil `Limiter` disables admission control; see
[Retries and limiters](#retries-and-limiters).

## Requests and responses

See [Requests](requests.md), [Responses](responses.md), and [Structured output](structured-output.md) for the request
and response contracts.

Build requests as `LlmRequest` struct literals with `MaxTokens` (`uint32`) and message helpers (`SystemMessage`,
`UserMessage`, `AssistantMessage`, `ToolResultMessage`, `ToolErrorMessage`, and `ToolResultsMessage`). Pass sealed
interfaces (`ContentBlock`, `MediaSource`, `ToolChoice`, and `ResponseFormat`) as struct values rather than pointers,
because pointer variants fail preflight with `ErrKindConfiguration`. Any `Message.Role` other than `RoleSystem`,
`RoleUser`, or `RoleAssistant` (including the zero value `""`) or any `Reasoning` value outside the `ReasoningEffort`
constants fails preflight validation with `ErrKindConfiguration`. Schemas (`ToolDefinition.InputSchema`,
`ResponseFormatJSONSchema.Schema`) are sent as their marshaled JSON, so maps, structs, and `json.RawMessage` are all
accepted. A model generates properties in schema order, and `encoding/json` marshals map keys in sorted order. Use a
`json.RawMessage` or a struct when property order matters, such as reasoning before the answer.

`prov.Chat()` returns `(Chat, bool)`. `Chat` declares `Dispatch`, `DispatchStream`, `Capabilities`, and
`MinOutputTokens`; the `bool` is `false` when the provider does not support chat. Every adapter except `system_one`
exposes a `Chat`. See [Providers](providers.md). The examples below use `chat` for this value.

Read responses with `reply.Text()`, `reply.Thinking()`, `reply.ToolUses()`, `reply.DecodeJSON(&dst)`, and
`reply.ToAssistantMessage()`. `DecodeJSON` passes the text of the
[final answer](structured-output.md#strict-json-parsing) to `encoding/json.Unmarshal` without stripping markdown fences
and returns `ErrKindParse` on invalid JSON.

`json.Marshal` serializes a request, a response, a chunk, a `ModelSpec` or a `ModelInfo` to its
[JSON form](responses.md#json-form), and `json.Unmarshal` deserializes it. The chunk unions are interfaces, which
`json.Unmarshal` cannot decode; use `UnmarshalStreamingChunk` or `UnmarshalSpeechChunk`.

```go
type Answer struct {
    OK     bool `json:"ok"`
    Answer int  `json:"answer"`
}

req := llmclient.LlmRequest{
    Model: "gpt-6-luna",
    Messages: []llmclient.Message{
        llmclient.SystemMessage("Answer as JSON."),
        llmclient.UserMessage("What is the answer?"),
    },
    MaxTokens: 128,
    ResponseFormat: llmclient.ResponseFormatJSONSchema{
        Name: "smoke_answer",
        Schema: map[string]any{
            "type":                 "object",
            "additionalProperties": false,
            "required":             []string{"ok", "answer"},
            "properties": map[string]any{
                "ok":     map[string]any{"type": "boolean"},
                "answer": map[string]any{"type": "integer"},
            },
        },
    },
}

chat, ok := prov.Chat()
if !ok {
    return errors.New("the provider has no chat")
}
reply, err := chat.Dispatch(ctx, req)
if err != nil {
    return err
}

var ans Answer
if err := reply.DecodeJSON(&ans); err != nil {
    return err
}
history := append(req.Messages, reply.ToAssistantMessage())
fmt.Printf("text=%s ok=%v answer=%d turns=%d\n", reply.Text(), ans.OK, ans.Answer, len(history))
```

Output from a `ReplayProvider` seeded with `{"ok":true,"answer":42}`:

```text
text={"ok":true,"answer":42} ok=true answer=42 turns=3
```

## Tool use

See [Tool use](tool-use.md) for tool choice, tool-loop mechanics, and preflight validation.

`ToolDefinition` holds `Name`, `Description`, and `InputSchema`; `Strict` and `DeferLoading` are optional `*bool`
pointers. `ToolChoice` accepts `ToolChoiceAuto{}`, `ToolChoiceNone{}`, `ToolChoiceRequired{}`, or
`ToolChoiceTool{Name: ...}`. `reply.ToolUses()` returns `[]ToolUseBlock`, with each call's `Input` as `map[string]any`.

`ToolResultsMessage(results...)` accepts `ToolResultBlock` values and returns `(Message, error)`, failing with
`ErrKindConfiguration` if empty. `ToolResultBlock.Media` carries `ImageBlock` and `DocumentBlock` values, while `Data`
holds provider-specific fields as `map[string]any`. Type-switch on `reply.FinishReason` to detect truncated responses
(`FinishReasonMaxTokens`, `FinishReasonFiltered`) that may omit trailing tool calls, and `FinishReasonMalformedOutput`;
see [truncated tool calls](tool-use.md#wire-and-replay-guarantees).

```go
weather := llmclient.ToolDefinition{
    Name:        "get_weather",
    Description: "Return current weather for a city.",
    InputSchema: map[string]any{
        "type":                 "object",
        "additionalProperties": false,
        "required":             []string{"city"},
        "properties":           map[string]any{"city": map[string]any{"type": "string"}},
    },
}
messages := []llmclient.Message{llmclient.UserMessage("What is the weather in Oslo?")}
for range 5 {
    reply, err := chat.Dispatch(ctx, llmclient.LlmRequest{
        Model:      "gpt-6-luna",
        Messages:   messages,
        MaxTokens:  128,
        Tools:      []llmclient.ToolDefinition{weather},
        ToolChoice: llmclient.ToolChoiceAuto{},
    })
    if err != nil {
        return err
    }
    calls := reply.ToolUses()
    if len(calls) == 0 {
        fmt.Printf("%s\nfinish=%s\n", reply.Text(), reply.FinishReason.FinishReasonKind())
        return nil
    }
    switch reply.FinishReason.(type) {
    case llmclient.FinishReasonMaxTokens, llmclient.FinishReasonFiltered:
        return fmt.Errorf("reply cut short (%s): a call may be missing", reply.FinishReason.FinishReasonKind())
    case llmclient.FinishReasonMalformedOutput:
        return errors.New("the output is malformed: run none of its calls")
    }
    results := make([]llmclient.ToolResultBlock, 0, len(calls))
    for _, call := range calls {
        fmt.Printf("tool_call=%s id=%s input=%v\n", call.Name, call.ID, call.Input)
        result := llmclient.ToolResultBlock{ToolUseID: call.ID}
        switch call.Name {
        case "get_weather":
            result.Output = fmt.Sprintf("%v: 14 C, clear", call.Input["city"])
        default:
            result.Output, result.IsError = "unknown tool: "+call.Name, true
        }
        results = append(results, result)
    }
    toolResults, err := llmclient.ToolResultsMessage(results...)
    if err != nil {
        return err
    }
    messages = append(messages, reply.ToAssistantMessage(), toolResults)
}
return errors.New("no answer after 5 rounds")
```

Output recorded against `tck/server` using a scripted scenario that returns one `get_weather` tool call followed by
text:

```text
tool_call=get_weather id=call_oslo_1 input=map[city:Oslo]
Oslo is currently 14 C and clear.
finish=end_turn
```

## Provider tools

See [Provider tools](provider-tools.md) for provider support, tool options, and preflight validation.

`LlmRequest.ProviderTools` holds `WebSearchTool`, `WebFetchTool`, `CodeExecutionTool`, `FileSearchTool`, `MCPTool`, and
`ToolSearchTool` struct values (never pointers). Nil optional fields are omitted; use Go's `new(expr)` to populate
pointer fields (for example, `MaxUses: new(uint32(2))`). Non-nil empty domain lists fail preflight validation.
`FileSearchTool.Filter` accepts a `FileFilterObject` on `openai` and a `FileFilterExpression` on `gemini`.
`MCPServer.Authorization` accepts an `oauth_bearer` `*ProviderCredential`; the caller remains responsible for closing
it.

Responses include `ProviderToolBlock` values (`Provider`, `Data`) and per-`TextBlock` `Citations` (with nil fields when
omitted). `Citation.Start` and `End` are rune offsets, so slice `[]rune(block.Text)` rather than the byte string.
`reply.ContainerID()` returns a `*string` for `CodeExecutionTool.Container` on subsequent requests. `reply.Usage` is a
`*TokenUsage` whose counts, including `CacheWriteTokens` and `WebSearchRequests`, are `*uint64`; an unreported count is
`nil`. `Vendor` is a `map[string]any` whose numbers are `json.Number`. On a paused turn
(`FinishReasonPaused`), append `reply.ToAssistantMessage()` and re-dispatch the request.

```go
reply, err := chat.Dispatch(ctx, llmclient.LlmRequest{
    Model:     "claude-haiku-5-5",
    Messages:  []llmclient.Message{llmclient.UserMessage("What is the newest stable Rust?")},
    MaxTokens: 1024,
    ProviderTools: []llmclient.ProviderTool{
        llmclient.WebSearchTool{
            MaxUses:        new(uint32(2)),
            AllowedDomains: []string{"blog.rust-lang.org"},
            UserLocation:   &llmclient.UserLocation{City: new("Oslo"), Country: new("NO")},
        },
    },
})
if err != nil {
    return err
}
fmt.Println(reply.Text())
for _, block := range reply.Content {
    switch b := block.(type) {
    case llmclient.TextBlock:
        for _, source := range b.Citations {
            if source.URL != nil {
                fmt.Printf("source: %s\n", *source.URL)
            }
        }
    case llmclient.ProviderToolBlock:
        fmt.Printf("tool: %v\n", b.Data["type"])
    }
}
if u := reply.Usage; u != nil && u.WebSearchRequests != nil {
    fmt.Printf("searches=%d\n", *u.WebSearchRequests)
}
```

Output recorded against `tck/server` using a response matching `wire/anthropic/web-search-unary`:

```text
The newest stable Rust is 1.100.1, from November 27.
tool: server_tool_use
tool: web_search_tool_result
source: https://blog.rust-lang.org/2026/11/27/Rust-1.100.1/
searches=1
```

## Computer use

See [Computer use](computer-use.md) for environments, provider action schemas, and safety acknowledgements.

Set `LlmRequest.ComputerUse` to `&llmclient.ComputerUse{Environment: llmclient.ComputerEnvironmentBrowser}` (or
`ComputerEnvironmentMobile` / `ComputerEnvironmentDesktop`), optionally setting `ExcludedActions` where supported. Each
computer action arrives as a `ToolUseBlock` in `reply.ToolUses()`; `openai` and `anthropic` populate `Toolset`, whereas
custom function tools leave it nil. Respond to each action in the [Tool use](#tool-use) loop with a `ToolResultBlock`
carrying the screenshot in `Media` and any provider-specific safety acknowledgement in `Data`.

```go
// answer executes a computer action in your browser and returns a screenshot of the result.
func answer(call llmclient.ToolUseBlock) (llmclient.ToolResultBlock, error) {
    fmt.Printf("%s: %v\n", call.Name, call.Input)
    png, err := os.ReadFile("screen.png") // the screenshot taken after the action
    if err != nil {
        return llmclient.ToolResultBlock{}, err
    }
    image := llmclient.ImageBlock{Source: llmclient.Base64Source{
        MediaType: "image/png",
        Data:      base64.StdEncoding.EncodeToString(png),
    }}
    return llmclient.ToolResultBlock{ToolUseID: call.ID, Media: []llmclient.MediaBlock{image}}, nil
}
```

Output recorded against `tck/server` using a scripted OpenAI scenario that requests a single screenshot:

```text
computer: map[actions:[map[type:screenshot]]]
The button is green.
```

## Reasoning

See [Reasoning](reasoning.md) for provider effort mappings and thinking-block replay rules.

`LlmRequest.Reasoning` is a `*ReasoningEffort`: nil omits reasoning fields, while `new(llmclient.ReasoningMedium)`
selects from `ReasoningNone`, `ReasoningMinimal`, `ReasoningLow`, `ReasoningMedium`, `ReasoningHigh`, `ReasoningXhigh`,
and `ReasoningMax`. Responses contain `ThinkingBlock` (`Text`, `*string` `Signature` and `Encrypted`, and the `Provider`
that issued them) and `RedactedThinkingBlock` (`Data`); `reply.Thinking()` concatenates the thinking text. For
`openai_compatible` servers that accept replayed reasoning fields, set `ProviderProfileParams.ReasoningField` to
`ReasoningFieldReasoningContent`, `ReasoningFieldReasoning` or `ReasoningFieldContent` and construct the provider with
`CreateProvider` (`OpenAICompatible` does not expose this option).

```go
req := llmclient.LlmRequest{
    Model:     "claude-opus-4-8",
    Messages:  []llmclient.Message{llmclient.UserMessage("Which prime follows 17?")},
    MaxTokens: 1024,
    Reasoning: new(llmclient.ReasoningMedium),
}
first, err := chat.Dispatch(ctx, req)
if err != nil {
    return err
}
for _, block := range first.Content {
    switch b := block.(type) {
    case llmclient.ThinkingBlock:
        fmt.Printf("thinking: %s (signed: %t)\n", b.Text, b.Signature != nil)
    case llmclient.RedactedThinkingBlock:
        fmt.Println("thinking: redacted")
    case llmclient.TextBlock:
        fmt.Printf("answer: %s\n", b.Text)
    }
}

req.Messages = append(req.Messages, first.ToAssistantMessage(), llmclient.UserMessage("And the next one?"))
second, err := chat.Dispatch(ctx, req)
if err != nil {
    return err
}
fmt.Printf("follow-up: %s\n", second.Text())
```

Output recorded against `tck/server` using a scripted scenario that verifies the replayed signed thinking block on the
second turn:

```text
thinking: Check 18 (even), then 19 (prime). (signed: true)
answer: 19
follow-up: 23
```

## Structured output

See [Structured output](structured-output.md) for the cross-provider schema dialect and tool coercion.

[Requests and responses](#requests-and-responses) demonstrates `ResponseFormatJSONSchema` and `DecodeJSON`. Call
`ValidateDialect(schema)` to check a schema directly; it returns a `*DialectViolation` (`Path`, `Reason`), or `nil` when
valid. Compare the result against `nil` before assigning it to an `error` variable to avoid a typed-nil interface value.
Preflight does not run this check.

For providers without native structured output, or for a schema that a provider rejects, use tool coercion.
`CoerceViaToolUse(name, description, schema)` builds a `ToolDefinition` and forced `ToolChoice` without checking the
schema, and `ExtractCoercedResponse(reply, name)` extracts the tool call arguments. Extraction failures return
`*CoercionError` with `Kind` set to `CoercionErrNoToolUseBlock`, `CoercionErrToolNameMismatch` (which populates
`Expected` and `Found`), or `CoercionErrMalformedOutput`.

```go
schema := map[string]any{
    "type":     "object",
    "required": []string{"city", "temp_c"},
    "properties": map[string]any{
        "city":   map[string]any{"type": "string"},
        "temp_c": map[string]any{"type": "integer", "minimum": -90},
    },
}
tool, choice := llmclient.CoerceViaToolUse("report_weather", "Report the weather.", schema)
reply, err := chat.Dispatch(ctx, llmclient.LlmRequest{
    Model:      "gpt-6-luna",
    Messages:   []llmclient.Message{llmclient.UserMessage("Report the Oslo temperature.")},
    MaxTokens:  256,
    Tools:      []llmclient.ToolDefinition{tool},
    ToolChoice: choice,
})
if err != nil {
    return err
}
data, err := llmclient.ExtractCoercedResponse(reply, "report_weather")
var ce *llmclient.CoercionError
if errors.As(err, &ce) {
    switch ce.Kind {
    case llmclient.CoercionErrNoToolUseBlock:
        fmt.Println("the model answered without the tool")
    case llmclient.CoercionErrToolNameMismatch:
        fmt.Printf("the model called %s\n", ce.Found)
    case llmclient.CoercionErrMalformedOutput:
        fmt.Println("the provider says that the output is malformed")
    }
    return err
}
fmt.Println(data)
```

Output recorded against `tck/server` using a scripted `report_weather` tool call:

```text
map[city:Oslo temp_c:12]
```

## Embeddings

See [Embeddings](embeddings.md) for request fields, long inputs, and vector comparison.

`Embedder()` returns `(Embedder, bool)`, indicating whether the provider supports embeddings. Each embedding vector is a
`[]float32`.

```go
provider, err := llmclient.OpenAI(os.Getenv("OPENAI_API_KEY"))
if err != nil {
    return err
}
defer provider.Close()

embedder, ok := provider.Embedder()
if !ok {
    return errors.New("this provider has no embeddings")
}
reply, err := embedder.Embed(ctx, llmclient.EmbeddingRequest{
    Model:  "text-embedding-3-small",
    Inputs: []string{"red", "crimson", "a lake"},
})
if err != nil {
    return err
}
fmt.Printf("vectors: %d of %d numbers\n", len(reply.Embeddings), len(reply.Embeddings[0]))
```

```text
vectors: 3 of 1536 numbers
```

## Transcription

See [Transcription](transcription.md) for request fields, supported media types, and provider options.

`Transcriber()` returns `(Transcriber, bool)`, indicating whether the provider supports speech-to-text.

```go
provider, err := llmclient.OpenAI(os.Getenv("OPENAI_API_KEY"))
if err != nil {
    return err
}
defer provider.Close()

transcriber, ok := provider.Transcriber()
if !ok {
    return errors.New("this provider has no speech to text")
}
audio, err := os.ReadFile("fox.wav")
if err != nil {
    return err
}
reply, err := transcriber.Transcribe(ctx, llmclient.TranscriptionRequest{
    Model: "gpt-transcribe",
    Audio: llmclient.Base64Source{
        MediaType: "audio/wav",
        Data:      base64.StdEncoding.EncodeToString(audio),
    },
    Languages: []string{"en"},
})
if err != nil {
    return err
}
fmt.Println(reply.Text)
```

```text
The quick brown fox jumps.
```

## Images

See [Images](images.md) for request parameters, provider options, image editing, and refusals.

`ImageGenerator()` returns `(ImageGenerator, bool)`, indicating whether the provider supports image generation.

```go
provider, err := llmclient.OpenAI(os.Getenv("OPENAI_API_KEY"))
if err != nil {
    return err
}
defer provider.Close()

generator, ok := provider.ImageGenerator()
if !ok {
    return errors.New("this provider makes no images")
}
reply, err := generator.GenerateImage(ctx, llmclient.ImageRequest{
    Model:        "gpt-image-2.5-flare",
    Prompt:       "A red bicycle against a white wall",
    Quality:      new("low"),
    OutputFormat: new(llmclient.ImageFormatJPEG),
})
if err != nil {
    return err
}
if err := os.WriteFile("bicycle.jpg", reply.Images[0].Data, 0o644); err != nil {
    return err
}
fmt.Println(reply.Images[0].MediaType)
```

```text
image/jpeg
```

## Text-to-speech

See [Text-to-speech](speech.md) for request fields, provider options, and audio output formats.

`SpeechGenerator()` returns `(SpeechGenerator, bool)`, indicating whether the provider supports text-to-speech.

```go
provider, err := llmclient.Gemini(os.Getenv("GEMINI_API_KEY"))
if err != nil {
    return err
}
defer provider.Close()

generator, ok := provider.SpeechGenerator()
if !ok {
    return errors.New("this provider has no text to speech")
}
speech, err := generator.GenerateSpeech(ctx, llmclient.SpeechRequest{
    Model:  "gemini-3.8-flash-lite-tts",
    Input:  "Your order has shipped.",
    Format: llmclient.SpeechFormatWAV,
    Voice:  new("Kore"),
})
if err != nil {
    return err
}
if err := os.WriteFile("shipped.wav", speech.Audio, 0o644); err != nil {
    return err
}
fmt.Println(speech.MediaType)
```

```text
audio/wav
```

`GenerateSpeechStream` streams synthesized audio incrementally as a `*SpeechStream` yielding `SpeechAudioChunk` and
`SpeechEndChunk`. Calling `Close` cancels the in-flight request.

```go
stream, err := generator.GenerateSpeechStream(ctx, llmclient.SpeechRequest{
    Model:  "gemini-3.8-flash-lite-tts",
    Input:  "Your order has shipped.",
    Format: llmclient.SpeechFormatPCM,
})
if err != nil {
    return err
}
defer stream.Close()
var audio []byte
for chunk, err := range stream.All() {
    if err != nil {
        return err
    }
    switch c := chunk.(type) {
    case llmclient.SpeechAudioChunk:
        audio = append(audio, c.Data...)
    case llmclient.SpeechEndChunk:
        fmt.Println(len(audio), "bytes")
    }
}
return os.WriteFile("shipped.pcm", audio, 0o644)
```

```text
86880 bytes
```

## Decisions

See [Decisions](decisions.md) for question kinds, answers, preflight validation, and errors.

`Decider()` returns `(Decider, bool)`; only `system_one`, `openrouter`, and `openai` providers support decisions.
`SystemOne("", WithBaseURL(baseURL))` builds a provider for a keyless local server. `DecisionState`, `Question`, and
`Answer` are sealed interfaces; match them with a type switch. An answer field that the provider omits is a `nil`
pointer.

```go
provider, err := llmclient.SystemOne("", llmclient.WithBaseURL("http://localhost:11434"))
if err != nil {
    return err
}
defer provider.Close()

decider, ok := provider.Decider()
if !ok {
    return errors.New("this provider has no decisions")
}
response, err := decider.Decide(ctx, llmclient.DecisionRequest{
    Model: "hf.co/ggml-org/Laya-GGUF:latest",
    State: llmclient.TextState{Text: "My parcel arrived with the screen cracked. I need a replacement before Friday."},
    Questions: []llmclient.Question{
        llmclient.YesNoQuestion{ID: "complaint", Instructions: "The customer is complaining."},
        llmclient.ChoiceQuestion{
            ID:           "team",
            Instructions: "Which team should handle this ticket?",
            Options:      []llmclient.ChoiceOption{{Name: "billing"}, {Name: "shipping"}, {Name: "returns"}},
        },
    },
})
if err != nil {
    return err
}
for _, answer := range response.Answers {
    switch a := answer.(type) {
    case llmclient.YesNoAnswer:
        if a.Probability != nil {
            fmt.Printf("%s: yes %v\n", a.ID, *a.Probability)
        }
    case llmclient.ChoiceAnswer:
        if a.Choice != nil {
            fmt.Printf("%s: %s\n", a.ID, *a.Choice)
        }
    case llmclient.ScoreAnswer:
        if a.Score != nil {
            fmt.Printf("%s: %v\n", a.ID, *a.Score)
        }
    case llmclient.RefusedAnswer:
        fmt.Printf("%s: refused\n", a.ID)
    }
}
return nil
```

Output from a local Ollama server:

```text
complaint: yes 0.583586157210414
team: shipping
```

## Streaming

See [Streaming](streaming.md) for chunk types and aggregation semantics.

`DispatchStream(ctx, req)` returns `(*ChunkStream, error)`. `CollectStream(stream, onChunk)` feeds every chunk through
`StreamAggregator`, invokes `onChunk` after each valid push, closes the stream on return, and maps `*AggregatorError` to
`ErrKindParse`.

```go
stream, err := chat.DispatchStream(ctx, llmclient.LlmRequest{
    Model:     "gpt-6-luna",
    Messages:  []llmclient.Message{llmclient.UserMessage("Stream PONG.")},
    MaxTokens: 64,
})
if err != nil {
    return err
}

reply, err := llmclient.CollectStream(stream, func(chunk llmclient.StreamingChunk) {
    if td, ok := chunk.(llmclient.TextDeltaChunk); ok {
        fmt.Print(td.Text)
    }
})
if err != nil {
    return err
}
fmt.Printf("\ncollect: model=%s\n", reply.ModelID)
if u := reply.Usage; u != nil && u.InputTokens != nil && u.OutputTokens != nil {
    fmt.Printf("in=%d out=%d\n", *u.InputTokens, *u.OutputTokens)
}
```

Output recorded against `tck/server` (scenario `smoke/openai`):

```text
PONG
collect: model=gpt-6-luna
in=12 out=2
```

When you consume chunks directly, range over `stream.All()` (`iter.Seq2[StreamingChunk, error]`, which closes the stream
when the loop exits) or call `stream.Next()` in a loop with `defer stream.Close()`.

```go
var args strings.Builder
for chunk, err := range stream.All() {
    if err != nil {
        return err
    }
    switch c := chunk.(type) {
    case llmclient.ToolUseStartChunk:
        fmt.Printf("tool=%s ", c.Name)
    case llmclient.ToolUseDeltaChunk:
        args.WriteString(c.PartialArgs)
    }
}
fmt.Printf("args=%s\n", args.String())
```

```go
defer stream.Close()
for {
    chunk, ok, err := stream.Next()
    if err != nil {
        return err
    }
    if !ok {
        break
    }
    if td, ok := chunk.(llmclient.TextDeltaChunk); ok {
        fmt.Print(td.Text)
    }
}
```

## Custom providers

A custom `Provider` (such as a test double or a wrapper) embeds `llmclient.NoCalls`, which returns `(nil, false)` from
`Chat`, `Embedder`, `Transcriber`, `ImageGenerator`, `SpeechGenerator`, and `Decider`, and overrides the accessors of
the call interfaces it implements.

A custom `Chat` returns `NewChunkStream(ctx, chunks)` from `DispatchStream`, where `chunks` is an
`iter.Seq2[StreamingChunk, error]`. The returned stream pulls one chunk at a time, surfaces `ErrKindCancelled` when
`ctx` is done, and blocks `Close` until the iterator returns. Wrapper providers can forward and transform an inner
stream via its `All()` iterator. Use `NewSpeechStream` for custom `SpeechGenerator` streams. Zero-value `ChunkStream{}`
and `SpeechStream{}` instances fail every operation with `ErrKindConfiguration`.

```go
type scriptedChat struct {
    chunks []llmclient.StreamingChunk
}

func (scriptedChat) Capabilities() llmclient.ChatCapabilitySet {
    return llmclient.NewChatCapabilitySet(llmclient.CapabilityStreaming)
}

func (scriptedChat) MinOutputTokens() uint32 { return 1 }

func (c scriptedChat) Dispatch(ctx context.Context, req llmclient.LlmRequest) (*llmclient.LlmResponse, error) {
    stream, err := c.DispatchStream(ctx, req)
    if err != nil {
        return nil, err
    }
    return llmclient.CollectStream(stream, nil)
}

func (c scriptedChat) DispatchStream(ctx context.Context, _ llmclient.LlmRequest) (*llmclient.ChunkStream, error) {
    return llmclient.NewChunkStream(ctx, func(yield func(llmclient.StreamingChunk, error) bool) {
        for _, chunk := range c.chunks {
            if !yield(chunk, nil) {
                return
            }
        }
    }), nil
}

type scripted struct {
    llmclient.NoCalls
    chat scriptedChat
}

func (p *scripted) Chat() (llmclient.Chat, bool) { return p.chat, true }

// Close, Name, Kind, AuthMode and ListModels complete Provider.

func run(ctx context.Context) error {
    var provider llmclient.Provider = &scripted{chat: scriptedChat{chunks: []llmclient.StreamingChunk{
        llmclient.TextDeltaChunk{Text: "PONG"},
        llmclient.MessageDeltaChunk{FinishReason: llmclient.FinishReasonEndTurn{}},
    }}}
    chat, ok := provider.Chat()
    if !ok {
        return errors.New("the provider has no chat")
    }
    reply, err := chat.Dispatch(ctx, llmclient.LlmRequest{Model: "m", MaxTokens: 16})
    if err != nil {
        return err
    }
    fmt.Println(reply.Text())
    return nil
}
```

```text
PONG
```

## Errors

See [Errors](errors.md) for the closed error vocabulary and retry guidance.

Provider calls return `*llmclient.LlmProviderError`. Unwrap with `errors.As` and switch on `pe.Kind` using the
`ErrKind...` constants. Profile parsing, routing, stream aggregation, coercion, and SSE line and event limits return
`*ProfileError`, `*ModelRouteError`, `*AggregatorError`, `*CoercionError`, and `ErrSSELineTooLong` or
`ErrSSEEventTooLarge`. `Status` is `0` when the provider reports no status.

```go
var pe *llmclient.LlmProviderError
if errors.As(err, &pe) {
    switch pe.Kind {
    case llmclient.ErrKindCancelled:
        fmt.Println("cancelled")
    case llmclient.ErrKindUpstreamTimeout:
        fmt.Printf("upstream_timeout phase=%s\n", pe.Phase)
    case llmclient.ErrKindRateLimited:
        if s := pe.RetryAfterSeconds; s != nil { // nil when the last 429 had no delay hint
            fmt.Printf("rate_limited reason=%s retry_after=%ds: %s\n", pe.RateLimitReason, *s, pe.Message)
        } else {
            fmt.Printf("rate_limited reason=%s: %s\n", pe.RateLimitReason, pe.Message)
        }
    case llmclient.ErrKindContextExceeded:
        fmt.Printf("context_exceeded model=%s\n", pe.Model)
    case llmclient.ErrKindStatus, llmclient.ErrKindTransient:
        if pe.Status != 0 { // 0 when the provider reports no status
            fmt.Printf("%s status=%d\n", pe.Kind, pe.Status)
        } else {
            fmt.Printf("%s: %s\n", pe.Kind, pe.Message)
        }
    case llmclient.ErrKindCapabilityUnsupported:
        fmt.Printf("capability_unsupported cap=%s\n", pe.Capability)
    case llmclient.ErrKindFiltered:
        fmt.Printf("filtered reason=%s\n", pe.Reason.SafetyCategoryKind())
    case llmclient.ErrKindConfiguration, llmclient.ErrKindParse,
        llmclient.ErrKindHTTP, llmclient.ErrKindInternal:
        fmt.Printf("%s: %s\n", pe.Kind, pe.Message)
    }
}
```

## Retries and limiters

See [Retry policies](retries-and-timeouts.md#retry-policies) and [Limiters](limiters.md) for policy behaviour and
`AimdLimiter` admission control.

Configure `ClientOptions.RetryPolicy` with `NewRateLimitRetry(params)`, `NewResilientRetry(params, maxElapsed, budget)`,
or `NoRetry{}`, and `ClientOptions.Limiter` with `NewAimdLimiter(params)`. Unlike `ClientOptions`, `RetryParams`,
`RetryBudgetParams`, and `AimdParams` do not apply zero-value defaults; start from `DefaultRetryParams()`,
`DefaultRetryBudgetParams()`, or `DefaultAimdParams()` and override specific fields (`MaxRetries: 0` permits one attempt
with no retries). Constructors reject invalid parameters with `ErrKindConfiguration`. Sharing a `*ResilientRetry` or
`*AimdLimiter` across providers shares its retry budget or concurrency limits, and `limiter.Snapshot(info)` inspects
per-key state. `Params()` returns the configured parameters of a policy or limiter; `*ResilientRetry` also exposes
`MaxElapsed()` and `BudgetParams()`.

```go
params := llmclient.DefaultRetryParams()
params.MaxRetries = 3
policy, err := llmclient.NewResilientRetry(params, 30*time.Second, llmclient.DefaultRetryBudgetParams())
if err != nil {
    return err
}
limiter, err := llmclient.NewAimdLimiter(llmclient.DefaultAimdParams())
if err != nil {
    return err
}
prov, err := llmclient.OpenAI(
    os.Getenv("OPENAI_API_KEY"),
    llmclient.WithBaseURL(baseURL),
    llmclient.WithClientOptions(llmclient.ClientOptions{
        UnaryDeadline: 30 * time.Second,
        RetryPolicy:   policy,
        Limiter:       limiter,
    }),
)
if err != nil {
    return err
}
defer prov.Close()

chat, ok := prov.Chat()
if !ok {
    return errors.New("the provider has no chat")
}
reply, err := chat.Dispatch(ctx, llmclient.LlmRequest{
    Model:     "gpt-6.2-sol",
    Messages:  []llmclient.Message{llmclient.UserMessage("Ping")},
    MaxTokens: 32,
})
if err != nil {
    return err
}
key := llmclient.CallInfo{
    Operation:    llmclient.OperationDispatch,
    Provider:     "openai", // the profile id set by OpenAI()
    ProviderKind: llmclient.ProviderKindOpenAI,
    Model:        "gpt-6.2-sol",
}
snap := limiter.Snapshot(key)
fmt.Printf("text=%s limit=%g in_flight=%d\n", reply.Text(), snap.Limit, snap.InFlight)
```

Output recorded against `tck/server` (scenario `wire/openai-responses/retry-429-then-ok`: `429` with `Retry-After: 0`,
then `200`). The `429` halves the key's concurrency limit from `64` to `32`:

```text
text=Pong limit=32 in_flight=0
```

Custom retry policies implement `Decide(RetryContext) RetryDecision`, returning `RetryDecisionStop{}` or
`RetryDecisionRetry{Delay: ..., Source: ...}` with `Delay` in whole milliseconds; stateful policies also implement
`OnSuccess(CallInfo)` (`SuccessRecorder`). Custom limiters implement `Acquire(ctx, CallInfo) (Permit, error)` and
`Permit.Release(AttemptOutcome)`. `Acquire` returns `NewCancelledError()` immediately when `ctx` is done, and rejects
throttled attempts with `NewRateLimitedErrorWithReason(llmclient.RateLimitReasonLimiter, nil)`.

## Cancellation

See [Cancellation](cancellation.md) for cancellation checkpoints across unary calls, streams, and retry waits.

Every operation accepts a `context.Context` as its first argument (`nil` falls back to `context.Background()`). A done
caller context from `context.WithCancel`, `context.WithTimeout`, or `context.WithDeadline` maps to `*LlmProviderError`
with `Kind == ErrKindCancelled`, while internal `ClientOptions` timeouts (`ConnectTimeout`, `UnaryDeadline`,
`AwaitingResponse`, and `StreamIdle`) map to `ErrKindUpstreamTimeout` with `Phase`.

```go
cancelCtx, cancel := context.WithCancel(ctx)
cancel()
_, err = chat.Dispatch(cancelCtx, req)
// errors.As(err, &pe) -> pe.Kind == llmclient.ErrKindCancelled

timeoutCtx, stop := context.WithTimeout(ctx, 80*time.Millisecond)
defer stop()
_, err = chat.Dispatch(timeoutCtx, req)
// errors.As(err, &pe) -> pe.Kind == llmclient.ErrKindCancelled
```

Running both calls against `tck/server` (scenario `wire/openai-responses/err-cancel-in-flight`) alongside a call that
hits `ClientOptions{UnaryDeadline: 150 * time.Millisecond}` (`wire/openai-responses/err-request-deadline-timeout`)
yields the following classification.

```text
with_cancel: cancelled
with_timeout: cancelled
unary_deadline: upstream_timeout phase=request_deadline
```

## Certificates and trace context

See [Trust anchors and mutual TLS](providers.md#certificates-of-one-provider) and
[Trace context propagation](observer.md#trace-context-propagation) for validation rules and header semantics.

`NewClientIdentity` parses the certificate chain and the private key, and validates that the key matches the first
certificate. Close the identity after the provider is constructed. The `TraceContext` callback runs once per HTTP
attempt, receives the `context.Context` of the call, and returns `nil` to send no trace headers.

```go
func gateway(
    apiKey, ca, chain, key string, traceparent func(context.Context) string,
) (llmclient.Provider, error) {
    identity, err := llmclient.NewClientIdentity(chain, key)
    if err != nil {
        return nil, err
    }
    defer identity.Close()
    options := llmclient.WithClientOptions(llmclient.ClientOptions{
        TrustAnchorsPEM: &ca,
        ClientIdentity:  identity,
        TraceContext: func(ctx context.Context) *llmclient.TraceContext {
            return &llmclient.TraceContext{Traceparent: traceparent(ctx)}
        },
    })
    return llmclient.OpenAICompatible("https://gateway.example", apiKey, options)
}
```

## Observer and cassettes

See [Observer](observer.md) and [Cassettes](cassettes.md) for event fields, safe headers, and cassette digests.

Implement `LlmObserver` (`OnAttemptEnd(ctx, AttemptEndEvent)` and `OnCallEnd(ctx, CallEndEvent)`) and attach it through
`WithClientOptions(ClientOptions{Observer: ...})` or `CreateProvider`. Concrete adapter constructors reject
`ClientOptions.Observer` with `ErrKindConfiguration`. Callbacks run synchronously on the calling goroutine, and panics
inside a callback are recovered. `ctx` is the call's context (providing access to trace spans or request IDs, though it
may already be cancelled).

Wrap any `Provider` with `NewRecordingProvider`, whose `Chat` records each successful `Dispatch`. Export the cassette
with `IntoCassette`, and replay it offline with `NewReplayProvider`, which always exposes a `Chat`. `recorder.Close()`
also closes the wrapped provider.

```go
type printObserver struct{}

func (printObserver) OnAttemptEnd(_ context.Context, ev llmclient.AttemptEndEvent) {
    status := 0
    if ev.HTTPStatus != nil {
        status = *ev.HTTPStatus
    }
    fmt.Printf("attempt=%d op=%s status=%d request_id=%s\n",
        ev.Attempt, ev.Operation, status, ev.SafeHeaders["x-request-id"])
}

func (printObserver) OnCallEnd(_ context.Context, ev llmclient.CallEndEvent) {
    fmt.Printf("call=%d op=%s provider=%s outcome=%s attempts=%d\n",
        ev.CallID, ev.Operation, ev.Provider, ev.Outcome, ev.Attempts)
}

prov, err := llmclient.OpenAI(
    "sk-tck-openai",
    llmclient.WithBaseURL(baseURL),
    llmclient.WithClientOptions(llmclient.ClientOptions{
        Observer: printObserver{},
    }),
)
if err != nil {
    return err
}
recorder := llmclient.NewRecordingProvider(prov)
defer recorder.Close()

recorded, ok := recorder.Chat()
if !ok {
    return errors.New("the provider has no chat")
}
live, err := recorded.Dispatch(ctx, req)
if err != nil {
    return err
}
cassette := recorder.IntoCassette("greeting")

replayer := llmclient.NewReplayProvider(llmclient.ProviderKindOpenAI, cassette)
defer replayer.Close()
replay, _ := replayer.Chat()
replayed, err := replay.Dispatch(ctx, req)
if err != nil {
    return err
}
fmt.Printf("live=%q replayed=%q entries=%d\n", live.Text(), replayed.Text(), len(cassette.Entries))
```

Running this example against `tck/server` (scenario `wire/openai-responses/unary-chat-no-reasoning-double-count`) prints
the observer events followed by the live and replayed text.

```text
attempt=1 op=dispatch status=200 request_id=req_tck_1
call=1 op=dispatch provider=openai outcome=ok attempts=1
live="Hello!" replayed="Hello!" entries=1
```

## OpenTelemetry

`github.com/descoped/llm-client/otel/go` is a separate optional module providing an OpenTelemetry observer that emits
spans and metrics for every call; see [Observer](observer.md#opentelemetry). Keeping it in a separate module preserves
the core client's zero external dependencies while leaving SDK and exporter configuration to the application.

```sh
go get github.com/descoped/llm-client/otel/go
```

`NewObserver` accepts `Options`; a zero-value `Options{}` uses the application's global tracer and meter providers:

```go
observer, err := llmclientotel.NewObserver(llmclientotel.Options{})
if err != nil {
	return err
}
provider, err := llmclient.OpenAI(apiKey,
	llmclient.WithClientOptions(llmclient.ClientOptions{Observer: observer}))
```

See the [module README](../../otel/go/README.md) for a complete OTLP export example, and the
[cross-language OpenTelemetry contract](../../otel/README.md) for all span, metric, and attribute names.

## Next

- [Names across languages](names.md) maps the main Go type, factory, method, and error names to Rust, TypeScript,
  Python, and Java.
- [Getting started](getting-started.md) covers installing the package in every language and running a first call.
