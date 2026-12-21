---
title: Go
description: >-
  Go 1.26 idioms and runnable examples for providers, requests, tools, reasoning, structured output, streaming,
  errors, retries, cancellation and observers.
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

## Building a provider and closing

See [Providers](providers.md), [Credentials](credentials.md), and [Secrets](secrets.md) for wire protocols, profile
validation, and credential rules.

Direct factories (`OpenAI`, `Gemini`, `GeminiVertex`, `Anthropic`, `OpenRouter`, `OpenAICompatible`, and
`AzureOpenAI`) accept variadic `DirectOption` functions (`WithBaseURL` and `WithClientOptions`). `OpenAICompatible`
and `AzureOpenAI` take their endpoint positionally and reject `WithBaseURL` with `ErrKindConfiguration`.

Always call `defer provider.Close()` and `defer cred.Close()` on standalone credentials. `Close` zeroes the library's
`[]byte` copy of the secret in place with `clear` and closes idle connections, while your original Go `string` stays in
caller memory. Both `ProviderCredential` and concrete providers emit redacted forms through `String`, `GoString`,
`Format`, and `LogValue`, and reject `MarshalJSON` and `MarshalText`.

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

Config-driven setups pair `NewProviderProfile` and a credential constructor with `CreateProvider`.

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

`ClientOptions` represents timeouts as `time.Duration` fields (`ConnectTimeout`, `UnaryDeadline`, `AwaitingResponse`
and `StreamIdle`). Because Go struct literals leave omitted fields at zero, a zero duration falls back to its normative
default, and a negative one fails with `ErrKindConfiguration`. A nil `RetryPolicy` selects `RateLimitRetry` with its
defaults, and a nil `Limiter` means no admission step; see [Retries and limiters](#retries-and-limiters).

## Requests and responses

See [Requests](requests.md), [Responses](responses.md), and [Structured output](structured-output.md) for the request
and response contracts.

Build requests as `LlmRequest` struct literals with `MaxTokens` (`uint32`) and message helpers (`SystemMessage`,
`UserMessage`, `AssistantMessage`, `ToolResultMessage`, `ToolErrorMessage`, and `ToolResultsMessage`). Pass sealed
interfaces (`ContentBlock`, `MediaSource`, `ToolChoice`, and `ResponseFormat`) as struct values rather than pointers,
because pointer variants fail pre-flight with `ErrKindConfiguration`. A `Message.Role` other than `RoleSystem`,
`RoleUser` or `RoleAssistant` (the zero value `""` included) and a `Reasoning` outside the `ReasoningEffort` constants
fail pre-flight the same way. Schemas (`ToolDefinition.InputSchema`, `ResponseFormatJSONSchema.Schema`) are judged by
the JSON they marshal to, so typed maps, structs and `json.RawMessage` all work.

Read responses with `reply.Text()`, `reply.Thinking()`, `reply.ToolUses()`, `reply.DecodeJSON(&dst)`, and
`reply.ToAssistantMessage()`. `DecodeJSON` passes `reply.Text()` directly to `encoding/json.Unmarshal` without stripping
markdown fences and returns `ErrKindParse` on invalid JSON.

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

reply, err := prov.Dispatch(ctx, req)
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

Running this code against a `ReplayProvider` seeded with `{"ok":true,"answer":42}` prints the line below.

```text
text={"ok":true,"answer":42} ok=true answer=42 turns=3
```

## Tool use

See [Tool use](tool-use.md) for tool choice, the tool loop and what preflight refuses.

A `ToolDefinition` has `Name`, `Description` and `InputSchema`; `Strict` and `DeferLoading` are `*bool`, unset when
nil. `ToolChoice` takes `ToolChoiceAuto{}`, `ToolChoiceNone{}`, `ToolChoiceRequired{}` or `ToolChoiceTool{Name: ...}`.
`reply.ToolUses()` returns `[]ToolUseBlock`, and each call's `Input` is a `map[string]any`.

`ToolResultsMessage(results...)` takes `ToolResultBlock` values and returns `(Message, error)`; called with none, it
fails with `ErrKindConfiguration`. A result's `Media` holds `ImageBlock` and `DocumentBlock` values, and `Data` a
provider's own fields as a `map[string]any`. A type switch on `reply.FinishReason` finds a reply cut short
(`FinishReasonMaxTokens`, `FinishReasonFiltered`), which can miss a later call; see
[truncated tool calls](tool-use.md#wire-and-replay-guarantees).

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
    reply, err := prov.Dispatch(ctx, llmclient.LlmRequest{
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

Running it against `tck/server`, with a scenario written for this example that answers one `get_weather` call and then
text, prints:

```text
tool_call=get_weather id=call_oslo_1 input=map[city:Oslo]
Oslo is currently 14 C and clear.
finish=end_turn
```

## Provider tools

See [Provider tools](provider-tools.md) for which provider runs which tool, the options, and what preflight refuses.

`LlmRequest.ProviderTools` is a `[]ProviderTool` of `WebSearchTool`, `WebFetchTool`, `CodeExecutionTool`,
`FileSearchTool`, `MCPTool` and `ToolSearchTool` values, never pointers. An option left nil is not sent; Go's
`new(expr)` fills a pointer field, as in `MaxUses: new(uint32(2))`. A domain list that is not nil but empty is refused.
`FileSearchTool.Filter` is a `FileFilterObject` on `openai` and a `FileFilterExpression` on `gemini`.
`MCPServer.Authorization` is a `*ProviderCredential` of kind `oauth_bearer` that stays yours to close after the call.

The reply holds `ProviderToolBlock` values (`Provider` and `Data`) and the `Citations` of each `TextBlock`, whose
fields are nil when not given. `Citation.Start` and `End` count runes, so slice `[]rune(block.Text)`, not the string.
`reply.ContainerID()` returns a `*string` to set as `CodeExecutionTool.Container` in the next request, and
`reply.Usage.WebSearchRequests` is a `*uint64`. On `FinishReasonPaused`, append `reply.ToAssistantMessage()` and send
the request again.

```go
reply, err := prov.Dispatch(ctx, llmclient.LlmRequest{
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
if n := reply.Usage.WebSearchRequests; n != nil {
    fmt.Printf("searches=%d\n", *n)
}
```

Running it against `tck/server`, with a scenario that answers as the `wire/anthropic/web-search-unary` scenario does,
prints:

```text
The newest stable Rust is 1.100.1, from November 27.
tool: server_tool_use
tool: web_search_tool_result
source: https://blog.rust-lang.org/2026/11/27/Rust-1.100.1/
searches=1
```

## Computer use

See [Computer use](computer-use.md) for the environments, the actions of each provider and the safety checks.

Set `LlmRequest.ComputerUse` to `&llmclient.ComputerUse{Environment: llmclient.ComputerEnvironmentBrowser}`
(`ComputerEnvironmentMobile` and `ComputerEnvironmentDesktop` are the others), with `ExcludedActions` where the provider
takes them. Each action is a `ToolUseBlock` in `reply.ToolUses()`; on `openai` and `anthropic` its `Toolset` is set,
while your own tools leave it nil. Answer each call in the loop of [Tool use](#tool-use) with a `ToolResultBlock` that
carries the screenshot in `Media`, and a consent the person gave in `Data`.

```go
// answer carries out a computer action in your browser and returns the new screenshot.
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

Running the tool use loop with `answer` against `tck/server`, with a scenario written for this example where `openai`
asks for one screenshot, prints:

```text
computer: map[actions:[map[type:screenshot]]]
The button is green.
```

## Reasoning

See [Reasoning](reasoning.md) for how each provider takes the effort and replays thinking.

`LlmRequest.Reasoning` is a `*ReasoningEffort`: nil sends no reasoning fields, and `new(llmclient.ReasoningMedium)`
sets one of `ReasoningNone`, `ReasoningMinimal`, `ReasoningLow`, `ReasoningMedium`, `ReasoningHigh`, `ReasoningXhigh`
and `ReasoningMax`. Thinking comes back as `ThinkingBlock` (`Text`, and `Signature` and `Encrypted` as `*string`) and
`RedactedThinkingBlock` (`Data`); `reply.Thinking()` joins the thinking text. For an `openai_compatible` server that
takes thinking back, set `ProviderProfileParams.ReasoningField` to `ReasoningFieldReasoningContent` or
`ReasoningFieldReasoning` and build the provider with `CreateProvider`; `OpenAICompatible` has no option for it.

```go
req := llmclient.LlmRequest{
    Model:     "claude-opus-4-8",
    Messages:  []llmclient.Message{llmclient.UserMessage("Which prime follows 17?")},
    MaxTokens: 1024,
    Reasoning: new(llmclient.ReasoningMedium),
}
first, err := prov.Dispatch(ctx, req)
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
second, err := prov.Dispatch(ctx, req)
if err != nil {
    return err
}
fmt.Printf("follow-up: %s\n", second.Text())
```

Running it against `tck/server`, with a scenario written for this example that also checks the signed thinking block
in the second request, prints:

```text
thinking: Check 18 (even), then 19 (prime). (signed: true)
answer: 19
follow-up: 23
```

## Structured output

See [Structured output](structured-output.md) for the schema dialect and tool coercion.

The example in [Requests and responses](#requests-and-responses) sends a `ResponseFormatJSONSchema` and decodes the
reply with `DecodeJSON`. `ValidateDialect(schema)` checks a schema yourself and returns a `*DialectViolation` (`Path`,
`Reason`), nil when the schema passes. Compare it with nil before you store it in an `error` variable, which would
otherwise hold a typed nil that is not `nil`. Preflight runs the same check and returns `ErrKindConfiguration`.

For a provider without structured output, or a schema outside the dialect, opt into tool coercion.
`CoerceViaToolUse(name, description, schema)` returns a `ToolDefinition` and a forced `ToolChoice` without checking
the dialect, and `ExtractCoercedResponse(reply, name)` returns the input of the call. It fails with a `*CoercionError`
whose `Kind` is `CoercionErrNoToolUseBlock` or `CoercionErrToolNameMismatch`, the second with `Expected` and `Found`.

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
reply, err := prov.Dispatch(ctx, llmclient.LlmRequest{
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
    }
    return err
}
fmt.Println(data)
```

Running it against `tck/server`, with a scenario written for this example that answers with one `report_weather`
call, prints:

```text
map[city:Oslo temp_c:12]
```

## Embeddings

See [Embeddings](embeddings.md) for the request, long texts and comparing vectors.

`Embedder()` returns an `Embedder` and whether the provider has one. Each vector is a `[]float32`.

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

`Embedder` is a method of the `LlmProvider` interface, and so are `Transcriber`, `ImageGenerator` and `SpeechGenerator`
below. A provider you write yourself embeds `llmclient.ChatOnly` for those it does not have (see
[A provider you write yourself](#a-provider-you-write-yourself)).

## Transcription

See [Transcription](transcription.md) for the request, the media types and what each provider takes.

`Transcriber()` returns a `Transcriber` and whether the provider has one.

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

See [Images](images.md) for the request, what each provider takes, changing an image, and refusals.

`ImageGenerator()` returns an `ImageGenerator` and whether the provider has one.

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

## Text to speech

See [Text to speech](speech.md) for the request, what each provider takes, and the audio that comes back.

`SpeechGenerator()` returns a `SpeechGenerator` and whether the provider has one.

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

`GenerateSpeechStream` gives the same audio as it is made, as a `*SpeechStream` of `SpeechAudioChunk` and
`SpeechEndChunk`. `Close` ends the call early.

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

## Streaming

See [Streaming](streaming.md) for chunk types and aggregation semantics.

`DispatchStream(ctx, req)` returns `(*ChunkStream, error)`. `CollectStream(stream, onChunk)` feeds every chunk through
`StreamAggregator`, invokes `onChunk` after each valid push, closes the stream on return, and maps `*AggregatorError` to
`ErrKindParse`.

```go
stream, err := prov.DispatchStream(ctx, llmclient.LlmRequest{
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
fmt.Printf("\ncollect: model=%s in=%d out=%d\n",
    reply.ModelID, reply.Usage.InputTokens, reply.Usage.OutputTokens)
```

Running this snippet against the local loopback test server (`tck/server`, scenario `smoke/openai`) produces the output
below.

```text
PONG
collect: model=gpt-6-luna in=12 out=2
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

## A provider you write yourself

A provider of your own, such as a test double, implements `LlmProvider`. The struct `llmclient.ChatOnly` has the
methods `Embedder`, `Transcriber`, `ImageGenerator` and `SpeechGenerator`, and each reports none: embed it for the kinds
of call your provider does not have.

Its `DispatchStream` returns `NewChunkStream(ctx, chunks)`, where `chunks` is an `iter.Seq2[StreamingChunk, error]`. The
stream reads it as it reads the library's own: one chunk at a time, `cancelled` once `ctx` is done, and `Close` returns
when `chunks` has. A provider that wraps another passes the other stream's `All()`, with its chunks changed.
`NewSpeechStream` does the same for a `SpeechGenerator` of your own. A `ChunkStream{}` or `SpeechStream{}` made without
them fails every call with `configuration`.

```go
type scripted struct {
    llmclient.ChatOnly
    chunks []llmclient.StreamingChunk
}

func (p *scripted) DispatchStream(ctx context.Context, _ llmclient.LlmRequest) (*llmclient.ChunkStream, error) {
    return llmclient.NewChunkStream(ctx, func(yield func(llmclient.StreamingChunk, error) bool) {
        for _, chunk := range p.chunks {
            if !yield(chunk, nil) {
                return
            }
        }
    }), nil
}

// Close, Name, Kind, AuthMode, Capabilities, MinOutputTokens, Dispatch and ListModels complete LlmProvider.

func run(ctx context.Context) error {
    var provider llmclient.LlmProvider = &scripted{chunks: []llmclient.StreamingChunk{
        llmclient.TextDeltaChunk{Text: "PONG"},
        llmclient.MessageDeltaChunk{FinishReason: llmclient.FinishReasonEndTurn{}},
    }}
    stream, err := provider.DispatchStream(ctx, llmclient.LlmRequest{Model: "m", MaxTokens: 16})
    if err != nil {
        return err
    }
    reply, err := llmclient.CollectStream(stream, nil)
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
`ErrSSEEventTooLarge`.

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
            fmt.Printf("rate_limited reason=%s retry_after=%ds\n", pe.RateLimitReason, *s)
        } else {
            fmt.Printf("rate_limited reason=%s\n", pe.RateLimitReason)
        }
    case llmclient.ErrKindContextExceeded:
        fmt.Printf("context_exceeded model=%s\n", pe.Model)
    case llmclient.ErrKindStatus, llmclient.ErrKindTransient:
        fmt.Printf("%s status=%d\n", pe.Kind, pe.Status)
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

See [Retry policies](retries-and-timeouts.md#retry-policies) for what each policy retries, and [Limiters](limiters.md)
for how `AimdLimiter` admits attempts.

`ClientOptions.RetryPolicy` takes `NewRateLimitRetry(params)`, `NewResilientRetry(params, maxElapsed, budget)` or
`NoRetry{}`, and `ClientOptions.Limiter` takes `NewAimdLimiter(params)`. `RetryParams`, `RetryBudgetParams` and
`AimdParams` use their fields as given, unlike `ClientOptions`, so start from `DefaultRetryParams()`,
`DefaultRetryBudgetParams()` or `DefaultAimdParams()` and change what you need; a zero `MaxRetries` means one attempt.
The constructors refuse bad parameters with `ErrKindConfiguration`. One `*ResilientRetry` or `*AimdLimiter` passed
to several providers shares its retry budget or its limits, and `limiter.Snapshot(info)` reads a key's state.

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

reply, err := prov.Dispatch(ctx, llmclient.LlmRequest{
    Model:     "gpt-6.2-sol",
    Messages:  []llmclient.Message{llmclient.UserMessage("Ping")},
    MaxTokens: 32,
})
if err != nil {
    return err
}
key := llmclient.CallInfo{
    Operation:    llmclient.OperationDispatch,
    Provider:     "openai", // the profile id that OpenAI() gives its provider
    ProviderKind: llmclient.ProviderKindOpenAI,
    Model:        "gpt-6.2-sol",
}
snap := limiter.Snapshot(key)
fmt.Printf("text=%s limit=%g in_flight=%d\n", reply.Text(), snap.Limit, snap.InFlight)
```

Running it against `tck/server` (scenario `wire/openai-responses/retry-429-then-ok`, a `429` with `Retry-After: 0` and
then a `200`) prints the line below. The `429` had a delay hint, so the key's limit was cut from `64` to `32`.

```text
text=Pong limit=32 in_flight=0
```

A policy of your own implements `Decide(RetryContext) RetryDecision` and returns `RetryDecisionStop{}` or
`RetryDecisionRetry{Delay: ..., Source: ...}` with a `Delay` in whole milliseconds; it adds `OnSuccess(CallInfo)`
(`SuccessRecorder`) when it keeps state across calls. A limiter of your own implements
`Acquire(ctx, CallInfo) (Permit, error)` and `Permit.Release(AttemptOutcome)`. `Acquire` returns
`NewCancelledError()` at once when `ctx` is done, and refuses an attempt with
`NewRateLimitedErrorWithReason(llmclient.RateLimitReasonLimiter, nil)`.

## Cancellation

See [Cancellation](cancellation.md) for cancellation checkpoints across unary calls, streams, and retry waits.

`Dispatch`, `DispatchStream`, and `ListModels` take `context.Context` as their first argument (`nil` falls back to
`context.Background()`). Any done caller context from `context.WithCancel`, `context.WithTimeout`, or
`context.WithDeadline` maps to `*LlmProviderError` with `Kind == ErrKindCancelled`, while internal `ClientOptions`
timeouts (`UnaryDeadline`, `AwaitingResponse`, and `StreamIdle`) map to `ErrKindUpstreamTimeout` with `Phase`.

```go
cancelCtx, cancel := context.WithCancel(ctx)
cancel()
_, err = prov.Dispatch(cancelCtx, req)
// errors.As(err, &pe) -> pe.Kind == llmclient.ErrKindCancelled

timeoutCtx, stop := context.WithTimeout(ctx, 80*time.Millisecond)
defer stop()
_, err = prov.Dispatch(timeoutCtx, req)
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

## Observer and cassettes

See [Observer](observer.md) and [Cassettes](cassettes.md) for event fields, safe headers, and cassette digests.

Implement `LlmObserver` (`OnAttemptEnd(ctx, AttemptEndEvent)` and `OnCallEnd(ctx, CallEndEvent)`) and attach it through
`WithClientOptions(ClientOptions{Observer: ...})` or `CreateProvider`. Concrete adapter constructors reject
`ClientOptions.Observer` with `ErrKindConfiguration`. Callbacks run synchronously on the calling goroutine, and panics
inside a callback are recovered. `ctx` is the context passed to the call, so a trace span or a request id in it is
available; it may already be cancelled.

Wrap any `LlmProvider` with `NewRecordingProvider` to capture successful `Dispatch` calls, export the cassette with
`IntoCassette`, and replay offline with `NewReplayProvider`. Calling `recorder.Close()` closes the wrapped provider too.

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

live, err := recorder.Dispatch(ctx, req)
if err != nil {
    return err
}
cassette := recorder.IntoCassette("greeting")

replayer := llmclient.NewReplayProvider(llmclient.ProviderKindOpenAI, cassette)
defer replayer.Close()
replayed, err := replayer.Dispatch(ctx, req)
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

`github.com/descoped/llm-client/otel/go` is an optional module with one observer. It reports every call as an
OpenTelemetry span and as metrics; see [Observer](observer.md#opentelemetry) for what that means. It is a module of its
own, so the client module keeps its zero dependencies. Your application chooses the SDK and where the data goes.

```sh
go get github.com/descoped/llm-client/otel/go
```

`NewObserver` takes `Options`. Its zero value uses the global tracer and meter providers of your application:

```go
observer, err := llmclientotel.NewObserver(llmclientotel.Options{})
if err != nil {
	return err
}
provider, err := llmclient.OpenAI(apiKey,
	llmclient.WithClientOptions(llmclient.ClientOptions{Observer: observer}))
```

The [module's README](../../otel/go/README.md) has a complete program that sends to an OTLP collector, and the
[contract for all languages](../../otel/README.md) names every span, metric and attribute.

## Next

- [Names across languages](names.md) maps the main Go type, factory, method, and error names to Rust, TypeScript,
  Python, and Java.
- [Getting started](getting-started.md) covers installing the package in every language and running a first call.
