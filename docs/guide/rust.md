---
title: Rust
description: >-
  Rust 2024 idioms and runnable examples for providers, requests, tools, media endpoints, streaming, errors, retries,
  limiters, cancellation, and observers.
order: 25
section: Languages
---

# Rust

The Rust implementation lives in `rust/` as package `descoped-llm-client` and imports as `descoped_llm_client`. It
targets Rust 2024 on `tokio`.

## Installation

`descoped-llm-client` is published on [crates.io](https://crates.io/crates/descoped-llm-client) and requires Rust 2024
(`rust-version = "1.100"` in `rust/Cargo.toml`).

Add the crate together with `tokio`, `serde_json` if you build tool or JSON schema values with `serde_json::json!`, and
`tokio-stream` if you read a stream with `StreamExt::next`.

```sh
cargo add descoped-llm-client
cargo add tokio --features rt-multi-thread,macros
cargo add serde_json
cargo add tokio-stream
```

The crate sends HTTP requests with `reqwest` backed by `rustls` (no OpenSSL dependency) on `tokio`, with HTTP redirects
disabled via `reqwest::redirect::Policy::none()`.

The default feature `preserve_order` enables the `serde_json` feature of the same name, so schemas are serialized in
insertion order. Cargo feature unification applies it to every crate in the build. If your code depends on the sorted
keys of `serde_json` without that feature, add the crate with `cargo add descoped-llm-client --no-default-features`.
Schemas are then serialized with sorted keys, and models generate output fields in schema order.

## Provider lifecycle

See [Providers and endpoints](providers.md), [Credentials](credentials.md), and [Secrets](secrets.md) for endpoint
rules, credential compatibility, and secret handling.

Direct factories (`openai`, `gemini`, `gemini_vertex`, `anthropic`, `openrouter`, `openai_compatible`, `azure_openai`,
`system_one`) return `Result<Arc<dyn Provider>, LlmProviderError>`. Each factory pairs with a `*_with` variant that also
accepts `ClientOptions` and an optional base URL; `openai_compatible` and `azure_openai` always require a URL, so their
variants add only `ClientOptions`.

For profile-driven setup, validate `ProviderProfileParams` with `ProviderProfile::new`, build a `ProviderCredential`,
and pass both to `create_provider`. `Arc<dyn Provider>` is `Send + Sync` and clones across Tokio tasks without locks.

`provider.chat()` returns `Option<Arc<dyn Chat>>`, which is `Some` for every adapter except `system_one`. `Chat` defines
`dispatch`, `dispatch_stream`, `capabilities()` and `min_output_tokens()`.

`ProviderCredential` holds keys and tokens in `zeroize::Zeroizing<String>`. Formatting a credential with `Debug` or
`Display` prints `<redacted:kind>`, and `ProviderCredential` does not implement `Serialize`. There is no `close()`
method. Rust zeroizes secret memory and drops the `reqwest` connection pool when the credential, the last
`Arc<dyn Provider>` and every call interface obtained from it go out of scope.

```rust
use descoped_llm_client::{
    ClientOptions, Provider, ProviderCredential, ProviderKind, ProviderProfile,
    ProviderProfileParams, create_provider, openai, openai_with,
};
use std::sync::Arc;

fn build_providers(base_url: Option<String>) -> Result<(), Box<dyn std::error::Error>> {
    let _default_openai: Arc<dyn Provider> = openai("sk-smoke-openai")?;
    let _custom_openai =
        openai_with("sk-smoke-openai", base_url.clone(), ClientOptions::default())?;

    let mut params = ProviderProfileParams::new("openai-main", ProviderKind::Openai);
    if let Some(url) = base_url {
        params = params.with_base_url(url);
    }
    let profile = ProviderProfile::new(params)?;
    let cred = ProviderCredential::api_key("sk-smoke-openai")?;
    println!("credential: {cred}");
    let _configured = create_provider(profile, Some(cred), ClientOptions::default())?;
    Ok(())
}
```

Observed output from `println!("credential: {cred}")`:

```text
credential: <redacted:api_key>
```

## Closed enums from configuration

Every closed enum parses its name with `str::parse`, formats it with `as_str`, and lists its values in `ALL`. An unknown
name returns `LlmProviderError::Configuration`, whose message lists the valid names:

```rust
use descoped_llm_client::{LlmProviderError, ProviderKind, ReasoningEffort};

fn settings(kind: &str, effort: &str) -> Result<(ProviderKind, ReasoningEffort), LlmProviderError> {
    Ok((kind.parse()?, effort.parse()?))
}

fn main() {
    println!("{:?}", settings("anthropic", "high"));
    if let Err(error) = settings("anthropic", "hgih") {
        println!("{error}");
    }
}
```

Observed output:

```text
Ok((Anthropic, High))
configuration error: unknown reasoning effort "hgih": expected one of none, minimal, low, medium, high, xhigh, max
```

## Requests and responses

See [Requests](requests.md) and [Responses](responses.md) for message roles, preflight rules, and response layout.

Construct requests with `LlmRequest::new(model, messages, max_tokens)` and chain consuming `.with_*` methods
(`with_tools`, `with_tool_choice`, `with_provider_tools`, `with_computer_use`, `with_response_format`,
`with_sampling`, `with_reasoning`, `with_prompt_caching`, `with_provider_options`). `Message` offers `system`, `user`,
`assistant`, `tool_result`, `tool_error`, and fallible `tool_results`.

On `LlmResponse`, `text()` and `thinking()` concatenate matching blocks into owned `String` values, `parse_json()`
parses the final answer strictly into `serde_json::Value`, `tool_uses()` borrows `Vec<ToolUseRef<'_>>`, and
`to_assistant_message()` wraps the response content verbatim for replay.

Requests, responses, chunks, `ModelSpec` and `ModelInfo` implement `serde`'s `Serialize` and `Deserialize` for their
[JSON form](responses.md#json-form).

```rust
use descoped_llm_client::{CancellationToken, Chat, LlmRequest, Message};

async fn unary_example(
    chat: &dyn Chat,
    cancel: &CancellationToken,
) -> Result<(), Box<dyn std::error::Error>> {
    let req = LlmRequest::new(
        "gpt-6-luna",
        vec![
            Message::system("You are a concise test assistant."),
            Message::user("Reply with PONG."),
        ],
        1024,
    );
    let reply = chat.dispatch(req, cancel).await?;
    println!("unary: {}", reply.text());
    if let Some(usage) = reply.usage {
        println!("in={:?} out={:?}", usage.input_tokens, usage.output_tokens);
    }
    Ok(())
}
```

The `smoke/openai` scenario on `tck/server` serves `unary_example`, `streaming_example`, `tool_loop_example`, and
`structured_output_example` in sequence. Observed output for `unary_example`:

```text
unary: PONG
in=Some(12) out=Some(2)
```

## Tool use

See [Tool use](tool-use.md) for tool choice, preflight rules, and multi-turn replay.

`ToolDefinition::new(name, description, input_schema)` defers `strict` to the adapter; `.with_strict(bool)` overrides
it, and `defer_loading` is a public `Option<bool>` field. `ToolChoice` is an enum with variants `Auto`, `None`,
`Required`, and `Tool { name }`. `ToolUseRef` converts into its call ID, so `ContentBlock::tool_result(call, output)`
and `ContentBlock::tool_error(call, error)` accept the call directly. `ContentBlock::tool_result_with_media` attaches
images or PDFs. `Message::tool_results` bundles result blocks into one `user` message and returns `Err`
(`configuration`) when given an empty list.

`tool_uses()` borrows from the response, so construct tool results before dropping the response.

```rust
use descoped_llm_client::{
    CancellationToken, Chat, ContentBlock, LlmRequest, Message, ToolChoice, ToolDefinition,
};
use serde_json::{Map, Value, json};

async fn tool_loop_example(
    chat: &dyn Chat,
    cancel: &CancellationToken,
) -> Result<(), Box<dyn std::error::Error>> {
    let weather = ToolDefinition::new(
        "get_weather",
        "Return weather for a city.",
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["city"],
            "properties": { "city": { "type": "string" } }
        }),
    );
    let first = LlmRequest::new("gpt-6-luna", vec![Message::user("Weather in Oslo?")], 1024)
        .with_tools(vec![weather.clone()])
        .with_tool_choice(ToolChoice::Auto);
    let turn1 = chat.dispatch(first.clone(), cancel).await?;

    let results: Vec<ContentBlock> = turn1
        .tool_uses()
        .iter()
        .map(|call| match run_tool(call.name, call.input) {
            Ok(output) => ContentBlock::tool_result(call, output),
            Err(error) => ContentBlock::tool_error(call, error),
        })
        .collect();

    let mut messages = first.messages;
    messages.push(turn1.to_assistant_message());
    messages.push(Message::tool_results(results)?);
    let second = LlmRequest::new("gpt-6-luna", messages, 1024)
        .with_tools(vec![weather])
        .with_tool_choice(ToolChoice::None);
    let turn2 = chat.dispatch(second, cancel).await?;
    println!("{} finish={:?}", turn2.text(), turn2.finish_reason);
    Ok(())
}

fn run_tool(name: &str, input: &Map<String, Value>) -> Result<String, String> {
    match name {
        "get_weather" => {
            let city = input.get("city").and_then(Value::as_str).unwrap_or("unknown");
            Ok(format!(r#"{{"city":"{city}","temp_c":2,"condition":"clear"}}"#))
        }
        other => Err(format!("unknown tool: {other}")),
    }
}
```

Observed output in `smoke/openai` after [Requests and responses](#requests-and-responses) and [Streaming](#streaming):

```text
Weather in Oslo is 2C and clear. finish=EndTurn
```

## Provider tools

See [Provider tools](provider-tools.md) for tool semantics, provider support, and options.

`with_provider_tools` accepts a `Vec<ProviderTool>`, an enum with variants `WebSearch(WebSearch)`, `WebFetch(WebFetch)`,
`CodeExecution(CodeExecution)`, `FileSearch(FileSearch)`, `Mcp(Mcp)`, and `ToolSearch(ToolSearch)`. Convenience
constructors `ProviderTool::web_search()`, `web_fetch()`, `code_execution()`, `file_search(stores)`, `mcp(servers)`, and
`tool_search()` build default configurations. `WebSearch`, `WebFetch`, and `CodeExecution` derive `Default`, so set the
desired fields and fill the rest with `..Default::default()`.

| Rust | Purpose |
|---|---|
| `FileFilter::Object(Map)`, `FileFilter::Expression(String)` | `FileSearch.filter` for `openai` and `gemini` |
| `McpServer::new(name, url)` | MCP server definition; `authorization` accepts `ProviderCredential::oauth_bearer` |
| `reply.container_id()` | `Option<&str>` passed to `CodeExecution { container }` on follow-up calls |
| `ContentBlock::ProviderTool { provider, data }` | Provider-executed tool event, or a block of an unknown type, as a provider-specific JSON object |
| `ContentBlock::Text { citations, .. }` | Source citations (`Vec<Citation>`) attached to text |
| `TokenUsage::web_search_requests` | `Option<u64>` count of billed web search requests, in `reply.usage` |
| `FinishReason::Paused` | Paused turn to replay on the next request |

`Citation::start` and `end` are Unicode scalar (`char`) offsets, not UTF-8 byte offsets; slice with `text.chars()`
rather than byte indexing.

```rust
use descoped_llm_client::{
    CancellationToken, Chat, ContentBlock, LlmRequest, Message, ProviderTool, UserLocation,
    WebSearch,
};
use serde_json::Value;

async fn web_search_example(
    chat: &dyn Chat,
    cancel: &CancellationToken,
) -> Result<(), Box<dyn std::error::Error>> {
    let search = WebSearch {
        max_uses: Some(3),
        blocked_domains: Some(vec!["example.com".into()]),
        user_location: Some(UserLocation {
            country: Some("NO".into()),
            ..Default::default()
        }),
        ..Default::default()
    };
    let question = Message::user("What is the newest stable Rust?");
    let request = LlmRequest::new("gpt-6-luna", vec![question], 1024)
        .with_provider_tools(vec![ProviderTool::WebSearch(search)]);
    let reply = chat.dispatch(request, cancel).await?;

    for block in &reply.content {
        match block {
            ContentBlock::ProviderTool { data, .. } => {
                println!("tool: {}", data.get("type").and_then(Value::as_str).unwrap_or("?"));
            }
            ContentBlock::Text { text, citations, .. } => {
                for source in citations {
                    let (Some(start), Some(end)) = (source.start, source.end) else {
                        continue;
                    };
                    let cited: String =
                        text.chars().skip(start as usize).take((end - start) as usize).collect();
                    println!("source: {} for {cited:?}", source.url.as_deref().unwrap_or("-"));
                }
            }
            _ => {}
        }
    }
    println!("{}", reply.text());
    Ok(())
}
```

Observed output against `tck/server` (`wire/openai-responses/web-search-unary`):

```text
tool: web_search_call
source: https://blog.rust-lang.org/ for "([blog](https://blog.rust-lang.org/))"
🦀 Searching done.🦀 Rust 1.100.1 ([blog](https://blog.rust-lang.org/))
```

## Computer use

See [Computer use](computer-use.md) for supported environments, provider action schemas, and safety acknowledgements.

Enable computer use with `with_computer_use(ComputerUse::new(ComputerEnvironment::Browser))`; set `excluded_actions`
(`Vec<String>`) to block specific actions. Computer actions arrive as `ToolUseRef` items with `toolset` set to `Some`
(on `gemini`, distinguish them by `name`). Return screenshots with `ContentBlock::tool_result_with_media`, or
`ContentBlock::tool_result_with_data` when attaching provider-specific fields such as confirmed safety checks.

```rust
use descoped_llm_client::{
    CancellationToken, Chat, ComputerEnvironment, ComputerUse, ContentBlock, LlmRequest,
    MediaSource, Message, ToolUseRef,
};
use serde_json::{Map, Value};

async fn computer_use_example(
    chat: &dyn Chat,
    cancel: &CancellationToken,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut messages = vec![Message::user("Click the green button.")];
    for _ in 0..10 {
        let request = LlmRequest::new("gpt-6-luna", messages.clone(), 1024)
            .with_computer_use(ComputerUse::new(ComputerEnvironment::Browser));
        let reply = chat.dispatch(request, cancel).await?;
        let calls = reply.tool_uses();
        if calls.is_empty() {
            println!("{}", reply.text());
            return Ok(());
        }
        let results = calls.iter().map(|call| perform(*call)).collect();
        messages.push(reply.to_assistant_message());
        messages.push(Message::tool_results(results)?);
    }
    Err("no answer after 10 rounds".into())
}

/// Execute `call.input` in your browser here, then return a new screenshot.
fn perform(call: ToolUseRef<'_>) -> ContentBlock {
    println!("{} {:?}: {}", call.name, call.toolset, Value::Object(call.input.clone()));
    let png = take_screenshot();
    let media = vec![ContentBlock::image(MediaSource::base64("image/png", png))];
    match call.input.get("pending_safety_checks") {
        Some(checks) if person_confirms(checks) => {
            let data = Map::from_iter([("acknowledged_safety_checks".to_owned(), checks.clone())]);
            ContentBlock::tool_result_with_data(call, "", media, data)
        }
        _ => ContentBlock::tool_result_with_media(call, "", media),
    }
}

fn take_screenshot() -> String {
    todo!("a PNG of the screen, in base64")
}

fn person_confirms(checks: &Value) -> bool {
    todo!("show {checks} to the person and return their answer")
}
```

## Reasoning

See [Reasoning](reasoning.md) for effort mapping and thinking-block replay across provider kinds.

`with_reasoning` accepts a `ReasoningEffort`: `None`, `Minimal`, `Low`, `Medium`, `High`, `Xhigh`, or `Max`. Reasoning
is returned as `ContentBlock::Thinking { text, signature, encrypted, provider }` and
`ContentBlock::RedactedThinking { data }`; `reply.thinking()` concatenates the `text` of all `Thinking` blocks. For
`openai_compatible`, configure `ProviderProfileParams::with_reasoning_field(ReasoningField::ReasoningContent)` (or
`Reasoning` or `Content`) and construct the provider with `create_provider` to replay thinking text on subsequent turns.

```rust
use descoped_llm_client::{
    CancellationToken, Chat, ContentBlock, LlmRequest, Message, ReasoningEffort,
};

async fn reasoning_example(
    chat: &dyn Chat,
    cancel: &CancellationToken,
) -> Result<Vec<Message>, Box<dyn std::error::Error>> {
    let mut messages = vec![Message::system("Be concise."), Message::user("Hi")];
    let request = LlmRequest::new("gpt-6.2-sol", messages.clone(), 64)
        .with_reasoning(ReasoningEffort::Max);
    let reply = chat.dispatch(request, cancel).await?;
    for block in &reply.content {
        if let ContentBlock::Thinking { text, signature, encrypted, .. } = block {
            println!(
                "thinking: {text:?} signature={} encrypted={}",
                signature.is_some(),
                encrypted.is_some()
            );
        }
    }
    let output_tokens = reply.usage.and_then(|usage| usage.output_tokens);
    println!("answer: {} (out={output_tokens:?})", reply.text());
    messages.push(reply.to_assistant_message());
    Ok(messages)
}
```

Observed output against `tck/server` (`wire/openai-responses/reasoning-max`):

```text
thinking: "Short greeting." signature=false encrypted=true
answer: Hello! (out=Some(42))
```

## Structured output

See [Structured output](structured-output.md) for the schema dialect, strict parsing, and tool coercion.

`ResponseFormat` is an enum with variants `Auto` (the default) and `JsonSchema { name, schema }`.
`validate_dialect(&schema)` returns `Result<(), DialectViolation>`; `DialectViolation` exposes `path` and `reason` and
does not implement `std::error::Error`, so map it before using `?`. `parse_json()` returns a `serde_json::Value`, which
`serde_json::from_value` deserializes into a target struct (using `serde`'s `derive` feature).

For tool coercion, `coerce_via_tool_use(name, description, schema)` returns `(ToolDefinition, ToolChoice)`, and
`extract_coerced_response(&reply, name)` returns `Result<&Map<String, Value>, CoercionError>` borrowed from the
response. `CoercionError` has variants `NoToolUseBlock`, `ToolNameMismatch { expected, found }`, and `MalformedOutput`.

```rust
use descoped_llm_client::{
    CancellationToken, Chat, LlmRequest, Message, ResponseFormat, validate_dialect,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Debug, Deserialize)]
struct Answer {
    ok: bool,
    answer: i64,
}

async fn structured_output_example(
    chat: &dyn Chat,
    cancel: &CancellationToken,
) -> Result<(), Box<dyn std::error::Error>> {
    let schema = json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["ok", "answer"],
        "properties": {
            "ok": { "type": "boolean" },
            "answer": { "type": "integer" }
        }
    });
    validate_dialect(&schema).map_err(|v| format!("schema {:?}: {}", v.path, v.reason))?;

    let request = LlmRequest::new("gpt-6-luna", vec![Message::user("Return JSON.")], 1024)
        .with_response_format(ResponseFormat::JsonSchema {
            name: "smoke_answer".into(),
            schema,
        });
    let reply = chat.dispatch(request, cancel).await?;
    let answer: Answer = serde_json::from_value(reply.parse_json()?)?;
    println!("{answer:?}");
    Ok(())
}
```

Observed output in `smoke/openai` after [Tool use](#tool-use):

```text
Answer { ok: true, answer: 42 }
```

## Embeddings

See [Embeddings](embeddings.md) for request parameters, truncation limits, and vector comparison.

`embedder()` returns `Option<Arc<dyn Embedder>>`. The returned `Arc` is safe to move across tasks and remains valid
after the provider is dropped; secret memory is zeroized when both are dropped.

```rust
use descoped_llm_client::{CancellationToken, EmbeddingRequest, openai};

async fn embed_example(api_key: String) -> Result<(), Box<dyn std::error::Error>> {
    let provider = openai(api_key)?;
    let embedder = provider.embedder().ok_or("this provider has no embeddings")?;
    let request = EmbeddingRequest::new("text-embedding-3-small", ["red", "crimson", "a lake"]);
    let reply = embedder.embed(request, &CancellationToken::new()).await?;
    println!("vectors: {} of {} numbers", reply.embeddings.len(), reply.embeddings[0].len());
    Ok(())
}
```

```text
vectors: 3 of 1536 numbers
```

## Transcription

See [Transcription](transcription.md) for request parameters, supported media types, and provider support.

`transcriber()` returns `Option<Arc<dyn Transcriber>>`. Audio input uses standard base64 encoding, shown here with the
`base64` crate.

```rust
use base64::{Engine as _, engine::general_purpose::STANDARD};
use descoped_llm_client::{CancellationToken, MediaSource, TranscriptionRequest, openai};

async fn transcribe_example(api_key: String) -> Result<(), Box<dyn std::error::Error>> {
    let provider = openai(api_key)?;
    let transcriber = provider.transcriber().ok_or("this provider has no speech to text")?;
    let audio = MediaSource::base64("audio/wav", STANDARD.encode(std::fs::read("fox.wav")?));
    let request = TranscriptionRequest::new("gpt-transcribe", audio).with_languages(["en"]);
    let reply = transcriber.transcribe(request, &CancellationToken::new()).await?;
    println!("{}", reply.text);
    Ok(())
}
```

```text
The quick brown fox jumps.
```

## Images

See [Images](images.md) for request options, provider support, image editing, and refusal handling.

`image_generator()` returns `Option<Arc<dyn ImageGenerator>>`.

```rust
use descoped_llm_client::{CancellationToken, ImageFormat, ImageRequest, openai};

async fn image_example(api_key: String) -> Result<(), Box<dyn std::error::Error>> {
    let provider = openai(api_key)?;
    let generator = provider.image_generator().ok_or("this provider makes no images")?;
    let request = ImageRequest::new("gpt-image-2.5-flare", "A red bicycle against a white wall")
        .with_quality("low")
        .with_output_format(ImageFormat::Jpeg);
    let reply = generator.generate_image(request, &CancellationToken::new()).await?;
    std::fs::write("bicycle.jpg", &reply.images[0].data)?;
    println!("{}", reply.images[0].media_type);
    Ok(())
}
```

```text
image/jpeg
```

## Text-to-speech

See [Text-to-speech](speech.md) for request options, provider support, and audio output formats.

`speech_generator()` returns `Option<Arc<dyn SpeechGenerator>>`.

```rust
use descoped_llm_client::{CancellationToken, SpeechFormat, SpeechRequest, gemini};

async fn speech_example(api_key: String) -> Result<(), Box<dyn std::error::Error>> {
    let provider = gemini(api_key)?;
    let generator = provider.speech_generator().ok_or("this provider has no text to speech")?;
    let request = SpeechRequest::new("gemini-3.8-flash-lite-tts", "Your order has shipped.", SpeechFormat::Wav)
        .with_voice("Kore");
    let speech = generator.generate_speech(request, &CancellationToken::new()).await?;
    std::fs::write("shipped.wav", &speech.audio)?;
    println!("{}", speech.media_type);
    Ok(())
}
```

```text
audio/wav
```

`generate_speech_stream` streams audio progressively as a `SpeechStream` yielding `SpeechChunk` items. Dropping the
stream cancels the in-flight request.

```rust
use descoped_llm_client::{CancellationToken, SpeechChunk, SpeechFormat, SpeechRequest, gemini};
use tokio_stream::StreamExt;

async fn speech_stream_example(api_key: String) -> Result<(), Box<dyn std::error::Error>> {
    let provider = gemini(api_key)?;
    let generator = provider.speech_generator().ok_or("this provider has no text to speech")?;
    let request = SpeechRequest::new("gemini-3.8-flash-lite-tts", "Your order has shipped.", SpeechFormat::Pcm);
    let mut stream = generator.generate_speech_stream(request, &CancellationToken::new()).await?;
    let mut audio = Vec::new();
    while let Some(chunk) = stream.next().await {
        match chunk? {
            SpeechChunk::Audio { data, .. } => audio.extend_from_slice(&data),
            SpeechChunk::End { usage, .. } => println!("{} bytes, {usage:?}", audio.len()),
        }
    }
    std::fs::write("shipped.pcm", &audio)?;
    Ok(())
}
```

```text
67680 bytes, Some(SpeechUsage { input_tokens: Some(6), output_tokens: Some(36) })
```

## Decisions

See [Decisions](decisions.md) for question kinds, answers, preflight validation, and errors.

`decider()` returns `Option<Arc<dyn Decider>>`, which is `Some` only for `system_one`, `openrouter`, and `openai`
providers. `system_one_with(None, Some(base_url), options)` constructs a provider for a keyless local server. Answer
fields are `Option`s; a field that the provider omits is `None`.

```rust
use descoped_llm_client::{
    Answer, CancellationToken, ClientOptions, DecisionRequest, DecisionState, Question, system_one_with,
};

async fn decide_example() -> Result<(), Box<dyn std::error::Error>> {
    let provider = system_one_with(None, Some("http://localhost:11434".into()), ClientOptions::default())?;
    let decider = provider.decider().ok_or("this provider has no decisions")?;
    let request = DecisionRequest::new(
        "hf.co/ggml-org/Laya-GGUF:latest",
        DecisionState::text("My parcel arrived with the screen cracked. I need a replacement before Friday."),
        vec![
            Question::yes_no("complaint", "The customer is complaining."),
            Question::choice("team", "Which team should handle this ticket?", ["billing", "shipping", "returns"]),
        ],
    );
    let response = decider.decide(request, &CancellationToken::new()).await?;
    for answer in &response.answers {
        match answer {
            Answer::YesNo { id, probability, .. } => println!("{id}: yes {probability:?}"),
            Answer::Choice { id, choice, .. } => println!("{id}: {choice:?}"),
            Answer::Score { id, score, .. } => println!("{id}: {score:?}"),
            Answer::Refused { id, .. } => println!("{id}: refused"),
        }
    }
    Ok(())
}
```

Output from a local Ollama server:

```text
complaint: yes Some(0.583586157210414)
team: Some("shipping")
```

## Streaming

See [Streaming](streaming.md) for chunk ordering and unary parity.

`dispatch_stream` returns a boxed `ChunkStream` (`Pin<Box<dyn Stream<Item = Result<StreamingChunk, LlmProviderError>> +
Send>>`). Pass ownership of the stream to `collect_stream(stream, |chunk| ...)` to receive live chunks and obtain the
folded `LlmResponse`. `collect_stream` drops the stream on return or error, and callers without a live callback pass
`|_| {}`.

```rust
use descoped_llm_client::{
    CancellationToken, Chat, LlmRequest, Message, StreamingChunk, collect_stream,
};

async fn streaming_example(
    chat: &dyn Chat,
    cancel: &CancellationToken,
) -> Result<(), Box<dyn std::error::Error>> {
    let req = LlmRequest::new("gpt-6-luna", vec![Message::user("Stream PONG.")], 1024);
    let stream = chat.dispatch_stream(req, cancel).await?;
    let mut deltas = Vec::new();
    let final_reply = collect_stream(stream, |chunk| {
        if let StreamingChunk::TextDelta { text, .. } = chunk {
            deltas.push(text.clone());
        }
    })
    .await?;
    println!(
        "deltas={deltas:?} text={} finish={:?}",
        final_reply.text(),
        final_reply.finish_reason
    );
    Ok(())
}
```

Observed output against `tck/server` (`smoke/openai`):

```text
deltas=["PO", "NG"] text=PONG finish=EndTurn
```

## Errors

See [Errors](errors.md) for the closed error vocabulary and retry boundaries.

`LlmProviderError` is a closed enum deriving `thiserror::Error`. Match all variants explicitly without a `_` wildcard so
the compiler flags any unhandled case, and call `err.kind_str()` when you need the snake_case discriminator string.

```rust
use descoped_llm_client::LlmProviderError;

fn classify_error(err: &LlmProviderError) -> &'static str {
    match err {
        LlmProviderError::Cancelled => "cancelled by caller",
        LlmProviderError::Configuration { .. } => "invalid configuration or request",
        LlmProviderError::CapabilityUnsupported { .. } => "provider lacks capability",
        LlmProviderError::ContextExceeded { .. } => "prompt exceeds context window",
        LlmProviderError::Filtered { .. } => "blocked by safety filter",
        LlmProviderError::RateLimited { .. } => "rate limited (rate, quota or limiter)",
        LlmProviderError::Transient { .. } => "transient upstream failure",
        LlmProviderError::UpstreamTimeout { .. } => "upstream timeout",
        LlmProviderError::Status { .. } => "non-retryable HTTP status",
        LlmProviderError::Parse { .. } => "invalid response or JSON payload",
        LlmProviderError::Http { .. } => "network transport error",
        LlmProviderError::Internal { .. } => "internal client invariant error",
    }
}
```

## Retries and limiters

See [Retry policies](retries-and-timeouts.md#retry-policies) and [Limiters](limiters.md) for retry rules and
`AimdLimiter` admission control.

`ClientOptions.retry_policy` is an `Arc<dyn RetryPolicy>` (defaulting to `RateLimitRetry::default()`), and
`ClientOptions.limiter` is an `Option<Arc<dyn Limiter>>`. `RateLimitRetry::new(RetryParams)` and
`ResilientRetry::new(RetryParams, max_elapsed, RetryBudgetParams)` validate their parameters and return a `Result`;
`NoRetry` is a unit struct. Durations in `RetryParams` use `std::time::Duration`.

Clones of `ResilientRetry` share one retry budget and clones of `AimdLimiter` share one state; keep a clone to inspect
`budget_tokens()` or `snapshot(&CallInfo)`, and pass the same `Arc` to multiple providers to share budgets or limits.
`params()` returns the configured parameters of `RateLimitRetry`, `ResilientRetry`, and `AimdLimiter`. `ResilientRetry`
also exposes `max_elapsed()` and `budget_params()`.

Custom retry policies implement `RetryPolicy` (`decide`, plus `on_success` when stateful). Custom limiters implement
the async `Limiter` trait with `#[async_trait::async_trait]` and return a `Box<dyn Permit>`.

```rust
use descoped_llm_client::{
    AimdLimiter, CallInfo, CancellationToken, ClientOptions, LlmRequest, Message, Operation,
    ProviderKind, ResilientRetry, RetryBudgetParams, RetryParams, openai_with,
};
use std::sync::Arc;
use std::time::Duration;

async fn retry_and_limiter_example(base_url: String) -> Result<(), Box<dyn std::error::Error>> {
    let params = RetryParams {
        max_retries: 3,
        ..Default::default()
    };
    let policy = ResilientRetry::new(params, Duration::from_secs(60), RetryBudgetParams::default())?;
    let limiter = AimdLimiter::default();
    let options = ClientOptions {
        retry_policy: Arc::new(policy.clone()),
        limiter: Some(Arc::new(limiter.clone())),
        ..Default::default()
    };
    let provider = openai_with("sk-tck-openai", Some(base_url), options)?;
    let chat = provider.chat().ok_or("the provider has no chat")?;

    let request = LlmRequest::new("gpt-6.2-sol", vec![Message::user("Ping")], 32);
    let reply = chat.dispatch(request, &CancellationToken::new()).await?;
    let key = CallInfo {
        operation: Operation::Dispatch,
        provider: "openai".into(),
        provider_kind: ProviderKind::Openai,
        model: Some("gpt-6.2-sol".into()),
    };
    println!("text={} budget={}", reply.text(), policy.budget_tokens());
    println!("{:?}", limiter.snapshot(&key));
    Ok(())
}
```

Observed output against `tck/server` (`wire/openai-responses/resilient-retries-503-with-retry-after`: `503` with
`Retry-After: 0`, then `200`). The retry spent `5` tokens from the `500`-token budget and the subsequent success
credited `1` back; a `503` does not reduce the AIMD concurrency limit.

```text
text=Pong budget=496
AimdSnapshot { limit: 64.0, in_flight: 0, waiting: 0, paused_until_ms: None }
```

## Cancellation

See [Cancellation](cancellation.md) for cancellation guarantees across retries and streams.

`CancellationToken` is re-exported at the crate root from `tokio_util::sync`. Every async call accepts a
`&CancellationToken`, so clone the token or create a `child_token()` to cancel from another task.

```rust
use descoped_llm_client::{
    CancellationToken, ClientOptions, LlmRequest, Message, openai_with,
};
use std::time::Duration;

async fn cancellation_example(base_url: String) -> Result<(), Box<dyn std::error::Error>> {
    let provider = openai_with("sk-tck-openai", Some(base_url), ClientOptions::default())?;
    let chat = provider.chat().ok_or("the provider has no chat")?;
    let token = CancellationToken::new();
    let cancel_handle = token.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(20)).await;
        cancel_handle.cancel();
    });

    let req = LlmRequest::new("gpt-6.2-sol", vec![Message::user("Slow call")], 64);
    let err = chat.dispatch(req, &token).await.unwrap_err();
    println!("cancel result: kind={} ({})", err.kind_str(), classify_error(&err));
    Ok(())
}
```

Observed output against `tck/server` (`wire/openai-responses/err-cancel-in-flight`):

```text
cancel result: kind=cancelled (cancelled by caller)
```

## Certificates and trace context

See [Trust anchors and mutual TLS](providers.md#certificates-of-one-provider) and
[Trace context propagation](observer.md#trace-context-propagation) for validation rules and header semantics.

`ClientIdentity::new` validates the certificate chain and private key and returns a `Result`. `ClientOptions` takes
ownership of the identity, and its key is zeroized once the provider is constructed. `trace_context` is an
`Arc<dyn TraceContextSource>`, invoked for each HTTP attempt on the thread that polls the call.

```rust
use descoped_llm_client::{
    ClientIdentity, ClientOptions, LlmProviderError, Provider, TraceContext, TraceContextSource,
    openai_compatible_with,
};
use std::sync::Arc;

#[derive(Debug)]
struct FixedTrace(String);

impl TraceContextSource for FixedTrace {
    fn trace_context(&self) -> Option<TraceContext> {
        Some(TraceContext {
            traceparent: self.0.clone(),
            tracestate: None,
        })
    }
}

fn gateway(
    api_key: String,
    ca: String,
    chain: String,
    key: String,
) -> Result<Arc<dyn Provider>, LlmProviderError> {
    let trace = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    openai_compatible_with(
        "https://gateway.example",
        Some(api_key),
        ClientOptions {
            trust_anchors_pem: Some(ca),
            client_identity: Some(ClientIdentity::new(chain, key)?),
            trace_context: Some(Arc::new(FixedTrace(trace.into()))),
            ..Default::default()
        },
    )
}
```

## Observer and cassettes

See [Observer](observer.md) and [Cassettes](cassettes.md) for event payloads, safe headers, and cassette digests.

Implement `LlmObserver` (`Send + Sync + Debug`, with default no-op `on_attempt_end` and `on_call_end`) and attach it
through `ClientOptions { observer: Some(Arc::new(...)), ..Default::default() }` on `create_provider` or any `*_with`
factory.

`RecordingProvider::new` wraps an `Arc<dyn Provider>`; its `Chat` records each successful unary `dispatch`. Export an
`LlmCassette` with `into_cassette` and replay it offline through the `Chat` of `ReplayProvider::from_cassette`.

```rust
use descoped_llm_client::{
    AttemptEndEvent, CallEndEvent, CancellationToken, ClientOptions, LlmObserver, LlmRequest,
    Message, Provider, ProviderKind, ReasoningEffort, RecordingProvider, ReplayProvider, openai_with,
};
use std::sync::Arc;

#[derive(Debug)]
struct PrintObserver;

impl LlmObserver for PrintObserver {
    fn on_attempt_end(&self, event: &AttemptEndEvent) {
        println!(
            "attempt {} status={:?} headers={:?}",
            event.attempt, event.http_status, event.safe_headers
        );
    }

    fn on_call_end(&self, event: &CallEndEvent) {
        println!(
            "call {} {:?} outcome={:?} attempts={}",
            event.call_id, event.operation, event.outcome, event.attempts
        );
    }
}

async fn observer_and_cassette_example(base_url: String) -> Result<(), Box<dyn std::error::Error>> {
    let options = ClientOptions {
        observer: Some(Arc::new(PrintObserver)),
        ..Default::default()
    };
    let live = openai_with("sk-tck-openai", Some(base_url), options)?;
    let recorder = RecordingProvider::new(live);

    let req = LlmRequest::new(
        "gpt-6.2-sol",
        vec![Message::system("Be concise."), Message::user("Hi")],
        64,
    )
    .with_reasoning(ReasoningEffort::Low);

    let cancel = CancellationToken::new();
    let chat = recorder.chat().ok_or("the provider has no chat")?;
    let live_reply = chat.dispatch(req.clone(), &cancel).await?;

    let cassette = recorder.into_cassette("openai-greeting");
    let replayer = ReplayProvider::from_cassette(ProviderKind::Openai, &cassette);
    let replay = replayer.chat().ok_or("a replay provider has a chat")?;
    let replayed = replay.dispatch(req, &cancel).await?;
    assert_eq!(live_reply, replayed);
    println!("replay matched: {}", replayed.text());
    Ok(())
}
```

Observed output against `tck/server` (`wire/openai-responses/unary-chat-no-reasoning-double-count`):

```text
attempt 1 status=Some(200) headers={"x-ratelimit-remaining-requests": "99", "x-request-id": "req_tck_1"}
call 1 Dispatch outcome=Ok attempts=1
replay matched: Hello!
```

## Next

- [Names across languages](names.md) maps the main Rust types, factories, methods, options, and errors to TypeScript,
  Python, Java, and Go.
- [Getting started](getting-started.md) covers installing the package in every language and running a first call.
