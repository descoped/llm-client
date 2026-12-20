---
title: Rust
description: >-
  Rust 2024 idioms and runnable examples for building providers, calling models, streaming, errors, cancellation and
  observers.
order: 25
section: Languages
---

# Rust

The Rust implementation lives in `rust/` as package `descoped-llm-client` and imports as `descoped_llm_client`. It
targets Rust 2024 on `tokio`.

## Installation

`descoped-llm-client` is published on [crates.io](https://crates.io/crates/descoped-llm-client) and requires Rust 2024
(`rust-version = "1.100"` in `rust/Cargo.toml`).

Add the crate together with `tokio`, plus `serde_json` if you build tool or JSON schema values with `serde_json::json!`.

```sh
cargo add descoped-llm-client
cargo add tokio --features rt-multi-thread,macros
cargo add serde_json
```

The crate sends HTTP requests with `reqwest` backed by `rustls` (no OpenSSL dependency) on `tokio`, with HTTP redirects
disabled via `reqwest::redirect::Policy::none()`.

## Building a provider and dropping secrets

See [Providers and endpoints](providers.md), [Credentials](credentials.md), and [Secrets](secrets.md) for endpoint
rules, credential compatibility, and secret handling.

Direct factories (`openai`, `gemini`, `gemini_vertex`, `anthropic`, `openrouter`, `openai_compatible`, `azure_openai`)
return `Result<Arc<dyn LlmProvider>, LlmProviderError>`. Each factory pairs with a `*_with` variant that also
takes `ClientOptions` and an optional base URL; `openai_compatible` and `azure_openai` always take their URL, so their
variants add only `ClientOptions`.

For profile-driven setup, validate `ProviderProfileParams` with `ProviderProfile::new`, build a `ProviderCredential`,
and pass both to `create_provider`. `Arc<dyn LlmProvider>` is `Send + Sync` and clones across Tokio tasks without locks.

`ProviderCredential` holds keys and tokens in `zeroize::Zeroizing<String>`. Formatting a credential with `Debug` or
`Display` prints `<redacted:kind>`, and `ProviderCredential` does not implement `Serialize`. There is no `close()`
method because Rust wipes secret memory and drops the `reqwest` connection pool when the last `Arc<dyn LlmProvider>` and
credential leave scope.

```rust
use descoped_llm_client::{
    ClientOptions, LlmProvider, ProviderCredential, ProviderKind, ProviderProfile,
    ProviderProfileParams, create_provider, openai, openai_with,
};
use std::sync::Arc;

fn build_providers(base_url: Option<String>) -> Result<(), Box<dyn std::error::Error>> {
    let _default_openai: Arc<dyn LlmProvider> = openai("sk-smoke-openai")?;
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

Observed output from `println!("credential: {cred}")` is shown below.

```text
credential: <redacted:api_key>
```

## Requests and responses

See [Requests](requests.md), [Responses](responses.md), and [Tool use](tool-use.md) for message roles, preflight rules,
and multi-turn tool replay.

Construct requests with `LlmRequest::new(model, messages, max_tokens)` and chain consuming `.with_*` methods
(`with_tools`, `with_tool_choice`, `with_response_format`, `with_sampling`, `with_reasoning`,
`with_prompt_caching`). `Message` offers `system`, `user`, `assistant`, `tool_result`, `tool_error`, and fallible
`tool_results`.

On `LlmResponse`, `text()` and `thinking()` concatenate matching blocks into owned `String` values, `parse_json()`
parses `text()` strictly into `serde_json::Value`, `tool_uses()` borrows `Vec<ToolUseRef<'_>>`, and
`to_assistant_message()` wraps the response content verbatim for replay.

```rust
use descoped_llm_client::{
    CancellationToken, ContentBlock, LlmProvider, LlmRequest, Message, ResponseFormat, ToolChoice,
    ToolDefinition,
};
use serde_json::{Map, Value, json};

async fn unary_example(
    provider: &dyn LlmProvider,
    cancel: &CancellationToken,
) -> Result<(), Box<dyn std::error::Error>> {
    let req = LlmRequest::new(
        "gpt-6-luna",
        vec![
            Message::system("You are a concise test assistant."),
            Message::user("Reply with PONG."),
        ],
        64,
    );
    let reply = provider.dispatch(req, cancel).await?;
    println!(
        "unary: {} (in={}, out={})",
        reply.text(),
        reply.usage.input_tokens,
        reply.usage.output_tokens
    );
    Ok(())
}

async fn tool_and_json_examples(
    provider: &dyn LlmProvider,
    cancel: &CancellationToken,
) -> Result<(), Box<dyn std::error::Error>> {
    let weather_tool = ToolDefinition::new(
        "get_weather",
        "Return weather for a city.",
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["city"],
            "properties": { "city": { "type": "string" } }
        }),
    );
    let req1 = LlmRequest::new("gpt-6-luna", vec![Message::user("Weather in Oslo?")], 256)
        .with_tools(vec![weather_tool.clone()])
        .with_tool_choice(ToolChoice::Tool {
            name: "get_weather".into(),
        });

    let turn1 = provider.dispatch(req1.clone(), cancel).await?;
    let results: Vec<ContentBlock> = turn1
        .tool_uses()
        .iter()
        .map(|call| ContentBlock::tool_result(call.id, run_weather(call.name, call.input)))
        .collect();

    let mut messages = req1.messages;
    messages.push(turn1.to_assistant_message());
    messages.push(Message::tool_results(results)?);

    let turn2 = provider
        .dispatch(
            LlmRequest::new("gpt-6-luna", messages, 128)
                .with_tools(vec![weather_tool])
                .with_tool_choice(ToolChoice::None),
            cancel,
        )
        .await?;
    println!("tool turn2: {}", turn2.text());

    let json_req = LlmRequest::new("gpt-6-luna", vec![Message::user("Return JSON.")], 128)
        .with_response_format(ResponseFormat::JsonSchema {
            name: "smoke_answer".into(),
            schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["ok", "answer"],
                "properties": {
                    "ok": { "type": "boolean" },
                    "answer": { "type": "integer" }
                }
            }),
        });
    let json_reply = provider.dispatch(json_req, cancel).await?;
    let parsed: Value = json_reply.parse_json()?;
    println!("parsed: {parsed}");
    Ok(())
}

fn run_weather(_name: &str, input: &Map<String, Value>) -> String {
    let city = input.get("city").and_then(Value::as_str).unwrap_or("unknown");
    json!({ "city": city, "temp_c": 2, "condition": "clear" }).to_string()
}
```

Running `unary_example`, `streaming_example` below, and `tool_and_json_examples` against `tck/server` with the
`smoke/openai` scenario produces the output below for the unary, tool, and JSON calls.

```text
unary: PONG (in=12, out=2)
tool turn2: Weather in Oslo is 2C and clear.
parsed: {"answer":42,"ok":true}
```

## Embeddings

See [Embeddings](embeddings.md) for the request, long texts and comparing vectors.

`embedder()` returns `Option<Arc<dyn Embedder>>`. The `Arc` can be moved into a task, and works on after the provider is
dropped; the secret is wiped when both are gone.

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

See [Transcription](transcription.md) for the request, the media types and what each provider takes.

`transcriber()` returns `Option<Arc<dyn Transcriber>>`. The recording is standard base64, here from the `base64` crate.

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

See [Images](images.md) for the request, what each provider takes, changing an image, and refusals.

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

## Text to speech

See [Text to speech](speech.md) for the request, what each provider takes, and the audio that comes back.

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

`generate_speech_stream` gives the same audio as it is made, as a `SpeechStream` of `SpeechChunk`. Dropping the
stream ends the call.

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

## Streaming

See [Streaming](streaming.md) for chunk ordering and unary parity.

`dispatch_stream` returns a boxed `ChunkStream` (`Pin<Box<dyn Stream<Item = Result<StreamingChunk, LlmProviderError>> +
Send>>`). Pass ownership of the stream to `collect_stream(stream, |chunk| ...)` to receive live chunks and obtain the
folded `LlmResponse`. `collect_stream` drops the stream on return or error, and callers without a live callback pass
`|_| {}`.

```rust
use descoped_llm_client::{
    CancellationToken, LlmProvider, LlmRequest, Message, StreamingChunk, collect_stream,
};

async fn streaming_example(
    provider: &dyn LlmProvider,
    cancel: &CancellationToken,
) -> Result<(), Box<dyn std::error::Error>> {
    let req = LlmRequest::new("gpt-6-luna", vec![Message::user("Stream PONG.")], 64);
    let stream = provider.dispatch_stream(req, cancel).await?;
    let mut deltas = Vec::new();
    let final_reply = collect_stream(stream, |chunk| {
        if let StreamingChunk::TextDelta { text } = chunk {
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

Observed output from `smoke/openai` on `tck/server` is shown below.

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

## Cancellation

See [Cancellation](cancellation.md) for cancellation guarantees across retries and streams.

`CancellationToken` is re-exported at the crate root from `tokio_util::sync`. Every async call (`dispatch`,
`dispatch_stream`, `list_models`) takes `&CancellationToken`, so clone the token or create a `child_token()` to cancel
from another task.

```rust
use descoped_llm_client::{
    CancellationToken, ClientOptions, LlmRequest, Message, openai_with,
};
use std::time::Duration;

async fn cancellation_example(base_url: String) -> Result<(), Box<dyn std::error::Error>> {
    let provider = openai_with("sk-tck-openai", Some(base_url), ClientOptions::default())?;
    let token = CancellationToken::new();
    let cancel_handle = token.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(20)).await;
        cancel_handle.cancel();
    });

    let req = LlmRequest::new("gpt-6.2-sol", vec![Message::user("Slow call")], 64);
    let err = provider.dispatch(req, &token).await.unwrap_err();
    println!("cancel result: kind={} ({})", err.kind_str(), classify_error(&err));
    Ok(())
}
```

Running against the `wire/openai-responses/err-cancel-in-flight` scenario on `tck/server` produces the output below.

```text
cancel result: kind=cancelled (cancelled by caller)
```

## Observer and cassettes

See [Observer](observer.md) and [Cassettes](cassettes.md) for event payloads, safe headers, and cassette digests.

Implement `LlmObserver` (`Send + Sync + Debug`, with default no-op `on_attempt_end` and `on_call_end`) and attach it
through `ClientOptions { observer: Some(Arc::new(...)), ..Default::default() }` on `create_provider` or any `*_with`
factory. Wrap an `Arc<dyn LlmProvider>` in `RecordingProvider::new`, export an `LlmCassette` with `into_cassette`, and
replay offline with `ReplayProvider::from_cassette`.

```rust
use descoped_llm_client::{
    AttemptEndEvent, CallEndEvent, CancellationToken, ClientOptions, LlmObserver, LlmProvider,
    LlmRequest, Message, ProviderKind, ReasoningEffort, RecordingProvider, ReplayProvider,
    openai_with,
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
    let live_reply = recorder.dispatch(req.clone(), &cancel).await?;

    let cassette = recorder.into_cassette("openai-greeting");
    let replayer = ReplayProvider::from_cassette(ProviderKind::Openai, &cassette);
    let replayed = replayer.dispatch(req, &cancel).await?;
    assert_eq!(live_reply, replayed);
    println!("replay matched: {}", replayed.text());
    Ok(())
}
```

Running against the `wire/openai-responses/unary-chat-no-reasoning-double-count` scenario on `tck/server` produces the
output below.

```text
attempt 1 status=Some(200) headers={"x-ratelimit-remaining-requests": "99", "x-request-id": "req_tck_1"}
call 1 Dispatch outcome=Ok attempts=1
replay matched: Hello!
```

## Next

- [Names across languages](names.md) maps the main Rust types, factories, methods, options, and errors to TypeScript,
  Python, Java, and Go.
- [Getting started](getting-started.md) covers installing the package in every language and running a first call.
