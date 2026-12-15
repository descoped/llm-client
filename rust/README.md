# `descoped-llm-client`

Direct, zero-framework, standalone LLM client library for Rust.

Owns one clean boundary: **profile & credentials → wire request → typed `LlmResponse` or `ChunkStream`**, with 100% conformance to `spec/v0.1.md` across OpenAI Responses, OpenAI-compatible Chat Completions (Azure, Ollama, vLLM, LM Studio), Google Gemini / Vertex AI, Anthropic Messages, and OpenRouter.

## Highlights

- **Strict separation of concerns:** `ProviderKind`, secret-free `ProviderProfile`, and opaque `ProviderCredential` (`Zeroizing<String>` wiped on drop; `Debug`/`Display` always emit `<redacted:kind>`).
- **Fail-closed defaults:** Refuses unknown fields (`deny_unknown_fields`), non-ASCII or control bytes in secrets, non-loopback `http://` base URLs, unadvertised capabilities, and HTTP `3xx` redirects.
- **Explicit budgets & cancellation:** `model` and `max_tokens` are always caller-supplied. Every call accepts a `CancellationToken` (re-exported at the crate root) with cancel-biased streaming and `429`-only `Retry-After` / exponential backoff.
- **Normative `StreamAggregator`:** Folds any provider's `ChunkStream` into a typed `LlmResponse` matching unary parity.
- **Deterministic cassettes:** RFC 8785 (JCS) SHA-256 request digests via `RecordingProvider` and `ReplayProvider`.

## Installation

```toml
[dependencies]
descoped-llm-client = "0.1"
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
tokio-stream = "0.1"
```

## Quickstart

### Unary completion

```rust
use descoped_llm_client::{
    CancellationToken, ClientOptions, LlmRequest, Message, ProviderCredential, ProviderKind,
    ProviderProfile, ProviderProfileParams, create_provider,
};

# async fn example() -> Result<(), Box<dyn std::error::Error>> {
let profile = ProviderProfile::new(
    ProviderProfileParams::new("openai-main", ProviderKind::Openai)
        .with_credential_ref("openai-key"),
)?;
let credential = ProviderCredential::api_key(std::env::var("OPENAI_API_KEY")?)?;
let provider = create_provider(profile, Some(credential), ClientOptions::default())?;

let request = LlmRequest::new(
    "gpt-6.2-sol",
    vec![Message::system("Be concise."), Message::user("Hello!")],
    256,
);
let response = provider.dispatch(request, &CancellationToken::new()).await?;
println!("finish={:?} blocks={:?}", response.finish_reason, response.content);
# Ok(())
# }
```

### Streaming with `StreamAggregator`

```rust
use descoped_llm_client::{
    CancellationToken, LlmProvider, LlmRequest, Message, StreamAggregator, StreamingChunk,
};
use tokio_stream::StreamExt;

# async fn example(provider: &dyn LlmProvider) -> Result<(), Box<dyn std::error::Error>> {
let cancel = CancellationToken::new();
let request = LlmRequest::new("gpt-6.2-sol", vec![Message::user("Stream a haiku")], 256);

let mut stream = provider.dispatch_stream(request, &cancel).await?;
let mut agg = StreamAggregator::new();
while let Some(chunk) = stream.next().await {
    let chunk = chunk?;
    if let StreamingChunk::TextDelta { ref text } = chunk {
        print!("{text}");
    }
    agg.push(chunk)?;
}
let response = agg.finalize()?;
println!("\nusage: {:?}", response.usage);
# Ok(())
# }
```

### Tool use & structured outputs

```rust
use descoped_llm_client::{
    LlmRequest, Message, ResponseFormat, ToolChoice, ToolDefinition,
};
use serde_json::json;

let tool_req = LlmRequest::new("gpt-6.2-sol", vec![Message::user("Weather in Oslo?")], 256)
    .with_tools(vec![ToolDefinition {
        name: "get_weather".into(),
        description: "Lookup current weather by city".into(),
        input_schema: json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["city"],
            "properties": { "city": { "type": "string" } }
        }),
    }])
    .with_tool_choice(ToolChoice::Auto);

let json_req = LlmRequest::new("gpt-6.2-sol", vec![Message::user("Extract city")], 256)
    .with_response_format(ResponseFormat::JsonSchema {
        name: "city_result".into(),
        schema: json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["city"],
            "properties": { "city": { "type": "string" } }
        }),
    });
```

### Local Ollama / vLLM (`openai_compatible`)

The `openai_compatible` adapter automatically appends `/v1/chat/completions` to `base_url`. Omit `/v1` when configuring local servers (for example `http://127.0.0.1:11434` for Ollama or `http://127.0.0.1:8000` for vLLM). Loopback `http://` profiles without Azure fields may omit `credential_ref` and pass `None` for the credential.

```rust
use descoped_llm_client::{
    ClientOptions, ProviderKind, ProviderProfile, ProviderProfileParams, create_provider,
};

# fn example() -> Result<(), Box<dyn std::error::Error>> {
let profile = ProviderProfile::new(
    ProviderProfileParams::new("ollama-local", ProviderKind::OpenaiCompatible)
        .with_base_url("http://127.0.0.1:11434"),
)?;
let provider = create_provider(profile, None, ClientOptions::default())?;
# let _ = provider;
# Ok(())
# }
```

### Deterministic cassette recording & replay

```rust
use descoped_llm_client::{
    CancellationToken, LlmProvider, LlmRequest, ProviderKind, RecordingProvider, ReplayProvider,
};
use std::sync::Arc;

# async fn example(
#     live: Arc<dyn LlmProvider>,
#     request: LlmRequest,
# ) -> Result<(), Box<dyn std::error::Error>> {
let cancel = CancellationToken::new();
let recorder = RecordingProvider::new(live);
let live_resp = recorder.dispatch(request.clone(), &cancel).await?;

let cassette = recorder.into_cassette("my-scenario");
let replayer = ReplayProvider::from_cassette(ProviderKind::Openai, &cassette);
let replay_resp = replayer.dispatch(request, &cancel).await?;
assert_eq!(live_resp, replay_resp);
# Ok(())
# }
```

## Live Smoke Test

`cargo test` runs `smoke_harness_loopback_selftest` against the shared loopback server (`tck/smoke-selftest`) across all six vendor wire shapes (`openai`, `gemini`, `anthropic`, `openrouter`, `azure`, `compat`).

To exercise real vendor endpoints with the exact same 4-check harness (`unary_text`, `stream_text`, `tool_roundtrip`, `structured_output`), export one or more target credentials and run the ignored test:

```sh
just smoke-rust
# or directly:
cargo test --manifest-path rust/Cargo.toml --test live_smoke -- --ignored --nocapture
```

| Target | Required env vars | Optional overrides (defaults) |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | `SMOKE_OPENAI_MODEL` (`gpt-6-luna`), `SMOKE_OPENAI_BASE_URL` |
| `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `SMOKE_GEMINI_MODEL` (`gemini-3.5-flash-lite`), `SMOKE_GEMINI_BASE_URL` |
| `anthropic` | `ANTHROPIC_API_KEY` | `SMOKE_ANTHROPIC_MODEL` (`claude-sonnet-4-6`), `SMOKE_ANTHROPIC_BASE_URL` |
| `openrouter` | `OPENROUTER_API_KEY` | `SMOKE_OPENROUTER_MODEL` (`openai/gpt-6-luna`), `SMOKE_OPENROUTER_BASE_URL` |
| `azure` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` | `SMOKE_AZURE_API_VERSION` (`2025-04-01-preview`), `SMOKE_AZURE_MODEL` (deployment) |
| `compat` | `SMOKE_COMPAT_BASE_URL`, `SMOKE_COMPAT_MODEL` | `SMOKE_COMPAT_API_KEY` (omit for keyless loopback servers) |

When no target is configured, the live test prints the variable table and exits cleanly unless `SMOKE_REQUIRE_ANY=1` (or `true`).

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
