# `descoped-llm-client`

Direct, zero-framework, standalone LLM client library for Rust.

Owns one clean boundary: **profile & credentials → wire request → typed `LlmResponse` or `ChunkStream`**, with 100% conformance to `spec/v0.3.md` across OpenAI Responses, OpenAI-compatible Chat Completions (Azure, Ollama, vLLM, LM Studio), Google Gemini / Vertex AI, Anthropic Messages, and OpenRouter.

## Highlights

- **Strict separation of concerns:** `ProviderKind`, secret-free `ProviderProfile`, and opaque `ProviderCredential` (`Zeroizing<String>` wiped on drop; `Debug`/`Display` always emit `<redacted:kind>`).
- **Direct vendor factories & config-driven path:** Start in a few lines with `openai`, `gemini`, `gemini_vertex`, `anthropic`, `openrouter`, `openai_compatible`, `azure_openai`, or `system_one` (decisions), or wire validated `ProviderProfile` + `ProviderCredential` via `create_provider`.
- **Fail-closed defaults:** Refuses unknown fields (`deny_unknown_fields`), non-ASCII or control bytes in secrets, non-loopback `http://` base URLs, unadvertised capabilities, and HTTP `3xx` redirects.
- **Explicit budgets & cancellation:** `model` and `max_tokens` are always caller-supplied. Every call accepts a `CancellationToken` (re-exported at the crate root) with cancel-biased streaming. Failed attempts go through a pluggable `RetryPolicy` (default `RateLimitRetry`: `429` with reason `rate` only, honouring `retry-after-ms` / `Retry-After`, else equal-jitter backoff) and an optional `Limiter` (`AimdLimiter` ships, cut only by a `429` rate limit). `ResilientRetry` also retries `5xx`, overload and transport errors before a `2xx` head, paid from a retry budget that successes refill.
- **Normative `StreamAggregator` & `collect_stream`:** Folds any provider's `ChunkStream` into a typed `LlmResponse` matching unary parity.
- **Live model listing:** `provider.list_models(&cancel)` queries each vendor's models endpoint (paginated for Gemini Developer API and Anthropic; Vertex `gcp_adc` and `ReplayProvider` fail closed with `configuration`).
- **Deterministic cassettes:** RFC 8785 (JCS) SHA-256 request digests via `RecordingProvider` and `ReplayProvider`.

## Installation

```toml
[dependencies]
descoped-llm-client = "0.4"
serde_json = "1"
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
```

## Quickstart

A provider is the connection to one provider instance. Each kind of call goes through a call interface it gives out: `provider.chat()` returns the `Chat` (`dispatch`, `dispatch_stream`, `capabilities()`, `min_output_tokens()`), and `embedder()`, `transcriber()`, `image_generator()`, `speech_generator()` and `decider()` return theirs, each `None` when the provider does not offer that kind of call. Every adapter but `system_one` has a chat; `list_models()` is on the provider itself.

All snippets below are copied verbatim from [`tests/readme_quickstart.rs`](tests/readme_quickstart.rs), which is compile-checked in CI.

### Unary & streaming completion

```rust
use descoped_llm_client::{
    CancellationToken, LlmRequest, Message, StreamingChunk, collect_stream, openai,
};

async fn quickstart_unary_and_streaming() -> Result<(), Box<dyn std::error::Error>> {
    let provider = openai(std::env::var("OPENAI_API_KEY")?)?;
    let chat = provider.chat().ok_or("the provider has no chat")?;
    let cancel = CancellationToken::new();
    let req = LlmRequest::new(
        "gpt-6-luna",
        vec![Message::user("Explain RFC 8785 in one sentence.")],
        256,
    );

    // Unary
    let reply = chat.dispatch(req.clone(), &cancel).await?;
    println!("{}", reply.text());

    // Streaming with live callback + full LlmResponse
    let stream = chat.dispatch_stream(req, &cancel).await?;
    let streamed = collect_stream(stream, |chunk| {
        if let StreamingChunk::TextDelta { text, .. } = chunk {
            print!("{text}");
        }
    })
    .await?;
    println!("\nusage: {:?}", streamed.usage);
    Ok(())
}
```

### Multi-turn tool replay (`to_assistant_message` + `Message::tool_results`)

Use `turn1.to_assistant_message()` to preserve `Thinking`, `RedactedThinking`, and opaque `ToolUse.signature` fields verbatim across turns, and `Message::tool_results(results)` to bundle parallel tool results into one `user` turn.

```rust
use descoped_llm_client::{
    CancellationToken, ContentBlock, LlmRequest, Message, ToolChoice, ToolDefinition, gemini,
};
use serde_json::{Map, Value, json};

async fn tool_roundtrip_example<F>(run_tool: F) -> Result<(), Box<dyn std::error::Error>>
where
    F: Fn(&str, &Map<String, Value>) -> String,
{
    let provider = gemini(std::env::var("GEMINI_API_KEY")?)?;
    let chat = provider.chat().ok_or("the provider has no chat")?;
    let cancel = CancellationToken::new();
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
    let req1 = LlmRequest::new(
        "gemini-3.5-flash-lite",
        vec![Message::user("Weather in Oslo?")],
        256,
    )
    .with_tools(vec![weather_tool.clone()])
    .with_tool_choice(ToolChoice::Auto);

    let turn1 = chat.dispatch(req1.clone(), &cancel).await?;
    let calls = turn1.tool_uses();
    if !calls.is_empty() {
        let results: Vec<ContentBlock> = calls
            .iter()
            .map(|call| ContentBlock::tool_result(call.id, run_tool(call.name, call.input)))
            .collect();
        let mut messages = req1.messages;
        messages.push(turn1.to_assistant_message());
        messages.push(Message::tool_results(results)?);

        let turn2 = chat
            .dispatch(
                LlmRequest::new("gemini-3.5-flash-lite", messages, 256)
                    .with_tools(vec![weather_tool]),
                &cancel,
            )
            .await?;
        println!("{}", turn2.text());
    }
    Ok(())
}
```

### Structured outputs (`parse_json`)

`reply.parse_json()` parses the text of the final answer strictly as JSON (no markdown-fence stripping) and fails closed with `LlmProviderError::Parse` on invalid output.

```rust
use descoped_llm_client::{CancellationToken, Chat, LlmRequest, Message, ResponseFormat};
use serde_json::{Value, json};

async fn structured_output_example(chat: &dyn Chat) -> Result<Value, Box<dyn std::error::Error>> {
    let cancel = CancellationToken::new();
    let req = LlmRequest::new("gpt-6-luna", vec![Message::user("Extract city")], 256)
        .with_response_format(ResponseFormat::JsonSchema {
            name: "city_result".into(),
            schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["city"],
                "properties": { "city": { "type": "string" } }
            }),
        });
    let reply = chat.dispatch(req, &cancel).await?;
    Ok(reply.parse_json()?)
}
```

### Local Ollama / vLLM (`openai_compatible`)

The `openai_compatible` adapter automatically appends `/v1/chat/completions` and `/v1/models` to `base_url`. Omit `/v1` when configuring local servers (for example `http://127.0.0.1:11434` for Ollama or `http://127.0.0.1:8000` for vLLM). Loopback `http://` profiles without Azure fields may pass `None` for the API key.

```rust
use descoped_llm_client::{Provider, openai_compatible};
use std::sync::Arc;

fn local_openai_compatible_example() -> Result<Arc<dyn Provider>, Box<dyn std::error::Error>> {
    let provider = openai_compatible("http://127.0.0.1:11434", None)?;
    Ok(provider)
}
```

### Decisions (`system_one`, `openrouter`, `openai`)

A `system_one` provider speaks TypeSafe's System One decision protocol and gives out a `Decider` and no chat. `decide` asks typed questions about one state and returns the probabilities the model sent ([Decisions](../docs/guide/decisions.md)). An `openrouter` provider gives out a `Decider` too, over OpenRouter's `/decisions` route, with its cost and receipt in `upstream_route`, and so does an `openai` provider, over OpenAI's `/v1/decisions` route, whose yes/no questions take no definitions of yes and no. On `openai` the state may also be `DecisionState::parts`: texts, JSON values and images (`StatePart`) in the order given; an image alone is one part.

```rust
async fn decide_example() -> Result<(), Box<dyn std::error::Error>> {
    // Keyless on a loopback address; `system_one(key)` targets https://api.typesafe.ai.
    let provider = system_one_with(
        None,
        Some("http://localhost:11434".into()),
        ClientOptions::default(),
    )?;
    let decider = provider.decider().ok_or("the provider has no decider")?;
    let request = DecisionRequest::new(
        "hf.co/ggml-org/Laya-GGUF:latest",
        DecisionState::text(
            "My parcel arrived with the screen cracked. I need a replacement before Friday.",
        ),
        vec![
            Question::yes_no("complaint", "The customer is complaining."),
            Question::choice(
                "team",
                "Which team should handle this ticket?",
                ["billing", "shipping", "returns"],
            ),
            Question::score(
                "urgency",
                "How urgent is this ticket?",
                ["low", "medium", "high"],
            ),
        ],
    );
    let response = decider.decide(request, &CancellationToken::new()).await?;
    for answer in &response.answers {
        // Each field is what the provider sent, `None` when it sent none.
        match answer {
            Answer::YesNo {
                id, probability, ..
            } => println!("{id}: yes {probability:?}"),
            Answer::Choice {
                id,
                choice,
                confidence,
                ..
            } => println!("{id}: {choice:?} ({confidence:?})"),
            Answer::Score { id, score, .. } => println!("{id}: {score:?}"),
            Answer::Refused { id, .. } => println!("{id}: refused"),
        }
    }
    Ok(())
}
```

### Multi-provider routing recipe

For applications serving multiple providers, validate your profile table once at startup with `refuse_ambiguous_routes`, then resolve each model call deterministically via `resolve_model_route`:

```rust
use descoped_llm_client::{
    CancellationToken, ChatCapability, ClientOptions, LlmRequest, Message, ModelSpec, Provider,
    ProviderCredential, ProviderKind, ProviderProfile, ProviderProfileParams, create_provider,
    refuse_ambiguous_routes, resolve_model_route,
};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

async fn multi_provider_routing_example(
    openai_key: String,
    anthropic_key: String,
) -> Result<(), Box<dyn std::error::Error>> {
    let catalog = vec![
        ModelSpec {
            provider: "openai".into(),
            id: "gpt-6-luna".into(),
            aliases: vec![],
            display_name: None,
            context_window: 200_000,
            max_output: 16_384,
            capabilities: BTreeSet::from([ChatCapability::Streaming]),
            supported_reasoning: vec![],
        },
        ModelSpec {
            provider: "anthropic".into(),
            id: "claude-sonnet-4-6".into(),
            aliases: vec![],
            display_name: None,
            context_window: 200_000,
            max_output: 16_384,
            capabilities: BTreeSet::from([ChatCapability::Streaming]),
            supported_reasoning: vec![],
        },
    ];
    let p_openai = ProviderProfile::new(ProviderProfileParams::new(
        "openai-main",
        ProviderKind::Openai,
    ))?;
    let p_anthropic = ProviderProfile::new(ProviderProfileParams::new(
        "anthropic-main",
        ProviderKind::Anthropic,
    ))?;
    let profiles = vec![p_openai.clone(), p_anthropic.clone()];
    refuse_ambiguous_routes(&catalog, &profiles)?;

    let mut providers: HashMap<String, Arc<dyn Provider>> = HashMap::new();
    providers.insert(
        p_openai.id().to_string(),
        create_provider(
            p_openai,
            Some(ProviderCredential::api_key(openai_key)?),
            ClientOptions::default(),
        )?,
    );
    providers.insert(
        p_anthropic.id().to_string(),
        create_provider(
            p_anthropic,
            Some(ProviderCredential::api_key(anthropic_key)?),
            ClientOptions::default(),
        )?,
    );

    let route = resolve_model_route("claude-sonnet-4-6", &catalog, &profiles)?;
    let chat = providers[&route.profile_id]
        .chat()
        .ok_or("the provider has no chat")?;
    let req = LlmRequest::new(route.canonical_model, vec![Message::user("Hello!")], 256);
    let _reply = chat.dispatch(req, &CancellationToken::new()).await?;
    Ok(())
}
```

To keep the catalog in step with a platform, compare the output of `list_models()` with it: `reconcile_catalog(kind, &catalog, &listed)` is pure and returns `CatalogReconciliation { uncataloged, unlisted }`, the listed models your catalog lacks and the cataloged models the platform did not list.

### Certificates and trace context (`trust_anchors_pem`, `client_identity`, `trace_context`)

On `ClientOptions`, `trust_anchors_pem` is PEM text with the only authorities the provider trusts, for a server with a certificate from a private authority, and `client_identity: Some(ClientIdentity::new(chain, key)?)` is what it presents to a server that asks for a client certificate. `trace_context` is a `TraceContextSource` that gives each HTTP attempt its W3C `traceparent` and `tracestate` headers; it must not block.

### Observing calls (`ClientOptions.observer`)

Set `observer: Some(Arc::new(MyObserver))` on `ClientOptions`, with `MyObserver` implementing `LlmObserver`. `on_attempt_end` receives an `AttemptEndEvent` after every HTTP attempt (status, safe headers, duration, the wait the retry policy chose before a retry, and the time queued in a `Limiter` when one is set); `on_call_end` receives one `CallEndEvent` per call of any kind, `list_models` included (outcome, attempts, time to first output chunk, error kind). A panic inside a callback is contained and never changes the call.

### Deterministic cassette recording & replay

Record real completions into a portable RFC 8785 (JCS) SHA-256 cassette with `RecordingProvider`, whose chat records each successful unary `dispatch`, then replay them offline in tests through the chat of a `ReplayProvider`:

```rust
use descoped_llm_client::{
    CancellationToken, LlmRequest, Provider, ProviderKind, RecordingProvider, ReplayProvider,
};
use std::sync::Arc;

async fn cassette_example(
    live: Arc<dyn Provider>,
    request: LlmRequest,
) -> Result<(), Box<dyn std::error::Error>> {
    let cancel = CancellationToken::new();
    let recorder = RecordingProvider::new(live);
    let chat = recorder.chat().ok_or("the provider has no chat")?;
    let live_resp = chat.dispatch(request.clone(), &cancel).await?;

    let cassette = recorder.into_cassette("my-scenario");
    let replayer = ReplayProvider::from_cassette(ProviderKind::Openai, &cassette);
    let replay = replayer.chat().ok_or("a replay provider has a chat")?;
    let replay_resp = replay.dispatch(request, &cancel).await?;
    assert_eq!(live_resp, replay_resp);
    Ok(())
}
```

## Live Smoke Test

`cargo test` (outside CI, where it is skipped) runs `smoke_harness_loopback_selftest` against the shared loopback server (`tck/smoke-selftest`) across all six vendor wire shapes (`openai`, `gemini`, `anthropic`, `openrouter`, `azure`, `compat`).

To exercise real vendor endpoints with the same harness (`unary_text`, `stream_text`, `tool_roundtrip`, `structured_output`, `prompt_cache` for Anthropic, OpenAI and Gemini, `list_models`, then the Anthropic, OpenAI, Gemini and OpenRouter edge checks), export one or more target credentials and run the ignored test:

```sh
just smoke-rust
# or directly (the smoke test does nothing unless the opt-in variable is set):
LLM_CLIENT_LIVE_SMOKE=1 cargo test --manifest-path rust/Cargo.toml --test live_smoke -- --ignored --nocapture
```

| Target | Required env vars | Optional overrides (defaults) |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | `SMOKE_OPENAI_MODEL` (`gpt-6-luna`), `SMOKE_OPENAI_BASE_URL` |
| `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `SMOKE_GEMINI_MODEL` (`gemini-3.5-flash-lite`), `SMOKE_GEMINI_BASE_URL` |
| `anthropic` | `ANTHROPIC_API_KEY` | `SMOKE_ANTHROPIC_MODEL` (`claude-haiku-5-5`), `SMOKE_ANTHROPIC_BASE_URL` |
| `openrouter` | `OPENROUTER_API_KEY` | `SMOKE_OPENROUTER_MODEL` (`openai/gpt-6-luna`), `SMOKE_OPENROUTER_BASE_URL` |
| `azure` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` | `SMOKE_AZURE_API_VERSION` (`2025-04-01-preview`), `SMOKE_AZURE_MODEL` (deployment) |
| `compat` | `SMOKE_COMPAT_BASE_URL`, `SMOKE_COMPAT_MODEL` | `SMOKE_COMPAT_API_KEY` (omit for keyless loopback servers) |

When no target is configured, the live test prints the variable table and exits cleanly unless `SMOKE_REQUIRE_ANY=1` (or `true`); `just smoke-rust` sets it for you.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
