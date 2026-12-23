# `descoped-llm-client`

Direct, zero-framework, standalone LLM client library for Rust.

The crate owns one boundary: **profile & credentials → wire request → typed `LlmResponse` or `ChunkStream`**. It
conforms fully to `spec/v0.3.md` across OpenAI Responses, OpenAI-compatible Chat Completions (Azure, Ollama, vLLM, LM
Studio), Google Gemini / Vertex AI, Anthropic Messages, and OpenRouter.

## Highlights

- **Strict separation of concerns:** `ProviderKind`, secret-free `ProviderProfile`, and opaque `ProviderCredential`
  (`Zeroizing<String>` wiped on drop; `Debug`/`Display` always emit `<redacted:kind>`).
- **Direct vendor factories & config-driven path:** Construct a provider with `openai`, `gemini`, `gemini_vertex`,
  `anthropic`, `openrouter`, `openai_compatible`, `azure_openai`, or `system_one` (decisions), or pass a validated
  `ProviderProfile` and a `ProviderCredential` to `create_provider`.
- **Fail-closed defaults:** Rejects unknown fields (`deny_unknown_fields`), non-ASCII or control bytes in secrets,
  non-loopback `http://` base URLs, unadvertised capabilities, and HTTP `3xx` redirects.
- **Explicit budgets & cancellation:** `model` and `max_tokens` are always caller-supplied. Every call accepts a
  `CancellationToken` (re-exported at the crate root), and streams check cancellation before each chunk.
- **Pluggable retries:** The default `RateLimitRetry` retries only a `429` with reason `rate`. It honours
  `retry-after-ms` / `Retry-After` and otherwise applies equal-jitter backoff. `ResilientRetry` also retries `5xx`,
  overload and transport errors before `2xx` response headers arrive, within a retry budget that successes refill.
- **Pluggable limiters:** An optional `Limiter` admits each attempt. The built-in `AimdLimiter` reduces its concurrency
  limit only on a `429` rate limit.
- **Normative `StreamAggregator` & `collect_stream`:** Folds any provider's `ChunkStream` into a typed `LlmResponse`
  matching unary parity.
- **Live model listing:** `provider.list_models(&cancel)` queries each vendor's models endpoint (paginated for Gemini
  Developer API and Anthropic; Vertex `gcp_adc` and `ReplayProvider` fail closed with `configuration`).
- **Deterministic cassettes:** RFC 8785 (JCS) SHA-256 request digests via `RecordingProvider` and `ReplayProvider`.

## Installation

```toml
[dependencies]
descoped-llm-client = "0.4"
serde_json = "1"
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
```

## Quickstart

A provider is the connection to one configured endpoint. It exposes one call interface per operation type.
`provider.chat()` returns the `Chat` (`dispatch`, `dispatch_stream`, `capabilities()`, `min_output_tokens()`).
`embedder()`, `transcriber()`, `image_generator()`, `speech_generator()` and `decider()` return the others. Each
accessor returns `None` when the provider does not support the operation. Every adapter except `system_one` exposes a
`Chat`; `list_models()` is a method of the provider itself.

All snippets below are copied verbatim from [`tests/readme_quickstart.rs`](tests/readme_quickstart.rs), which is
compile-checked in CI.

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

Use `turn1.to_assistant_message()` to preserve `Thinking`, `RedactedThinking`, and opaque `ToolUse.signature` fields
verbatim across turns, and `Message::tool_results(results)` to bundle parallel tool results into one `user` turn.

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

`reply.parse_json()` parses the text of the final answer strictly as JSON (no markdown-fence stripping) and fails closed
with `LlmProviderError::Parse` on invalid output.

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

The `openai_compatible` adapter appends `/v1/chat/completions` and `/v1/models` to `base_url`. Omit `/v1` when
configuring local servers (for example `http://127.0.0.1:11434` for Ollama or `http://127.0.0.1:8000` for vLLM).
Loopback `http://` profiles without Azure fields accept `None` as the API key.

```rust
use descoped_llm_client::{Provider, openai_compatible};
use std::sync::Arc;

fn local_openai_compatible_example() -> Result<Arc<dyn Provider>, Box<dyn std::error::Error>> {
    let provider = openai_compatible("http://127.0.0.1:11434", None)?;
    Ok(provider)
}
```

### Decisions (`system_one`, `openrouter`, `openai`)

A `system_one` provider implements TypeSafe's System One decision protocol and exposes a `Decider` but no `Chat`.
`decide` evaluates typed questions about one state and returns the probabilities reported by the model. See
[Decisions](../docs/guide/decisions.md).

`openrouter` and `openai` providers also expose a `Decider`:

- `openrouter` uses OpenRouter's `/decisions` route and reports `settled_cost_usd` and `provider_receipt` in
  `upstream_route`.
- `openai` uses OpenAI's `/v1/decisions` route. Its yes/no questions do not support `true_means` and `false_means`. The
  state can also be `DecisionState::parts`, an ordered list of texts, JSON values and images (`StatePart`). Send a
  single image as one part.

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
        // Fields hold the provider's values; `None` when absent.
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

For applications with multiple providers, validate the profile table once at startup with `refuse_ambiguous_routes`,
then resolve each model name deterministically with `resolve_model_route`:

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

To detect drift between the catalog and a vendor's live model list, pass the output of `list_models()` to
`reconcile_catalog(kind, &catalog, &listed)`. This pure function returns
`CatalogReconciliation { uncataloged, unlisted }`: `uncataloged` holds listed model IDs missing from the catalog, and
`unlisted` holds cataloged model IDs missing from the vendor's list.

### Certificates and trace context (`trust_anchors_pem`, `client_identity`, `trace_context`)

These `ClientOptions` fields configure TLS and W3C Trace Context for one provider:

- `trust_anchors_pem` contains PEM CA certificates that replace the default trust store, for servers with a certificate
  from a private certificate authority (CA).
- `client_identity: Some(ClientIdentity::new(chain, key)?)` supplies the client certificate and private key for mutual
  TLS (mTLS).
- `trace_context` is a `TraceContextSource`, invoked once per HTTP attempt. It supplies the W3C `traceparent` and
  `tracestate` headers and must not block.

### Observing calls (`ClientOptions.observer`)

Set `observer: Some(Arc::new(MyObserver))` on `ClientOptions`, with `MyObserver` implementing `LlmObserver`.

- `on_attempt_end` receives one `AttemptEndEvent` after every HTTP attempt: status, safe headers, duration, the delay
  before a retry, and the time queued in a `Limiter` when one is configured.
- `on_call_end` receives one `CallEndEvent` per call of any operation, including `list_models`: outcome, attempts, time
  to first output chunk (`ttft_ms`), and error kind.

A panic inside a callback is contained and never affects the call.

### Deterministic cassette recording & replay

`RecordingProvider` records each successful unary `dispatch` of its `Chat` into a portable cassette keyed by RFC 8785
(JCS) SHA-256 request digests. The `Chat` of a `ReplayProvider` replays the cassette offline in tests:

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

## Live smoke test

`cargo test` runs `smoke_harness_loopback_selftest` against the shared loopback server (`tck/smoke-selftest`) for every
target: `openai`, `gemini`, `anthropic`, `openrouter`, `azure`, `compat`, and `system_one`. The self-test is skipped in
CI.

To run the same harness against live vendor endpoints, export the credentials of one or more targets and run the ignored
test. It runs `unary_text`, `stream_text`, `tool_roundtrip`, `structured_output`, `prompt_cache` (Anthropic, OpenAI and
Gemini) and `list_models`, then the Anthropic, OpenAI, Gemini and OpenRouter edge checks. The `system_one` target runs
only the `decisions` check.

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
| `compat` | `SMOKE_COMPAT_BASE_URL`, `SMOKE_COMPAT_MODEL` | `SMOKE_COMPAT_API_KEY` (omit for keyless loopback servers), `SMOKE_COMPAT_EMBEDDING_MODEL`, `SMOKE_COMPAT_TRANSCRIPTION_MODEL`, `SMOKE_COMPAT_SPEECH_MODEL` |
| `system_one` | `SMOKE_SYSTEM_ONE_BASE_URL`, `SMOKE_SYSTEM_ONE_MODEL` | `SMOKE_SYSTEM_ONE_API_KEY` |

When no target is configured, the live test prints the supported variables and exits cleanly unless
`SMOKE_REQUIRE_ANY=1` (or `true`) is set; `just smoke-rust` sets it.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
