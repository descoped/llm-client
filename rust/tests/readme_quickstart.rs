//! Compile-checked source of truth for the code snippets in `rust/README.md`.
//!
//! Every example function below is compiled by `cargo test` and `cargo clippy --all-targets`
//! in CI so README examples cannot drift from the public API.

#![allow(dead_code)]

use descoped_llm_client::{
    CancellationToken, ClientOptions, ContentBlock, LlmProvider, LlmRequest, Message, ModelSpec,
    ProviderCapability, ProviderCredential, ProviderKind, ProviderProfile, ProviderProfileParams,
    RecordingProvider, ReplayProvider, ResponseFormat, StreamingChunk, ToolChoice, ToolDefinition,
    collect_stream, create_provider, gemini, openai, openai_compatible, refuse_ambiguous_routes,
    resolve_model_route,
};
use serde_json::{Map, Value, json};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

async fn quickstart_unary_and_streaming() -> Result<(), Box<dyn std::error::Error>> {
    let provider = openai(std::env::var("OPENAI_API_KEY")?)?;
    let cancel = CancellationToken::new();
    let req = LlmRequest::new(
        "gpt-6-luna",
        vec![Message::user("Explain RFC 8785 in one sentence.")],
        256,
    );

    // Unary
    let reply = provider.dispatch(req.clone(), &cancel).await?;
    println!("{}", reply.text());

    // Streaming with live callback + full LlmResponse
    let stream = provider.dispatch_stream(req, &cancel).await?;
    let streamed = collect_stream(stream, |chunk| {
        if let StreamingChunk::TextDelta { text } = chunk {
            print!("{text}");
        }
    })
    .await?;
    println!("\nusage: {:?}", streamed.usage);
    Ok(())
}

async fn tool_roundtrip_example<F>(run_tool: F) -> Result<(), Box<dyn std::error::Error>>
where
    F: Fn(&str, &Map<String, Value>) -> String,
{
    let provider = gemini(std::env::var("GEMINI_API_KEY")?)?;
    let cancel = CancellationToken::new();
    let weather_tool = ToolDefinition {
        name: "get_weather".into(),
        description: "Return weather for a city.".into(),
        input_schema: json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["city"],
            "properties": { "city": { "type": "string" } }
        }),
    };
    let req1 = LlmRequest::new(
        "gemini-3.5-flash-lite",
        vec![Message::user("Weather in Oslo?")],
        256,
    )
    .with_tools(vec![weather_tool.clone()])
    .with_tool_choice(ToolChoice::Auto);

    let turn1 = provider.dispatch(req1.clone(), &cancel).await?;
    let calls = turn1.tool_uses();
    if !calls.is_empty() {
        let results: Vec<ContentBlock> = calls
            .iter()
            .map(|call| ContentBlock::tool_result(call.id, run_tool(call.name, call.input)))
            .collect();
        let mut messages = req1.messages;
        messages.push(turn1.to_assistant_message());
        messages.push(Message::tool_results(results)?);

        let turn2 = provider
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

async fn structured_output_example(
    provider: &dyn LlmProvider,
) -> Result<Value, Box<dyn std::error::Error>> {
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
    let reply = provider.dispatch(req, &cancel).await?;
    Ok(reply.parse_json()?)
}

fn local_openai_compatible_example() -> Result<Arc<dyn LlmProvider>, Box<dyn std::error::Error>> {
    let provider = openai_compatible("http://127.0.0.1:11434", None)?;
    Ok(provider)
}

async fn cassette_example(
    live: Arc<dyn LlmProvider>,
    request: LlmRequest,
) -> Result<(), Box<dyn std::error::Error>> {
    let cancel = CancellationToken::new();
    let recorder = RecordingProvider::new(live);
    let live_resp = recorder.dispatch(request.clone(), &cancel).await?;

    let cassette = recorder.into_cassette("my-scenario");
    let replayer = ReplayProvider::from_cassette(ProviderKind::Openai, &cassette);
    let replay_resp = replayer.dispatch(request, &cancel).await?;
    assert_eq!(live_resp, replay_resp);
    Ok(())
}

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
            capabilities: BTreeSet::from([ProviderCapability::BasicCompletion]),
            supported_reasoning: vec![],
        },
        ModelSpec {
            provider: "anthropic".into(),
            id: "claude-sonnet-4-6".into(),
            aliases: vec![],
            display_name: None,
            context_window: 200_000,
            max_output: 16_384,
            capabilities: BTreeSet::from([ProviderCapability::BasicCompletion]),
            supported_reasoning: vec![],
        },
    ];
    let p_openai = ProviderProfile::new(
        ProviderProfileParams::new("openai-main", ProviderKind::Openai)
            .with_credential_ref("openai-key"),
    )?;
    let p_anthropic = ProviderProfile::new(
        ProviderProfileParams::new("anthropic-main", ProviderKind::Anthropic)
            .with_credential_ref("anthropic-key"),
    )?;
    let profiles = vec![p_openai.clone(), p_anthropic.clone()];
    refuse_ambiguous_routes(&catalog, &profiles)?;

    let mut providers: HashMap<String, Arc<dyn LlmProvider>> = HashMap::new();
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
    let provider = &providers[&route.profile_id];
    let req = LlmRequest::new(route.canonical_model, vec![Message::user("Hello!")], 256);
    let _reply = provider.dispatch(req, &CancellationToken::new()).await?;
    Ok(())
}

#[test]
fn readme_quickstart_snippets_compile_and_route() {
    let provider = local_openai_compatible_example().expect("local loopback factory");
    assert_eq!(provider.kind(), ProviderKind::OpenaiCompatible);
}
