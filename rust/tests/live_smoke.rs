use descoped_llm_client::{
    CancellationToken, ClientOptions, ContentBlock, FinishReason, LlmProvider, LlmRequest, Message,
    ProviderCredential, ProviderKind, ProviderProfile, ProviderProfileParams, RecordingProvider,
    ResponseFormat, Role, StreamAggregator, StreamingChunk, ToolChoice, ToolDefinition,
    create_provider,
};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use tokio_stream::StreamExt;

const SYSTEM_PROMPT: &str = "You are a concise test assistant.";
const WEATHER_TOOL_NAME: &str = "get_weather";
const WEATHER_TOOL_OUTPUT: &str = r#"{"city":"Oslo","temp_c":2,"condition":"clear"}"#;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("rust/ parent is repo root")
        .to_path_buf()
}

struct SmokeTckServerGuard {
    child: Child,
    base_url: String,
}

impl SmokeTckServerGuard {
    fn start(root: &Path) -> Self {
        let manifest = root.join("tck/server/Cargo.toml");
        let wire_dir = root.join("tck/smoke-selftest");
        let build = Command::new("cargo")
            .args(["build", "--locked", "--quiet", "--manifest-path"])
            .arg(&manifest)
            .status()
            .expect("invoke cargo build for tck/server");
        assert!(build.success(), "tck/server build failed");

        let bin = root.join("tck/server/target/debug/llm-client-tck-server");
        // Fall back to `cargo run --locked --quiet` if a shared CARGO_TARGET_DIR moved the binary.
        let mut child = if bin.is_file() {
            Command::new(&bin)
                .args(["--wire-dir"])
                .arg(&wire_dir)
                .args(["--port", "0"])
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .expect("spawn tck-server binary")
        } else {
            Command::new("cargo")
                .args(["run", "--locked", "--quiet", "--manifest-path"])
                .arg(&manifest)
                .args(["--", "--wire-dir"])
                .arg(&wire_dir)
                .args(["--port", "0"])
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .expect("spawn tck-server via cargo run")
        };

        let stdout = child.stdout.take().expect("tck-server stdout");
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        reader.read_line(&mut line).expect("read TCK_SERVER_URL");
        let url = line
            .trim()
            .strip_prefix("TCK_SERVER_URL=")
            .unwrap_or_else(|| panic!("unexpected tck-server startup line: {line:?}"))
            .to_string();

        Self {
            child,
            base_url: url,
        }
    }
}

impl Drop for SmokeTckServerGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn is_text_finish_reason(reason: &FinishReason) -> bool {
    match reason {
        FinishReason::EndTurn | FinishReason::MaxTokens | FinishReason::StopSequence => true,
        FinishReason::ToolUse | FinishReason::Filtered { .. } => false,
    }
}

fn collect_text(blocks: &[ContentBlock]) -> String {
    let mut out = String::new();
    for block in blocks {
        match block {
            ContentBlock::Text { text } => out.push_str(text),
            ContentBlock::ToolUse { .. }
            | ContentBlock::ToolResult { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. } => {}
        }
    }
    out
}

/// The prompt of the `prompt_cache` check: the same text in every language, longer than the
/// vendor's minimum cacheable prompt.
fn cache_prompt() -> String {
    let mut text = String::from("Reference list for the prompt cache check.\n");
    for i in 1..=40 {
        text.push_str(&format!(
            "Entry {i}: alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike.\n"
        ));
    }
    text.push_str("Reply with exactly the single word OK.");
    text
}

fn weather_tool_definition() -> ToolDefinition {
    ToolDefinition {
        name: WEATHER_TOOL_NAME.into(),
        description: "Return the current weather for a city.".into(),
        input_schema: json!({
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name"
                }
            },
            "required": ["city"],
            "additionalProperties": false
        }),
    }
}

async fn run_smoke_target(
    provider: &dyn LlmProvider,
    target_name: &str,
    model: &str,
    prompt_cache: bool,
) -> Result<(), String> {
    let cancel = CancellationToken::new();

    // 1. unary_text
    let unary_req = LlmRequest::new(
        model,
        vec![
            Message::system(SYSTEM_PROMPT),
            Message::user("Reply with exactly the single word PONG."),
        ],
        64,
    );
    let unary_resp = provider
        .dispatch(unary_req, &cancel)
        .await
        .map_err(|e| format!("{target_name}/unary_text dispatch failed: {e}"))?;
    if unary_resp.model_id.trim().is_empty() {
        return Err(format!("{target_name}/unary_text returned empty model_id"));
    }
    let unary_text = collect_text(&unary_resp.content);
    if unary_text.trim().is_empty() {
        return Err(format!("{target_name}/unary_text returned empty text"));
    }
    if unary_resp.usage.input_tokens == 0 || unary_resp.usage.output_tokens == 0 {
        return Err(format!(
            "{target_name}/unary_text expected positive token usage, got input={} output={}",
            unary_resp.usage.input_tokens, unary_resp.usage.output_tokens
        ));
    }
    if !is_text_finish_reason(&unary_resp.finish_reason) {
        return Err(format!(
            "{target_name}/unary_text unexpected finish_reason: {:?}",
            unary_resp.finish_reason
        ));
    }
    println!(
        "[smoke] target={target_name} model={model} check=unary_text ok input_tokens={} output_tokens={}",
        unary_resp.usage.input_tokens, unary_resp.usage.output_tokens
    );

    // 2. stream_text
    let stream_req = LlmRequest::new(
        model,
        vec![
            Message::system(SYSTEM_PROMPT),
            Message::user("Reply with exactly the single word PONG."),
        ],
        64,
    );
    let mut stream = provider
        .dispatch_stream(stream_req, &cancel)
        .await
        .map_err(|e| format!("{target_name}/stream_text dispatch_stream failed: {e}"))?;
    let mut agg = StreamAggregator::new();
    let mut text_delta_chunks = 0usize;
    while let Some(item) = stream.next().await {
        let chunk = item.map_err(|e| format!("{target_name}/stream_text chunk error: {e}"))?;
        match &chunk {
            StreamingChunk::TextDelta { .. } => text_delta_chunks += 1,
            StreamingChunk::ThinkingDelta { .. }
            | StreamingChunk::ThinkingSignature { .. }
            | StreamingChunk::ThinkingEncrypted { .. }
            | StreamingChunk::RedactedThinking { .. }
            | StreamingChunk::ToolUseStart { .. }
            | StreamingChunk::ToolUseDelta { .. }
            | StreamingChunk::ToolUseSignature { .. }
            | StreamingChunk::ToolUseStop
            | StreamingChunk::MessageDelta { .. }
            | StreamingChunk::ModelId { .. }
            | StreamingChunk::UpstreamRoute { .. } => {}
        }
        agg.push(chunk)
            .map_err(|e| format!("{target_name}/stream_text aggregator push failed: {e}"))?;
    }
    let stream_resp = agg
        .finalize()
        .map_err(|e| format!("{target_name}/stream_text aggregator finalize failed: {e}"))?;
    if text_delta_chunks == 0 {
        return Err(format!(
            "{target_name}/stream_text expected at least one TextDelta chunk"
        ));
    }
    if stream_resp.model_id.trim().is_empty() {
        return Err(format!("{target_name}/stream_text returned empty model_id"));
    }
    let stream_text = collect_text(&stream_resp.content);
    if stream_text.trim().is_empty() {
        return Err(format!("{target_name}/stream_text returned empty text"));
    }
    if !is_text_finish_reason(&stream_resp.finish_reason) {
        return Err(format!(
            "{target_name}/stream_text unexpected finish_reason: {:?}",
            stream_resp.finish_reason
        ));
    }
    println!(
        "[smoke] target={target_name} model={model} check=stream_text ok input_tokens={} output_tokens={}",
        stream_resp.usage.input_tokens, stream_resp.usage.output_tokens
    );

    // 3. tool_roundtrip
    let tool = weather_tool_definition();
    let tool_user_msg = Message::user("Use the get_weather tool to check the weather in Oslo.");
    let turn1_req = LlmRequest::new(
        model,
        vec![Message::system(SYSTEM_PROMPT), tool_user_msg.clone()],
        256,
    )
    .with_tools(vec![tool.clone()])
    // Auto, not forced: some models (Claude Opus 5.5, Fable 5.2) refuse a forced tool choice, and the prompt asks for the tool.
    .with_tool_choice(ToolChoice::Auto);
    let turn1_resp = provider
        .dispatch(turn1_req, &cancel)
        .await
        .map_err(|e| format!("{target_name}/tool_roundtrip turn 1 failed: {e}"))?;

    let mut matched_weather_call = false;
    let mut tool_results = Vec::new();
    for block in &turn1_resp.content {
        match block {
            ContentBlock::ToolUse {
                id,
                name,
                input,
                signature: _,
            } => {
                if id.trim().is_empty() {
                    return Err(format!(
                        "{target_name}/tool_roundtrip turn 1 returned ToolUse with empty id"
                    ));
                }
                if name == WEATHER_TOOL_NAME {
                    let has_city = input
                        .get("city")
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.trim().is_empty());
                    if !has_city {
                        return Err(format!(
                            "{target_name}/tool_roundtrip turn 1 get_weather input missing non-empty string 'city'"
                        ));
                    }
                    matched_weather_call = true;
                }
                tool_results.push(ContentBlock::ToolResult {
                    tool_use_id: id.clone(),
                    output: WEATHER_TOOL_OUTPUT.into(),
                    is_error: false,
                });
            }
            ContentBlock::Text { .. }
            | ContentBlock::ToolResult { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. } => {}
        }
    }
    if !matched_weather_call {
        return Err(format!(
            "{target_name}/tool_roundtrip turn 1 missing ToolUse for '{WEATHER_TOOL_NAME}'"
        ));
    }

    let turn2_req = LlmRequest::new(
        model,
        vec![
            Message::system(SYSTEM_PROMPT),
            tool_user_msg,
            Message {
                role: Role::Assistant,
                content: turn1_resp.content.clone(),
            },
            Message {
                role: Role::User,
                content: tool_results,
            },
        ],
        128,
    )
    .with_tools(vec![tool])
    .with_tool_choice(ToolChoice::None);
    let turn2_resp = provider
        .dispatch(turn2_req, &cancel)
        .await
        .map_err(|e| format!("{target_name}/tool_roundtrip turn 2 failed: {e}"))?;
    let turn2_text = collect_text(&turn2_resp.content);
    if turn2_text.trim().is_empty() {
        return Err(format!(
            "{target_name}/tool_roundtrip turn 2 returned empty text"
        ));
    }
    if !is_text_finish_reason(&turn2_resp.finish_reason) {
        return Err(format!(
            "{target_name}/tool_roundtrip turn 2 unexpected finish_reason: {:?}",
            turn2_resp.finish_reason
        ));
    }
    println!(
        "[smoke] target={target_name} model={model} check=tool_roundtrip ok input_tokens={} output_tokens={}",
        turn1_resp.usage.input_tokens + turn2_resp.usage.input_tokens,
        turn1_resp.usage.output_tokens + turn2_resp.usage.output_tokens
    );

    // 4. structured_output
    let structured_req = LlmRequest::new(
        model,
        vec![
            Message::system(SYSTEM_PROMPT),
            Message::user("Return JSON with ok set to true and answer set to 42."),
        ],
        128,
    )
    .with_response_format(ResponseFormat::JsonSchema {
        name: "smoke_answer".into(),
        schema: json!({
            "type": "object",
            "properties": {
                "ok": { "type": "boolean" },
                "answer": { "type": "integer" }
            },
            "required": ["ok", "answer"],
            "additionalProperties": false
        }),
    });
    let structured_resp = provider
        .dispatch(structured_req, &cancel)
        .await
        .map_err(|e| format!("{target_name}/structured_output dispatch failed: {e}"))?;
    let structured_text = collect_text(&structured_resp.content);
    let parsed: Value = serde_json::from_str(structured_text.trim())
        .map_err(|e| format!("{target_name}/structured_output response is not valid JSON: {e}"))?;
    let obj = parsed.as_object().ok_or_else(|| {
        format!("{target_name}/structured_output expected JSON object, got {parsed}")
    })?;
    if obj.get("ok").and_then(Value::as_bool) != Some(true) {
        return Err(format!(
            "{target_name}/structured_output expected ok=true, got {parsed}"
        ));
    }
    if obj.get("answer").and_then(Value::as_i64) != Some(42) {
        return Err(format!(
            "{target_name}/structured_output expected answer=42, got {parsed}"
        ));
    }
    println!(
        "[smoke] target={target_name} model={model} check=structured_output ok input_tokens={} output_tokens={}",
        structured_resp.usage.input_tokens, structured_resp.usage.output_tokens
    );

    // prompt_cache, for anthropic only: the one vendor whose wire the flag changes. The same
    // request twice; the second reads the prompt the first wrote to the cache.
    if prompt_cache {
        let cache_req = LlmRequest::new(
            model,
            vec![
                Message::system(SYSTEM_PROMPT),
                Message::user(cache_prompt()),
            ],
            16,
        )
        .with_prompt_caching(true);
        let first = provider
            .dispatch(cache_req.clone(), &cancel)
            .await
            .map_err(|e| format!("{target_name}/prompt_cache call 1 failed: {e}"))?;
        let second = provider
            .dispatch(cache_req, &cancel)
            .await
            .map_err(|e| format!("{target_name}/prompt_cache call 2 failed: {e}"))?;
        let cached = second.usage.cached_tokens;
        if cached == 0 || cached > second.usage.input_tokens {
            return Err(format!(
                "{target_name}/prompt_cache expected 0 < cached_tokens <= input_tokens on call 2, got cached={cached} input={}",
                second.usage.input_tokens
            ));
        }
        println!(
            "[smoke] target={target_name} model={model} check=prompt_cache ok input_tokens={} output_tokens={} cached_tokens={}",
            first.usage.input_tokens + second.usage.input_tokens,
            first.usage.output_tokens + second.usage.output_tokens,
            first.usage.cached_tokens + cached
        );
    }

    // list_models
    let models = provider
        .list_models(&cancel)
        .await
        .map_err(|e| format!("{target_name}/list_models failed: {e}"))?;
    if models.is_empty() {
        return Err(format!("{target_name}/list_models returned no models"));
    }
    if let Some(bad) = models
        .iter()
        .find(|m| m.id.trim().is_empty() || m.capabilities.is_empty())
    {
        return Err(format!(
            "{target_name}/list_models returned an incomplete entry: {bad:?}"
        ));
    }
    println!(
        "[smoke] target={target_name} model={model} check=list_models ok models={}",
        models.len()
    );

    Ok(())
}

struct SelftestScenario {
    scenario_id: &'static str,
    profile_id: &'static str,
    kind: ProviderKind,
    model: &'static str,
    api_key: Option<&'static str>,
    azure: Option<(&'static str, &'static str)>,
}

#[tokio::test]
async fn smoke_harness_loopback_selftest() {
    // The smoke harness runs only on a developer machine: its self-test is skipped in CI.
    if std::env::var_os("CI").is_some() {
        println!("Skipping smoke_harness_loopback_selftest in CI");
        return;
    }
    let root = repo_root();
    let server = SmokeTckServerGuard::start(&root);
    let http = reqwest::Client::new();

    let scenarios = [
        SelftestScenario {
            scenario_id: "smoke/openai",
            profile_id: "smoke-openai",
            kind: ProviderKind::Openai,
            model: "gpt-6-luna",
            api_key: Some("sk-smoke-openai"),
            azure: None,
        },
        SelftestScenario {
            scenario_id: "smoke/gemini",
            profile_id: "smoke-gemini",
            kind: ProviderKind::Gemini,
            model: "gemini-3.5-flash-lite",
            api_key: Some("AIza-smoke-gemini"),
            azure: None,
        },
        SelftestScenario {
            scenario_id: "smoke/anthropic",
            profile_id: "smoke-anthropic",
            kind: ProviderKind::Anthropic,
            model: "claude-sonnet-4-6",
            api_key: Some("sk-ant-smoke"),
            azure: None,
        },
        SelftestScenario {
            scenario_id: "smoke/openrouter",
            profile_id: "smoke-openrouter",
            kind: ProviderKind::Openrouter,
            model: "openai/gpt-6-luna",
            api_key: Some("sk-or-smoke"),
            azure: None,
        },
        SelftestScenario {
            scenario_id: "smoke/azure",
            profile_id: "smoke-azure",
            kind: ProviderKind::OpenaiCompatible,
            model: "gpt-6-luna",
            api_key: Some("az-smoke-key"),
            azure: Some(("gpt-6-luna", "2025-04-01-preview")),
        },
        SelftestScenario {
            scenario_id: "smoke/compat",
            profile_id: "smoke-compat",
            kind: ProviderKind::OpenaiCompatible,
            model: "llama3.3",
            api_key: None,
            azure: None,
        },
    ];

    for sc in scenarios {
        let begin: Value = http
            .post(format!("{}/__tck/session", server.base_url))
            .json(&json!({ "scenario_id": sc.scenario_id }))
            .send()
            .await
            .unwrap_or_else(|e| panic!("{}: begin session HTTP error: {e}", sc.scenario_id))
            .json()
            .await
            .unwrap_or_else(|e| panic!("{}: begin session JSON error: {e}", sc.scenario_id));

        let sid = begin["session_id"]
            .as_str()
            .unwrap_or_else(|| panic!("{}: missing session_id in {begin}", sc.scenario_id));
        let base_url = begin["base_url"]
            .as_str()
            .unwrap_or_else(|| panic!("{}: missing base_url in {begin}", sc.scenario_id));

        let mut params = ProviderProfileParams::new(sc.profile_id, sc.kind).with_base_url(base_url);
        let credential = sc.api_key.map(|key| {
            ProviderCredential::api_key(key)
                .unwrap_or_else(|e| panic!("{}: invalid credential: {e}", sc.scenario_id))
        });
        if let Some((deployment, api_version)) = sc.azure {
            params = params.with_azure(deployment, api_version);
        }

        let profile = ProviderProfile::new(params)
            .unwrap_or_else(|e| panic!("{}: ProviderProfile::new failed: {e}", sc.scenario_id));
        let provider = create_provider(profile, credential, ClientOptions::default())
            .unwrap_or_else(|e| panic!("{}: create_provider failed: {e}", sc.scenario_id));

        let prompt_cache = sc.kind == ProviderKind::Anthropic;
        if let Err(err) =
            run_smoke_target(provider.as_ref(), sc.scenario_id, sc.model, prompt_cache).await
        {
            panic!("{err}");
        }

        let verify: Value = http
            .post(format!("{}/__tck/session/{sid}/verify", server.base_url))
            .send()
            .await
            .unwrap_or_else(|e| panic!("{}: verify HTTP error: {e}", sc.scenario_id))
            .json()
            .await
            .unwrap_or_else(|e| panic!("{}: verify JSON error: {e}", sc.scenario_id));
        let errors = verify
            .get("errors")
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or(0);
        assert!(
            verify["ok"].as_bool() == Some(true) && errors == 0,
            "{}: tck/server verification failed: {verify}",
            sc.scenario_id
        );
    }
}

/// Writes the target's cassette to `SMOKE_CASSETTE_DIR/rust-<target>.json` when that variable is set.
fn write_cassette(recorder: &RecordingProvider, target_name: &str) {
    let Some(dir) = non_empty_env("SMOKE_CASSETTE_DIR") else {
        return;
    };
    let cassette = recorder.into_cassette(format!("smoke/{target_name}"));
    let path = Path::new(&dir).join(format!("rust-{target_name}.json"));
    let json = serde_json::to_string_pretty(&cassette).expect("a cassette serializes");
    std::fs::write(&path, json + "\n").expect("the cassette directory is writable");
    println!("[smoke] target={target_name} cassette={}", path.display());
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name).ok().and_then(|value| {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    })
}

struct LiveTarget {
    name: &'static str,
    model: String,
    provider: Result<Arc<dyn LlmProvider>, String>,
}

fn build_provider_target(
    name: &'static str,
    model: String,
    params: ProviderProfileParams,
    api_key: Option<String>,
) -> LiveTarget {
    let provider = (|| -> Result<Arc<dyn LlmProvider>, String> {
        let credential = match api_key {
            Some(key) => Some(
                ProviderCredential::api_key(key)
                    .map_err(|e| format!("{name}: credential error: {e}"))?,
            ),
            None => None,
        };
        let profile =
            ProviderProfile::new(params).map_err(|e| format!("{name}: profile error: {e}"))?;
        create_provider(profile, credential, ClientOptions::default())
            .map_err(|e| format!("{name}: create_provider error: {e}"))
    })();
    LiveTarget {
        name,
        model,
        provider,
    }
}

fn collect_live_targets() -> Vec<LiveTarget> {
    let mut targets = Vec::new();

    if let Some(key) = non_empty_env("OPENAI_API_KEY") {
        let model = non_empty_env("SMOKE_OPENAI_MODEL").unwrap_or_else(|| "gpt-6-luna".into());
        let mut params = ProviderProfileParams::new("smoke-openai", ProviderKind::Openai);
        if let Some(base_url) = non_empty_env("SMOKE_OPENAI_BASE_URL") {
            params = params.with_base_url(base_url);
        }
        targets.push(build_provider_target("openai", model, params, Some(key)));
    }

    if let Some(key) = non_empty_env("GEMINI_API_KEY").or_else(|| non_empty_env("GOOGLE_API_KEY")) {
        let model =
            non_empty_env("SMOKE_GEMINI_MODEL").unwrap_or_else(|| "gemini-3.5-flash-lite".into());
        let mut params = ProviderProfileParams::new("smoke-gemini", ProviderKind::Gemini);
        if let Some(base_url) = non_empty_env("SMOKE_GEMINI_BASE_URL") {
            params = params.with_base_url(base_url);
        }
        targets.push(build_provider_target("gemini", model, params, Some(key)));
    }

    if let Some(key) = non_empty_env("ANTHROPIC_API_KEY") {
        let model =
            non_empty_env("SMOKE_ANTHROPIC_MODEL").unwrap_or_else(|| "claude-haiku-5-5".into());
        let mut params = ProviderProfileParams::new("smoke-anthropic", ProviderKind::Anthropic);
        if let Some(base_url) = non_empty_env("SMOKE_ANTHROPIC_BASE_URL") {
            params = params.with_base_url(base_url);
        }
        targets.push(build_provider_target("anthropic", model, params, Some(key)));
    }

    if let Some(key) = non_empty_env("OPENROUTER_API_KEY") {
        let model =
            non_empty_env("SMOKE_OPENROUTER_MODEL").unwrap_or_else(|| "openai/gpt-6-luna".into());
        let mut params = ProviderProfileParams::new("smoke-openrouter", ProviderKind::Openrouter);
        if let Some(base_url) = non_empty_env("SMOKE_OPENROUTER_BASE_URL") {
            params = params.with_base_url(base_url);
        }
        targets.push(build_provider_target(
            "openrouter",
            model,
            params,
            Some(key),
        ));
    }

    if let (Some(key), Some(endpoint), Some(deployment)) = (
        non_empty_env("AZURE_OPENAI_API_KEY"),
        non_empty_env("AZURE_OPENAI_ENDPOINT"),
        non_empty_env("AZURE_OPENAI_DEPLOYMENT"),
    ) {
        let api_version =
            non_empty_env("SMOKE_AZURE_API_VERSION").unwrap_or_else(|| "2025-04-01-preview".into());
        let model = non_empty_env("SMOKE_AZURE_MODEL").unwrap_or_else(|| deployment.clone());
        let params = ProviderProfileParams::new("smoke-azure", ProviderKind::OpenaiCompatible)
            .with_base_url(endpoint)
            .with_azure(deployment, api_version);
        targets.push(build_provider_target("azure", model, params, Some(key)));
    }

    if let (Some(base_url), Some(model)) = (
        non_empty_env("SMOKE_COMPAT_BASE_URL"),
        non_empty_env("SMOKE_COMPAT_MODEL"),
    ) {
        let api_key = non_empty_env("SMOKE_COMPAT_API_KEY");
        let params = ProviderProfileParams::new("smoke-compat", ProviderKind::OpenaiCompatible)
            .with_base_url(base_url);
        targets.push(build_provider_target("compat", model, params, api_key));
    }

    targets
}

#[tokio::test]
#[ignore = "opt-in live vendor smoke test (run via `just smoke-rust`)"]
async fn live_vendor_smoke() {
    if std::env::var("LLM_CLIENT_LIVE_SMOKE").as_deref() != Ok("1") {
        println!(
            "Skipping live_vendor_smoke: set LLM_CLIENT_LIVE_SMOKE=1 (or run `just smoke-rust`) to invoke real vendor APIs."
        );
        return;
    }
    let targets = collect_live_targets();
    if targets.is_empty() {
        println!("No live vendor smoke targets configured. Set one or more of:");
        println!(
            "  openai:     OPENAI_API_KEY (optional: SMOKE_OPENAI_MODEL, SMOKE_OPENAI_BASE_URL)"
        );
        println!(
            "  gemini:     GEMINI_API_KEY or GOOGLE_API_KEY (optional: SMOKE_GEMINI_MODEL, SMOKE_GEMINI_BASE_URL)"
        );
        println!(
            "  anthropic:  ANTHROPIC_API_KEY (optional: SMOKE_ANTHROPIC_MODEL, SMOKE_ANTHROPIC_BASE_URL)"
        );
        println!(
            "  openrouter: OPENROUTER_API_KEY (optional: SMOKE_OPENROUTER_MODEL, SMOKE_OPENROUTER_BASE_URL)"
        );
        println!(
            "  azure:      AZURE_OPENAI_API_KEY + AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_DEPLOYMENT (optional: SMOKE_AZURE_API_VERSION, SMOKE_AZURE_MODEL)"
        );
        println!(
            "  compat:     SMOKE_COMPAT_BASE_URL + SMOKE_COMPAT_MODEL (optional: SMOKE_COMPAT_API_KEY)"
        );
        let require_any = non_empty_env("SMOKE_REQUIRE_ANY")
            .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true"))
            .unwrap_or(false);
        assert!(
            !require_any,
            "SMOKE_REQUIRE_ANY is enabled, but no live vendor targets were configured"
        );
        return;
    }

    let mut failures = Vec::new();
    for target in targets {
        match target.provider {
            Ok(provider) => {
                // The recorder passes every call through and keeps the unary replies, so a passing
                // target leaves a cassette at no extra cost.
                let recorder = RecordingProvider::new(provider);
                let prompt_cache = target.name == "anthropic";
                match run_smoke_target(&recorder, target.name, &target.model, prompt_cache).await {
                    Ok(()) => write_cassette(&recorder, target.name),
                    Err(err) => {
                        eprintln!("[smoke] FAIL {err}");
                        failures.push(err);
                    }
                }
            }
            Err(err) => {
                eprintln!("[smoke] FAIL {err}");
                failures.push(err);
            }
        }
    }

    assert!(
        failures.is_empty(),
        "live vendor smoke failures:\n{}",
        failures.join("\n")
    );
}
