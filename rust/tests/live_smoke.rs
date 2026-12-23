use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use descoped_llm_client::{
    Answer, AttemptEndEvent, CallEndEvent, CallOutcome, CancellationToken, Chat, ChoiceOption,
    ClientOptions, CodeExecution, ComputerEnvironment, ComputerUse, ContentBlock, DecisionRequest,
    DecisionState, EmbeddingRequest, FinishReason, ImageFormat, ImageRequest, LlmObserver,
    LlmProviderError, LlmRequest, LlmResponse, McpServer, MediaSource, Message, Operation,
    Provider, ProviderCredential, ProviderKind, ProviderProfile, ProviderProfileParams,
    ProviderTool, Question, ReasoningEffort, RecordingProvider, ResilientRetry, ResponseFormat,
    RetrySource, Role, Sampling, SpeechChunk, SpeechFormat, SpeechRequest, StreamAggregator,
    StreamingChunk, TimeRange, TokenUsage, ToolChoice, ToolDefinition, TranscriptionRequest,
    WebSearch, create_provider,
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
const NAMED_TOOL_PROMPT: &str = "What time is it on the tracker? My ticket is number 1.";
const MAX_LOOP_ROUNDS: usize = 6;
/// Non-ASCII text in several scripts, an emoji, and characters JSON escapes.
const UNICODE_PROMPT: &str = "Repeat this line exactly and write nothing else: Ærø Ωμέγα 日本語 مرحبا 🙂 \"quoted\" back\\slash";
const UNICODE_NEEDLES: [&str; 3] = ["Ærø", "日本語", "🙂"];
/// What differs between the vendors that run the edge checks.
struct EdgeVendor {
    kind: ProviderKind,
    /// The profile id and the base URL variable of the provider that holds the refused key.
    bad_key_profile: &'static str,
    base_url_env: &'static str,
    bad_key: &'static str,
    unknown_model: &'static str,
    /// The adapter's `min_output_tokens`: the smallest `max_tokens` a request may carry.
    min_tokens: u32,
    /// The sampling values refused before the network (the API has no such parameter), not sent.
    sampling_preflight: &'static [&'static str],
    /// Reasoning `none` is refused before the network (Gemini: no level turns thinking off).
    none_preflight: bool,
    /// What proves that a reply's reasoning can be replayed.
    thinking_proof: ThinkingProof,
    /// The status the vendor answers a refused key with.
    bad_key_status: u16,
    /// The status the vendor answers a model it does not have with.
    unknown_model_status: u16,
    /// The adapter offers prompt caching (OpenRouter: no).
    prompt_cache: bool,
    /// The provider has a web fetch of its own (OpenAI: no).
    web_fetch: bool,
    /// The provider says what its tools did in blocks of their own (OpenRouter: no).
    provider_tool_blocks: bool,
    /// The prompt is cached on request (Anthropic), so a second call that reads nothing from the
    /// cache fails; OpenAI and Gemini cache on their own as best effort, so it is reported as
    /// `not_cached`.
    cache_guaranteed: bool,
    /// The model decides whether to reason (OpenAI): one without reasoning may refuse
    /// `structured_reasoning` and `thinking_replay` with a 400 (reported as refused), and a
    /// `thinking_replay` turn 1 without reasoning is reported as `not_reasoned` and replayed
    /// without it. Where it is false (Anthropic, Gemini), both fail.
    reasoning_optional: bool,
    /// The model of the `embeddings` check (Anthropic has no embeddings).
    embedding_model: Option<&'static str>,
    /// The model of the `transcription` check (Anthropic has no speech to text).
    transcription_model: Option<&'static str>,
    /// The model of the `image` check (Anthropic makes no images).
    image_model: Option<&'static str>,
    /// The model and voice of the `speech` check (OpenAI and Anthropic have no text to speech).
    speech: Option<(&'static str, &'static str)>,
    /// The model of the `decisions` check (Anthropic and Gemini have no decisions).
    decision_model: Option<&'static str>,
}

/// What a vendor returns with its reasoning that it checks again when the reply is replayed.
#[derive(Clone, Copy)]
enum ThinkingProof {
    /// A thinking block's signature (Anthropic).
    Signature,
    /// A thinking block's encrypted content (OpenAI, and OpenRouter's `reasoning_details`).
    Encrypted,
    /// A tool call's signature (Gemini's `thoughtSignature` on the `functionCall` part).
    ToolSignature,
}

const ANTHROPIC_EDGES: EdgeVendor = EdgeVendor {
    kind: ProviderKind::Anthropic,
    bad_key_profile: "smoke-anthropic-bad-key",
    base_url_env: "SMOKE_ANTHROPIC_BASE_URL",
    bad_key: "sk-ant-api03-not-a-real-key",
    unknown_model: "claude-no-such-model",
    min_tokens: 1,
    sampling_preflight: &["temperature", "top_p", "top_k"],
    none_preflight: false,
    thinking_proof: ThinkingProof::Signature,
    bad_key_status: 401,
    unknown_model_status: 404,
    prompt_cache: true,
    web_fetch: true,
    provider_tool_blocks: true,
    cache_guaranteed: true,
    reasoning_optional: false,
    embedding_model: None,
    transcription_model: None,
    image_model: None,
    speech: None,
    decision_model: None,
};

const OPENAI_EDGES: EdgeVendor = EdgeVendor {
    kind: ProviderKind::Openai,
    bad_key_profile: "smoke-openai-bad-key",
    base_url_env: "SMOKE_OPENAI_BASE_URL",
    bad_key: "sk-proj-not-a-real-key",
    unknown_model: "gpt-no-such-model",
    min_tokens: 16,
    sampling_preflight: &["top_k"],
    none_preflight: false,
    thinking_proof: ThinkingProof::Encrypted,
    bad_key_status: 401,
    unknown_model_status: 404,
    prompt_cache: true,
    web_fetch: false,
    provider_tool_blocks: true,
    cache_guaranteed: false,
    reasoning_optional: true,
    embedding_model: Some("text-embedding-3-small"),
    transcription_model: Some("gpt-transcribe"),
    image_model: Some("gpt-image-2.5-flare"),
    speech: None,
    decision_model: Some("gpt-6-luna"),
};

const GEMINI_EDGES: EdgeVendor = EdgeVendor {
    kind: ProviderKind::Gemini,
    bad_key_profile: "smoke-gemini-bad-key",
    base_url_env: "SMOKE_GEMINI_BASE_URL",
    bad_key: "AIza-not-a-real-key",
    unknown_model: "gemini-no-such-model",
    min_tokens: 1,
    sampling_preflight: &[],
    none_preflight: true,
    thinking_proof: ThinkingProof::ToolSignature,
    // Gemini answers a key it does not know with 400 INVALID_ARGUMENT, not 401.
    bad_key_status: 400,
    unknown_model_status: 404,
    prompt_cache: true,
    web_fetch: true,
    provider_tool_blocks: true,
    cache_guaranteed: false,
    reasoning_optional: false,
    embedding_model: Some("gemini-embedding-2"),
    transcription_model: Some("gemini-transcribe-1"),
    image_model: Some("gemini-3.1-flash-lite-image"),
    speech: Some(("gemini-3.8-flash-lite-tts", "Kore")),
    decision_model: None,
};

const OPENROUTER_EDGES: EdgeVendor = EdgeVendor {
    kind: ProviderKind::Openrouter,
    bad_key_profile: "smoke-openrouter-bad-key",
    base_url_env: "SMOKE_OPENROUTER_BASE_URL",
    bad_key: "sk-or-v1-not-a-real-key",
    unknown_model: "openai/no-such-model",
    min_tokens: 16,
    sampling_preflight: &[],
    none_preflight: false,
    thinking_proof: ThinkingProof::Encrypted,
    bad_key_status: 401,
    // OpenRouter answers a model id it does not know with 400, not 404.
    unknown_model_status: 400,
    prompt_cache: false,
    web_fetch: true,
    provider_tool_blocks: false,
    cache_guaranteed: false,
    reasoning_optional: true,
    embedding_model: Some("openai/text-embedding-3-small"),
    transcription_model: Some("elevenlabs/scribe-v2"),
    image_model: Some("openai/gpt-image-2.5-flare"),
    speech: Some(("google/gemini-3.8-flash-lite-tts", "Kore")),
    // OpenRouter's alias for the newest release of the family.
    decision_model: Some("~typesafe/jev-latest"),
};

/// The edge checks of a provider kind, if it has them.
fn edge_vendor(kind: ProviderKind) -> Option<&'static EdgeVendor> {
    match kind {
        ProviderKind::Anthropic => Some(&ANTHROPIC_EDGES),
        ProviderKind::Openai => Some(&OPENAI_EDGES),
        ProviderKind::Gemini => Some(&GEMINI_EDGES),
        ProviderKind::OpenaiCompatible | ProviderKind::Openrouter | ProviderKind::SystemOne => None,
    }
}

const REASONING_LEVELS: [(&str, ReasoningEffort); 5] = [
    ("none", ReasoningEffort::None),
    ("minimal", ReasoningEffort::Minimal),
    ("low", ReasoningEffort::Low),
    ("medium", ReasoningEffort::Medium),
    ("high", ReasoningEffort::High),
];

fn smoke_answer_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "ok": { "type": "boolean" },
            "answer": { "type": "integer" }
        },
        "required": ["ok", "answer"],
        "additionalProperties": false
    })
}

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
        FinishReason::ToolUse
        | FinishReason::Paused
        | FinishReason::MalformedOutput
        | FinishReason::Filtered { .. } => false,
    }
}

fn collect_text(blocks: &[ContentBlock]) -> String {
    let mut out = String::new();
    for block in blocks {
        match block {
            ContentBlock::Text { text, .. } => out.push_str(text),
            ContentBlock::ToolUse { .. }
            | ContentBlock::ToolResult { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::Image { .. }
            | ContentBlock::Document { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::ProviderTool { .. } => {}
        }
    }
    out
}

/// The prompt of the `prompt_cache` check: the same text in every language, longer than the
/// vendor's minimum cacheable prompt.
fn cache_prompt() -> String {
    let mut text = String::from("Reference list for the prompt cache check.\n");
    for i in 1..=80 {
        text.push_str(&format!(
            "Entry {i}: alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike.\n"
        ));
    }
    text.push_str("Reply with exactly the single word OK.");
    text
}

fn weather_tool_definition() -> ToolDefinition {
    ToolDefinition::new(
        WEATHER_TOOL_NAME,
        "Return the current weather for a city.",
        json!({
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
    )
}

/// `unary_text`: a one-word reply, with a model id, text, token usage and a text finish.
async fn smoke_unary_text(
    chat: &dyn Chat,
    target_name: &str,
    model: &str,
    cancel: &CancellationToken,
) -> Result<(), String> {
    let unary_req = LlmRequest::new(
        model,
        vec![
            Message::system(SYSTEM_PROMPT),
            Message::user("Reply with exactly the single word PONG."),
        ],
        1024,
    );
    let unary_resp = chat
        .dispatch(unary_req, cancel)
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
    Ok(())
}

/// `stream_text`: the same reply streamed, in text deltas that aggregate to a whole reply.
async fn smoke_stream_text(
    chat: &dyn Chat,
    target_name: &str,
    model: &str,
    cancel: &CancellationToken,
) -> Result<(), String> {
    let stream_req = LlmRequest::new(
        model,
        vec![
            Message::system(SYSTEM_PROMPT),
            Message::user("Reply with exactly the single word PONG."),
        ],
        1024,
    );
    let mut stream = chat
        .dispatch_stream(stream_req, cancel)
        .await
        .map_err(|e| format!("{target_name}/stream_text dispatch_stream failed: {e}"))?;
    let mut agg = StreamAggregator::new();
    let mut text_delta_chunks = 0usize;
    while let Some(item) = stream.next().await {
        let chunk = item.map_err(|e| format!("{target_name}/stream_text chunk error: {e}"))?;
        match &chunk {
            StreamingChunk::TextDelta { .. } => text_delta_chunks += 1,
            StreamingChunk::TextStop
            | StreamingChunk::ThinkingStop
            | StreamingChunk::Citation { .. }
            | StreamingChunk::ProviderTool { .. }
            | StreamingChunk::ThinkingDelta { .. }
            | StreamingChunk::ThinkingSignature { .. }
            | StreamingChunk::ThinkingEncrypted { .. }
            | StreamingChunk::RedactedThinking { .. }
            | StreamingChunk::ToolUseStart { .. }
            | StreamingChunk::ToolUseDelta { .. }
            | StreamingChunk::ToolUseSignature { .. }
            | StreamingChunk::ToolUseStop
            | StreamingChunk::MessageDelta { .. }
            | StreamingChunk::ModelId { .. }
            | StreamingChunk::TextSignature { .. }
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
    Ok(())
}

/// `tool_roundtrip`: a `get_weather` call with a city, then its result back for a final text.
async fn smoke_tool_roundtrip(
    chat: &dyn Chat,
    target_name: &str,
    model: &str,
    cancel: &CancellationToken,
) -> Result<(), String> {
    let tool = weather_tool_definition();
    let tool_user_msg = Message::user("Use the get_weather tool to check the weather in Oslo.");
    let turn1_req = LlmRequest::new(
        model,
        vec![Message::system(SYSTEM_PROMPT), tool_user_msg.clone()],
        1024,
    )
    .with_tools(vec![tool.clone()])
    // Auto, not forced: some models (Claude Opus 5.5, Fable 5.2) refuse a forced tool choice, and the prompt asks for the tool.
    .with_tool_choice(ToolChoice::Auto);
    let turn1_resp = chat
        .dispatch(turn1_req, cancel)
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
                toolset: _,
                signature: _,
                namespace: _,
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
                    media: Vec::new(),
                    data: None,
                });
            }
            ContentBlock::Text { .. }
            | ContentBlock::ToolResult { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::Image { .. }
            | ContentBlock::Document { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::ProviderTool { .. } => {}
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
        1024,
    )
    .with_tools(vec![tool])
    .with_tool_choice(ToolChoice::None);
    let turn2_resp = chat
        .dispatch(turn2_req, cancel)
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
    Ok(())
}

/// `structured_output`: a reply that is the JSON the schema asks for.
async fn smoke_structured_output(
    chat: &dyn Chat,
    target_name: &str,
    model: &str,
    cancel: &CancellationToken,
) -> Result<(), String> {
    let structured_req = LlmRequest::new(
        model,
        vec![
            Message::system(SYSTEM_PROMPT),
            Message::user("Return JSON with ok set to true and answer set to 42."),
        ],
        1024,
    )
    .with_response_format(ResponseFormat::JsonSchema {
        name: "smoke_answer".into(),
        schema: smoke_answer_schema(),
    });
    let structured_resp = chat
        .dispatch(structured_req, cancel)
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
    Ok(())
}

/// `prompt_cache`, for anthropic (whose wire the flag changes), openai and gemini (which cache a
/// long prompt on their own). The same request twice; the second reads what the first cached.
/// OpenAI and Gemini cache as best effort, so a second call that reads nothing is reported as
/// not_cached there.
async fn smoke_prompt_cache(
    chat: &dyn Chat,
    target_name: &str,
    model: &str,
    cancel: &CancellationToken,
    vendor: &EdgeVendor,
) -> Result<(), String> {
    let cache_req = LlmRequest::new(
        model,
        vec![
            Message::system(SYSTEM_PROMPT),
            Message::user(cache_prompt()),
        ],
        16,
    )
    .with_prompt_caching(true);
    let first = chat
        .dispatch(cache_req.clone(), cancel)
        .await
        .map_err(|e| format!("{target_name}/prompt_cache call 1 failed: {e}"))?;
    let second = chat
        .dispatch(cache_req, cancel)
        .await
        .map_err(|e| format!("{target_name}/prompt_cache call 2 failed: {e}"))?;
    let cached = second.usage.cached_tokens;
    if (cached == 0 && vendor.cache_guaranteed) || cached > second.usage.input_tokens {
        return Err(format!(
            "{target_name}/prompt_cache expected 0 < cached_tokens <= input_tokens on call 2, got cached={cached} input={}",
            second.usage.input_tokens
        ));
    }
    println!(
        "[smoke] target={target_name} model={model} check=prompt_cache ok input_tokens={} output_tokens={} cached_tokens={}{}",
        first.usage.input_tokens + second.usage.input_tokens,
        first.usage.output_tokens + second.usage.output_tokens,
        first.usage.cached_tokens + cached,
        if cached == 0 { " not_cached" } else { "" }
    );
    Ok(())
}

/// `list_models`: the models, each with an id, and a published context window where the
/// vendor publishes one.
async fn smoke_list_models(
    provider: &dyn Provider,
    target_name: &str,
    model: &str,
    cancel: &CancellationToken,
) -> Result<(), String> {
    let models = provider
        .list_models(cancel)
        .await
        .map_err(|e| format!("{target_name}/list_models failed: {e}"))?;
    if models.is_empty() {
        return Err(format!("{target_name}/list_models returned no models"));
    }
    if models.iter().any(|m| m.id.trim().is_empty()) {
        return Err(format!("{target_name}/list_models returned an empty id"));
    }
    if matches!(target_name, "anthropic" | "gemini" | "openrouter")
        && !models.iter().any(|m| m.context_window.is_some())
    {
        return Err(format!(
            "{target_name}/list_models returned no published context window"
        ));
    }
    println!(
        "[smoke] target={target_name} model={model} check=list_models ok models={}",
        models.len()
    );
    Ok(())
}

async fn run_smoke_target(
    provider: &dyn Provider,
    target_name: &str,
    model: &str,
    prompt_cache: Option<&EdgeVendor>,
) -> Result<(), String> {
    let cancel = CancellationToken::new();
    let chat = provider
        .chat()
        .ok_or_else(|| format!("{target_name}: the provider has no chat"))?;
    let chat = chat.as_ref();

    smoke_unary_text(chat, target_name, model, &cancel).await?;
    smoke_stream_text(chat, target_name, model, &cancel).await?;
    smoke_tool_roundtrip(chat, target_name, model, &cancel).await?;
    smoke_structured_output(chat, target_name, model, &cancel).await?;
    if let Some(vendor) = prompt_cache.filter(|v| v.prompt_cache) {
        smoke_prompt_cache(chat, target_name, model, &cancel, vendor).await?;
    }
    smoke_list_models(provider, target_name, model, &cancel).await?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Edge checks (Anthropic, OpenAI and Gemini): every request feature the adapter maps, run live
// once per language after the shared checks. `recorded` keeps the replies of requests built from
// fixed inputs; `direct` serves the calls whose request carries an earlier reply (or a stream),
// and `bad_key` holds a credential the vendor refuses.

fn bad_key_provider(vendor: &EdgeVendor, base_url: Option<&str>) -> Arc<dyn Provider> {
    let mut params = ProviderProfileParams::new(vendor.bad_key_profile, vendor.kind);
    if let Some(url) = base_url {
        params = params.with_base_url(url);
    }
    let profile = ProviderProfile::new(params).expect("bad-key profile");
    let credential = ProviderCredential::api_key(vendor.bad_key).expect("bad-key credential");
    create_provider(profile, Some(credential), ClientOptions::default()).expect("bad-key provider")
}

/// A `400` saying the model does not accept a request feature: the vendor's choice per model,
/// reported as `refused_by_model` rather than failed.
fn refused_by_model(err: &LlmProviderError) -> bool {
    match err {
        LlmProviderError::Status {
            status: 400,
            message,
        } => {
            let m = message.to_ascii_lowercase();
            m.contains("not supported")
                || m.contains("does not support")
                || m.contains("deprecated")
                || m.contains("cannot be disabled")
        }
        // OpenRouter, for a model no host of which takes the input.
        LlmProviderError::Status {
            status: 404,
            message,
        } => message.contains("No endpoints found that support"),
        _ => false,
    }
}

/// Prints one line per HTTP attempt (its status, its time and, when the policy retried it, the wait)
/// and one per call, so a run shows how long the vendor took and how the policy rode out a busy one.
#[derive(Debug)]
struct RetryReporter {
    target: String,
}

impl LlmObserver for RetryReporter {
    fn on_attempt_end(&self, event: &AttemptEndEvent) {
        let status = event
            .http_status
            .map_or_else(|| "none".to_string(), |s| s.to_string());
        let retry = event.retry.as_ref().map_or_else(String::new, |retry| {
            let source = match retry.source {
                RetrySource::RetryAfter => "retry_after",
                RetrySource::Backoff => "backoff",
            };
            format!(" delay_ms={} source={source}", retry.delay_ms)
        });
        println!(
            "[smoke] attempt target={} attempt={} status={status} duration_ms={}{retry}",
            self.target, event.attempt, event.duration_ms
        );
    }

    fn on_call_end(&self, event: &CallEndEvent) {
        let operation = match event.operation {
            Operation::Dispatch => "dispatch",
            Operation::DispatchStream => "dispatch_stream",
            Operation::ListModels => "list_models",
            Operation::Embed => "embed",
            Operation::Transcribe => "transcribe",
            Operation::GenerateImage => "generate_image",
            Operation::GenerateSpeech => "generate_speech",
            Operation::GenerateSpeechStream => "generate_speech_stream",
            Operation::Decide => "decide",
        };
        let outcome = match event.outcome {
            CallOutcome::Ok => "ok",
            CallOutcome::Error => "error",
            CallOutcome::Abandoned => "abandoned",
        };
        println!(
            "[smoke] call target={} operation={operation} outcome={outcome} attempts={} duration_ms={}",
            self.target, event.attempts, event.duration_ms
        );
    }
}

/// The options a smoke target runs with: `ResilientRetry`, as a caller that wants to ride out a
/// busy vendor would choose, and an observer that reports each retry.
fn smoke_options(target: &str) -> ClientOptions {
    ClientOptions {
        retry_policy: Arc::new(ResilientRetry::default()),
        observer: Some(Arc::new(RetryReporter {
            target: target.to_string(),
        })),
        ..ClientOptions::default()
    }
}

fn report(target_name: &str, model: &str, check: &str, usages: &[&TokenUsage]) {
    let input: u64 = usages.iter().map(|u| u.input_tokens).sum();
    let output: u64 = usages.iter().map(|u| u.output_tokens).sum();
    println!(
        "[smoke] target={target_name} model={model} check={check} ok input_tokens={input} output_tokens={output}"
    );
}

/// One line for a check that sends one request per parameter value: which were accepted (`:ok`),
/// refused by the model (`:refused`) or refused before the network (`:preflight`).
fn report_params(
    target_name: &str,
    model: &str,
    check: &str,
    usages: &[TokenUsage],
    seen: &[String],
) {
    let input: u64 = usages.iter().map(|u| u.input_tokens).sum();
    let output: u64 = usages.iter().map(|u| u.output_tokens).sum();
    println!(
        "[smoke] target={target_name} model={model} check={check} ok input_tokens={input} output_tokens={output} {}",
        seen.join(",")
    );
}

fn report_refused(target_name: &str, model: &str, check: &str, err: &LlmProviderError) {
    println!(
        "[smoke] target={target_name} model={model} check={check} ok refused_by_model ({err})"
    );
}

/// A public MCP server that takes no token, which every provider with MCP servers can reach.
const MCP_SERVER_URL: &str = "https://developers.openai.com/mcp";
/// The server's name: Gemini takes no `-` in it.
const MCP_SERVER_NAME: &str = "openai_docs";

fn has_provider_tool(resp: &LlmResponse) -> bool {
    resp.content
        .iter()
        .any(|block| matches!(block, ContentBlock::ProviderTool { .. }))
}

/// Whether the answer names a source; every source must have a web address and a place inside
/// its text.
fn check_citations(resp: &LlmResponse) -> Result<bool, String> {
    let mut cited = false;
    for block in &resp.content {
        if let ContentBlock::Text {
            text, citations, ..
        } = block
        {
            for citation in citations {
                cited = true;
                let length = text.chars().count() as u64;
                if !citation
                    .url
                    .as_deref()
                    .is_some_and(|url| url.starts_with("http"))
                    || citation.end.is_some_and(|end| end > length)
                {
                    return Err(format!("{citation:?} does not fit a text of {length}"));
                }
            }
        }
    }
    Ok(cited)
}

fn tool_uses(resp: &LlmResponse) -> Vec<(String, String, serde_json::Map<String, Value>)> {
    resp.content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolUse {
                id, name, input, ..
            } => Some((id.clone(), name.clone(), input.clone())),
            _ => None,
        })
        .collect()
}

/// `tck/smoke-tools.json`: a tool list as an MCP server returns it, a task, and the results.
fn smoke_tools() -> Value {
    let path = repo_root().join("tck/smoke-tools.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("read tck/smoke-tools.json"))
        .expect("parse tck/smoke-tools.json")
}

/// `tck/smoke-media.json`: a question about an image and a PDF, and what the answer names.
fn smoke_media() -> Value {
    let path = repo_root().join("tck/smoke-media.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("read tck/smoke-media.json"))
        .expect("parse tck/smoke-media.json")
}

fn smoke_tool_definitions(doc: &Value) -> Vec<ToolDefinition> {
    let text = |tool: &Value, key: &str| tool[key].as_str().expect("a string").to_string();
    doc["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .map(|tool| {
            ToolDefinition::new(
                text(tool, "name"),
                text(tool, "description"),
                tool["inputSchema"].clone(),
            )
        })
        .collect()
}

/// The first scripted result for the tool, with the id the call asks for if it names one: its
/// text and whether it is an error.
fn scripted_result(
    doc: &Value,
    name: &str,
    input: &serde_json::Map<String, Value>,
) -> (String, bool) {
    doc["results"]
        .as_array()
        .expect("results")
        .iter()
        .find(|r| r["name"] == name && r.get("id").is_none_or(|id| input.get("id") == Some(id)))
        .map_or(("Unknown tool".into(), true), |r| {
            (
                r["text"].as_str().expect("text").to_string(),
                r["isError"] == true,
            )
        })
}

fn weather_request(model: &str, prompt: &str, max_tokens: u32) -> LlmRequest {
    LlmRequest::new(
        model,
        vec![Message::system(SYSTEM_PROMPT), Message::user(prompt)],
        max_tokens,
    )
    .with_tools(vec![weather_tool_definition()])
}

async fn stream_collect(
    chat: &dyn Chat,
    req: LlmRequest,
    cancel: &CancellationToken,
) -> Result<(LlmResponse, Vec<&'static str>), LlmProviderError> {
    let mut stream = chat.dispatch_stream(req, cancel).await?;
    let mut agg = StreamAggregator::new();
    let mut seen = Vec::new();
    while let Some(item) = stream.next().await {
        let chunk = item?;
        let kind = match &chunk {
            StreamingChunk::ThinkingDelta { .. } => "thinking_delta",
            StreamingChunk::ThinkingSignature { .. } => "thinking_signature",
            StreamingChunk::ThinkingEncrypted { .. } => "thinking_encrypted",
            StreamingChunk::ToolUseStart { .. } => "tool_use_start",
            StreamingChunk::ToolUseDelta { .. } => "tool_use_delta",
            StreamingChunk::ToolUseSignature { .. } => "tool_use_signature",
            StreamingChunk::TextDelta { .. }
            | StreamingChunk::TextStop
            | StreamingChunk::ThinkingStop
            | StreamingChunk::Citation { .. }
            | StreamingChunk::ProviderTool { .. }
            | StreamingChunk::RedactedThinking { .. }
            | StreamingChunk::ToolUseStop
            | StreamingChunk::MessageDelta { .. }
            | StreamingChunk::ModelId { .. }
            | StreamingChunk::TextSignature { .. }
            | StreamingChunk::UpstreamRoute { .. } => "",
        };
        if !kind.is_empty() {
            seen.push(kind);
        }
        agg.push(chunk)
            .map_err(|e| LlmProviderError::parse(format!("aggregator: {e}")))?;
    }
    let resp = agg
        .finalize()
        .map_err(|e| LlmProviderError::parse(format!("aggregator: {e}")))?;
    Ok((resp, seen))
}

/// Two texts that mean the same and one that does not.
const EMBEDDING_TEXTS: [&str; 3] = [
    "The cat sleeps on the sofa.",
    "A kitten is napping on the couch.",
    "The central bank raised interest rates.",
];

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

/// What a server of one's own does beside chat, when its model is named. Such a server may count no
/// tokens, and give no word times.
async fn run_compat_extras(
    recorded: &dyn Provider,
    target_name: &str,
    model: &str,
) -> Result<(), String> {
    let cancel = CancellationToken::new();
    let fail = |check: &str, msg: String| format!("{target_name}/{check} {msg}");

    if let Some(embedding_model) = non_empty_env("SMOKE_COMPAT_EMBEDDING_MODEL") {
        let embedder = recorded
            .embedder()
            .ok_or_else(|| fail("embeddings", "the provider gives out no embedder".into()))?;
        let resp = embedder
            .embed(
                EmbeddingRequest::new(embedding_model, EMBEDDING_TEXTS),
                &cancel,
            )
            .await
            .map_err(|e| fail("embeddings", format!("embed failed: {e}")))?;
        let [cat, kitten, bank] = resp.embeddings.as_slice() else {
            let count = resp.embeddings.len();
            return Err(fail("embeddings", format!("{count} vectors for 3 texts")));
        };
        let (near, far) = (cosine(cat, kitten), cosine(cat, bank));
        if near <= far {
            return Err(fail(
                "embeddings",
                format!("the texts that mean the same are not closer: {near} and {far}"),
            ));
        }
        report(target_name, model, "embeddings", &[]);
    }

    if let Some(transcription_model) = non_empty_env("SMOKE_COMPAT_TRANSCRIPTION_MODEL") {
        let media = smoke_media();
        let field = |key: &str| media["recording"][key].as_str().expect("a string");
        let transcriber = recorded.transcriber().ok_or_else(|| {
            fail(
                "transcription",
                "the provider gives out no transcriber".into(),
            )
        })?;
        let audio = MediaSource::base64(field("media_type"), field("data"));
        let req = TranscriptionRequest::new(transcription_model, audio)
            .with_languages([field("language")]);
        let resp = transcriber
            .transcribe(req, &cancel)
            .await
            .map_err(|e| fail("transcription", format!("transcribe failed: {e}")))?;
        if !resp.text.to_lowercase().contains(field("says")) {
            return Err(fail(
                "transcription",
                format!("unexpected transcript {:?}", resp.text),
            ));
        }
        report(target_name, model, "transcription", &[]);
    }

    if let Some(speech_model) = non_empty_env("SMOKE_COMPAT_SPEECH_MODEL") {
        let tokens = speak(recorded, &speech_model, None, &cancel)
            .await
            .map_err(|e| fail("speech", e))?;
        report(target_name, model, "speech", &[&tokens]);
        let tokens = speak_stream(recorded, &speech_model, None, &cancel)
            .await
            .map_err(|e| fail("speech_stream", e))?;
        report(target_name, model, "speech_stream", &[&tokens]);
    }
    Ok(())
}

/// The `speech` check: `smoke-media.json`'s sentence read aloud, which must come back as WAV.
async fn speak(
    provider: &dyn Provider,
    speech_model: &str,
    voice: Option<&str>,
    cancel: &CancellationToken,
) -> Result<TokenUsage, String> {
    let generator = provider
        .speech_generator()
        .ok_or_else(|| "the provider gives out no speech generator".to_string())?;
    let input = smoke_media()["speech_input"]
        .as_str()
        .expect("a string")
        .to_string();
    let mut req = SpeechRequest::new(speech_model, input, SpeechFormat::Wav);
    if let Some(voice) = voice {
        req = req.with_voice(voice);
    }
    let resp = generator
        .generate_speech(req, cancel)
        .await
        .map_err(|e| format!("generate_speech failed: {e}"))?;
    let audio = &resp.audio;
    if !resp.media_type.to_ascii_lowercase().starts_with("audio/")
        || !audio.starts_with(b"RIFF")
        || audio.get(8..12) != Some(b"WAVE".as_slice())
    {
        return Err(format!(
            "not WAV: {} of {} bytes",
            resp.media_type,
            audio.len()
        ));
    }
    Ok(resp
        .usage
        .map_or_else(TokenUsage::default, |usage| TokenUsage {
            input_tokens: usage.input_tokens.unwrap_or(0),
            output_tokens: usage.output_tokens.unwrap_or(0),
            ..TokenUsage::default()
        }))
}

/// The `speech_stream` check: the same sentence streamed as PCM, which must come as audio chunks
/// and then one end chunk.
async fn speak_stream(
    provider: &dyn Provider,
    speech_model: &str,
    voice: Option<&str>,
    cancel: &CancellationToken,
) -> Result<TokenUsage, String> {
    let generator = provider
        .speech_generator()
        .ok_or_else(|| "the provider gives out no speech generator".to_string())?;
    let input = smoke_media()["speech_input"]
        .as_str()
        .expect("a string")
        .to_string();
    let mut req = SpeechRequest::new(speech_model, input, SpeechFormat::Pcm);
    if let Some(voice) = voice {
        req = req.with_voice(voice);
    }
    let mut stream = generator
        .generate_speech_stream(req, cancel)
        .await
        .map_err(|e| format!("generate_speech_stream failed: {e}"))?;
    let mut audio_bytes = 0;
    let mut end = None;
    while let Some(chunk) = stream.next().await {
        match chunk.map_err(|e| format!("the speech stream failed: {e}"))? {
            SpeechChunk::Audio { .. } if end.is_some() => {
                return Err("audio after the end chunk".to_string());
            }
            SpeechChunk::Audio { data, media_type } => {
                if !media_type.to_ascii_lowercase().starts_with("audio/") {
                    return Err(format!("not audio: {media_type}"));
                }
                audio_bytes += data.len();
            }
            SpeechChunk::End { usage, .. } => end = Some(usage),
        }
    }
    let usage = end.ok_or_else(|| "the stream has no end chunk".to_string())?;
    if audio_bytes == 0 {
        return Err("the stream has no audio".to_string());
    }
    Ok(usage.map_or_else(TokenUsage::default, |usage| TokenUsage {
        input_tokens: usage.input_tokens.unwrap_or(0),
        output_tokens: usage.output_tokens.unwrap_or(0),
        ..TokenUsage::default()
    }))
}

/// The message the `decisions` check asks about.
const DECISION_TEXT: &str = "My parcel arrived today and the screen is cracked. I want to send it back and get my money back.";
const DECISION_TEAMS: [&str; 3] = ["billing", "shipping", "returns"];

/// The three questions of the `decisions` check about a state, one of each kind. The yes/no question
/// carries no definitions: OpenAI refuses them.
fn decision_request(model: &str, state: DecisionState) -> DecisionRequest {
    DecisionRequest::new(
        model,
        state,
        vec![
            Question::yes_no("complaint", "The customer is complaining."),
            Question::choice(
                "team",
                "Which team should handle this message?",
                DECISION_TEAMS.map(ChoiceOption::new),
            ),
            Question::score(
                "urgency",
                "How urgent is this message?",
                ["low", "medium", "high"],
            ),
        ],
    )
}

/// One call of the `decisions` check: the three questions about `state`, and what their answers must
/// hold. The confidence, and the probabilities of a choice, may be absent. Returns the tokens, `None`
/// when the provider counts none.
async fn decide(
    provider: &dyn Provider,
    decision_model: &str,
    state: DecisionState,
    cancel: &CancellationToken,
) -> Result<Option<TokenUsage>, String> {
    let decider = provider
        .decider()
        .ok_or("the provider gives out no decider")?;
    let resp = decider
        .decide(decision_request(decision_model, state), cancel)
        .await
        .map_err(|e| format!("decide failed: {e}"))?;
    let [
        Answer::YesNo {
            id: complaint,
            probability: Some(yes),
            ..
        },
        Answer::Choice {
            id: team,
            choice: Some(pick),
            probabilities,
            ..
        },
        Answer::Score {
            id: urgency,
            score: Some(score),
            ..
        },
    ] = resp.answers.as_slice()
    else {
        return Err(format!(
            "not a yes/no, a choice and a score, each answered: {:?}",
            resp.answers
        ));
    };
    if [complaint, team, urgency] != ["complaint", "team", "urgency"] {
        return Err(format!(
            "the answers are not in question order: {complaint}, {team}, {urgency}"
        ));
    }
    if *yes <= 0.5 {
        return Err(format!("the complaint is not seen: yes {yes}"));
    }
    if !DECISION_TEAMS.contains(&pick.as_str()) {
        return Err(format!("the pick is no option: {pick}"));
    }
    if let Some(probabilities) = probabilities {
        if !probabilities.iter().map(|p| &p.name).eq(DECISION_TEAMS) {
            return Err(format!(
                "the probabilities are not in option order: {probabilities:?}"
            ));
        }
        let picked = probabilities.iter().find(|p| p.name == *pick);
        if picked.is_none_or(|top| {
            probabilities
                .iter()
                .any(|p| p.probability > top.probability)
        }) {
            return Err(format!(
                "the pick {pick} is not the most probable: {probabilities:?}"
            ));
        }
    }
    if !(0.0..=2.0).contains(score) {
        return Err(format!("the score is not from 0 to 2: {score}"));
    }
    Ok(resp.usage.as_ref().map(TokenUsage::from))
}

/// The `decisions` check of a System One server of one's own, its only check: it has no chat, and may
/// count no tokens.
async fn run_system_one(
    provider: &dyn Provider,
    target_name: &str,
    model: &str,
) -> Result<(), String> {
    let state = DecisionState::text(DECISION_TEXT);
    let usage = decide(provider, model, state, &CancellationToken::new())
        .await
        .map_err(|e| format!("{target_name}/decisions {e}"))?;
    report(
        target_name,
        model,
        "decisions",
        &[&usage.unwrap_or_default()],
    );
    Ok(())
}

/// What the edge checks share: the vendor's facts, its providers, and the media fixture.
struct Edges<'a> {
    vendor: &'a EdgeVendor,
    /// The provider whose chat calls are recorded, for its other call interfaces.
    recorder: &'a dyn Provider,
    /// Its chat, whose calls are recorded.
    recorded: &'a dyn Chat,
    direct: &'a dyn Chat,
    /// The chat of a provider that holds a refused key.
    bad_key: &'a dyn Chat,
    target_name: &'a str,
    model: &'a str,
    cancel: CancellationToken,
    media: Value,
}

impl Edges<'_> {
    /// A check's failure, named by its target and check.
    fn fail(&self, check: &str, msg: String) -> String {
        format!("{}/{check} {msg}", self.target_name)
    }

    /// A string of `smoke-media.json`.
    fn field(&self, part: &str, key: &str) -> String {
        self.media[part][key]
            .as_str()
            .expect("a string")
            .to_string()
    }

    /// `unicode`: non-ASCII and escaped characters out and back.
    async fn unicode(&self) -> Result<(), String> {
        let Edges {
            recorded,
            target_name,
            model,
            ..
        } = *self;
        let unicode_req = LlmRequest::new(
            model,
            vec![
                Message::system(SYSTEM_PROMPT),
                Message::user(UNICODE_PROMPT),
            ],
            // Room for a model that reasons by default before it answers.
            1024,
        );
        let resp = recorded
            .dispatch(unicode_req, &self.cancel)
            .await
            .map_err(|e| self.fail("unicode", format!("dispatch failed: {e}")))?;
        let text = collect_text(&resp.content);
        for needle in UNICODE_NEEDLES {
            if !text.contains(needle) {
                return Err(self.fail("unicode", format!("reply lacks {needle:?}: {text:?}")));
            }
        }
        report(target_name, model, "unicode", &[&resp.usage]);
        Ok(())
    }

    /// `reasoning`: every level, one call each; `none` sends thinking disabled, so its reply holds
    /// no thinking (Gemini refuses `none` before the network). A model may refuse any level.
    async fn reasoning(&self) -> Result<(), String> {
        let Edges {
            vendor,
            recorded,
            target_name,
            model,
            ..
        } = *self;
        let mut reasoning_usage = Vec::new();
        let mut reasoning_seen = Vec::new();
        for (name, level) in REASONING_LEVELS {
            let req = LlmRequest::new(
                model,
                vec![
                    Message::system(SYSTEM_PROMPT),
                    Message::user("Reply with exactly the single word PONG."),
                ],
                256,
            )
            .with_reasoning(level);
            let preflight = level == ReasoningEffort::None && vendor.none_preflight;
            match recorded.dispatch(req, &self.cancel).await {
                Err(LlmProviderError::Configuration { .. }) if preflight => {
                    reasoning_seen.push(format!("{name}:preflight"));
                }
                other if preflight => {
                    return Err(self.fail(
                        "reasoning",
                        format!("{name} expected a configuration refusal, got {other:?}"),
                    ));
                }
                Ok(resp) => {
                    if level == ReasoningEffort::None
                        && resp
                            .content
                            .iter()
                            .any(|b| matches!(b, ContentBlock::Thinking { .. }))
                    {
                        return Err(self.fail("reasoning", "none returned thinking".into()));
                    }
                    reasoning_seen.push(format!("{name}:ok"));
                    reasoning_usage.push(resp.usage);
                }
                Err(e) if refused_by_model(&e) => reasoning_seen.push(format!("{name}:refused")),
                Err(e) => {
                    return Err(self.fail("reasoning", format!("{name} dispatch failed: {e}")));
                }
            }
        }
        report_params(
            target_name,
            model,
            "reasoning",
            &reasoning_usage,
            &reasoning_seen,
        );
        Ok(())
    }

    /// `max_tokens`: a reply cut at the caller's limit finishes as max_tokens.
    async fn max_tokens(&self) -> Result<(), String> {
        let Edges {
            vendor,
            recorded,
            target_name,
            model,
            ..
        } = *self;
        let req = LlmRequest::new(
            model,
            vec![
                Message::system(SYSTEM_PROMPT),
                Message::user("Count from 1 to 50, separated by spaces."),
            ],
            vendor.min_tokens,
        );
        let resp = recorded
            .dispatch(req, &self.cancel)
            .await
            .map_err(|e| self.fail("max_tokens", format!("dispatch failed: {e}")))?;
        if resp.finish_reason != FinishReason::MaxTokens {
            return Err(self.fail(
                "max_tokens",
                format!(
                    "expected finish_reason max_tokens, got {:?}",
                    resp.finish_reason
                ),
            ));
        }
        report(target_name, model, "max_tokens", &[&resp.usage]);
        Ok(())
    }

    /// `sampling`: temperature, top_p and top_k, one call each; a model may refuse any of them.
    async fn sampling(&self) -> Result<(), String> {
        let Edges {
            vendor,
            recorded,
            target_name,
            model,
            ..
        } = *self;
        let mut sampling_usage = Vec::new();
        let mut sampling_seen = Vec::new();
        for (name, sampling) in [
            (
                "temperature",
                Sampling {
                    temperature: Some(0.5),
                    top_p: None,
                    top_k: None,
                },
            ),
            (
                "top_p",
                Sampling {
                    temperature: None,
                    top_p: Some(0.9),
                    top_k: None,
                },
            ),
            (
                "top_k",
                Sampling {
                    temperature: None,
                    top_p: None,
                    top_k: Some(1),
                },
            ),
        ] {
            let preflight = vendor.sampling_preflight.contains(&name);
            let req = LlmRequest::new(
                model,
                vec![
                    Message::system(SYSTEM_PROMPT),
                    Message::user("Reply with exactly the single word PONG."),
                ],
                // A thinking model spends output tokens on thoughts before it answers.
                1024,
            )
            .with_sampling(sampling);
            match recorded.dispatch(req, &self.cancel).await {
                Err(LlmProviderError::Configuration { .. }) if preflight => {
                    sampling_seen.push(format!("{name}:preflight"));
                }
                other if preflight => {
                    return Err(self.fail(
                        "sampling",
                        format!("{name} expected a configuration refusal, got {other:?}"),
                    ));
                }
                Ok(resp) if !collect_text(&resp.content).trim().is_empty() => {
                    sampling_seen.push(format!("{name}:ok"));
                    sampling_usage.push(resp.usage);
                }
                Ok(_) => return Err(self.fail("sampling", format!("{name} returned empty text"))),
                Err(e) if refused_by_model(&e) => sampling_seen.push(format!("{name}:refused")),
                Err(e) => return Err(self.fail("sampling", format!("{name} dispatch failed: {e}"))),
            }
        }
        report_params(
            target_name,
            model,
            "sampling",
            &sampling_usage,
            &sampling_seen,
        );
        Ok(())
    }

    /// `structured_reasoning`: a JSON schema together with adaptive thinking, one output_config.
    async fn structured_reasoning(&self) -> Result<(), String> {
        let Edges {
            vendor,
            recorded,
            target_name,
            model,
            ..
        } = *self;
        let req = LlmRequest::new(
            model,
            vec![
                Message::system(SYSTEM_PROMPT),
                Message::user("Return JSON with ok set to true and answer set to 42."),
            ],
            2048,
        )
        .with_reasoning(ReasoningEffort::Low)
        .with_response_format(ResponseFormat::JsonSchema {
            name: "smoke_answer".into(),
            schema: smoke_answer_schema(),
        });
        match recorded.dispatch(req, &self.cancel).await {
            Ok(resp) => {
                let parsed: Value = serde_json::from_str(collect_text(&resp.content).trim())
                    .map_err(|e| {
                        self.fail("structured_reasoning", format!("reply is not JSON: {e}"))
                    })?;
                if parsed.get("ok") != Some(&Value::Bool(true))
                    || parsed.get("answer").and_then(Value::as_i64) != Some(42)
                {
                    return Err(
                        self.fail("structured_reasoning", format!("unexpected JSON {parsed}"))
                    );
                }
                report(target_name, model, "structured_reasoning", &[&resp.usage]);
            }
            Err(e) if vendor.reasoning_optional && refused_by_model(&e) => {
                report_refused(target_name, model, "structured_reasoning", &e);
            }
            Err(e) => {
                return Err(self.fail("structured_reasoning", format!("dispatch failed: {e}")));
            }
        }
        Ok(())
    }

    /// `tool_choice_required`: the model must call a tool.
    async fn tool_choice_required(&self) -> Result<(), String> {
        let Edges {
            recorded,
            target_name,
            model,
            ..
        } = *self;
        let req = weather_request(model, "What is the weather in Oslo right now?", 256)
            .with_tool_choice(ToolChoice::Required);
        match recorded.dispatch(req, &self.cancel).await {
            Ok(resp) => {
                if tool_uses(&resp).is_empty() || resp.finish_reason != FinishReason::ToolUse {
                    return Err(self.fail("tool_choice_required", "returned no tool call".into()));
                }
                report(target_name, model, "tool_choice_required", &[&resp.usage]);
            }
            Err(e) if refused_by_model(&e) => {
                report_refused(target_name, model, "tool_choice_required", &e);
            }
            Err(e) => {
                return Err(self.fail("tool_choice_required", format!("dispatch failed: {e}")));
            }
        }
        Ok(())
    }

    /// `tool_choice_named`: the model must call the named tool, though the question asks for another.
    async fn tool_choice_named(&self) -> Result<(), String> {
        let Edges {
            recorded,
            target_name,
            model,
            ..
        } = *self;
        let tool_doc = smoke_tools();
        let req = LlmRequest::new(
            model,
            vec![
                Message::system(SYSTEM_PROMPT),
                Message::user(NAMED_TOOL_PROMPT),
            ],
            1024,
        )
        .with_tools(smoke_tool_definitions(&tool_doc))
        .with_tool_choice(ToolChoice::Tool {
            name: "get-ticket".into(),
        });
        match recorded.dispatch(req, &self.cancel).await {
            Ok(resp) => {
                let names: Vec<String> = tool_uses(&resp).into_iter().map(|c| c.1).collect();
                if !names.iter().any(|name| name == "get-ticket")
                    || resp.finish_reason != FinishReason::ToolUse
                {
                    return Err(self.fail(
                        "tool_choice_named",
                        format!("expected a get-ticket call, got {names:?}"),
                    ));
                }
                report(target_name, model, "tool_choice_named", &[&resp.usage]);
            }
            Err(e) if refused_by_model(&e) => {
                report_refused(target_name, model, "tool_choice_named", &e);
            }
            Err(e) => {
                return Err(self.fail("tool_choice_named", format!("dispatch failed: {e}")));
            }
        }
        Ok(())
    }

    /// `parallel_tools`: two tool calls in one reply, answered in one message with one result and
    /// one error result.
    async fn parallel_tools(&self) -> Result<(), String> {
        let Edges {
            recorded,
            direct,
            target_name,
            model,
            ..
        } = *self;
        let turn1 = weather_request(
            model,
            "Get the current weather for Oslo and for Bergen. Call get_weather once for each city, \
             both calls in this one reply.",
            512,
        )
        .with_tool_choice(ToolChoice::Auto);
        let turn1_resp = recorded
            .dispatch(turn1.clone(), &self.cancel)
            .await
            .map_err(|e| self.fail("parallel_tools", format!("turn 1 failed: {e}")))?;
        let calls = tool_uses(&turn1_resp);
        if calls.len() < 2 || calls[0].0 == calls[1].0 {
            return Err(self.fail(
                "parallel_tools",
                format!(
                    "expected two tool calls with distinct ids, got {}",
                    calls.len()
                ),
            ));
        }
        let mut results = vec![ContentBlock::tool_result(
            calls[0].0.clone(),
            WEATHER_TOOL_OUTPUT,
        )];
        for call in &calls[1..] {
            results.push(ContentBlock::tool_error(
                call.0.clone(),
                "weather service unavailable",
            ));
        }
        let mut messages = turn1.messages.clone();
        messages.push(turn1_resp.to_assistant_message());
        messages.push(
            Message::tool_results(results)
                .map_err(|e| self.fail("parallel_tools", e.to_string()))?,
        );
        // Room for a model that reasons by default before it answers.
        let turn2 = LlmRequest::new(model, messages, 1024)
            .with_tools(vec![weather_tool_definition()])
            .with_tool_choice(ToolChoice::None);
        let turn2_resp = direct
            .dispatch(turn2, &self.cancel)
            .await
            .map_err(|e| self.fail("parallel_tools", format!("turn 2 failed: {e}")))?;
        if collect_text(&turn2_resp.content).trim().is_empty()
            || !is_text_finish_reason(&turn2_resp.finish_reason)
        {
            return Err(self.fail("parallel_tools", "turn 2 returned no final text".into()));
        }
        report(
            target_name,
            model,
            "parallel_tools",
            &[&turn1_resp.usage, &turn2_resp.usage],
        );
        Ok(())
    }

    /// `stream_tool`: a tool call whose arguments arrive as deltas.
    async fn stream_tool(&self) -> Result<(), String> {
        let Edges {
            direct,
            target_name,
            model,
            ..
        } = *self;
        let req = weather_request(
            model,
            "What is the weather in Oslo right now? Use the tool.",
            256,
        )
        .with_tool_choice(ToolChoice::Auto);
        let (resp, seen) = stream_collect(direct, req, &self.cancel)
            .await
            .map_err(|e| self.fail("stream_tool", format!("stream failed: {e}")))?;
        let calls = tool_uses(&resp);
        let city = calls
            .first()
            .and_then(|c| c.2.get("city"))
            .and_then(Value::as_str);
        if !seen.contains(&"tool_use_start")
            || !seen.contains(&"tool_use_delta")
            || city.is_none_or(str::is_empty)
        {
            return Err(self.fail(
                "stream_tool",
                format!("expected a streamed get_weather call with a city, saw {seen:?}"),
            ));
        }
        if resp.finish_reason != FinishReason::ToolUse {
            return Err(self.fail(
                "stream_tool",
                format!("unexpected finish_reason {:?}", resp.finish_reason),
            ));
        }
        report(target_name, model, "stream_tool", &[&resp.usage]);
        Ok(())
    }

    /// `tool_loop`: streamed rounds over several tools, one of them without arguments, with a failed
    /// result among them, until the model answers.
    async fn tool_loop(&self) -> Result<(), String> {
        let Edges {
            direct,
            target_name,
            model,
            ..
        } = *self;
        let tool_doc = smoke_tools();
        let task = tool_doc["task"].as_str().expect("task");
        let mut messages = vec![Message::system(SYSTEM_PROMPT), Message::user(task)];
        let mut called = std::collections::BTreeSet::new();
        let mut failed_results = 0;
        let mut usages = Vec::new();
        let answer = loop {
            if usages.len() == MAX_LOOP_ROUNDS {
                return Err(self.fail(
                    "tool_loop",
                    format!("no answer after {MAX_LOOP_ROUNDS} rounds"),
                ));
            }
            let req = LlmRequest::new(model, messages.clone(), 4096)
                .with_tools(smoke_tool_definitions(&tool_doc))
                .with_tool_choice(ToolChoice::Auto);
            let (resp, _) = stream_collect(direct, req, &self.cancel)
                .await
                .map_err(|e| {
                    self.fail(
                        "tool_loop",
                        format!("round {} failed: {e}", usages.len() + 1),
                    )
                })?;
            usages.push(resp.usage);
            let calls = tool_uses(&resp);
            if calls.is_empty() {
                break resp;
            }
            let mut results = Vec::new();
            for (id, name, input) in calls {
                let (text, is_error) = scripted_result(&tool_doc, &name, &input);
                called.insert(name);
                results.push(if is_error {
                    failed_results += 1;
                    ContentBlock::tool_error(id, text)
                } else {
                    ContentBlock::tool_result(id, text)
                });
            }
            messages.push(resp.to_assistant_message());
            messages.push(
                Message::tool_results(results)
                    .map_err(|e| self.fail("tool_loop", e.to_string()))?,
            );
        };
        let advertised: std::collections::BTreeSet<_> = smoke_tool_definitions(&tool_doc)
            .into_iter()
            .map(|tool| tool.name)
            .collect();
        if called != advertised || failed_results == 0 {
            return Err(self.fail(
                "tool_loop",
                format!("called only {called:?}, with {failed_results} failed results"),
            ));
        }
        let text = collect_text(&answer.content);
        if !text.contains("4101") || answer.finish_reason != FinishReason::EndTurn {
            return Err(self.fail(
                "tool_loop",
                format!("unexpected answer {text:?} ({:?})", answer.finish_reason),
            ));
        }
        report(
            target_name,
            model,
            "tool_loop",
            &usages.iter().collect::<Vec<_>>(),
        );
        Ok(())
    }

    /// `media_input`: an image and a PDF as data, in one message with a question about both. A
    /// model that takes no images refuses it.
    async fn media_input(&self) -> Result<(), String> {
        let Edges {
            direct,
            target_name,
            model,
            ..
        } = *self;
        let question = self.media["question"].as_str().expect("question");
        let req = LlmRequest::new(
            model,
            vec![Message {
                role: Role::User,
                content: vec![
                    ContentBlock::image(MediaSource::base64(
                        self.field("image", "media_type"),
                        self.field("image", "data"),
                    )),
                    ContentBlock::document_with_filename(
                        MediaSource::base64(
                            self.field("document", "media_type"),
                            self.field("document", "data"),
                        ),
                        self.field("document", "filename"),
                    ),
                    ContentBlock::text(question),
                ],
            }],
            1024,
        );
        match direct.dispatch(req, &self.cancel).await {
            Err(e) if refused_by_model(&e) => report_refused(target_name, model, "media_input", &e),
            Err(e) => return Err(self.fail("media_input", format!("dispatch failed: {e}"))),
            Ok(resp) => {
                let text = collect_text(&resp.content).to_lowercase();
                let expected = self.media["answer_contains"]
                    .as_array()
                    .expect("answer_contains");
                if !expected
                    .iter()
                    .all(|word| text.contains(word.as_str().expect("a word")))
                {
                    return Err(self.fail("media_input", format!("unexpected answer {text:?}")));
                }
                report(target_name, model, "media_input", &[&resp.usage]);
            }
        }
        Ok(())
    }

    /// `tool_media`: a tool gives an image and no text. A model that takes no images refuses it.
    async fn tool_media(&self) -> Result<(), String> {
        let Edges {
            direct,
            target_name,
            model,
            ..
        } = *self;
        let tool = ToolDefinition::new(
            self.field("tool", "name"),
            self.field("tool", "description"),
            self.media["tool"]["input_schema"].clone(),
        );
        let question = self.media["tool_question"].as_str().expect("tool_question");
        let mut messages = vec![Message::user(question)];
        let look_request = |messages: &[Message]| {
            LlmRequest::new(model, messages.to_vec(), 1024).with_tools(vec![tool.clone()])
        };
        let turn1 = direct
            .dispatch(look_request(&messages), &self.cancel)
            .await
            .map_err(|e| self.fail("tool_media", format!("turn 1 dispatch failed: {e}")))?;
        let results: Vec<ContentBlock> = turn1
            .tool_uses()
            .iter()
            .map(|call| {
                let image = MediaSource::base64(
                    self.field("image", "media_type"),
                    self.field("image", "data"),
                );
                ContentBlock::tool_result_with_media(call, "", vec![ContentBlock::image(image)])
            })
            .collect();
        if results.is_empty() {
            return Err(self.fail("tool_media", "turn 1 called no tool".into()));
        }
        messages.push(turn1.to_assistant_message());
        messages.push(
            Message::tool_results(results).map_err(|e| self.fail("tool_media", e.to_string()))?,
        );
        match direct.dispatch(look_request(&messages), &self.cancel).await {
            Err(e) if refused_by_model(&e) => report_refused(target_name, model, "tool_media", &e),
            Err(e) => return Err(self.fail("tool_media", format!("turn 2 dispatch failed: {e}"))),
            Ok(turn2) => {
                let text = collect_text(&turn2.content).to_lowercase();
                let expected = self.media["tool_answer_contains"]
                    .as_array()
                    .expect("tool_answer_contains");
                if !expected
                    .iter()
                    .all(|word| text.contains(word.as_str().expect("a word")))
                {
                    return Err(self.fail("tool_media", format!("unexpected answer {text:?}")));
                }
                report(
                    target_name,
                    model,
                    "tool_media",
                    &[&turn1.usage, &turn2.usage],
                );
            }
        }
        Ok(())
    }

    /// `web_search`: the provider searches by itself, with a tool of the caller in the same request;
    /// the streamed answer then goes back whole, so the vendor checks its own blocks.
    async fn web_search(&self) -> Result<(), String> {
        let Edges {
            vendor,
            direct,
            target_name,
            model,
            ..
        } = *self;
        let mut messages = vec![Message::user(
            "Search the web for the newest stable version of the Rust programming language. Answer in one sentence.",
        )];
        let search_request = |messages: &[Message]| {
            LlmRequest::new(model, messages.to_vec(), 4096)
                .with_tools(vec![weather_tool_definition()])
                .with_provider_tools(vec![ProviderTool::web_search()])
        };
        let mut first = search_request(&messages);
        if target_name == "gemini" {
            first.provider_tools = vec![ProviderTool::WebSearch(WebSearch {
                time_range: Some(TimeRange {
                    start: "2026-10-01T00:00:00Z".into(),
                    end: "2026-12-01T00:00:00Z".into(),
                }),
                ..WebSearch::default()
            })];
        }
        match stream_collect(direct, first, &self.cancel).await {
            Err(e) if refused_by_model(&e) => report_refused(target_name, model, "web_search", &e),
            Err(e) => return Err(self.fail("web_search", format!("turn 1 stream failed: {e}"))),
            Ok((turn1, _)) => {
                let cited = check_citations(&turn1).map_err(|e| self.fail("web_search", e))?;
                if cited && vendor.provider_tool_blocks && !has_provider_tool(&turn1) {
                    return Err(
                        self.fail("web_search", "sources without a provider_tool block".into())
                    );
                }
                if collect_text(&turn1.content).trim().is_empty() {
                    return Err(self.fail("web_search", "turn 1 returned empty text".into()));
                }
                messages.push(turn1.to_assistant_message());
                messages.push(Message::user("Say that again in Norwegian."));
                let turn2 = direct
                    .dispatch(search_request(&messages), &self.cancel)
                    .await
                    .map_err(|e| self.fail("web_search", format!("turn 2 dispatch failed: {e}")))?;
                if collect_text(&turn2.content).trim().is_empty() {
                    return Err(self.fail("web_search", "turn 2 returned empty text".into()));
                }
                let usage = [turn1.usage, turn2.usage];
                if cited {
                    report(target_name, model, "web_search", &[&usage[0], &usage[1]]);
                } else {
                    report_params(
                        target_name,
                        model,
                        "web_search",
                        &usage,
                        &["not_cited".into()],
                    );
                }
            }
        }
        Ok(())
    }

    /// `web_fetch`: the provider reads a page by its address.
    async fn web_fetch(&self) -> Result<(), String> {
        let Edges {
            vendor,
            direct,
            target_name,
            model,
            ..
        } = *self;
        let req = LlmRequest::new(
            model,
            vec![Message::user(
                "Fetch https://example.com and quote the heading of the page.",
            )],
            4096,
        )
        .with_provider_tools(vec![ProviderTool::web_fetch()]);
        match direct.dispatch(req, &self.cancel).await {
            Err(e) if refused_by_model(&e) => report_refused(target_name, model, "web_fetch", &e),
            Err(e) => return Err(self.fail("web_fetch", format!("dispatch failed: {e}"))),
            Ok(resp) => {
                let text = collect_text(&resp.content);
                if !text.to_lowercase().contains("example domain") {
                    return Err(self.fail("web_fetch", format!("unexpected answer {text:?}")));
                }
                if vendor.provider_tool_blocks && !has_provider_tool(&resp) {
                    return Err(self.fail("web_fetch", "no provider_tool block".into()));
                }
                report(target_name, model, "web_fetch", &[&resp.usage]);
            }
        }
        Ok(())
    }

    /// `code_execution`: the provider runs code the model writes; the streamed answer then goes back
    /// whole, with its container where the provider names one.
    async fn code_execution(&self) -> Result<(), String> {
        let Edges {
            vendor,
            direct,
            target_name,
            model,
            ..
        } = *self;
        let mut messages = vec![Message::user(
            "Use code execution to add up the first 20 prime numbers. Reply with only the number.",
        )];
        let code_request = |messages: &[Message], container: Option<String>| {
            LlmRequest::new(model, messages.to_vec(), 4096).with_provider_tools(vec![
                ProviderTool::CodeExecution(CodeExecution { container }),
            ])
        };
        match stream_collect(direct, code_request(&messages, None), &self.cancel).await {
            Err(e) if refused_by_model(&e) => {
                report_refused(target_name, model, "code_execution", &e);
            }
            Err(e) => {
                return Err(self.fail("code_execution", format!("turn 1 stream failed: {e}")));
            }
            Ok((turn1, _)) => {
                let text = collect_text(&turn1.content);
                if !text.contains("639") || !has_provider_tool(&turn1) {
                    return Err(self.fail(
                        "code_execution",
                        format!("expected 639 and a provider_tool block, got {text:?}"),
                    ));
                }
                let container = turn1.container_id().map(str::to_owned);
                if container.is_none() && vendor.kind != ProviderKind::Gemini {
                    return Err(self.fail("code_execution", "no container id".into()));
                }
                messages.push(turn1.to_assistant_message());
                messages.push(Message::user(
                    "Now use code execution to subtract 39 from it. Reply with only the number.",
                ));
                let turn2 = direct
                    .dispatch(code_request(&messages, container), &self.cancel)
                    .await
                    .map_err(|e| {
                        self.fail("code_execution", format!("turn 2 dispatch failed: {e}"))
                    })?;
                let text = collect_text(&turn2.content);
                if !text.contains("600") {
                    return Err(self.fail("code_execution", format!("expected 600, got {text:?}")));
                }
                report(
                    target_name,
                    model,
                    "code_execution",
                    &[&turn1.usage, &turn2.usage],
                );
            }
        }
        Ok(())
    }

    /// `computer_use`: the model asks for a screenshot by its provider's own tool, streamed; the call
    /// then goes back whole with a picture as the answer. Gemini wants the page's address beside it.
    async fn computer_use(&self) -> Result<(), String> {
        let Edges {
            vendor,
            direct,
            target_name,
            model,
            ..
        } = *self;
        let question = self.media["screen_question"]
            .as_str()
            .expect("screen_question");
        let mut messages = vec![Message::user(question)];
        let screen_request = |messages: &[Message]| {
            LlmRequest::new(model, messages.to_vec(), 2048)
                .with_computer_use(ComputerUse::new(ComputerEnvironment::Browser))
        };
        match stream_collect(direct, screen_request(&messages), &self.cancel).await {
            Err(e) if refused_by_model(&e) => {
                report_refused(target_name, model, "computer_use", &e);
            }
            Err(e) => {
                return Err(self.fail("computer_use", format!("turn 1 stream failed: {e}")));
            }
            Ok((turn1, _)) => {
                let calls = turn1.tool_uses();
                let gemini = vendor.kind == ProviderKind::Gemini;
                if calls.is_empty() || calls.iter().any(|c| c.toolset.is_none() != gemini) {
                    return Err(self.fail(
                        "computer_use",
                        format!("turn 1 made no marked call: {:?}", turn1.content),
                    ));
                }
                let results = calls
                    .iter()
                    .map(|call| ContentBlock::ToolResult {
                        tool_use_id: call.id.to_owned(),
                        output: String::new(),
                        is_error: false,
                        media: vec![ContentBlock::image(MediaSource::base64(
                            self.field("image", "media_type"),
                            self.field("image", "data"),
                        ))],
                        data: gemini.then(|| {
                            serde_json::Map::from_iter([(
                                "url".to_owned(),
                                "https://example.com/".into(),
                            )])
                        }),
                    })
                    .collect();
                messages.push(turn1.to_assistant_message());
                messages.push(
                    Message::tool_results(results)
                        .map_err(|e| self.fail("computer_use", e.to_string()))?,
                );
                let turn2 = direct
                    .dispatch(screen_request(&messages), &self.cancel)
                    .await
                    .map_err(|e| {
                        self.fail("computer_use", format!("turn 2 dispatch failed: {e}"))
                    })?;
                let text = collect_text(&turn2.content).to_lowercase();
                let expected = self.media["tool_answer_contains"]
                    .as_array()
                    .expect("tool_answer_contains");
                if !expected
                    .iter()
                    .all(|word| text.contains(word.as_str().expect("a word")))
                {
                    return Err(self.fail("computer_use", format!("unexpected answer {text:?}")));
                }
                report(
                    target_name,
                    model,
                    "computer_use",
                    &[&turn1.usage, &turn2.usage],
                );
            }
        }
        Ok(())
    }

    /// `mcp`: the provider lists a public MCP server's tools and calls them itself; the answer then
    /// goes back whole for a second turn, which the vendor must take.
    async fn mcp(&self) -> Result<(), String> {
        let Edges {
            direct,
            target_name,
            model,
            ..
        } = *self;
        let mcp = || {
            vec![ProviderTool::mcp(vec![McpServer::new(
                MCP_SERVER_NAME,
                MCP_SERVER_URL,
            )])]
        };
        let mut messages = vec![Message::user(
            "Use the docs server to find what the Responses API is. Answer in one sentence.",
        )];
        let turn1 = LlmRequest::new(model, messages.clone(), 4096).with_provider_tools(mcp());
        match direct.dispatch(turn1, &self.cancel).await {
            Err(e) if refused_by_model(&e) => report_refused(target_name, model, "mcp", &e),
            Err(e) => return Err(self.fail("mcp", format!("turn 1 dispatch failed: {e}"))),
            Ok(turn1) => {
                if !has_provider_tool(&turn1) {
                    return Err(self.fail("mcp", "turn 1 has no provider_tool block".into()));
                }
                if collect_text(&turn1.content).trim().is_empty() {
                    return Err(self.fail("mcp", "turn 1 has no text".into()));
                }
                messages.push(turn1.to_assistant_message());
                messages.push(Message::user(
                    "Now name one built-in tool of that API, in a few words.",
                ));
                let turn2 = LlmRequest::new(model, messages, 4096).with_provider_tools(mcp());
                let turn2 = direct
                    .dispatch(turn2, &self.cancel)
                    .await
                    .map_err(|e| self.fail("mcp", format!("turn 2 dispatch failed: {e}")))?;
                if collect_text(&turn2.content).trim().is_empty() {
                    return Err(self.fail("mcp", "turn 2 has no text".into()));
                }
                report(target_name, model, "mcp", &[&turn1.usage, &turn2.usage]);
            }
        }
        Ok(())
    }

    /// `tool_search`: three deferred tools behind the provider's tool search; the model must find
    /// and call the weather tool, and the answer goes back whole with the result. OpenAI takes the
    /// call back only with its namespace.
    async fn tool_search(&self) -> Result<(), String> {
        let Edges {
            direct,
            target_name,
            model,
            ..
        } = *self;
        let deferred = |tool: ToolDefinition| ToolDefinition {
            defer_loading: Some(true),
            ..tool
        };
        let other = |name: &str, description: &str| {
            deferred(ToolDefinition::new(
                name,
                description,
                json!({
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"],
                    "additionalProperties": false
                }),
            ))
        };
        let tools = vec![
            deferred(weather_tool_definition()),
            other("get_stock_price", "Return the price of a stock."),
            other("send_email", "Send an email."),
        ];
        let mut messages = vec![Message::user(
            "What is the weather in Oslo? Use your tools.",
        )];
        let turn1 = LlmRequest::new(model, messages.clone(), 1024)
            .with_tools(tools.clone())
            .with_provider_tools(vec![ProviderTool::tool_search()]);
        match direct.dispatch(turn1, &self.cancel).await {
            Err(e) if refused_by_model(&e) => report_refused(target_name, model, "tool_search", &e),
            Err(e) => return Err(self.fail("tool_search", format!("turn 1 dispatch failed: {e}"))),
            Ok(turn1) => {
                if !has_provider_tool(&turn1) {
                    return Err(
                        self.fail("tool_search", "turn 1 has no provider_tool block".into())
                    );
                }
                let Some(call) = turn1
                    .tool_uses()
                    .into_iter()
                    .find(|call| call.name == WEATHER_TOOL_NAME)
                else {
                    return Err(self.fail("tool_search", "turn 1 did not call get_weather".into()));
                };
                let result = ContentBlock::tool_result(call.id, "Sunny, 3 C");
                messages.push(turn1.to_assistant_message());
                messages.push(
                    Message::tool_results(vec![result])
                        .map_err(|e| self.fail("tool_search", e.to_string()))?,
                );
                let turn2 = LlmRequest::new(model, messages, 1024)
                    .with_tools(tools)
                    .with_provider_tools(vec![ProviderTool::tool_search()]);
                let turn2 = direct.dispatch(turn2, &self.cancel).await.map_err(|e| {
                    self.fail("tool_search", format!("turn 2 dispatch failed: {e}"))
                })?;
                if collect_text(&turn2.content).trim().is_empty() {
                    return Err(self.fail("tool_search", "turn 2 has no text".into()));
                }
                report(
                    target_name,
                    model,
                    "tool_search",
                    &[&turn1.usage, &turn2.usage],
                );
            }
        }
        Ok(())
    }

    /// `thinking_replay`: streamed reasoning with its signature (Anthropic), encrypted content
    /// (OpenAI) or tool call signature (Gemini), then the reply replayed verbatim with the tool
    /// result; the vendor checks it. A model without reasoning refuses the level.
    async fn thinking_replay(&self) -> Result<(), String> {
        let Edges {
            vendor,
            direct,
            target_name,
            model,
            ..
        } = *self;
        let turn1 = weather_request(
            model,
            "First count the prime numbers below 200, then call get_weather for Oslo.",
            4096,
        )
        .with_tool_choice(ToolChoice::Auto)
        .with_reasoning(ReasoningEffort::High);
        match stream_collect(direct, turn1.clone(), &self.cancel).await {
            Err(e) if vendor.reasoning_optional && refused_by_model(&e) => {
                report_refused(target_name, model, "thinking_replay", &e);
            }
            Err(e) => {
                return Err(self.fail("thinking_replay", format!("turn 1 stream failed: {e}")));
            }
            Ok((turn1_resp, seen)) => {
                let (proof, chunk) = match vendor.thinking_proof {
                    ThinkingProof::Signature => (
                        turn1_resp.content.iter().any(|b| {
                            matches!(b, ContentBlock::Thinking { signature: Some(s), .. } if !s.is_empty())
                        }),
                        "thinking_signature",
                    ),
                    ThinkingProof::Encrypted => (
                        turn1_resp.content.iter().any(|b| {
                            matches!(b, ContentBlock::Thinking { encrypted: Some(e), .. } if !e.is_empty())
                        }),
                        "thinking_encrypted",
                    ),
                    ThinkingProof::ToolSignature => (
                        turn1_resp.content.iter().any(|b| {
                            matches!(b, ContentBlock::ToolUse { signature: Some(s), .. } if !s.is_empty())
                        }),
                        "tool_use_signature",
                    ),
                };
                let calls = tool_uses(&turn1_resp);
                let not_reasoned = vendor.reasoning_optional
                    && !turn1_resp
                        .content
                        .iter()
                        .any(|b| matches!(b, ContentBlock::Thinking { .. }));
                if (!not_reasoned && (!proof || !seen.contains(&chunk))) || calls.is_empty() {
                    return Err(self.fail(
                        "thinking_replay",
                        format!(
                            "expected replayable thinking ({chunk}) and a tool call, saw {seen:?} and {} calls",
                            calls.len()
                        ),
                    ));
                }
                let mut messages = turn1.messages.clone();
                messages.push(turn1_resp.to_assistant_message());
                messages.push(
                    Message::tool_results(
                        calls
                            .iter()
                            .map(|c| ContentBlock::tool_result(c.0.clone(), WEATHER_TOOL_OUTPUT))
                            .collect(),
                    )
                    .map_err(|e| self.fail("thinking_replay", e.to_string()))?,
                );
                let turn2 = LlmRequest::new(model, messages, 4096)
                    .with_tools(vec![weather_tool_definition()])
                    .with_tool_choice(ToolChoice::Auto)
                    .with_reasoning(ReasoningEffort::High);
                let turn2_resp = direct
                    .dispatch(turn2, &self.cancel)
                    .await
                    .map_err(|e| self.fail("thinking_replay", format!("turn 2 failed: {e}")))?;
                if collect_text(&turn2_resp.content).trim().is_empty() {
                    return Err(self.fail("thinking_replay", "turn 2 returned no text".into()));
                }
                if not_reasoned {
                    report_params(
                        target_name,
                        model,
                        "thinking_replay",
                        &[turn1_resp.usage, turn2_resp.usage],
                        &["not_reasoned".to_string()],
                    );
                } else {
                    report(
                        target_name,
                        model,
                        "thinking_replay",
                        &[&turn1_resp.usage, &turn2_resp.usage],
                    );
                }
            }
        }
        Ok(())
    }

    /// `cancel_stream`: cancelling after the first text delta ends the stream as cancelled.
    async fn cancel_stream(&self) -> Result<(), String> {
        let Edges {
            direct,
            target_name,
            model,
            ..
        } = *self;
        let req = LlmRequest::new(
            model,
            vec![
                Message::system(SYSTEM_PROMPT),
                Message::user("Write the numbers from 1 to 300, one per line."),
            ],
            1024,
        );
        let call_cancel = CancellationToken::new();
        let mut stream = direct
            .dispatch_stream(req, &call_cancel)
            .await
            .map_err(|e| self.fail("cancel_stream", format!("dispatch_stream failed: {e}")))?;
        let mut cancelled = false;
        let outcome = tokio::time::timeout(std::time::Duration::from_secs(30), async {
            while let Some(item) = stream.next().await {
                match item {
                    Ok(StreamingChunk::TextDelta { .. }) if !call_cancel.is_cancelled() => {
                        call_cancel.cancel()
                    }
                    Ok(_) => {}
                    Err(LlmProviderError::Cancelled) => {
                        cancelled = true;
                        break;
                    }
                    Err(e) => return Err(e.to_string()),
                }
            }
            Ok(())
        })
        .await;
        match outcome {
            Ok(Ok(())) if cancelled => {}
            Ok(Ok(())) => {
                return Err(self.fail("cancel_stream", "stream ended without cancelled".into()));
            }
            Ok(Err(e)) => return Err(self.fail("cancel_stream", format!("unexpected error {e}"))),
            Err(_) => return Err(self.fail("cancel_stream", "no cancelled within 30 s".into())),
        }
        report(target_name, model, "cancel_stream", &[]);
        Ok(())
    }

    /// `embeddings`: texts that mean the same lie closer, and a text that is too long is refused.
    async fn embeddings(&self, embedding_model: &str) -> Result<(), String> {
        let Edges {
            recorder,
            target_name,
            model,
            ..
        } = *self;
        let embedder = recorder
            .embedder()
            .ok_or_else(|| self.fail("embeddings", "the provider gives out no embedder".into()))?;
        let req = EmbeddingRequest::new(embedding_model, EMBEDDING_TEXTS).with_dimensions(128);
        let resp = embedder
            .embed(req, &self.cancel)
            .await
            .map_err(|e| self.fail("embeddings", format!("embed failed: {e}")))?;
        let [cat, kitten, bank] = resp.embeddings.as_slice() else {
            let count = resp.embeddings.len();
            return Err(self.fail("embeddings", format!("{count} vectors for 3 texts")));
        };
        if [cat, kitten, bank].iter().any(|v| v.len() != 128) {
            return Err(self.fail("embeddings", "a vector is not 128 numbers".into()));
        }
        let (near, far) = (cosine(cat, kitten), cosine(cat, bank));
        if near <= far {
            return Err(self.fail(
                "embeddings",
                format!("the texts that mean the same are not closer: {near} and {far}"),
            ));
        }
        let usage = resp
            .usage
            .filter(|u| u.input_tokens > 0)
            .ok_or_else(|| self.fail("embeddings", "no token count".into()))?;
        let too_long = EmbeddingRequest::new(embedding_model, ["word ".repeat(10_000)]);
        match embedder.embed(too_long, &self.cancel).await {
            Err(LlmProviderError::ContextExceeded { .. }) => {}
            other => {
                return Err(self.fail(
                    "embeddings",
                    format!("expected context_exceeded for a long text, got {other:?}"),
                ));
            }
        }
        report(target_name, model, "embeddings", &[&usage.into()]);
        Ok(())
    }

    /// `transcription`: the recording comes back as text, with word times and a speaker where the
    /// provider has them.
    async fn transcription(&self, transcription_model: &str) -> Result<(), String> {
        let Edges {
            recorder,
            target_name,
            model,
            ..
        } = *self;
        let transcriber = recorder.transcriber().ok_or_else(|| {
            self.fail(
                "transcription",
                "the provider gives out no transcriber".into(),
            )
        })?;
        let audio = MediaSource::base64(
            self.field("recording", "media_type"),
            self.field("recording", "data"),
        );
        let mut req = TranscriptionRequest::new(transcription_model, audio)
            .with_languages([self.field("recording", "language")])
            .with_vocabulary([self.field("recording", "term")]);
        let detailed = recorder.kind() != ProviderKind::Openai;
        if detailed {
            req = req.with_word_timestamps().with_speakers();
        }
        let resp = transcriber
            .transcribe(req, &self.cancel)
            .await
            .map_err(|e| self.fail("transcription", format!("transcribe failed: {e}")))?;
        if !resp
            .text
            .to_lowercase()
            .contains(&self.field("recording", "says"))
        {
            return Err(self.fail(
                "transcription",
                format!("unexpected transcript {:?}", resp.text),
            ));
        }
        let in_order = match (resp.words.first(), resp.words.last()) {
            (Some(first), Some(last)) => first.start < last.end,
            _ => !detailed,
        };
        if !in_order {
            return Err(self.fail(
                "transcription",
                format!("the words are not in order: {:?}", resp.words),
            ));
        }
        let usage = resp
            .usage
            .ok_or_else(|| self.fail("transcription", "no usage".into()))?;
        let tokens = TokenUsage {
            input_tokens: usage.input_tokens.unwrap_or(0),
            output_tokens: usage.output_tokens.unwrap_or(0),
            ..TokenUsage::default()
        };
        report(target_name, model, "transcription", &[&tokens]);
        Ok(())
    }

    /// `image`: one image from a text, and that image changed.
    async fn image(&self, image_model: &str) -> Result<(), String> {
        let Edges {
            recorder,
            target_name,
            model,
            ..
        } = *self;
        let generator = recorder.image_generator().ok_or_else(|| {
            self.fail("image", "the provider gives out no image generator".into())
        })?;
        let text = |name: &str| self.media[name].as_str().unwrap_or_default().to_string();
        let mut made = None;
        let mut usages = Vec::new();
        for prompt in ["image_prompt", "image_edit_prompt"] {
            let mut req = ImageRequest::new(image_model, text(prompt))
                .with_output_format(ImageFormat::Jpeg)
                .with_images(made.take());
            if recorder.kind() != ProviderKind::Gemini {
                req = req.with_quality("low");
            }
            let resp = generator
                .generate_image(req, &self.cancel)
                .await
                .map_err(|e| self.fail("image", format!("{prompt} failed: {e}")))?;
            let image = &resp.images[0];
            if image.media_type != "image/jpeg" || !image.data.starts_with(b"\xff\xd8\xff") {
                return Err(self.fail("image", format!("{prompt}: not a JPEG: {image:?}")));
            }
            made = Some(MediaSource::base64(
                &image.media_type,
                BASE64.encode(&image.data),
            ));
            let usage = resp
                .usage
                .ok_or_else(|| self.fail("image", "no usage".into()))?;
            usages.push(TokenUsage {
                input_tokens: usage.input_tokens.unwrap_or(0),
                output_tokens: usage.output_tokens.unwrap_or(0),
                ..TokenUsage::default()
            });
        }
        report(target_name, model, "image", &[&usages[0], &usages[1]]);
        Ok(())
    }

    /// `speech`: a sentence read aloud as WAV; speech_stream: the same as PCM while it is made.
    async fn speech(&self, speech_model: &str, voice: &str) -> Result<(), String> {
        let Edges {
            recorder,
            target_name,
            model,
            ..
        } = *self;
        let tokens = speak(recorder, speech_model, Some(voice), &self.cancel)
            .await
            .map_err(|e| self.fail("speech", e))?;
        report(target_name, model, "speech", &[&tokens]);
        let tokens = speak_stream(recorder, speech_model, Some(voice), &self.cancel)
            .await
            .map_err(|e| self.fail("speech_stream", e))?;
        report(target_name, model, "speech_stream", &[&tokens]);
        Ok(())
    }

    /// `decisions`: a yes/no, a choice and a score about one text, a model the vendor does not have
    /// refused, and on OpenAI the same questions about a JSON object.
    async fn decisions(&self, decision_model: &str) -> Result<(), String> {
        let Edges {
            vendor,
            recorder,
            target_name,
            model,
            ..
        } = *self;
        let counted = |usage: Option<TokenUsage>| {
            usage
                .filter(|u| u.input_tokens > 0)
                .ok_or_else(|| self.fail("decisions", "no token count".into()))
        };
        let state = DecisionState::text(DECISION_TEXT);
        let usage = decide(recorder, decision_model, state.clone(), &self.cancel)
            .await
            .map_err(|e| self.fail("decisions", e))?;
        let mut usages = vec![counted(usage)?];

        let decider = recorder
            .decider()
            .ok_or_else(|| self.fail("decisions", "the provider gives out no decider".into()))?;
        let unknown = decision_request(vendor.unknown_model, state);
        match decider.decide(unknown, &self.cancel).await {
            Err(LlmProviderError::Status { .. }) => {}
            other => {
                return Err(self.fail(
                    "decisions",
                    format!("expected a status error for an unknown model, got {other:?}"),
                ));
            }
        }

        if vendor.kind == ProviderKind::Openai {
            let state = DecisionState::json(
                json!({ "order": 4471, "channel": "email", "message": DECISION_TEXT }),
            );
            let usage = decide(recorder, decision_model, state, &self.cancel)
                .await
                .map_err(|e| self.fail("decisions", format!("JSON state: {e}")))?;
            usages.push(counted(usage)?);
        }
        report(
            target_name,
            model,
            "decisions",
            &usages.iter().collect::<Vec<_>>(),
        );
        Ok(())
    }

    /// `error_unknown_model` and `error_bad_key`: vendor refusals surface as status errors.
    async fn refusals(&self) -> Result<(), String> {
        let Edges {
            vendor,
            direct,
            bad_key,
            target_name,
            model,
            ..
        } = *self;
        let req = LlmRequest::new(
            vendor.unknown_model,
            vec![Message::user("Reply with exactly the single word PONG.")],
            16,
        );
        match direct.dispatch(req.clone(), &self.cancel).await {
            Err(LlmProviderError::Status { status, .. })
                if status == vendor.unknown_model_status => {}
            other => {
                return Err(self.fail(
                    "error_unknown_model",
                    format!(
                        "expected status {}, got {other:?}",
                        vendor.unknown_model_status
                    ),
                ));
            }
        }
        report(target_name, model, "error_unknown_model", &[]);
        let req = LlmRequest::new(
            model,
            vec![Message::user("Reply with exactly the single word PONG.")],
            16,
        );
        match bad_key.dispatch(req, &self.cancel).await {
            Err(LlmProviderError::Status { status, .. }) if status == vendor.bad_key_status => {}
            other => {
                return Err(self.fail(
                    "error_bad_key",
                    format!("expected status {}, got {other:?}", vendor.bad_key_status),
                ));
            }
        }
        report(target_name, model, "error_bad_key", &[]);
        Ok(())
    }
}

async fn run_edges(
    vendor: &EdgeVendor,
    recorder: &dyn Provider,
    direct: &dyn Provider,
    bad_key: &dyn Provider,
    target_name: &str,
    model: &str,
) -> Result<(), String> {
    let chat = |provider: &dyn Provider| {
        provider
            .chat()
            .ok_or_else(|| format!("{target_name}: the provider has no chat"))
    };
    let (recorded, direct, bad_key) = (chat(recorder)?, chat(direct)?, chat(bad_key)?);
    let edges = Edges {
        vendor,
        recorder,
        recorded: recorded.as_ref(),
        direct: direct.as_ref(),
        bad_key: bad_key.as_ref(),
        target_name,
        model,
        cancel: CancellationToken::new(),
        media: smoke_media(),
    };
    edges.unicode().await?;
    edges.reasoning().await?;
    edges.max_tokens().await?;
    edges.sampling().await?;
    edges.structured_reasoning().await?;
    edges.tool_choice_required().await?;
    edges.tool_choice_named().await?;
    edges.parallel_tools().await?;
    edges.stream_tool().await?;
    edges.tool_loop().await?;
    edges.media_input().await?;
    edges.tool_media().await?;
    edges.web_search().await?;
    if vendor.web_fetch {
        edges.web_fetch().await?;
    }
    // OpenRouter has no code execution, computer use or MCP servers.
    if vendor.kind != ProviderKind::Openrouter {
        edges.code_execution().await?;
        edges.computer_use().await?;
        edges.mcp().await?;
    }
    if matches!(vendor.kind, ProviderKind::Anthropic | ProviderKind::Openai) {
        edges.tool_search().await?;
    }
    edges.thinking_replay().await?;
    edges.cancel_stream().await?;
    if let Some(embedding_model) = vendor.embedding_model {
        edges.embeddings(embedding_model).await?;
    }
    if let Some(transcription_model) = vendor.transcription_model {
        edges.transcription(transcription_model).await?;
    }
    if let Some(image_model) = vendor.image_model {
        edges.image(image_model).await?;
    }
    if let Some((speech_model, voice)) = vendor.speech {
        edges.speech(speech_model, voice).await?;
    }
    if let Some(decision_model) = vendor.decision_model {
        edges.decisions(decision_model).await?;
    }
    edges.refusals().await?;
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
        SelftestScenario {
            scenario_id: "smoke/system_one",
            profile_id: "smoke-system-one",
            kind: ProviderKind::SystemOne,
            model: "laya",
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
        let provider = create_provider(profile, credential, smoke_options(sc.scenario_id))
            .unwrap_or_else(|e| panic!("{}: create_provider failed: {e}", sc.scenario_id));

        let edges = edge_vendor(sc.kind);
        let outcome = if sc.kind == ProviderKind::SystemOne {
            run_system_one(provider.as_ref(), sc.scenario_id, sc.model).await
        } else {
            run_smoke_target(provider.as_ref(), sc.scenario_id, sc.model, edges).await
        };
        if let Err(err) = outcome {
            panic!("{err}");
        }
        if let Some(vendor) = edges {
            let bad_key = bad_key_provider(vendor, Some(base_url));
            if let Err(err) = run_edges(
                vendor,
                provider.as_ref(),
                provider.as_ref(),
                bad_key.as_ref(),
                sc.scenario_id,
                sc.model,
            )
            .await
            {
                panic!("{err}");
            }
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
    provider: Result<Arc<dyn Provider>, String>,
}

fn build_provider_target(
    name: &'static str,
    model: String,
    params: ProviderProfileParams,
    api_key: Option<String>,
) -> LiveTarget {
    let provider = (|| -> Result<Arc<dyn Provider>, String> {
        let credential = match api_key {
            Some(key) => Some(
                ProviderCredential::api_key(key)
                    .map_err(|e| format!("{name}: credential error: {e}"))?,
            ),
            None => None,
        };
        let profile =
            ProviderProfile::new(params).map_err(|e| format!("{name}: profile error: {e}"))?;
        create_provider(profile, credential, smoke_options(name))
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

    if let (Some(base_url), Some(model)) = (
        non_empty_env("SMOKE_SYSTEM_ONE_BASE_URL"),
        non_empty_env("SMOKE_SYSTEM_ONE_MODEL"),
    ) {
        let api_key = non_empty_env("SMOKE_SYSTEM_ONE_API_KEY");
        let params = ProviderProfileParams::new("smoke-system-one", ProviderKind::SystemOne)
            .with_base_url(base_url);
        targets.push(build_provider_target("system_one", model, params, api_key));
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
            "  compat:     SMOKE_COMPAT_BASE_URL + SMOKE_COMPAT_MODEL (optional: SMOKE_COMPAT_API_KEY, SMOKE_COMPAT_EMBEDDING_MODEL, SMOKE_COMPAT_TRANSCRIPTION_MODEL, SMOKE_COMPAT_SPEECH_MODEL)"
        );
        println!(
            "  system_one: SMOKE_SYSTEM_ONE_BASE_URL + SMOKE_SYSTEM_ONE_MODEL (optional: SMOKE_SYSTEM_ONE_API_KEY)"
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
            // Decisions are not recorded, so this target leaves no cassette.
            Ok(provider) if target.name == "system_one" => {
                if let Err(err) =
                    run_system_one(provider.as_ref(), target.name, &target.model).await
                {
                    eprintln!("[smoke] FAIL {err}");
                    failures.push(err);
                }
            }
            Ok(provider) => {
                // The recorder passes every call through and keeps the unary replies, so a passing
                // target leaves a cassette at no extra cost.
                let direct = Arc::clone(&provider);
                let recorder = RecordingProvider::new(provider);
                // azure and compat (both openai_compatible) have no edge checks.
                let edges = match target.name {
                    "anthropic" => Some(&ANTHROPIC_EDGES),
                    "openai" => Some(&OPENAI_EDGES),
                    "gemini" => Some(&GEMINI_EDGES),
                    "openrouter" => Some(&OPENROUTER_EDGES),
                    _ => None,
                };
                let mut outcome =
                    run_smoke_target(&recorder, target.name, &target.model, edges).await;
                if let (Some(vendor), Ok(())) = (edges, &outcome) {
                    let base_url = non_empty_env(vendor.base_url_env);
                    let bad_key = bad_key_provider(vendor, base_url.as_deref());
                    outcome = run_edges(
                        vendor,
                        &recorder,
                        direct.as_ref(),
                        bad_key.as_ref(),
                        target.name,
                        &target.model,
                    )
                    .await;
                }
                if outcome.is_ok() && target.name == "compat" {
                    outcome = run_compat_extras(&recorder, target.name, &target.model).await;
                }
                match outcome {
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
