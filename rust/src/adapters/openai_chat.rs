use crate::adapters::{encode_path_segment, parse_openai_error};
use crate::credential::{ProviderAuthMode, ProviderCredential};
use crate::egress::{HttpEgress, classify_generic_status, sensitive_header_value};
use crate::error::LlmProviderError;
use crate::profile::{ProviderKind, ProviderProfile};
use crate::provider::{ChunkStream, ClientOptions, LlmProvider, preflight_check};
use crate::schema::is_strict_conformant;
use crate::sse::SseEvent;
use crate::types::{
    ContentBlock, FinishReason, LlmRequest, LlmResponse, ModelInfo, ProviderCapability,
    ResponseFormat, Role, SafetyCategory, StreamingChunk, TokenUsage, ToolChoice, UpstreamRoute,
};
use reqwest::header::HeaderValue;
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;
use tokio_util::sync::CancellationToken;
use url::form_urlencoded;
use zeroize::Zeroizing;

pub const OPENROUTER_DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1";

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChatDialect {
    GenericCompat,
    Azure,
    OpenRouter,
}

pub struct OpenAiChatProvider {
    profile: ProviderProfile,
    auth_mode: ProviderAuthMode,
    auth_header: Option<HeaderValue>,
    dialect: ChatDialect,
    egress: HttpEgress,
    capabilities: BTreeSet<ProviderCapability>,
}

impl OpenAiChatProvider {
    pub fn new_compatible(
        profile: ProviderProfile,
        credential: Option<ProviderCredential>,
        options: ClientOptions,
    ) -> Result<Self, LlmProviderError> {
        if profile.kind() != ProviderKind::OpenaiCompatible {
            return Err(LlmProviderError::configuration(
                "new_compatible requires ProviderKind::OpenaiCompatible",
            ));
        }
        let dialect = if profile.is_azure() {
            ChatDialect::Azure
        } else {
            ChatDialect::GenericCompat
        };
        if profile.credential_ref().is_some() && credential.is_none() {
            return Err(LlmProviderError::configuration(
                "profile requires a credential",
            ));
        }
        let (auth_mode, auth_header) = match credential {
            Some(cred) => {
                let Some(key) = cred.expose_api_key() else {
                    return Err(LlmProviderError::configuration(format!(
                        "openai_compatible requires api_key credential, got {}",
                        cred.auth_mode().as_str()
                    )));
                };
                let raw = match dialect {
                    ChatDialect::Azure => Zeroizing::new(key.to_string()),
                    ChatDialect::GenericCompat | ChatDialect::OpenRouter => {
                        Zeroizing::new(format!("Bearer {key}"))
                    }
                };
                (cred.auth_mode(), Some(sensitive_header_value(raw)?))
            }
            None => (ProviderAuthMode::Unspecified, None),
        };
        let capabilities = options.capabilities_override.clone().unwrap_or_else(|| {
            BTreeSet::from([
                ProviderCapability::BasicCompletion,
                ProviderCapability::Streaming,
                ProviderCapability::ToolUse,
                ProviderCapability::StructuredOutputs,
                ProviderCapability::MultiTurnReasoning,
            ])
        });
        let egress = HttpEgress::new(options)?;
        Ok(Self {
            profile,
            auth_mode,
            auth_header,
            dialect,
            egress,
            capabilities,
        })
    }

    pub fn new_openrouter(
        profile: ProviderProfile,
        credential: Option<ProviderCredential>,
        options: ClientOptions,
    ) -> Result<Self, LlmProviderError> {
        if profile.kind() != ProviderKind::Openrouter {
            return Err(LlmProviderError::configuration(
                "new_openrouter requires ProviderKind::Openrouter",
            ));
        }
        let cred = credential.ok_or_else(|| {
            LlmProviderError::configuration("openrouter requires an api_key credential")
        })?;
        let Some(key) = cred.expose_api_key() else {
            return Err(LlmProviderError::configuration(format!(
                "openrouter requires api_key credential, got {}",
                cred.auth_mode().as_str()
            )));
        };
        let auth_mode = cred.auth_mode();
        let auth_header = Some(sensitive_header_value(Zeroizing::new(format!(
            "Bearer {key}"
        )))?);
        let capabilities = options.capabilities_override.clone().unwrap_or_else(|| {
            BTreeSet::from([
                ProviderCapability::BasicCompletion,
                ProviderCapability::Streaming,
                ProviderCapability::ToolUse,
                ProviderCapability::StructuredOutputs,
                ProviderCapability::MultiTurnReasoning,
            ])
        });
        let egress = HttpEgress::new(options)?;
        Ok(Self {
            profile,
            auth_mode,
            auth_header,
            dialect: ChatDialect::OpenRouter,
            egress,
            capabilities,
        })
    }

    fn endpoint_url(&self) -> Result<String, LlmProviderError> {
        match self.dialect {
            ChatDialect::Azure => {
                let base = self
                    .profile
                    .base_url()
                    .ok_or_else(|| LlmProviderError::configuration("missing Azure base_url"))?;
                let deployment = self
                    .profile
                    .deployment()
                    .ok_or_else(|| LlmProviderError::configuration("missing Azure deployment"))?;
                let api_version = self
                    .profile
                    .api_version()
                    .ok_or_else(|| LlmProviderError::configuration("missing Azure api_version"))?;
                let encoded_deployment = encode_path_segment(deployment);
                let encoded_version: String =
                    form_urlencoded::byte_serialize(api_version.as_bytes()).collect();
                Ok(format!(
                    "{base}/openai/deployments/{encoded_deployment}/chat/completions?api-version={encoded_version}"
                ))
            }
            ChatDialect::GenericCompat => {
                let base = self.profile.base_url().ok_or_else(|| {
                    LlmProviderError::configuration("missing openai_compatible base_url")
                })?;
                Ok(format!("{base}/v1/chat/completions"))
            }
            ChatDialect::OpenRouter => {
                let base = self
                    .profile
                    .base_url()
                    .unwrap_or(OPENROUTER_DEFAULT_BASE_URL);
                Ok(format!("{base}/chat/completions"))
            }
        }
    }

    fn apply_headers(
        &self,
        mut req: reqwest::RequestBuilder,
        stream: bool,
    ) -> reqwest::RequestBuilder {
        req = req.header("content-type", "application/json");
        if stream {
            req = req.header("accept", "text/event-stream");
        }
        if let Some(ref val) = self.auth_header {
            match self.dialect {
                ChatDialect::Azure => {
                    req = req.header("api-key", val.clone());
                }
                ChatDialect::GenericCompat | ChatDialect::OpenRouter => {
                    req = req.header("authorization", val.clone());
                }
            }
        }
        if self.dialect == ChatDialect::OpenRouter {
            if let Some(ref referer) = self.egress.options().openrouter_referer {
                req = req.header("http-referer", referer);
            }
            if let Some(ref title) = self.egress.options().openrouter_title {
                req = req.header("x-title", title);
            }
        }
        req
    }

    fn classify_error(
        &self,
        status: u16,
        headers: &reqwest::header::HeaderMap,
        raw_body: &[u8],
        model: &str,
    ) -> LlmProviderError {
        if self.dialect == ChatDialect::OpenRouter
            && let Some(err) = classify_openrouter_error(status, raw_body)
        {
            return err;
        }
        match parse_openai_error(status, raw_body, model) {
            Ok(err) => err,
            Err(msg) => {
                classify_generic_status(status, headers, msg, self.egress.options().max_retry_after)
            }
        }
    }
}

#[async_trait::async_trait]
impl LlmProvider for OpenAiChatProvider {
    fn name(&self) -> &str {
        self.profile.id()
    }

    fn kind(&self) -> ProviderKind {
        self.profile.kind()
    }

    fn auth_mode(&self) -> ProviderAuthMode {
        self.auth_mode
    }

    fn capabilities(&self) -> BTreeSet<ProviderCapability> {
        self.capabilities.clone()
    }

    fn min_output_tokens(&self) -> u32 {
        1
    }

    async fn dispatch(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
    ) -> Result<LlmResponse, LlmProviderError> {
        preflight_check(self, &request, false, cancel)?;
        let body = build_chat_body(&request, false, self.dialect, self.egress.options())?;
        let url = self.endpoint_url()?;

        let (status, headers, raw_body) = self
            .egress
            .send_unary_with_retry(cancel, |client| {
                self.apply_headers(client.post(&url), false)
                    .json(&body)
                    .send()
            })
            .await?;

        if !(200..300).contains(&status) {
            return Err(self.classify_error(status, &headers, &raw_body, &request.model));
        }

        let val: Value = serde_json::from_slice(&raw_body)
            .map_err(|e| LlmProviderError::parse(format!("invalid Chat Completions JSON: {e}")))?;
        parse_chat_body(
            &val,
            &request.model,
            self.dialect == ChatDialect::OpenRouter,
        )
    }

    async fn dispatch_stream(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
    ) -> Result<ChunkStream, LlmProviderError> {
        preflight_check(self, &request, true, cancel)?;
        let body = build_chat_body(&request, true, self.dialect, self.egress.options())?;
        let url = self.endpoint_url()?;

        let resp = self
            .egress
            .send_stream_with_retry(cancel, |client| {
                self.apply_headers(client.post(&url), true)
                    .json(&body)
                    .send()
            })
            .await?;

        let status = resp.status().as_u16();
        if !(200..300).contains(&status) {
            let headers = resp.headers().clone();
            let raw_body = self.egress.read_error_body(resp, cancel).await?;
            return Err(self.classify_error(status, &headers, &raw_body, &request.model));
        }

        let initial = vec![StreamingChunk::ModelId {
            model: request.model.clone(),
        }];
        let mut translator = ChatStreamTranslator {
            is_openrouter: self.dialect == ChatDialect::OpenRouter,
            ..Default::default()
        };
        Ok(self
            .egress
            .spawn_sse_stream(resp, initial, cancel.clone(), move |ev| {
                translator.translate(ev)
            }))
    }

    async fn list_models(
        &self,
        cancel: &CancellationToken,
    ) -> Result<Vec<ModelInfo>, LlmProviderError> {
        if cancel.is_cancelled() {
            return Err(LlmProviderError::Cancelled);
        }
        Ok(Vec::new())
    }
}

fn classify_openrouter_error(status: u16, raw_body: &[u8]) -> Option<LlmProviderError> {
    let raw = String::from_utf8_lossy(raw_body);
    let val = serde_json::from_str::<Value>(&raw).ok();
    let msg = val
        .as_ref()
        .and_then(|v| v.get("error"))
        .and_then(|e| e.get("message"))
        .and_then(Value::as_str)
        .unwrap_or(&raw)
        .to_string();
    let meta = val
        .as_ref()
        .and_then(|v| v.get("error"))
        .and_then(|e| e.get("metadata"));

    match status {
        402 => Some(LlmProviderError::configuration(msg)),
        403 => {
            if meta.and_then(|m| m.get("reasons")).is_some() {
                Some(LlmProviderError::Filtered {
                    reason: SafetyCategory::Safety,
                })
            } else {
                None
            }
        }
        408 => Some(LlmProviderError::Transient {
            status,
            detail: format!("408: {msg}"),
        }),
        502 => {
            if meta.and_then(|m| m.get("provider_name")).is_some() {
                Some(LlmProviderError::Transient {
                    status,
                    detail: format!("502: {msg}"),
                })
            } else {
                Some(LlmProviderError::configuration(msg))
            }
        }
        _ => None,
    }
}

fn build_chat_body(
    request: &LlmRequest,
    stream: bool,
    dialect: ChatDialect,
    options: &ClientOptions,
) -> Result<Value, LlmProviderError> {
    let mut wire_messages: Vec<Value> = Vec::new();
    for msg in &request.messages {
        match msg.role {
            Role::System => {
                let mut text = String::new();
                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text: t } => text.push_str(t),
                        ContentBlock::ToolUse { .. }
                        | ContentBlock::ToolResult { .. }
                        | ContentBlock::Thinking { .. }
                        | ContentBlock::RedactedThinking { .. } => {
                            return Err(LlmProviderError::internal(
                                "system message may contain only text content blocks",
                            ));
                        }
                    }
                }
                wire_messages.push(json!({ "role": "system", "content": text }));
            }
            Role::User => {
                let mut text_parts = String::new();
                for block in &msg.content {
                    match block {
                        ContentBlock::ToolResult {
                            tool_use_id,
                            output,
                            is_error,
                        } => {
                            let content = if *is_error {
                                json!({ "error": output }).to_string()
                            } else {
                                output.clone()
                            };
                            wire_messages.push(json!({
                                "role": "tool",
                                "tool_call_id": tool_use_id,
                                "content": content,
                            }));
                        }
                        ContentBlock::Text { text } => text_parts.push_str(text),
                        ContentBlock::ToolUse { .. }
                        | ContentBlock::Thinking { .. }
                        | ContentBlock::RedactedThinking { .. } => {
                            return Err(LlmProviderError::internal(
                                "user message may contain only text or tool_result blocks",
                            ));
                        }
                    }
                }
                if !text_parts.is_empty() {
                    wire_messages.push(json!({ "role": "user", "content": text_parts }));
                }
            }
            Role::Assistant => {
                let mut text_parts = String::new();
                let mut tool_calls: Vec<Value> = Vec::new();
                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } => {
                            text_parts.push_str(text);
                        }
                        ContentBlock::ToolUse {
                            id, name, input, ..
                        } => {
                            let args = serde_json::to_string(input).map_err(|e| {
                                LlmProviderError::internal(format!("serialize tool args: {e}"))
                            })?;
                            tool_calls.push(json!({
                                "id": id,
                                "type": "function",
                                "function": { "name": name, "arguments": args },
                            }));
                        }
                        // Chat Completions has no standard structured thinking replay field;
                        // deliberately omit private reasoning blocks rather than leaking them
                        // into visible assistant `content`.
                        ContentBlock::Thinking { .. } | ContentBlock::RedactedThinking { .. } => {}
                        ContentBlock::ToolResult { .. } => {
                            return Err(LlmProviderError::internal(
                                "assistant message cannot contain tool_result blocks",
                            ));
                        }
                    }
                }
                let mut obj = Map::new();
                obj.insert("role".into(), json!("assistant"));
                if !text_parts.is_empty() || tool_calls.is_empty() {
                    obj.insert("content".into(), json!(text_parts));
                }
                if !tool_calls.is_empty() {
                    obj.insert("tool_calls".into(), Value::Array(tool_calls));
                }
                wire_messages.push(Value::Object(obj));
            }
        }
    }

    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    body.insert("messages".into(), Value::Array(wire_messages));
    match dialect {
        ChatDialect::Azure => {
            body.insert("max_completion_tokens".into(), json!(request.max_tokens));
        }
        ChatDialect::GenericCompat | ChatDialect::OpenRouter => {
            body.insert("max_tokens".into(), json!(request.max_tokens));
        }
    }
    body.insert("stream".into(), json!(stream));
    if stream {
        body.insert("stream_options".into(), json!({ "include_usage": true }));
    }

    if !request.tools.is_empty() {
        let tools: Vec<Value> = request
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                        "strict": is_strict_conformant(&t.input_schema),
                    }
                })
            })
            .collect();
        body.insert("tools".into(), Value::Array(tools));
    }
    if let Some(ref tc) = request.tool_choice {
        let wire_tc = match tc {
            ToolChoice::Auto => json!("auto"),
            ToolChoice::None => json!("none"),
            ToolChoice::Required => json!("required"),
            ToolChoice::Tool { name } => {
                json!({ "type": "function", "function": { "name": name } })
            }
        };
        body.insert("tool_choice".into(), wire_tc);
    }
    match &request.response_format {
        ResponseFormat::Auto => {}
        ResponseFormat::JsonSchema { name, schema } => {
            body.insert(
                "response_format".into(),
                json!({
                    "type": "json_schema",
                    "json_schema": {
                        "name": name,
                        "schema": schema,
                        "strict": true,
                    }
                }),
            );
        }
    }
    if let Some(temp) = request.sampling.temperature {
        body.insert("temperature".into(), json!(temp));
    }
    if let Some(top_p) = request.sampling.top_p {
        body.insert("top_p".into(), json!(top_p));
    }
    if let Some(effort) = request.reasoning {
        match dialect {
            ChatDialect::OpenRouter => {
                body.insert("reasoning".into(), json!({ "effort": effort.as_str() }));
            }
            ChatDialect::Azure | ChatDialect::GenericCompat => {
                body.insert("reasoning_effort".into(), json!(effort.as_str()));
            }
        }
    }
    if dialect == ChatDialect::OpenRouter
        && let Some(ref prefs) = options.openrouter_provider_preferences
    {
        body.insert("provider".into(), prefs.clone());
    }

    Ok(Value::Object(body))
}

fn parse_chat_usage(usage_val: Option<&Value>) -> TokenUsage {
    let Some(u) = usage_val.and_then(Value::as_object) else {
        return TokenUsage::default();
    };
    let input_tokens = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
    let output_tokens = u
        .get("completion_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cached_tokens = u
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    TokenUsage {
        input_tokens,
        output_tokens,
        cached_tokens,
    }
}

fn parse_openrouter_route(val: &Value) -> Option<UpstreamRoute> {
    let settled_cost_usd = val.get("usage").and_then(|u| u.get("cost")).and_then(|c| {
        if let Some(s) = c.as_str() {
            Some(s.to_string())
        } else {
            c.as_f64().map(|n| n.to_string())
        }
    });
    let provider_receipt = val
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    if settled_cost_usd.is_some() || provider_receipt.is_some() {
        Some(UpstreamRoute {
            settled_cost_usd,
            provider_receipt,
        })
    } else {
        None
    }
}

fn map_chat_finish_reason(raw: Option<&str>) -> FinishReason {
    match raw {
        None | Some("stop") => FinishReason::EndTurn,
        Some("length") => FinishReason::MaxTokens,
        Some("tool_calls" | "function_call") => FinishReason::ToolUse,
        Some("content_filter") => FinishReason::Filtered {
            reason: SafetyCategory::Safety,
        },
        Some(other) => FinishReason::Filtered {
            reason: SafetyCategory::Other {
                reason: other.to_string(),
            },
        },
    }
}

fn parse_chat_body(
    val: &Value,
    fallback_model: &str,
    is_openrouter: bool,
) -> Result<LlmResponse, LlmProviderError> {
    let mut content = Vec::new();
    let mut saw_refusal = false;
    let mut saw_tool_call = false;

    let choice = val
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first());

    if let Some(ch) = choice
        && let Some(msg) = ch.get("message")
    {
        if let Some(refusal) = msg.get("refusal").and_then(Value::as_str)
            && !refusal.is_empty()
        {
            saw_refusal = true;
            content.push(ContentBlock::text(refusal));
        } else {
            if let Some(text) = msg.get("content").and_then(Value::as_str)
                && !text.is_empty()
            {
                content.push(ContentBlock::text(text));
            }
            if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    saw_tool_call = true;
                    let id = tc
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let func = tc.get("function");
                    let name = func
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let args_str = func
                        .and_then(|f| f.get("arguments"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let input = if args_str.is_empty() {
                        Map::new()
                    } else {
                        match serde_json::from_str::<Value>(args_str) {
                            Ok(Value::Object(m)) => m,
                            _ => {
                                return Err(LlmProviderError::parse(
                                    "Chat Completions tool arguments must be a JSON object",
                                ));
                            }
                        }
                    };
                    content.push(ContentBlock::ToolUse {
                        id,
                        name,
                        input,
                        signature: None,
                    });
                }
            }
        }
    }

    let finish_reason = if saw_refusal {
        FinishReason::Filtered {
            reason: SafetyCategory::Safety,
        }
    } else if saw_tool_call {
        FinishReason::ToolUse
    } else {
        map_chat_finish_reason(
            choice
                .and_then(|c| c.get("finish_reason"))
                .and_then(Value::as_str),
        )
    };

    let model_id = val
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_model)
        .to_string();

    Ok(LlmResponse {
        content,
        finish_reason,
        usage: parse_chat_usage(val.get("usage")),
        model_id,
        upstream_route: if is_openrouter {
            parse_openrouter_route(val)
        } else {
            None
        },
    })
}

#[derive(Default)]
struct ChatStreamTranslator {
    is_openrouter: bool,
    open_tool_index: Option<u64>,
    finish_emitted: bool,
}

impl ChatStreamTranslator {
    fn translate(&mut self, ev: SseEvent) -> Result<Vec<StreamingChunk>, LlmProviderError> {
        let data = ev.data.trim();
        if data.is_empty() {
            return Ok(Vec::new());
        }
        let mut chunks = Vec::new();
        if data == "[DONE]" {
            if self.open_tool_index.take().is_some() {
                chunks.push(StreamingChunk::ToolUseStop);
            }
            if !self.finish_emitted {
                self.finish_emitted = true;
                chunks.push(StreamingChunk::MessageDelta {
                    finish_reason: Some(FinishReason::EndTurn),
                    usage: None,
                });
            }
            return Ok(chunks);
        }

        let val: Value = serde_json::from_str(data)
            .map_err(|e| LlmProviderError::parse(format!("invalid Chat SSE JSON: {e}")))?;

        if let Some(m) = val.get("model").and_then(Value::as_str)
            && !m.is_empty()
        {
            chunks.push(StreamingChunk::ModelId {
                model: m.to_string(),
            });
        }
        if self.is_openrouter
            && let Some(route) = parse_openrouter_route(&val)
        {
            chunks.push(StreamingChunk::UpstreamRoute { route });
        }

        if let Some(choice) = val
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
        {
            if let Some(delta) = choice.get("delta") {
                if let Some(text) = delta.get("content").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    chunks.push(StreamingChunk::TextDelta {
                        text: text.to_string(),
                    });
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0);
                        let func = tc.get("function");
                        if let Some(name) = func.and_then(|f| f.get("name")).and_then(Value::as_str)
                            && !name.is_empty()
                        {
                            if self.open_tool_index.is_some() && self.open_tool_index != Some(idx) {
                                chunks.push(StreamingChunk::ToolUseStop);
                            }
                            let id = tc
                                .get("id")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(ToOwned::to_owned)
                                .unwrap_or_else(|| format!("chat-call:{}", uuid::Uuid::now_v7()));
                            self.open_tool_index = Some(idx);
                            chunks.push(StreamingChunk::ToolUseStart {
                                id,
                                name: name.to_string(),
                            });
                        }
                        if self.open_tool_index == Some(idx)
                            && let Some(args) = func
                                .and_then(|f| f.get("arguments"))
                                .and_then(Value::as_str)
                            && !args.is_empty()
                        {
                            chunks.push(StreamingChunk::ToolUseDelta {
                                partial_args: args.to_string(),
                            });
                        }
                    }
                }
            }

            if let Some(fr_str) = choice.get("finish_reason").and_then(Value::as_str) {
                if self.open_tool_index.take().is_some() {
                    chunks.push(StreamingChunk::ToolUseStop);
                }
                self.finish_emitted = true;
                chunks.push(StreamingChunk::MessageDelta {
                    finish_reason: Some(map_chat_finish_reason(Some(fr_str))),
                    usage: None,
                });
            }
        }

        if let Some(u) = val.get("usage")
            && !u.is_null()
        {
            chunks.push(StreamingChunk::MessageDelta {
                finish_reason: None,
                usage: Some(parse_chat_usage(Some(u))),
            });
        }

        Ok(chunks)
    }
}
