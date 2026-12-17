use crate::adapters::{extract_single_system_text, parse_openai_error, parse_openai_models_list};
use crate::credential::{ProviderAuthMode, ProviderCredential};
use crate::egress::{HttpEgress, classify_generic_status, sensitive_header_value};
use crate::error::LlmProviderError;
use crate::profile::{ProviderKind, ProviderProfile};
use crate::provider::{ChunkStream, ClientOptions, LlmProvider, preflight_check};
use crate::schema::is_strict_conformant;
use crate::sse::SseEvent;
use crate::types::{
    ContentBlock, FinishReason, LlmRequest, LlmResponse, ModelInfo, ProviderCapability,
    ResponseFormat, Role, SafetyCategory, StreamingChunk, TokenUsage, ToolChoice,
};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use tokio_util::sync::CancellationToken;
use zeroize::Zeroizing;

pub const OPENAI_DEFAULT_BASE_URL: &str = "https://api.openai.com";

pub struct OpenAiResponsesProvider {
    profile: ProviderProfile,
    credential: ProviderCredential,
    egress: HttpEgress,
    capabilities: BTreeSet<ProviderCapability>,
}

impl OpenAiResponsesProvider {
    pub fn new(
        profile: ProviderProfile,
        credential: Option<ProviderCredential>,
        options: ClientOptions,
    ) -> Result<Self, LlmProviderError> {
        if profile.kind() != ProviderKind::Openai {
            return Err(LlmProviderError::configuration(
                "OpenAiResponsesProvider requires ProviderKind::Openai",
            ));
        }
        let cred = credential.ok_or_else(|| {
            LlmProviderError::configuration("openai provider requires an api_key credential")
        })?;
        // Validate credential kind and header syntax eagerly without caching secret bytes.
        Self::materialize_auth_header(&cred)?;
        let capabilities = options.capabilities_override.clone().unwrap_or_else(|| {
            BTreeSet::from([
                ProviderCapability::BasicCompletion,
                ProviderCapability::Streaming,
                ProviderCapability::ToolUse,
                ProviderCapability::StructuredOutputs,
                ProviderCapability::MultiTurnReasoning,
                ProviderCapability::PromptCaching,
            ])
        });
        let egress = HttpEgress::for_base_url(options, profile.base_url())?;
        Ok(Self {
            profile,
            credential: cred,
            egress,
            capabilities,
        })
    }

    fn materialize_auth_header(
        cred: &ProviderCredential,
    ) -> Result<reqwest::header::HeaderValue, LlmProviderError> {
        let key = cred.expose_api_key().ok_or_else(|| {
            LlmProviderError::configuration(format!(
                "openai provider requires api_key credential, got {}",
                cred.auth_mode().as_str()
            ))
        })?;
        sensitive_header_value(Zeroizing::new(format!("Bearer {key}")))
    }

    fn endpoint_url(&self) -> String {
        let base = self.profile.base_url().unwrap_or(OPENAI_DEFAULT_BASE_URL);
        format!("{base}/v1/responses")
    }

    fn models_url(&self) -> String {
        let base = self.profile.base_url().unwrap_or(OPENAI_DEFAULT_BASE_URL);
        format!("{base}/v1/models")
    }

    fn apply_auth_header(
        &self,
        req: reqwest::RequestBuilder,
    ) -> Result<reqwest::RequestBuilder, LlmProviderError> {
        let auth_val = Self::materialize_auth_header(&self.credential)?;
        Ok(req.header("authorization", auth_val))
    }

    fn apply_headers(
        &self,
        mut req: reqwest::RequestBuilder,
        stream: bool,
    ) -> Result<reqwest::RequestBuilder, LlmProviderError> {
        req = self
            .apply_auth_header(req)?
            .header("content-type", "application/json");
        if stream {
            req = req.header("accept", "text/event-stream");
        }
        Ok(req)
    }
}

#[async_trait::async_trait]
impl LlmProvider for OpenAiResponsesProvider {
    fn name(&self) -> &str {
        self.profile.id()
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Openai
    }

    fn auth_mode(&self) -> ProviderAuthMode {
        self.credential.auth_mode()
    }

    fn capabilities(&self) -> BTreeSet<ProviderCapability> {
        self.capabilities.clone()
    }

    fn min_output_tokens(&self) -> u32 {
        16
    }

    async fn dispatch(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
    ) -> Result<LlmResponse, LlmProviderError> {
        preflight_check(self, &request, false, cancel)?;
        let body = build_responses_body(&request, false)?;
        let url = self.endpoint_url();

        let (status, headers, raw_body) = self
            .egress
            .send_unary_with_retry(cancel, |client| {
                Ok(self.apply_headers(client.post(&url), false)?.json(&body))
            })
            .await?;

        if !(200..300).contains(&status) {
            return match parse_openai_error(status, &raw_body, &request.model) {
                Ok(err) => Err(err),
                Err(msg) => Err(classify_generic_status(
                    status,
                    &headers,
                    msg,
                    self.egress.options().max_retry_after,
                )),
            };
        }

        let val: Value = serde_json::from_slice(&raw_body)
            .map_err(|e| LlmProviderError::parse(format!("invalid Responses JSON: {e}")))?;
        parse_responses_body(&val, &request.model)
    }

    async fn dispatch_stream(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
    ) -> Result<ChunkStream, LlmProviderError> {
        preflight_check(self, &request, true, cancel)?;
        let body = build_responses_body(&request, true)?;
        let url = self.endpoint_url();

        let resp = self
            .egress
            .send_stream_with_retry(cancel, |client| {
                Ok(self.apply_headers(client.post(&url), true)?.json(&body))
            })
            .await?;

        let status = resp.status().as_u16();
        if !(200..300).contains(&status) {
            let headers = resp.headers().clone();
            let raw_body = self.egress.read_error_body(resp, cancel).await?;
            return match parse_openai_error(status, &raw_body, &request.model) {
                Ok(err) => Err(err),
                Err(msg) => Err(classify_generic_status(
                    status,
                    &headers,
                    msg,
                    self.egress.options().max_retry_after,
                )),
            };
        }

        let initial = vec![StreamingChunk::ModelId {
            model: request.model.clone(),
        }];
        let mut translator = ResponsesStreamTranslator {
            model: request.model,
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
        let url = self.models_url();
        let (status, headers, raw_body) = self
            .egress
            .send_unary_with_retry(cancel, |client| self.apply_auth_header(client.get(&url)))
            .await?;

        if !(200..300).contains(&status) {
            return match parse_openai_error(status, &raw_body, "") {
                Ok(err) => Err(err),
                Err(msg) => Err(classify_generic_status(
                    status,
                    &headers,
                    msg,
                    self.egress.options().max_retry_after,
                )),
            };
        }
        parse_openai_models_list(self, &raw_body, false)
    }
}

fn build_responses_body(request: &LlmRequest, stream: bool) -> Result<Value, LlmProviderError> {
    let instructions = extract_single_system_text(&request.messages)?;
    let mut input_items: Vec<Value> = Vec::new();

    for msg in &request.messages {
        if msg.role == Role::System {
            continue;
        }
        let role_str = match msg.role {
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::System => unreachable!(),
        };
        let text_part_type = if msg.role == Role::User {
            "input_text"
        } else {
            "output_text"
        };
        let mut pending_parts: Vec<Value> = Vec::new();
        let flush_parts = |parts: &mut Vec<Value>, items: &mut Vec<Value>| {
            if !parts.is_empty() {
                items.push(json!({
                    "type": "message",
                    "role": role_str,
                    "content": std::mem::take(parts),
                }));
            }
        };
        for block in &msg.content {
            match block {
                ContentBlock::Text { text } => {
                    pending_parts.push(json!({ "type": text_part_type, "text": text }));
                }
                ContentBlock::ToolUse {
                    id, name, input, ..
                } => {
                    flush_parts(&mut pending_parts, &mut input_items);
                    let args = serde_json::to_string(input).map_err(|e| {
                        LlmProviderError::internal(format!("serialize tool args: {e}"))
                    })?;
                    input_items.push(json!({
                        "type": "function_call",
                        "call_id": id,
                        "name": name,
                        "arguments": args,
                    }));
                }
                ContentBlock::ToolResult {
                    tool_use_id,
                    output,
                    is_error,
                } => {
                    flush_parts(&mut pending_parts, &mut input_items);
                    let wire_out = if *is_error {
                        json!({ "error": output }).to_string()
                    } else {
                        output.clone()
                    };
                    input_items.push(json!({
                        "type": "function_call_output",
                        "call_id": tool_use_id,
                        "output": wire_out,
                    }));
                }
                ContentBlock::Thinking {
                    text, encrypted, ..
                } => {
                    flush_parts(&mut pending_parts, &mut input_items);
                    if text.is_empty() && encrypted.is_none() {
                        continue;
                    }
                    let mut item = Map::new();
                    item.insert("type".into(), json!("reasoning"));
                    if text.is_empty() {
                        item.insert("summary".into(), json!([]));
                    } else {
                        item.insert(
                            "summary".into(),
                            json!([{ "type": "summary_text", "text": text }]),
                        );
                    }
                    if let Some(enc) = encrypted {
                        item.insert("encrypted_content".into(), json!(enc));
                    }
                    input_items.push(Value::Object(item));
                }
                ContentBlock::RedactedThinking { .. } => {}
            }
        }
        flush_parts(&mut pending_parts, &mut input_items);
    }

    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    body.insert("input".into(), Value::Array(input_items));
    body.insert("max_output_tokens".into(), json!(request.max_tokens));
    body.insert("store".into(), json!(false));
    body.insert("stream".into(), json!(stream));

    if let Some(inst) = instructions {
        body.insert("instructions".into(), json!(inst));
    }
    if !request.tools.is_empty() {
        let tools: Vec<Value> = request
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                    "strict": is_strict_conformant(&t.input_schema),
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
            ToolChoice::Tool { name } => json!({ "type": "function", "name": name }),
        };
        body.insert("tool_choice".into(), wire_tc);
    }
    match &request.response_format {
        ResponseFormat::Auto => {}
        ResponseFormat::JsonSchema { name, schema } => {
            body.insert(
                "text".into(),
                json!({
                    "format": {
                        "type": "json_schema",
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
        body.insert("reasoning".into(), json!({ "effort": effort.as_str() }));
    }

    Ok(Value::Object(body))
}

fn parse_responses_usage(usage_val: Option<&Value>) -> TokenUsage {
    let Some(u) = usage_val.and_then(Value::as_object) else {
        return TokenUsage::default();
    };
    // OpenAI output_tokens ALREADY includes reasoning_tokens — never double-count!
    let input_tokens = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
    let output_tokens = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
    let cached_tokens = u
        .get("input_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    TokenUsage {
        input_tokens,
        output_tokens,
        cached_tokens,
    }
}

fn parse_responses_body(
    val: &Value,
    fallback_model: &str,
) -> Result<LlmResponse, LlmProviderError> {
    let mut content = Vec::new();
    let mut saw_refusal = false;
    let mut saw_tool_call = false;
    let response_status = val.get("status").and_then(Value::as_str);
    let is_incomplete = response_status == Some("incomplete");

    if let Some(outputs) = val.get("output").and_then(Value::as_array) {
        for item in outputs {
            let ty = item.get("type").and_then(Value::as_str).unwrap_or("");
            match ty {
                "message" => {
                    if let Some(parts) = item.get("content").and_then(Value::as_array) {
                        for p in parts {
                            match p.get("type").and_then(Value::as_str) {
                                Some("output_text") => {
                                    if let Some(t) = p.get("text").and_then(Value::as_str)
                                        && !t.is_empty()
                                    {
                                        content.push(ContentBlock::text(t));
                                    }
                                }
                                Some("refusal") => {
                                    saw_refusal = true;
                                    if let Some(t) = p.get("refusal").and_then(Value::as_str)
                                        && !t.is_empty()
                                    {
                                        content.push(ContentBlock::text(t));
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                "reasoning" => {
                    let summary_text = item
                        .get("summary")
                        .and_then(Value::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|s| s.get("text").and_then(Value::as_str))
                                .collect::<Vec<_>>()
                                .join("\n")
                        })
                        .unwrap_or_default();
                    let encrypted = item
                        .get("encrypted_content")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned);
                    if !summary_text.is_empty() || encrypted.is_some() {
                        content.push(ContentBlock::Thinking {
                            text: summary_text,
                            signature: None,
                            encrypted,
                        });
                    }
                }
                "function_call" => {
                    if item.get("status").and_then(Value::as_str) == Some("incomplete") {
                        continue;
                    }
                    let id = item
                        .get("call_id")
                        .or_else(|| item.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let name = item
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let args_str = item.get("arguments").and_then(Value::as_str).unwrap_or("");
                    let input = if args_str.is_empty() {
                        Map::new()
                    } else {
                        match serde_json::from_str::<Value>(args_str) {
                            Ok(Value::Object(m)) => m,
                            Ok(_) if is_incomplete => continue,
                            Ok(_) => {
                                return Err(LlmProviderError::parse(
                                    "OpenAI function_call arguments must be a JSON object",
                                ));
                            }
                            Err(_) if is_incomplete => continue,
                            Err(e) => {
                                return Err(LlmProviderError::parse(format!(
                                    "invalid OpenAI function_call arguments JSON: {e}"
                                )));
                            }
                        }
                    };
                    saw_tool_call = true;
                    content.push(ContentBlock::ToolUse {
                        id,
                        name,
                        input,
                        signature: None,
                    });
                }
                "refusal" => {
                    saw_refusal = true;
                    if let Some(t) = item.get("refusal").and_then(Value::as_str)
                        && !t.is_empty()
                    {
                        content.push(ContentBlock::text(t));
                    }
                }
                _ => {}
            }
        }
    }

    let finish_reason = if saw_refusal {
        FinishReason::Filtered {
            reason: SafetyCategory::Safety,
        }
    } else if is_incomplete {
        map_incomplete_reason(
            val.get("incomplete_details")
                .and_then(|d| d.get("reason"))
                .and_then(Value::as_str),
        )
    } else if response_status == Some("failed") {
        FinishReason::Filtered {
            reason: SafetyCategory::Other {
                reason: "response.failed".into(),
            },
        }
    } else if saw_tool_call {
        FinishReason::ToolUse
    } else {
        FinishReason::EndTurn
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
        usage: parse_responses_usage(val.get("usage")),
        model_id,
        upstream_route: None,
    })
}

fn map_incomplete_reason(reason: Option<&str>) -> FinishReason {
    match reason {
        None | Some("") | Some("max_output_tokens") => FinishReason::MaxTokens,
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

#[derive(Default)]
struct ResponsesStreamTranslator {
    model: String,
    open_items: BTreeMap<u64, String>,
    /// `function_call` items held until `response.output_item.done`, so an incomplete call is
    /// dropped as unary drops it (spec §7).
    pending_calls: BTreeMap<u64, PendingCall>,
    saw_refusal: bool,
    saw_tool_call: bool,
}

struct PendingCall {
    id: String,
    name: String,
    deltas: Vec<String>,
}

impl PendingCall {
    /// Whether the arguments are empty or a whole JSON object, as the aggregator requires at stop.
    fn args_complete(&self) -> bool {
        let args = self.deltas.concat();
        args.is_empty() || serde_json::from_str::<Map<String, Value>>(&args).is_ok()
    }

    /// The call's `tool_use_start` and argument deltas, followed by `tool_use_stop` when `stop`.
    fn into_chunks(self, stop: bool) -> impl Iterator<Item = StreamingChunk> {
        std::iter::once(StreamingChunk::ToolUseStart {
            id: self.id,
            name: self.name,
        })
        .chain(
            self.deltas
                .into_iter()
                .map(|partial_args| StreamingChunk::ToolUseDelta { partial_args }),
        )
        .chain(stop.then_some(StreamingChunk::ToolUseStop))
    }
}

impl ResponsesStreamTranslator {
    fn translate(&mut self, ev: SseEvent) -> Result<Vec<StreamingChunk>, LlmProviderError> {
        let data = ev.data.trim();
        if data.is_empty() {
            return Ok(Vec::new());
        }
        let val: Value = serde_json::from_str(data)
            .map_err(|e| LlmProviderError::parse(format!("invalid Responses SSE JSON: {e}")))?;
        let Some(event_name) = ev
            .event
            .as_deref()
            .or_else(|| val.get("type").and_then(Value::as_str))
        else {
            return Ok(Vec::new());
        };

        let mut chunks = Vec::new();
        match event_name {
            "response.created" => {
                if let Some(m) = val
                    .get("response")
                    .and_then(|r| r.get("model"))
                    .and_then(Value::as_str)
                    && !m.is_empty()
                {
                    chunks.push(StreamingChunk::ModelId {
                        model: m.to_string(),
                    });
                }
            }
            "response.output_item.added" => {
                let idx = val.get("output_index").and_then(Value::as_u64).unwrap_or(0);
                if let Some(item) = val.get("item") {
                    let ty = item.get("type").and_then(Value::as_str).unwrap_or("");
                    self.open_items.insert(idx, ty.to_string());
                    if ty == "function_call" {
                        let id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(ToOwned::to_owned)
                            .unwrap_or_else(|| format!("openai-call:{}", uuid::Uuid::now_v7()));
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        self.pending_calls.insert(
                            idx,
                            PendingCall {
                                id,
                                name,
                                deltas: Vec::new(),
                            },
                        );
                    }
                }
            }
            "response.output_item.done" => {
                let idx = val.get("output_index").and_then(Value::as_u64).unwrap_or(0);
                if let Some(ty) = self.open_items.remove(&idx) {
                    if ty == "function_call" {
                        let item_status = val
                            .get("item")
                            .and_then(|i| i.get("status"))
                            .and_then(Value::as_str);
                        match self.pending_calls.remove(&idx) {
                            Some(call) if item_status == Some("incomplete") => drop(call),
                            Some(call) if call.args_complete() => {
                                self.saw_tool_call = true;
                                chunks.extend(call.into_chunks(true));
                            }
                            // Truncated arguments: held to the terminal event, which drops the
                            // call on an incomplete response.
                            Some(call) => {
                                self.pending_calls.insert(idx, call);
                            }
                            None => {}
                        }
                    } else if ty == "reasoning"
                        && let Some(enc) = val
                            .get("item")
                            .and_then(|i| i.get("encrypted_content"))
                            .and_then(Value::as_str)
                        && !enc.is_empty()
                    {
                        chunks.push(StreamingChunk::ThinkingEncrypted {
                            encrypted: enc.to_string(),
                        });
                    }
                }
            }
            "response.output_text.delta" => {
                if let Some(delta) = val.get("delta").and_then(Value::as_str)
                    && !delta.is_empty()
                {
                    chunks.push(StreamingChunk::TextDelta {
                        text: delta.to_string(),
                    });
                }
            }
            "response.refusal.delta" => {
                self.saw_refusal = true;
                if let Some(delta) = val.get("delta").and_then(Value::as_str)
                    && !delta.is_empty()
                {
                    chunks.push(StreamingChunk::TextDelta {
                        text: delta.to_string(),
                    });
                }
            }
            "response.function_call_arguments.delta" => {
                if let Some(delta) = val.get("delta").and_then(Value::as_str)
                    && !delta.is_empty()
                {
                    let idx = val.get("output_index").and_then(Value::as_u64).unwrap_or(0);
                    match self.pending_calls.get_mut(&idx) {
                        Some(call) => call.deltas.push(delta.to_string()),
                        // No open call: the aggregator refuses the stray delta.
                        None => chunks.push(StreamingChunk::ToolUseDelta {
                            partial_args: delta.to_string(),
                        }),
                    }
                }
            }
            "response.reasoning_summary_text.delta" => {
                if let Some(delta) = val.get("delta").and_then(Value::as_str)
                    && !delta.is_empty()
                {
                    chunks.push(StreamingChunk::ThinkingDelta {
                        text: delta.to_string(),
                    });
                }
            }
            "response.completed" | "response.incomplete" | "response.failed" => {
                let resp = val.get("response").unwrap_or(&val);
                if let Some(m) = resp.get("model").and_then(Value::as_str)
                    && !m.is_empty()
                {
                    chunks.push(StreamingChunk::ModelId {
                        model: m.to_string(),
                    });
                }
                let status = resp.get("status").and_then(Value::as_str).unwrap_or("");
                let incomplete = status == "incomplete" || event_name == "response.incomplete";
                // A call never finished is dropped on an incomplete response, as unary drops it;
                // otherwise it stays open so the aggregator fails closed.
                for (_, call) in std::mem::take(&mut self.pending_calls) {
                    if !incomplete {
                        chunks.extend(call.into_chunks(false));
                    }
                }
                let finish_reason = if self.saw_refusal {
                    FinishReason::Filtered {
                        reason: SafetyCategory::Safety,
                    }
                } else if incomplete {
                    map_incomplete_reason(
                        resp.get("incomplete_details")
                            .and_then(|d| d.get("reason"))
                            .and_then(Value::as_str),
                    )
                } else if status == "failed" || event_name == "response.failed" {
                    FinishReason::Filtered {
                        reason: SafetyCategory::Other {
                            reason: "response.failed".into(),
                        },
                    }
                } else if self.saw_tool_call {
                    FinishReason::ToolUse
                } else {
                    FinishReason::EndTurn
                };
                let usage = resp.get("usage").map(|u| parse_responses_usage(Some(u)));
                chunks.push(StreamingChunk::MessageDelta {
                    finish_reason: Some(finish_reason),
                    usage,
                });
            }
            "error" => {
                let err_obj = val
                    .get("error")
                    .and_then(Value::as_object)
                    .or_else(|| val.as_object());
                // An empty code or type counts as absent, and the event's own type is no error type.
                let code = err_obj
                    .and_then(|o| o.get("code"))
                    .and_then(Value::as_str)
                    .filter(|c| !c.is_empty());
                let ty = err_obj
                    .and_then(|o| o.get("type"))
                    .and_then(Value::as_str)
                    .filter(|t| !t.is_empty() && *t != "error");
                let msg = err_obj
                    .and_then(|o| o.get("message"))
                    .and_then(Value::as_str)
                    .unwrap_or("upstream stream error");
                let lower = msg.to_ascii_lowercase();
                if code == Some("context_length_exceeded")
                    || ty == Some("exceed_context_size_error")
                    || (code.is_none()
                        && ty.is_none()
                        && (lower.contains("exceeds the available context size")
                            || lower.contains("maximum context length")
                            || lower.contains("context window")
                            || lower.contains("n_ctx")))
                {
                    return Err(LlmProviderError::ContextExceeded {
                        model: self.model.clone(),
                        limit_tokens: None,
                        requested_tokens: None,
                    });
                }
                if code == Some("rate_limit_exceeded") || ty == Some("rate_limit_error") {
                    return Err(LlmProviderError::RateLimited {
                        retry_after_seconds: None,
                    });
                }
                if matches!(ty, Some("server_error" | "api_error" | "overloaded_error"))
                    || matches!(code, Some("server_error" | "overloaded"))
                {
                    let status = if ty == Some("overloaded_error") || code == Some("overloaded") {
                        529
                    } else {
                        500
                    };
                    return Err(LlmProviderError::Transient {
                        status,
                        detail: format!("{status}: {msg}"),
                    });
                }
                let formatted = match code {
                    Some(c) if !c.is_empty() => format!("{c}: {msg}"),
                    _ => msg.to_string(),
                };
                return Err(LlmProviderError::Status {
                    status: 400,
                    message: formatted,
                });
            }
            _ => {}
        }
        Ok(chunks)
    }
}
