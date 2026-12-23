use crate::adapters::provider_options::with_options;
use crate::adapters::{
    DEFAULT_DOCUMENT_NAME, NO_ERROR_MESSAGE, StreamBlocks, canonical_json, citation_span,
    embeddings, event_object, extract_single_system_text, images, is_openai_context_overflow,
    is_openai_quota_code, json_entry, json_object, media_url, no_answer, no_open_call, non_empty,
    openai_decisions, openai_transient_status, parse_openai_error, parse_openai_models_list, put,
    tool_arguments, tool_result_output, transcription, typed_entry, url_citation, wire_location,
};
use crate::credential::{ProviderAuthMode, ProviderCredential};
use crate::decision::{
    DecisionCapabilities, DecisionRequest, DecisionResponse, check_decision_request,
};
use crate::egress::{
    CallSpec, ErrorResponse, HttpEgress, classify_generic_status, sensitive_header_value,
};
use crate::error::{LlmProviderError, RateLimitReason};
use crate::profile::{ProviderKind, ProviderProfile};
use crate::provider::{
    Chat, ChunkStream, ClientOptions, Decider, Embedder, ImageGenerator, OPENAI_COMPUTER_CALL,
    Provider, Transcriber, preflight_check, toolsets_by_id,
};
use crate::schema::is_strict_conformant;
use crate::sse::SseEvent;
use crate::types::{
    ChatCapability, Citation, ContentBlock, EmbeddingRequest, EmbeddingResponse, FinishReason,
    ImageRequest, ImageResponse, ImageUsage, LlmRequest, LlmResponse, MediaSource, Message,
    ModelInfo, ProviderTool, ResponseFormat, Role, SafetyCategory, StreamingChunk, TokenUsage,
    ToolChoice, TranscriptionRequest, TranscriptionResponse, TranscriptionUsage,
};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;
use zeroize::Zeroizing;

pub const OPENAI_DEFAULT_BASE_URL: &str = "https://api.openai.com";

/// What every call needs: where the provider is, the credential and the egress. The provider and what it
/// gives out share one, so there is one copy of the secret, wiped when the last of them is dropped.
struct Connection {
    profile: ProviderProfile,
    credential: ProviderCredential,
    egress: HttpEgress,
    capabilities: BTreeSet<ChatCapability>,
}

pub struct OpenAiResponsesProvider {
    connection: Arc<Connection>,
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
        Connection::materialize_auth_header(&cred)?;
        let capabilities = options
            .chat_capabilities_override
            .clone()
            .unwrap_or_else(|| {
                BTreeSet::from([
                    ChatCapability::Streaming,
                    ChatCapability::ToolUse,
                    ChatCapability::StructuredOutputs,
                    ChatCapability::PromptCaching,
                    ChatCapability::WebSearch,
                    ChatCapability::CodeExecution,
                    ChatCapability::Mcp,
                    ChatCapability::ToolSearch,
                    ChatCapability::ComputerUse,
                    ChatCapability::FileSearch,
                ])
            });
        let egress = HttpEgress::new(options, &profile, Some(&cred))?;
        Ok(Self {
            connection: Arc::new(Connection {
                profile,
                credential: cred,
                egress,
                capabilities,
            }),
        })
    }
}

impl Connection {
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

    fn embeddings_url(&self) -> String {
        let base = self.profile.base_url().unwrap_or(OPENAI_DEFAULT_BASE_URL);
        format!("{base}/v1/embeddings")
    }

    fn transcriptions_url(&self) -> String {
        let base = self.profile.base_url().unwrap_or(OPENAI_DEFAULT_BASE_URL);
        format!("{base}/v1/audio/transcriptions")
    }

    fn images_url(&self, edit: bool) -> String {
        let base = self.profile.base_url().unwrap_or(OPENAI_DEFAULT_BASE_URL);
        let operation = if edit { "edits" } else { "generations" };
        format!("{base}/v1/images/{operation}")
    }

    fn decisions_url(&self) -> String {
        let base = self.profile.base_url().unwrap_or(OPENAI_DEFAULT_BASE_URL);
        format!("{base}/v1/decisions")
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
impl Provider for OpenAiResponsesProvider {
    fn name(&self) -> &str {
        self.connection.profile.id()
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Openai
    }

    fn auth_mode(&self) -> ProviderAuthMode {
        self.connection.auth_mode()
    }

    fn chat(&self) -> Option<Arc<dyn Chat>> {
        Some(self.connection.clone())
    }

    fn embedder(&self) -> Option<Arc<dyn Embedder>> {
        Some(self.connection.clone())
    }

    fn image_generator(&self) -> Option<Arc<dyn ImageGenerator>> {
        Some(self.connection.clone())
    }

    fn transcriber(&self) -> Option<Arc<dyn Transcriber>> {
        Some(self.connection.clone())
    }

    fn decider(&self) -> Option<Arc<dyn Decider>> {
        Some(self.connection.clone())
    }

    async fn list_models(
        &self,
        cancel: &CancellationToken,
    ) -> Result<Vec<ModelInfo>, LlmProviderError> {
        self.connection.list_models(cancel).await
    }
}

#[async_trait::async_trait]
impl Chat for Connection {
    fn capabilities(&self) -> BTreeSet<ChatCapability> {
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
        preflight_check(
            self,
            ProviderKind::Openai,
            self.auth_mode(),
            &request,
            false,
            cancel,
        )?;
        let body = build_responses_body(&request, false)?;
        let url = self.endpoint_url();

        let model = request.model.as_str();
        self.egress
            .unary(
                cancel,
                &CallSpec::dispatch(model).with_mcp_tokens(&request),
                |client| Ok(self.apply_headers(client.post(&url), false)?.json(&body)),
                |resp| classify_openai_error(resp, model),
                |raw_body| {
                    let val = json_object(raw_body, "Responses")?;
                    parse_responses_body(&val, model)
                },
                |response| Some(response.usage),
            )
            .await
    }

    async fn dispatch_stream(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
    ) -> Result<ChunkStream, LlmProviderError> {
        preflight_check(
            self,
            ProviderKind::Openai,
            self.auth_mode(),
            &request,
            true,
            cancel,
        )?;
        let body = build_responses_body(&request, true)?;
        let url = self.endpoint_url();

        let head = self
            .egress
            .stream(
                cancel,
                &CallSpec::dispatch_stream(&request.model).with_mcp_tokens(&request),
                |client| Ok(self.apply_headers(client.post(&url), true)?.json(&body)),
                |resp| classify_openai_error(resp, &request.model),
            )
            .await?;

        let initial = vec![StreamingChunk::ModelId {
            model: request.model.clone(),
        }];
        let mut translator = ResponsesStreamTranslator {
            model: request.model,
            ..Default::default()
        };
        Ok(self
            .egress
            .spawn_sse_stream(head, initial, cancel.clone(), move |ev| {
                translator.translate(ev)
            }))
    }
}

impl Connection {
    fn auth_mode(&self) -> ProviderAuthMode {
        self.credential.auth_mode()
    }

    async fn list_models(
        &self,
        cancel: &CancellationToken,
    ) -> Result<Vec<ModelInfo>, LlmProviderError> {
        if cancel.is_cancelled() {
            return Err(LlmProviderError::Cancelled);
        }
        let url = self.models_url();
        self.egress
            .unary(
                cancel,
                &CallSpec::list_models(),
                |client| self.apply_auth_header(client.get(&url)),
                |resp| classify_openai_error(resp, ""),
                |raw_body| parse_openai_models_list(raw_body, false),
                |_| None,
            )
            .await
    }
}

#[async_trait::async_trait]
impl ImageGenerator for Connection {
    async fn generate_image(
        &self,
        request: ImageRequest,
        cancel: &CancellationToken,
    ) -> Result<ImageResponse, LlmProviderError> {
        images::preflight(ProviderKind::Openai, &request, cancel)?;
        let body = images::openai_body(&request)?;
        let url = self.images_url(!request.images.is_empty());
        self.egress
            .unary(
                cancel,
                &CallSpec::generate_image(&request.model),
                |client| Ok(self.apply_auth_header(client.post(&url))?.json(&body)),
                |resp| {
                    images::refused_prompt(resp.body)
                        .unwrap_or_else(|| classify_openai_error(resp, &request.model))
                },
                |raw_body| images::parse_openai(raw_body, &request, false),
                |response| response.usage.and_then(ImageUsage::tokens),
            )
            .await
    }
}

#[async_trait::async_trait]
impl Transcriber for Connection {
    async fn transcribe(
        &self,
        request: TranscriptionRequest,
        cancel: &CancellationToken,
    ) -> Result<TranscriptionResponse, LlmProviderError> {
        let audio = transcription::preflight(ProviderKind::Openai, &request, cancel)?;
        let form = transcription::openai_body(&request, &audio, "languages[]")?;
        let url = self.transcriptions_url();
        self.egress
            .unary(
                cancel,
                &CallSpec::transcribe(&request.model),
                |client| {
                    let request = client.post(&url).header("content-type", &form.content_type);
                    Ok(self.apply_auth_header(request)?.body(form.body.clone()))
                },
                |resp| classify_openai_error(resp, &request.model),
                |raw_body| transcription::parse_openai(raw_body, &request, false),
                |response| response.usage.and_then(TranscriptionUsage::tokens),
            )
            .await
    }
}

#[async_trait::async_trait]
impl Embedder for Connection {
    async fn embed(
        &self,
        request: EmbeddingRequest,
        cancel: &CancellationToken,
    ) -> Result<EmbeddingResponse, LlmProviderError> {
        embeddings::preflight(ProviderKind::Openai, &request, cancel)?;
        let body = embeddings::openai_body(&request, "base64", None)?;
        let url = self.embeddings_url();
        self.egress
            .unary(
                cancel,
                &CallSpec::embed(&request.model),
                |client| Ok(self.apply_headers(client.post(&url), false)?.json(&body)),
                |resp| {
                    embeddings::openai_text_too_long(resp, &request.model)
                        .unwrap_or_else(|| classify_openai_error(resp, &request.model))
                },
                |raw_body| embeddings::parse_openai(raw_body, &request, false),
                |response| response.usage.map(Into::into),
            )
            .await
    }
}

/// OpenAI's decision route (`spec/v0.3.md` §7.6, OpenAI).
#[async_trait::async_trait]
impl Decider for Connection {
    fn capabilities(&self) -> DecisionCapabilities {
        openai_decisions::capabilities()
    }

    async fn decide(
        &self,
        request: DecisionRequest,
        cancel: &CancellationToken,
    ) -> Result<DecisionResponse, LlmProviderError> {
        if cancel.is_cancelled() {
            return Err(LlmProviderError::Cancelled);
        }
        check_decision_request(&request, &Decider::capabilities(self))?;
        openai_decisions::check_state(&request)?;
        let body = openai_decisions::request_body(&request)?;
        let url = self.decisions_url();
        self.egress
            .unary(
                cancel,
                &CallSpec::decide(&request.model),
                |client| Ok(self.apply_headers(client.post(&url), false)?.json(&body)),
                |resp| {
                    openai_decisions::over_context(resp, &request.model)
                        .unwrap_or_else(|| classify_openai_error(resp, &request.model))
                },
                |raw| openai_decisions::parse_answer(&request, raw),
                |response| response.usage.as_ref().map(Into::into),
            )
            .await
    }
}

/// Classifies a non-2xx Responses API answer.
fn classify_openai_error(resp: &ErrorResponse<'_>, model: &str) -> LlmProviderError {
    match parse_openai_error(resp.status, resp.body, model) {
        Ok(err) => err,
        Err(msg) => classify_generic_status(resp, msg),
    }
}

/// The entries of `tools` for one provider tool: one per MCP server, one for any other.
fn provider_tool(
    tool: &ProviderTool,
    body: &mut Map<String, Value>,
) -> Result<Vec<Value>, LlmProviderError> {
    let wire = match tool {
        ProviderTool::WebSearch(search) => {
            let mut wire = Map::new();
            wire.insert("type".into(), json!("web_search"));
            let mut filters = Map::new();
            put(
                &mut filters,
                "allowed_domains",
                search.allowed_domains.as_ref(),
            );
            put(
                &mut filters,
                "blocked_domains",
                search.blocked_domains.as_ref(),
            );
            if !filters.is_empty() {
                wire.insert("filters".into(), Value::Object(filters));
            }
            let location = search.user_location.as_ref().map(wire_location);
            put(&mut wire, "user_location", location.as_ref());
            // OpenAI limits the calls of all its tools together; pre-flight keeps search the only one.
            put(body, "max_tool_calls", search.max_uses.as_ref());
            Value::Object(wire)
        }
        // Refused pre-flight (spec §2.5 step 5): OpenAI has no such tool.
        ProviderTool::WebFetch(_) => {
            return Err(LlmProviderError::CapabilityUnsupported {
                capability: ChatCapability::WebFetch,
            });
        }
        ProviderTool::CodeExecution(code) => {
            let container = code
                .container
                .as_ref()
                .map_or_else(|| json!({ "type": "auto" }), |id| json!(id));
            json!({ "type": "code_interpreter", "container": container })
        }
        ProviderTool::FileSearch(search) => {
            let mut wire = Map::new();
            wire.insert("type".into(), json!("file_search"));
            wire.insert("vector_store_ids".into(), json!(search.stores));
            put(&mut wire, "max_num_results", search.max_results.as_ref());
            put(&mut wire, "filters", search.filter.as_ref());
            Value::Object(wire)
        }
        ProviderTool::ToolSearch(_) => json!({ "type": "tool_search" }),
        ProviderTool::Mcp(mcp) => {
            return mcp
                .servers
                .iter()
                .map(|server| {
                    let mut wire = Map::new();
                    wire.insert("type".into(), json!("mcp"));
                    wire.insert("server_label".into(), json!(server.name));
                    wire.insert("server_url".into(), json!(server.url));
                    if let Some(credential) = &server.authorization {
                        wire.insert("authorization".into(), json!(super::mcp_token(credential)?));
                    }
                    put(&mut wire, "allowed_tools", server.allowed_tools.as_ref());
                    if server.defer_loading == Some(true) {
                        wire.insert("defer_loading".into(), json!(true));
                    }
                    // Naming the server is the caller's consent (spec §7).
                    wire.insert("require_approval".into(), json!("never"));
                    Ok(Value::Object(wire))
                })
                .collect();
        }
    };
    Ok(vec![wire])
}

/// What OpenAI adds to its answer only when asked: what the tool found.
fn include_of(tool: &ProviderTool) -> Option<&'static str> {
    match tool {
        ProviderTool::CodeExecution(_) => Some("code_interpreter_call.outputs"),
        ProviderTool::FileSearch(_) => Some("file_search_call.results"),
        ProviderTool::WebSearch(_)
        | ProviderTool::WebFetch(_)
        | ProviderTool::Mcp(_)
        | ProviderTool::ToolSearch(_) => None,
    }
}

/// An image or a document as one content part; `None` for any other block.
fn media_part(block: &ContentBlock) -> Option<Value> {
    Some(match block {
        ContentBlock::Image { source } => {
            json!({ "type": "input_image", "image_url": media_url(source) })
        }
        ContentBlock::Document { source, filename } => match source {
            MediaSource::Base64 { .. } => json!({
                "type": "input_file",
                "filename": filename.as_deref().unwrap_or(DEFAULT_DOCUMENT_NAME),
                "file_data": media_url(source),
            }),
            // The API refuses a filename next to `file_url`.
            MediaSource::Url { url } => json!({ "type": "input_file", "file_url": url }),
        },
        ContentBlock::Text { .. }
        | ContentBlock::ToolUse { .. }
        | ContentBlock::ToolResult { .. }
        | ContentBlock::Thinking { .. }
        | ContentBlock::RedactedThinking { .. }
        | ContentBlock::ProviderTool { .. } => return None,
    })
}

/// The answer to a computer call; pre-flight has checked that it is one image.
fn computer_screenshot(media: &[ContentBlock]) -> Result<Value, LlmProviderError> {
    let [ContentBlock::Image { source }] = media else {
        return Err(LlmProviderError::internal(
            "the result of a computer call is not one image",
        ));
    };
    Ok(json!({ "type": "computer_screenshot", "image_url": media_url(source) }))
}

/// The input items of one message: its text and media parts gathered into `message` items, between
/// the items of its other blocks.
fn message_items(
    msg: &Message,
    toolsets: &HashMap<&str, &str>,
    input_items: &mut Vec<Value>,
) -> Result<(), LlmProviderError> {
    // The system message goes as `instructions`.
    let (role_str, text_part_type) = match msg.role {
        Role::System => return Ok(()),
        Role::User => ("user", "input_text"),
        Role::Assistant => ("assistant", "output_text"),
    };
    let mut pending_parts: Vec<Value> = Vec::new();
    let mut pending_phase: Option<&str> = None;
    let flush_parts = |parts: &mut Vec<Value>, phase: Option<&str>, items: &mut Vec<Value>| {
        if !parts.is_empty() {
            let mut item = json!({
                "type": "message",
                "role": role_str,
                "content": std::mem::take(parts),
            });
            if let Some(phase) = phase {
                item["phase"] = json!(phase);
            }
            items.push(item);
        }
    };
    for block in &msg.content {
        match block {
            // Only Gemini reads a signature, and without a text nothing else is there.
            ContentBlock::Text {
                text, signature, ..
            } if text.is_empty() && signature.is_some() => {}
            ContentBlock::Text { text, phase, .. } => {
                // OpenAI asks for the phase of every assistant message back (spec §7).
                let phase = phase.as_deref().filter(|_| msg.role == Role::Assistant);
                if phase != pending_phase {
                    flush_parts(&mut pending_parts, pending_phase, input_items);
                    pending_phase = phase;
                }
                pending_parts.push(json!({ "type": text_part_type, "text": text }));
            }
            ContentBlock::Image { .. } | ContentBlock::Document { .. } => {
                pending_parts.extend(media_part(block));
            }
            ContentBlock::ToolUse {
                id, input, toolset, ..
            } if toolset.as_deref() == Some(OPENAI_COMPUTER_CALL) => {
                flush_parts(&mut pending_parts, pending_phase, input_items);
                let mut item = input.clone();
                item.insert("type".into(), json!(OPENAI_COMPUTER_CALL));
                item.insert("call_id".into(), json!(id));
                input_items.push(Value::Object(item));
            }
            ContentBlock::ToolUse {
                id,
                name,
                input,
                namespace,
                ..
            } => {
                flush_parts(&mut pending_parts, pending_phase, input_items);
                let args = canonical_json(input.clone());
                let mut item = json!({
                    "type": "function_call",
                    "call_id": id,
                    "name": name,
                    "arguments": args,
                });
                // OpenAI refuses a loaded tool's call without its namespace (spec §7).
                if let Some(namespace) = namespace {
                    item["namespace"] = json!(namespace);
                }
                input_items.push(item);
            }
            ContentBlock::ToolResult {
                tool_use_id,
                output,
                is_error,
                media,
                data,
            } => {
                flush_parts(&mut pending_parts, pending_phase, input_items);
                let mut item = data.clone().unwrap_or_default();
                item.insert("call_id".into(), json!(tool_use_id));
                if toolsets.get(tool_use_id.as_str()) == Some(&OPENAI_COMPUTER_CALL) {
                    item.insert("type".into(), json!("computer_call_output"));
                    item.insert("output".into(), computer_screenshot(media)?);
                } else {
                    let wire_out = tool_result_output(
                        output,
                        *is_error,
                        "input_text",
                        media.iter().filter_map(media_part),
                    );
                    item.insert("type".into(), json!("function_call_output"));
                    item.insert("output".into(), wire_out);
                }
                input_items.push(Value::Object(item));
            }
            ContentBlock::Thinking {
                text,
                encrypted,
                provider: None | Some(ProviderKind::Openai),
                ..
            } => {
                flush_parts(&mut pending_parts, pending_phase, input_items);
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
                put(&mut item, "encrypted_content", encrypted.as_ref());
                input_items.push(Value::Object(item));
            }
            ContentBlock::Thinking { .. } | ContentBlock::RedactedThinking { .. } => {}
            ContentBlock::ProviderTool { provider, data } => {
                if *provider == ProviderKind::Openai {
                    flush_parts(&mut pending_parts, pending_phase, input_items);
                    input_items.push(Value::Object(data.clone()));
                }
            }
        }
    }
    flush_parts(&mut pending_parts, pending_phase, input_items);
    Ok(())
}

fn build_responses_body(request: &LlmRequest, stream: bool) -> Result<Value, LlmProviderError> {
    let instructions = extract_single_system_text(&request.messages)?;
    let mut input_items: Vec<Value> = Vec::new();
    let toolsets = toolsets_by_id(&request.messages);

    for msg in &request.messages {
        message_items(msg, &toolsets, &mut input_items)?;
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
    if !request.tools.is_empty()
        || !request.provider_tools.is_empty()
        || request.computer_use.is_some()
    {
        let mut tools: Vec<Value> = request
            .tools
            .iter()
            .map(|t| {
                let mut wire = json!({
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                    "strict": t.strict.unwrap_or_else(|| is_strict_conformant(&t.input_schema)),
                });
                if t.defer_loading == Some(true) {
                    wire["defer_loading"] = json!(true);
                }
                wire
            })
            .collect();
        for tool in &request.provider_tools {
            tools.extend(provider_tool(tool, &mut body)?);
        }
        if request.computer_use.is_some() {
            tools.push(json!({ "type": "computer" }));
        }
        body.insert("tools".into(), Value::Array(tools));
        let include: Vec<_> = request
            .provider_tools
            .iter()
            .filter_map(include_of)
            .collect();
        if !include.is_empty() {
            body.insert("include".into(), json!(include));
        }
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

    with_options(Value::Object(body), &request.provider_options)
}

fn parse_responses_usage(usage_val: Option<&Value>) -> TokenUsage {
    let Some(u) = usage_val.and_then(Value::as_object) else {
        return TokenUsage::default();
    };
    // OpenAI output_tokens ALREADY includes reasoning_tokens — never double-count!
    let input_tokens = u
        .get("input_tokens")
        .and_then(super::token_count)
        .unwrap_or(0);
    let output_tokens = u
        .get("output_tokens")
        .and_then(super::token_count)
        .unwrap_or(0);
    let cached_tokens = u
        .get("input_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(super::token_count)
        .unwrap_or(0);
    TokenUsage {
        input_tokens,
        output_tokens,
        cached_tokens,
        web_search_requests: None,
    }
}

fn parse_annotation(annotation: &Value) -> Option<Citation> {
    match annotation.get("type").and_then(Value::as_str)? {
        "url_citation" => url_citation(annotation),
        "file_citation" => file_citation(annotation),
        "container_file_citation" => {
            let span = citation_span(annotation);
            Some(Citation {
                container_id: non_empty(annotation, "container_id"),
                start: span.map(|(start, _)| start),
                end: span.map(|(_, end)| end),
                ..file_citation(annotation)?
            })
        }
        _ => None,
    }
}

/// A file OpenAI names by its id, `None` without one.
fn file_citation(annotation: &Value) -> Option<Citation> {
    Some(Citation {
        file_id: Some(non_empty(annotation, "file_id")?),
        title: non_empty(annotation, "filename"),
        ..Citation::default()
    })
}

/// The id of a call's item: its `call_id`, else its `id`, else a minted one (spec §7).
fn call_id(item: &Value) -> String {
    non_empty(item, "call_id")
        .or_else(|| non_empty(item, "id"))
        .unwrap_or_else(|| format!("openai-call:{}", uuid::Uuid::now_v7()))
}

/// The call of a `computer_call` item: its id and its actions, or `None` when it was cut off.
fn computer_call(item: &Value) -> (String, Option<Map<String, Value>>) {
    let id = call_id(item);
    if item.get("status").and_then(Value::as_str) == Some("incomplete") {
        return (id, None);
    }
    let mut input = Map::new();
    let set = |key| item.get(key).filter(|v: &&Value| !v.is_null());
    // OpenAI sends a finished call without actions at times, and refuses it back without the list.
    input.insert(
        "actions".into(),
        set("actions").cloned().unwrap_or(json!([])),
    );
    put(
        &mut input,
        "pending_safety_checks",
        set("pending_safety_checks"),
    );
    (id, Some(input))
}

/// The name of a computer call, which has none on the wire.
const COMPUTER: &str = "computer";

/// The text of a `message` output item, its `output_text` and `refusal` parts, and whether it held a
/// refusal. A part of another type cannot go back on its own, so it fails the call (spec §7).
fn message_content(
    item: &Value,
    content: &mut Vec<ContentBlock>,
) -> Result<bool, LlmProviderError> {
    let mut refusal = false;
    let phase = non_empty(item, "phase");
    if let Some(parts) = item.get("content").and_then(Value::as_array) {
        for p in parts {
            let (_, kind) = typed_entry(Some(p), "a part of an OpenAI message")?;
            match kind {
                "output_text" => {
                    if let Some(t) = p.get("text").and_then(Value::as_str)
                        && !t.is_empty()
                    {
                        let citations = p
                            .get("annotations")
                            .and_then(Value::as_array)
                            .map(|a| a.iter().filter_map(parse_annotation).collect())
                            .unwrap_or_default();
                        content.push(ContentBlock::Text {
                            text: t.to_string(),
                            citations,
                            phase: phase.clone(),
                            signature: None,
                        });
                    }
                }
                "refusal" => {
                    refusal = true;
                    if let Some(t) = p.get("refusal").and_then(Value::as_str)
                        && !t.is_empty()
                    {
                        content.push(ContentBlock::Text {
                            text: t.to_string(),
                            citations: Vec::new(),
                            phase: phase.clone(),
                            signature: None,
                        });
                    }
                }
                _ => {
                    return Err(LlmProviderError::parse(format!(
                        "an OpenAI message has a part of type {kind}, which the client does not know"
                    )));
                }
            }
        }
    }
    Ok(refusal)
}

/// The text of a `reasoning` item: its `content`, or its `summary` when that has none (spec §7). The
/// parts are joined with a line break.
fn thinking_text(item: &Value) -> String {
    let joined = |field: &str| {
        let parts = item.get(field).and_then(Value::as_array);
        parts
            .into_iter()
            .flatten()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let content = joined("content");
    if content.is_empty() {
        joined("summary")
    } else {
        content
    }
}

/// A `refusal` item's text, when it has one.
fn refusal_item(item: &Value) -> Option<ContentBlock> {
    non_empty(item, "refusal").map(ContentBlock::text)
}

/// The start of a `function_call` item's tool call.
fn function_call_start(item: &Value) -> StreamingChunk {
    StreamingChunk::ToolUseStart {
        id: call_id(item),
        name: non_empty(item, "name").unwrap_or_default(),
        toolset: None,
        namespace: non_empty(item, "namespace"),
    }
}

/// Refuses a response that has not ended, such as a queued or a cancelled one; one without a status
/// has (spec §7).
fn check_ended(response: &Value) -> Result<(), LlmProviderError> {
    match response.get("status").and_then(Value::as_str) {
        None | Some("" | "completed" | "incomplete" | "failed") => Ok(()),
        Some(status) => Err(LlmProviderError::parse(format!(
            "the Responses answer is not final: its status is {status}"
        ))),
    }
}

/// The finish reason of a whole answer, unary or streamed (spec §7): a refusal is filtered, an
/// incomplete answer gives its reason, and a call ends it as a tool use.
fn answer_finish(
    response: &Value,
    incomplete: bool,
    saw_refusal: bool,
    saw_tool_call: bool,
) -> FinishReason {
    if saw_refusal {
        FinishReason::Filtered {
            reason: SafetyCategory::Safety,
        }
    } else if incomplete {
        map_incomplete_reason(
            response
                .get("incomplete_details")
                .and_then(|d| d.get("reason"))
                .and_then(Value::as_str),
        )
    } else if saw_tool_call {
        FinishReason::ToolUse
    } else {
        FinishReason::EndTurn
    }
}

fn parse_responses_body(
    val: &Value,
    fallback_model: &str,
) -> Result<LlmResponse, LlmProviderError> {
    let mut content = Vec::new();
    let mut saw_refusal = false;
    let mut saw_tool_call = false;
    // A function_call cut off (incomplete, or arguments not an object): the stream leaves it open.
    let mut saw_cut_call = false;
    let response_status = val.get("status").and_then(Value::as_str);
    if response_status == Some("failed") {
        return Err(failed_response_error(val, fallback_model));
    }
    if let Some(error) = val.get("error").filter(|e| e.is_object()) {
        return Err(classify_error_object(error, fallback_model));
    }
    check_ended(val)?;
    let is_incomplete = response_status == Some("incomplete");

    for item in val
        .get("output")
        .and_then(Value::as_array)
        .ok_or_else(|| no_answer("Responses", "output"))?
    {
        let (object, kind) = typed_entry(Some(item), "an OpenAI output item")?;
        match kind {
            "message" => saw_refusal |= message_content(item, &mut content)?,
            "reasoning" => {
                let text = thinking_text(item);
                let encrypted = non_empty(item, "encrypted_content");
                if !text.is_empty() || encrypted.is_some() {
                    content.push(ContentBlock::Thinking {
                        provider: encrypted.is_some().then_some(ProviderKind::Openai),
                        text,
                        signature: None,
                        encrypted,
                    });
                }
            }
            "function_call" => {
                // A cut-off call can only be the last one: the stream fails a later start as
                // overlapping_tool_use_start (spec §7).
                if saw_cut_call {
                    return Err(LlmProviderError::parse(
                        "OpenAI function_call item after a cut-off function_call",
                    ));
                }
                let id = call_id(item);
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let args_str = tool_arguments(item.get("arguments"))?;
                let cut_off = item.get("status").and_then(Value::as_str) == Some("incomplete");
                let Some(input) = tool_args_object(args_str).filter(|_| !cut_off) else {
                    saw_cut_call = true;
                    continue;
                };
                saw_tool_call = true;
                content.push(ContentBlock::ToolUse {
                    id,
                    name,
                    input,
                    toolset: None,
                    signature: None,
                    namespace: non_empty(item, "namespace"),
                });
            }
            OPENAI_COMPUTER_CALL => {
                if saw_cut_call {
                    return Err(LlmProviderError::parse(
                        "OpenAI computer_call item after a cut-off call",
                    ));
                }
                let (id, Some(input)) = computer_call(item) else {
                    saw_cut_call = true;
                    continue;
                };
                saw_tool_call = true;
                content.push(ContentBlock::ToolUse {
                    id,
                    name: COMPUTER.into(),
                    input,
                    toolset: Some(OPENAI_COMPUTER_CALL.into()),
                    signature: None,
                    namespace: None,
                });
            }
            "refusal" => {
                saw_refusal = true;
                content.extend(refusal_item(item));
            }
            // Every other item is kept whole, whatever its type is (spec §7).
            _ => content.push(ContentBlock::ProviderTool {
                provider: ProviderKind::Openai,
                data: object.clone(),
            }),
        }
    }

    let finish_reason = answer_finish(val, is_incomplete, saw_refusal, saw_tool_call);
    // As the aggregator does with a call still open: dropped under max_tokens or filtered, refused
    // otherwise, since a completed response with a cut-off call contradicts itself (spec §7).
    if saw_cut_call {
        match finish_reason {
            FinishReason::MaxTokens | FinishReason::Filtered { .. } => {}
            FinishReason::EndTurn
            | FinishReason::ToolUse
            | FinishReason::StopSequence
            | FinishReason::Paused
            | FinishReason::MalformedOutput => {
                return Err(LlmProviderError::parse(
                    "OpenAI function_call cut off in a completed response",
                ));
            }
        }
    }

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

/// The error an OpenAI error object gives outside an error response: a stream's `error` event, or the
/// `error` of a failed response (spec §7).
fn classify_error_object(error: &Value, model: &str) -> LlmProviderError {
    // An empty code or type counts as absent, and the event's own type is no error type.
    let code = error
        .get("code")
        .and_then(Value::as_str)
        .filter(|c| !c.is_empty());
    let ty = error
        .get("type")
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty() && *t != "error");
    let msg = error
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or(NO_ERROR_MESSAGE);
    if is_openai_context_overflow(code, ty, msg) {
        return LlmProviderError::ContextExceeded {
            model: model.to_string(),
        };
    }
    let quota = code.is_some_and(is_openai_quota_code);
    if quota || code == Some("rate_limit_exceeded") || ty == Some("rate_limit_error") {
        return LlmProviderError::RateLimited {
            reason: if quota {
                RateLimitReason::Quota
            } else {
                RateLimitReason::Rate
            },
            retry_after_seconds: None,
        };
    }
    if let Some(status) = openai_transient_status(code, ty) {
        let detail = match code.or(ty) {
            Some(name) if !name.is_empty() => format!("{name}: {msg}"),
            _ => msg.to_string(),
        };
        return LlmProviderError::Transient { status, detail };
    }
    let formatted = match code {
        Some(c) if !c.is_empty() => format!("{c}: {msg}"),
        _ => msg.to_string(),
    };
    LlmProviderError::Status {
        status: 400,
        message: formatted,
    }
}

/// A failed response is the error it names, never an answer (spec §7).
fn failed_response_error(response: &Value, model: &str) -> LlmProviderError {
    match response.get("error") {
        Some(error) if error.is_object() => classify_error_object(error, model),
        _ => LlmProviderError::Transient {
            status: 500,
            detail: "response.failed".into(),
        },
    }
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

/// The two forms of a `reasoning` item's text.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ThinkingForm {
    /// The model's own text, in `content`.
    Content,
    /// A summary of it, in `summary`.
    Summary,
}

/// The line breaks before the next part of a reasoning item's text.
fn push_breaks(chunks: &mut Vec<StreamingChunk>, breaks: usize) {
    chunks.extend((0..breaks).map(|_| StreamingChunk::ThinkingDelta { text: "\n".into() }));
}

#[derive(Default)]
struct ResponsesStreamTranslator {
    model: String,
    open_items: BTreeMap<u64, String>,
    /// The `phase` of each open `message`, by output index.
    phases: BTreeMap<u64, String>,
    /// The joined argument deltas of each open `function_call`, by output index.
    call_args: BTreeMap<u64, String>,
    /// The output indexes of the open items whose text came in deltas.
    streamed: BTreeSet<u64>,
    /// The form of each open `reasoning` item's first delta, by output index: the other is not read.
    thinking_forms: BTreeMap<u64, ThinkingForm>,
    /// How many line breaks between the parts of a reasoning text are held back, by output index: they go
    /// before the next delta of the item, and are dropped when no delta came (spec §7).
    held_breaks: BTreeMap<u64, usize>,
    saw_refusal: bool,
    saw_tool_call: bool,
    /// The open text part, by output and content index, and the open reasoning item.
    blocks: StreamBlocks<(u64, u64)>,
}

/// The index of the output item an event is about.
fn output_index(event: &Value) -> u64 {
    event
        .get("output_index")
        .and_then(Value::as_u64)
        .unwrap_or(0)
}

/// The output and content index of the part an event is about.
fn part_key(event: &Value) -> (u64, u64) {
    let content = event.get("content_index").and_then(Value::as_u64);
    (output_index(event), content.unwrap_or(0))
}

/// Tool arguments parsed as the aggregator parses them: empty or `null` is an empty object, and
/// `None` means they are not a JSON object.
fn tool_args_object(args: &str) -> Option<Map<String, Value>> {
    if args.is_empty() {
        return Some(Map::new());
    }
    match serde_json::from_str(args) {
        Ok(Value::Object(map)) => Some(map),
        Ok(Value::Null) => Some(Map::new()),
        _ => None,
    }
}

impl ResponsesStreamTranslator {
    /// `response.output_item.added`: an output item opens; a function call starts here.
    fn item_added(
        &mut self,
        val: &Value,
        chunks: &mut Vec<StreamingChunk>,
    ) -> Result<(), LlmProviderError> {
        if let Some(item) = val.get("item") {
            let ty = item.get("type").and_then(Value::as_str).unwrap_or("");
            self.open_items.insert(output_index(val), ty.to_string());
            if let Some(phase) = non_empty(item, "phase") {
                self.phases.insert(output_index(val), phase);
            }
            if ty == "function_call" {
                tool_arguments(item.get("arguments"))?;
                self.call_args.insert(output_index(val), String::new());
                chunks.push(function_call_start(item));
            }
        }
        Ok(())
    }

    /// `response.output_item.done`: an output item ends, whole, by its type. What no delta brought is
    /// read from it, also when no `added` came before it (spec §7).
    fn item_done(
        &mut self,
        val: &Value,
        chunks: &mut Vec<StreamingChunk>,
    ) -> Result<(), LlmProviderError> {
        let idx = output_index(val);
        let opened = self.open_items.remove(&idx).filter(|ty| !ty.is_empty());
        let is_streamed = self.streamed.remove(&idx);
        self.phases.remove(&idx);
        self.thinking_forms.remove(&idx);
        let breaks = self.held_breaks.remove(&idx).unwrap_or(0);
        if is_streamed {
            push_breaks(chunks, breaks);
        }
        let item = val.get("item").unwrap_or(&Value::Null);
        json_entry(Some(item), "an OpenAI output item")?;
        let ty = opened
            .as_deref()
            .or_else(|| item.get("type").and_then(Value::as_str))
            .unwrap_or("");
        match ty {
            "function_call" => self.function_call_done(idx, item, chunks)?,
            OPENAI_COMPUTER_CALL => {
                let (id, input) = computer_call(item);
                chunks.push(StreamingChunk::ToolUseStart {
                    id,
                    name: COMPUTER.into(),
                    toolset: Some(OPENAI_COMPUTER_CALL.into()),
                    namespace: None,
                });
                if let Some(input) = input {
                    self.saw_tool_call = true;
                    chunks.push(StreamingChunk::ToolUseDelta {
                        partial_args: canonical_json(input),
                    });
                    chunks.push(StreamingChunk::ToolUseStop);
                }
            }
            "reasoning" => {
                let text = thinking_text(item);
                if !is_streamed && !text.is_empty() {
                    chunks.push(StreamingChunk::ThinkingDelta { text });
                }
                if let Some(encrypted) = non_empty(item, "encrypted_content") {
                    chunks.push(StreamingChunk::ThinkingEncrypted {
                        provider: ProviderKind::Openai,
                        encrypted,
                    });
                }
            }
            "message" | "refusal" => {
                let mut content = Vec::new();
                if ty == "refusal" {
                    self.saw_refusal = true;
                    content.extend(refusal_item(item));
                } else {
                    self.saw_refusal |= message_content(item, &mut content)?;
                }
                if !is_streamed {
                    self.whole_text(idx, content, chunks);
                }
            }
            // Every other item is kept whole, whatever its type is (spec §7).
            _ => {
                let (object, _) = typed_entry(Some(item), "an OpenAI output item")?;
                chunks.push(StreamingChunk::ProviderTool {
                    provider: ProviderKind::Openai,
                    data: object.clone(),
                });
            }
        }
        Ok(())
    }

    /// A `function_call` item ends: with the arguments of the item when no delta brought any. An
    /// incomplete or cut-off call stays open: the aggregator discards it under `max_tokens` or
    /// `filtered` and fails closed otherwise (spec §7).
    fn function_call_done(
        &mut self,
        idx: u64,
        item: &Value,
        chunks: &mut Vec<StreamingChunk>,
    ) -> Result<(), LlmProviderError> {
        let whole = tool_arguments(item.get("arguments"))?;
        let mut args = self.call_args.remove(&idx).unwrap_or_else(|| {
            chunks.push(function_call_start(item));
            String::new()
        });
        if args.is_empty() && !whole.is_empty() {
            whole.clone_into(&mut args);
            chunks.push(StreamingChunk::ToolUseDelta {
                partial_args: args.clone(),
            });
        }
        if item.get("status").and_then(Value::as_str) != Some("incomplete")
            && tool_args_object(&args).is_some()
        {
            self.saw_tool_call = true;
            chunks.push(StreamingChunk::ToolUseStop);
        }
        Ok(())
    }

    /// The text blocks of an item for which no delta came, with their citations.
    fn whole_text(
        &mut self,
        idx: u64,
        content: Vec<ContentBlock>,
        chunks: &mut Vec<StreamingChunk>,
    ) {
        for (part, block) in (0..).zip(content) {
            if let ContentBlock::Text {
                text,
                citations,
                phase,
                ..
            } = block
            {
                self.blocks.push_in_phase(chunks, (idx, part), &text, phase);
                chunks.extend(
                    citations
                        .into_iter()
                        .map(|citation| StreamingChunk::Citation { citation }),
                );
            }
        }
    }

    /// The next part of a reasoning text begins. Unary joins the parts with a line break; so does the
    /// stream (spec §7).
    fn thinking_part(&mut self, val: &Value, index: &str, form: ThinkingForm) {
        let idx = output_index(val);
        if self.thinking_forms.get(&idx).is_none_or(|f| *f == form)
            && val.get(index).and_then(Value::as_u64).unwrap_or(0) > 0
        {
            *self.held_breaks.entry(idx).or_default() += 1;
        }
    }

    /// A piece of a reasoning text.
    fn thinking_delta(
        &mut self,
        val: &Value,
        form: ThinkingForm,
        chunks: &mut Vec<StreamingChunk>,
    ) {
        let idx = output_index(val);
        if let Some(text) = non_empty(val, "delta")
            && *self.thinking_forms.entry(idx).or_insert(form) == form
        {
            self.streamed.insert(idx);
            push_breaks(chunks, self.held_breaks.remove(&idx).unwrap_or(0));
            chunks.push(StreamingChunk::ThinkingDelta { text });
        }
    }

    /// A piece of output text or of a refusal, into the text block of its part.
    fn text_delta(&mut self, val: &Value, chunks: &mut Vec<StreamingChunk>) {
        if let Some(delta) = non_empty(val, "delta") {
            self.streamed.insert(output_index(val));
            let phase = self.phases.get(&output_index(val)).cloned();
            self.blocks
                .push_in_phase(chunks, part_key(val), &delta, phase);
        }
    }

    /// A piece of a function call's arguments.
    fn arguments_delta(
        &mut self,
        val: &Value,
        chunks: &mut Vec<StreamingChunk>,
    ) -> Result<(), LlmProviderError> {
        let delta = tool_arguments(val.get("delta"))?;
        if !delta.is_empty() {
            let args = self.call_args.get_mut(&output_index(val));
            args.ok_or_else(no_open_call)?.push_str(delta);
            chunks.push(StreamingChunk::ToolUseDelta {
                partial_args: delta.to_string(),
            });
        }
        Ok(())
    }

    /// `response.function_call_arguments.done`: the whole arguments, sent when no delta was.
    fn arguments_done(
        &mut self,
        val: &Value,
        chunks: &mut Vec<StreamingChunk>,
    ) -> Result<(), LlmProviderError> {
        let whole = tool_arguments(val.get("arguments"))?;
        if !whole.is_empty() {
            let args = self.call_args.get_mut(&output_index(val));
            let args = args.ok_or_else(no_open_call)?;
            if args.is_empty() {
                args.push_str(whole);
                chunks.push(StreamingChunk::ToolUseDelta {
                    partial_args: whole.to_string(),
                });
            }
        }
        Ok(())
    }

    /// `response.completed`, `response.incomplete` or `response.failed`: the answer ends, with its
    /// finish reason and usage, or fails.
    fn finish(
        &self,
        event_name: &str,
        val: &Value,
        chunks: &mut Vec<StreamingChunk>,
    ) -> Result<(), LlmProviderError> {
        let resp = val.get("response").unwrap_or(val);
        let status = resp.get("status").and_then(Value::as_str).unwrap_or("");
        if status == "failed" || event_name == "response.failed" {
            return Err(failed_response_error(resp, &self.model));
        }
        check_ended(resp)?;
        if let Some(m) = resp.get("model").and_then(Value::as_str)
            && !m.is_empty()
        {
            chunks.push(StreamingChunk::ModelId {
                model: m.to_string(),
            });
        }
        let incomplete = status == "incomplete" || event_name == "response.incomplete";
        let finish_reason = answer_finish(resp, incomplete, self.saw_refusal, self.saw_tool_call);
        let usage = resp
            .get("usage")
            .filter(|u| u.is_object())
            .map(|u| parse_responses_usage(Some(u)));
        chunks.push(StreamingChunk::MessageDelta {
            finish_reason: Some(finish_reason),
            usage,
        });
        Ok(())
    }

    fn translate(&mut self, ev: SseEvent) -> Result<Vec<StreamingChunk>, LlmProviderError> {
        let data = ev.data.trim();
        // OpenRouter ends a stream with `[DONE]`, after the event that ends the answer (spec §7).
        if data.is_empty() || data == "[DONE]" {
            return Ok(Vec::new());
        }
        let val = event_object(data, "Responses")?;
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
            "response.output_item.added" => self.item_added(&val, &mut chunks)?,
            "response.output_item.done" => self.item_done(&val, &mut chunks)?,
            "response.output_text.delta" => self.text_delta(&val, &mut chunks),
            "response.output_text.annotation.added" => {
                if self.blocks.is_open(&part_key(&val))
                    && let Some(citation) = val.get("annotation").and_then(parse_annotation)
                {
                    chunks.push(StreamingChunk::Citation { citation });
                }
            }
            "response.refusal.delta" => {
                self.saw_refusal = true;
                self.text_delta(&val, &mut chunks);
            }
            "response.function_call_arguments.delta" => {
                self.arguments_delta(&val, &mut chunks)?;
            }
            "response.function_call_arguments.done" => {
                self.arguments_done(&val, &mut chunks)?;
            }
            "response.content_part.added"
                if val.pointer("/part/type").and_then(Value::as_str) == Some("reasoning_text") =>
            {
                self.thinking_part(&val, "content_index", ThinkingForm::Content);
            }
            "response.reasoning_text.delta" => {
                self.thinking_delta(&val, ThinkingForm::Content, &mut chunks);
            }
            "response.reasoning_summary_part.added" => {
                self.thinking_part(&val, "summary_index", ThinkingForm::Summary);
            }
            "response.reasoning_summary_text.delta" => {
                self.thinking_delta(&val, ThinkingForm::Summary, &mut chunks);
            }
            "response.completed" | "response.incomplete" | "response.failed" => {
                self.finish(event_name, &val, &mut chunks)?;
            }
            "error" => {
                let error = val.get("error").filter(|e| e.is_object());
                return Err(classify_error_object(error.unwrap_or(&val), &self.model));
            }
            _ => {}
        }
        self.blocks.after(&mut chunks, output_index(&val));
        Ok(chunks)
    }
}
