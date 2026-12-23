use crate::adapters::provider_options::with_options;
use crate::adapters::{
    NO_ERROR_MESSAGE, StreamBlocks, canonical_json, encode_query_value, event_object,
    extract_single_system_text, json_object, merge_counts, no_answer, no_open_call, non_empty, put,
    rate_limit_reason, text_and_media, token_count, tool_arguments, typed_entry, wire_location,
};
use crate::credential::{ProviderAuthMode, ProviderCredential};
use crate::egress::{
    CallSpec, ErrorResponse, HttpEgress, classify_generic_status, sensitive_header_value,
};
use crate::error::LlmProviderError;
use crate::profile::{ProviderKind, ProviderProfile};
use crate::provider::{
    Chat, ChunkStream, ClientOptions, MAX_MODEL_LIST_PAGES, Provider, preflight_check,
    toolsets_by_id,
};
use crate::sse::SseEvent;
use crate::types::{
    ChatCapability, Citation, ComputerEnvironment, ComputerUse, ContentBlock, FinishReason,
    LlmRequest, LlmResponse, Mcp, MediaSource, Message, ModelInfo, ProviderTool, ReasoningEffort,
    ResponseFormat, Role, SafetyCategory, StreamingChunk, TokenUsage, ToolChoice, ToolDefinition,
};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;
use zeroize::Zeroizing;

pub const ANTHROPIC_DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
pub const ANTHROPIC_VERSION: &str = "2026-10-21";
pub const ANTHROPIC_OAUTH_BETA: &str = "oauth-2025-04-20";
/// The beta of Anthropic's MCP connector, sent when a request has MCP servers (spec §7).
pub const ANTHROPIC_MCP_BETA: &str = "mcp-client-2026-11-21";

/// What every call needs: where the provider is, the credential and the egress. The provider and what it
/// gives out share one, so there is one copy of the secret, wiped when the last of them is dropped.
struct Connection {
    profile: ProviderProfile,
    credential: ProviderCredential,
    egress: HttpEgress,
    capabilities: BTreeSet<ChatCapability>,
}

pub struct AnthropicProvider {
    connection: Arc<Connection>,
}

impl AnthropicProvider {
    pub fn new(
        profile: ProviderProfile,
        credential: Option<ProviderCredential>,
        options: ClientOptions,
    ) -> Result<Self, LlmProviderError> {
        if profile.kind() != ProviderKind::Anthropic {
            return Err(LlmProviderError::configuration(
                "AnthropicProvider requires ProviderKind::Anthropic",
            ));
        }
        let cred = credential.ok_or_else(|| {
            LlmProviderError::configuration("anthropic provider requires a credential")
        })?;
        // Validate credential compatibility and header syntax eagerly without caching secret bytes.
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
                    ChatCapability::WebFetch,
                    ChatCapability::CodeExecution,
                    ChatCapability::Mcp,
                    ChatCapability::ToolSearch,
                    ChatCapability::ComputerUse,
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
    ) -> Result<(&'static str, reqwest::header::HeaderValue, bool), LlmProviderError> {
        if let Some(key) = cred.expose_api_key() {
            Ok((
                "x-api-key",
                sensitive_header_value(Zeroizing::new(key.to_string()))?,
                false,
            ))
        } else if let Some(tok) = cred.expose_oauth_bearer() {
            Ok((
                "authorization",
                sensitive_header_value(Zeroizing::new(format!("Bearer {tok}")))?,
                true,
            ))
        } else {
            Err(LlmProviderError::configuration(format!(
                "anthropic provider rejects credential auth mode '{}'",
                cred.auth_mode().as_str()
            )))
        }
    }

    fn endpoint_url(&self) -> String {
        let base = self
            .profile
            .base_url()
            .unwrap_or(ANTHROPIC_DEFAULT_BASE_URL);
        format!("{base}/v1/messages")
    }

    fn models_url(&self, after_id: Option<&str>) -> String {
        let base = self
            .profile
            .base_url()
            .unwrap_or(ANTHROPIC_DEFAULT_BASE_URL);
        match after_id {
            Some(cursor) => format!(
                "{base}/v1/models?limit=1000&after_id={}",
                encode_query_value(cursor)
            ),
            None => format!("{base}/v1/models?limit=1000"),
        }
    }

    fn apply_auth_and_version_headers(
        &self,
        mut req: reqwest::RequestBuilder,
        mcp: bool,
    ) -> Result<reqwest::RequestBuilder, LlmProviderError> {
        let (header_name, header_val, send_oauth_beta) =
            Self::materialize_auth_header(&self.credential)?;
        req = req
            .header("anthropic-version", ANTHROPIC_VERSION)
            .header(header_name, header_val);
        let betas: Vec<&str> = [
            send_oauth_beta.then_some(ANTHROPIC_OAUTH_BETA),
            mcp.then_some(ANTHROPIC_MCP_BETA),
        ]
        .into_iter()
        .flatten()
        .collect();
        if !betas.is_empty() {
            req = req.header("anthropic-beta", betas.join(","));
        }
        Ok(req)
    }

    fn apply_headers(
        &self,
        mut req: reqwest::RequestBuilder,
        stream: bool,
        mcp: bool,
    ) -> Result<reqwest::RequestBuilder, LlmProviderError> {
        req = self
            .apply_auth_and_version_headers(req, mcp)?
            .header("content-type", "application/json");
        if stream {
            req = req.header("accept", "text/event-stream");
        }
        Ok(req)
    }
}

#[async_trait::async_trait]
impl Provider for AnthropicProvider {
    fn name(&self) -> &str {
        self.connection.profile.id()
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Anthropic
    }

    fn auth_mode(&self) -> ProviderAuthMode {
        self.connection.auth_mode()
    }

    fn chat(&self) -> Option<Arc<dyn Chat>> {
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
        1
    }

    async fn dispatch(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
    ) -> Result<LlmResponse, LlmProviderError> {
        preflight_check(
            self,
            ProviderKind::Anthropic,
            self.auth_mode(),
            &request,
            false,
            cancel,
        )?;
        let body = build_anthropic_body(&request, false)?;
        let url = self.endpoint_url();
        let mcp = has_mcp(&request);

        let model = request.model.as_str();
        self.egress
            .unary(
                cancel,
                &CallSpec::dispatch(model).with_mcp_tokens(&request),
                |client| {
                    Ok(self
                        .apply_headers(client.post(&url), false, mcp)?
                        .json(&body))
                },
                |resp| classify_anthropic_error(resp, model),
                |raw_body| {
                    let val = json_object(raw_body, "Anthropic")?;
                    parse_anthropic_body(&val, model)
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
            ProviderKind::Anthropic,
            self.auth_mode(),
            &request,
            true,
            cancel,
        )?;
        let body = build_anthropic_body(&request, true)?;
        let url = self.endpoint_url();
        let mcp = has_mcp(&request);

        let head = self
            .egress
            .stream(
                cancel,
                &CallSpec::dispatch_stream(&request.model).with_mcp_tokens(&request),
                |client| {
                    Ok(self
                        .apply_headers(client.post(&url), true, mcp)?
                        .json(&body))
                },
                |resp| classify_anthropic_error(resp, &request.model),
            )
            .await?;

        let initial = vec![StreamingChunk::ModelId {
            model: request.model.clone(),
        }];
        let mut translator = AnthropicStreamTranslator {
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

        let mut models = Vec::new();
        let mut seen_cursors: HashSet<String> = HashSet::new();
        let mut after_id: Option<String> = None;
        let call = CallSpec::list_models();

        for page in 1..=MAX_MODEL_LIST_PAGES {
            let url = self.models_url(after_id.as_deref());
            let val: Value = self
                .egress
                .unary(
                    cancel,
                    &call,
                    |client| self.apply_auth_and_version_headers(client.get(&url), false),
                    |resp| classify_anthropic_error(resp, ""),
                    |raw_body| {
                        serde_json::from_slice(raw_body).map_err(|e| {
                            LlmProviderError::parse(format!("invalid Anthropic models JSON: {e}"))
                        })
                    },
                    |_| None,
                )
                .await?;
            let items = val.get("data").and_then(Value::as_array).ok_or_else(|| {
                LlmProviderError::parse("Anthropic models response missing 'data' array")
            })?;

            for item in items {
                let obj = item.as_object().ok_or_else(|| {
                    LlmProviderError::parse("Anthropic models entry must be an object")
                })?;
                let id = obj
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        LlmProviderError::parse("Anthropic models entry missing non-empty 'id'")
                    })?;
                let display_name = obj
                    .get("display_name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);
                models.push(ModelInfo {
                    id: id.to_string(),
                    display_name,
                    context_window: obj.get("max_input_tokens").and_then(token_count),
                    max_output: obj.get("max_tokens").and_then(token_count),
                    input_modalities: published_input(item),
                    output_modalities: None,
                    reasoning_efforts: published_efforts(item),
                    tool_use: None,
                    structured_outputs: supported(item, "structured_outputs"),
                    web_search: supported(item, "server_tools/web_search"),
                    code_execution: supported(item, "server_tools/code_execution"),
                });
            }

            let has_more = val
                .get("has_more")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if !has_more {
                return Ok(models);
            }

            let next_cursor = val
                .get("last_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    LlmProviderError::parse(
                        "Anthropic models response set has_more=true without non-empty last_id",
                    )
                })?
                .to_string();

            if !seen_cursors.insert(next_cursor.clone()) {
                return Err(LlmProviderError::parse(
                    "Anthropic models list repeated last_id cursor",
                ));
            }
            if page >= MAX_MODEL_LIST_PAGES {
                return Err(LlmProviderError::parse(format!(
                    "Anthropic models list exceeded maximum of {MAX_MODEL_LIST_PAGES} pages"
                )));
            }
            after_id = Some(next_cursor);
        }

        Err(LlmProviderError::parse(format!(
            "Anthropic models list exceeded maximum of {MAX_MODEL_LIST_PAGES} pages"
        )))
    }
}

/// An image or a document as one block; `None` for any other block.
fn media_block(block: &ContentBlock) -> Option<Value> {
    Some(match block {
        ContentBlock::Image { source } => {
            json!({ "type": "image", "source": media_source(source) })
        }
        ContentBlock::Document { source, filename } => {
            let mut document = json!({ "type": "document", "source": media_source(source) });
            if let Some(name) = filename {
                document["title"] = json!(name);
            }
            document
        }
        ContentBlock::Text { .. }
        | ContentBlock::ToolUse { .. }
        | ContentBlock::ToolResult { .. }
        | ContentBlock::Thinking { .. }
        | ContentBlock::RedactedThinking { .. }
        | ContentBlock::ProviderTool { .. } => return None,
    })
}

fn media_source(source: &MediaSource) -> Value {
    match source {
        MediaSource::Base64 { media_type, data } => {
            json!({ "type": "base64", "media_type": media_type, "data": data })
        }
        MediaSource::Url { url } => json!({ "type": "url", "url": url }),
    }
}

/// An answer with a provider tool can be the last message: Anthropic goes on with it (spec §7).
fn continues_paused_answer(message: &Message) -> bool {
    message.role == Role::Assistant
        && message.content.iter().any(|block| {
            matches!(
                block,
                ContentBlock::ProviderTool { provider: ProviderKind::Anthropic, data }
                    if is_message_block(data)
            )
        })
}

/// The citations Anthropic gave, which it wants back with their text.
fn wire_citations(citations: &[Citation]) -> Vec<Value> {
    citations
        .iter()
        .filter_map(|c| {
            let encrypted = c.encrypted.as_ref()?;
            let mut wire = Map::new();
            wire.insert("type".into(), json!("web_search_result_location"));
            wire.insert("url".into(), json!(c.url));
            wire.insert("title".into(), json!(c.title));
            wire.insert(
                "cited_text".into(),
                json!(c.cited_text.as_deref().unwrap_or("")),
            );
            wire.insert("encrypted_index".into(), json!(encrypted));
            Some(Value::Object(wire))
        })
        .collect()
}

/// The `container` of an answer is no block of its message, so it is not sent back as one (spec §7). It
/// has no `type`, which every block has.
fn is_message_block(data: &Map<String, Value>) -> bool {
    data.contains_key("type")
}

/// Whether the request has MCP servers, which take a beta header.
fn has_mcp(request: &LlmRequest) -> bool {
    request
        .provider_tools
        .iter()
        .any(|tool| matches!(tool, ProviderTool::Mcp(_)))
}

/// The entries of `tools` for one provider tool; a container and MCP servers go to the top of `body`.
fn provider_tool(
    tool: &ProviderTool,
    body: &mut Map<String, Value>,
) -> Result<Vec<Value>, LlmProviderError> {
    let mut wire = Map::new();
    match tool {
        ProviderTool::WebSearch(search) => {
            wire.insert("type".into(), json!("web_search_20250305"));
            wire.insert("name".into(), json!("web_search"));
            put(&mut wire, "max_uses", search.max_uses.as_ref());
            put(
                &mut wire,
                "allowed_domains",
                search.allowed_domains.as_ref(),
            );
            put(
                &mut wire,
                "blocked_domains",
                search.blocked_domains.as_ref(),
            );
            let location = search.user_location.as_ref().map(wire_location);
            put(&mut wire, "user_location", location.as_ref());
        }
        ProviderTool::WebFetch(fetch) => {
            wire.insert("type".into(), json!("web_fetch_20250910"));
            wire.insert("name".into(), json!("web_fetch"));
            put(&mut wire, "max_uses", fetch.max_uses.as_ref());
            put(&mut wire, "allowed_domains", fetch.allowed_domains.as_ref());
            put(&mut wire, "blocked_domains", fetch.blocked_domains.as_ref());
            put(
                &mut wire,
                "max_content_tokens",
                fetch.max_content_tokens.as_ref(),
            );
        }
        ProviderTool::CodeExecution(code) => {
            wire.insert("type".into(), json!("code_execution_20250825"));
            wire.insert("name".into(), json!("code_execution"));
            put(body, "container", code.container.as_ref());
        }
        // Refused pre-flight (spec §2.5 step 5): Anthropic has no such tool.
        ProviderTool::FileSearch(_) => {
            return Err(LlmProviderError::CapabilityUnsupported {
                capability: ChatCapability::FileSearch,
            });
        }
        ProviderTool::Mcp(mcp) => return mcp_toolsets(mcp, body),
        // The BM25 variant takes a query in words, as OpenAI's search does (spec §7).
        ProviderTool::ToolSearch(_) => {
            wire.insert("type".into(), json!("tool_search_tool_bm25_20251119"));
            wire.insert("name".into(), json!("tool_search_tool_bm25"));
        }
    }
    Ok(vec![Value::Object(wire)])
}

/// One `mcp_toolset` per server, and the servers in the top-level `mcp_servers`.
fn mcp_toolsets(mcp: &Mcp, body: &mut Map<String, Value>) -> Result<Vec<Value>, LlmProviderError> {
    let mut servers = Vec::with_capacity(mcp.servers.len());
    let mut toolsets = Vec::with_capacity(mcp.servers.len());
    for server in &mcp.servers {
        let mut wire = Map::new();
        wire.insert("type".into(), json!("url"));
        wire.insert("url".into(), json!(server.url));
        wire.insert("name".into(), json!(server.name));
        if let Some(credential) = &server.authorization {
            wire.insert(
                "authorization_token".into(),
                json!(super::mcp_token(credential)?),
            );
        }
        servers.push(Value::Object(wire));
        let mut toolset = Map::new();
        toolset.insert("type".into(), json!("mcp_toolset"));
        toolset.insert("mcp_server_name".into(), json!(server.name));
        let mut default_config = Map::new();
        if server.allowed_tools.is_some() {
            default_config.insert("enabled".into(), json!(false));
        }
        // The tools of `configs` take the default's `defer_loading` (spec §7).
        if server.defer_loading == Some(true) {
            default_config.insert("defer_loading".into(), json!(true));
        }
        if !default_config.is_empty() {
            toolset.insert("default_config".into(), Value::Object(default_config));
        }
        if let Some(allowed) = &server.allowed_tools {
            let configs: Map<String, Value> = allowed
                .iter()
                .map(|name| (name.clone(), json!({ "enabled": true })))
                .collect();
            toolset.insert("configs".into(), Value::Object(configs));
        }
        toolsets.push(Value::Object(toolset));
    }
    body.insert("mcp_servers".into(), Value::Array(servers));
    Ok(toolsets)
}

/// Whether the toolset of a call is one of Anthropic's, and not another provider's mark.
fn is_toolset(name: &str) -> bool {
    matches!(name, "computer" | "browser")
}

/// The Anthropic wire form of one user tool.
fn wire_tool(t: &ToolDefinition) -> Value {
    let mut wire = Map::new();
    wire.insert("name".into(), json!(t.name));
    wire.insert("description".into(), json!(t.description));
    wire.insert("input_schema".into(), t.input_schema.clone());
    put(&mut wire, "strict", t.strict.as_ref());
    if t.defer_loading == Some(true) {
        wire.insert("defer_loading".into(), json!(true));
    }
    Value::Object(wire)
}

fn computer_use_tool(computer_use: &ComputerUse) -> Result<Value, LlmProviderError> {
    let kind = match computer_use.environment {
        ComputerEnvironment::Browser => "browser_toolset_20260801",
        ComputerEnvironment::Desktop => "computer_toolset_20260801",
        // Refused pre-flight (spec §2.5 step 11).
        ComputerEnvironment::Mobile => {
            return Err(LlmProviderError::configuration(
                "Anthropic's computer use has a desktop and a browser, no mobile",
            ));
        }
    };
    let mut wire = json!({ "type": kind });
    for action in &computer_use.excluded_actions {
        wire["configs"][action] = json!({ "enabled": false });
    }
    Ok(wire)
}

/// The id of a call as Anthropic takes it: it refuses every character but these (spec §7).
fn wire_id(id: &str) -> String {
    id.chars()
        .map(|c| match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '_' | '-' => c,
            _ => '_',
        })
        .collect()
}

/// The Anthropic form of one content block, `None` for a block that only another provider reads.
fn wire_block(
    role: Role,
    block: &ContentBlock,
    toolsets: &HashMap<&str, &str>,
) -> Result<Option<Value>, LlmProviderError> {
    Ok(match block {
        ContentBlock::Text {
            text, signature, ..
        } if text.is_empty() && signature.is_some() => None,
        ContentBlock::Text {
            text, citations, ..
        } => {
            let mut wire = json!({ "type": "text", "text": text });
            let citations = wire_citations(citations);
            // Anthropic refuses citations in a user message (spec §7).
            if role == Role::Assistant && !citations.is_empty() {
                wire["citations"] = Value::Array(citations);
            }
            Some(wire)
        }
        ContentBlock::ProviderTool { provider, data } => {
            let own = *provider == ProviderKind::Anthropic && is_message_block(data);
            own.then(|| Value::Object(data.clone()))
        }
        ContentBlock::Image { .. } | ContentBlock::Document { .. } => media_block(block),
        ContentBlock::ToolUse {
            id,
            name,
            input,
            toolset,
            ..
        } => {
            let mut wire = json!({
                "type": "tool_use",
                "id": wire_id(id),
                "name": name,
                "input": input,
            });
            if let Some(toolset) = toolset.as_deref().filter(|t| is_toolset(t)) {
                wire["toolset_name"] = json!(toolset);
            }
            Some(wire)
        }
        ContentBlock::ToolResult {
            tool_use_id,
            output,
            is_error,
            media,
            data,
        } => {
            let own = data.iter().cloned().map(Value::Object);
            let mut wire = json!({
                "type": "tool_result",
                "tool_use_id": wire_id(tool_use_id),
                "content": text_and_media(
                    output.clone(),
                    "text",
                    media.iter().filter_map(media_block).chain(own),
                ),
                "is_error": is_error,
            });
            if let Some(toolset) = toolsets.get(tool_use_id.as_str()).filter(|t| is_toolset(t)) {
                wire["toolset_name"] = json!(toolset);
            }
            Some(wire)
        }
        // Anthropic signs all its thinking and refuses a block without a signature.
        ContentBlock::Thinking {
            text,
            signature: Some(signature),
            provider: Some(ProviderKind::Anthropic),
            ..
        } if !signature.is_empty() => Some(json!({
            "type": "thinking",
            "thinking": text,
            "signature": signature,
        })),
        ContentBlock::Thinking { .. } => None,
        ContentBlock::RedactedThinking { data } => Some(json!({
            "type": "redacted_thinking",
            "data": data,
        })),
    })
}

fn build_anthropic_body(request: &LlmRequest, stream: bool) -> Result<Value, LlmProviderError> {
    let system_text = extract_single_system_text(&request.messages)?;
    let non_system: Vec<_> = request
        .messages
        .iter()
        .filter(|m| m.role != Role::System)
        .collect();
    if !non_system
        .last()
        .is_some_and(|m| m.role == Role::User || continues_paused_answer(m))
    {
        return Err(LlmProviderError::internal(
            "Anthropic conversation must end on a user turn or a paused answer",
        ));
    }

    let toolsets = toolsets_by_id(&request.messages);
    let mut messages = Vec::with_capacity(non_system.len());
    for msg in non_system {
        let role = match msg.role {
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::System => unreachable!(),
        };
        let mut blocks = Vec::new();
        for block in &msg.content {
            blocks.extend(wire_block(msg.role, block, &toolsets)?);
        }
        messages.push(json!({ "role": role, "content": blocks }));
    }

    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    body.insert("max_tokens".into(), json!(request.max_tokens));
    body.insert("messages".into(), Value::Array(messages));
    if let Some(sys) = system_text {
        body.insert("system".into(), json!(sys));
    }
    if stream {
        body.insert("stream".into(), json!(true));
    }
    if request.prompt_caching {
        body.insert("cache_control".into(), json!({ "type": "ephemeral" }));
    }
    if !request.tools.is_empty()
        || !request.provider_tools.is_empty()
        || request.computer_use.is_some()
    {
        let mut tools: Vec<Value> = request.tools.iter().map(wire_tool).collect();
        for tool in &request.provider_tools {
            tools.extend(provider_tool(tool, &mut body)?);
        }
        if let Some(computer_use) = &request.computer_use {
            tools.push(computer_use_tool(computer_use)?);
        }
        body.insert("tools".into(), Value::Array(tools));
    }
    if let Some(ref tc) = request.tool_choice {
        let wire_tc = match tc {
            ToolChoice::Auto => json!({ "type": "auto" }),
            ToolChoice::None => json!({ "type": "none" }),
            ToolChoice::Required => json!({ "type": "any" }),
            ToolChoice::Tool { name } => json!({ "type": "tool", "name": name }),
        };
        body.insert("tool_choice".into(), wire_tc);
    }
    let mut output_config = Map::new();
    match &request.response_format {
        ResponseFormat::Auto => {}
        ResponseFormat::JsonSchema { schema, .. } => {
            output_config.insert(
                "format".into(),
                json!({ "type": "json_schema", "schema": schema }),
            );
        }
    }
    if let Some(effort) = request.reasoning {
        // Budget-free controls: `budget_tokens` is deprecated on Claude 4.6 and rejected from 4.7.
        let (thinking, level) = match effort {
            ReasoningEffort::None => ("disabled", None),
            ReasoningEffort::Minimal | ReasoningEffort::Low => ("adaptive", Some("low")),
            ReasoningEffort::Medium => ("adaptive", Some("medium")),
            ReasoningEffort::High => ("adaptive", Some("high")),
            ReasoningEffort::Xhigh => ("adaptive", Some("xhigh")),
            ReasoningEffort::Max => ("adaptive", Some("max")),
        };
        body.insert("thinking".into(), json!({ "type": thinking }));
        if let Some(level) = level {
            output_config.insert("effort".into(), json!(level));
        }
    }
    if !output_config.is_empty() {
        body.insert("output_config".into(), Value::Object(output_config));
    }

    with_options(Value::Object(body), &request.provider_options)
}

fn parse_anthropic_usage(usage_val: Option<&Value>) -> TokenUsage {
    let Some(u) = usage_val.and_then(Value::as_object) else {
        return TokenUsage::default();
    };
    let base_in = u
        .get("input_tokens")
        .and_then(super::token_count)
        .unwrap_or(0);
    let cache_create = u
        .get("cache_creation_input_tokens")
        .and_then(super::token_count)
        .unwrap_or(0);
    let cache_read = u
        .get("cache_read_input_tokens")
        .and_then(super::token_count)
        .unwrap_or(0);
    let output_tokens = u
        .get("output_tokens")
        .and_then(super::token_count)
        .unwrap_or(0);
    TokenUsage {
        input_tokens: super::token_sum(&[base_in, cache_create, cache_read]),
        output_tokens,
        cached_tokens: cache_read,
        web_search_requests: u
            .get("server_tool_use")
            .and_then(|s| s.get("web_search_requests"))
            .and_then(super::token_count),
    }
}

/// A search result that backs a text, as a [`Citation`]; other kinds of location have no URL.
fn parse_citation(citation: &Value) -> Option<Citation> {
    if citation.get("type").and_then(Value::as_str) != Some("web_search_result_location") {
        return None;
    }
    Some(Citation {
        url: Some(non_empty(citation, "url")?),
        title: non_empty(citation, "title"),
        cited_text: non_empty(citation, "cited_text"),
        encrypted: non_empty(citation, "encrypted_index"),
        ..Citation::default()
    })
}

/// The `container` of an answer or of a stream's last event, as the data of a block.
fn container_data(obj: Option<&Value>) -> Option<Map<String, Value>> {
    let container = obj?.get("container").filter(|c| c.is_object())?;
    Some(Map::from_iter([("container".into(), container.clone())]))
}

fn map_anthropic_stop_reason(stop_reason: &str, stop_details: Option<&Value>) -> FinishReason {
    match stop_reason {
        "end_turn" => FinishReason::EndTurn,
        "max_tokens" | "model_context_window_exceeded" => FinishReason::MaxTokens,
        "stop_sequence" => FinishReason::StopSequence,
        "tool_use" => FinishReason::ToolUse,
        "pause_turn" => FinishReason::Paused,
        "schema_enforcement_failed" => FinishReason::MalformedOutput,
        "refusal" => {
            let category = match stop_details
                .and_then(|d| d.get("category"))
                .and_then(Value::as_str)
            {
                Some("cyber") => SafetyCategory::Cyber,
                Some("bio") => SafetyCategory::Bio,
                Some("frontier_llm") => SafetyCategory::FrontierLlm,
                Some("general_harms") => SafetyCategory::GeneralHarms,
                Some(other) => SafetyCategory::Other {
                    reason: other.to_string(),
                },
                None => SafetyCategory::Safety,
            };
            FinishReason::Filtered { reason: category }
        }
        other => FinishReason::Filtered {
            reason: SafetyCategory::Other {
                reason: other.to_string(),
            },
        },
    }
}

/// The `input` of a `tool_use` block: an object, or nothing for an empty one.
fn tool_use_input(block: &Value) -> Result<Map<String, Value>, LlmProviderError> {
    match block.get("input") {
        None | Some(Value::Null) => Ok(Map::new()),
        Some(Value::Object(input)) => Ok(input.clone()),
        Some(_) => Err(LlmProviderError::parse(
            "Anthropic tool_use.input must be a JSON object",
        )),
    }
}

fn parse_anthropic_body(
    val: &Value,
    fallback_model: &str,
) -> Result<LlmResponse, LlmProviderError> {
    if val.get("error").is_some_and(Value::is_object) {
        return Err(stream_error(val, fallback_model));
    }
    let blocks = val
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| no_answer("Anthropic", "content"))?;
    let mut content = Vec::new();
    for b in blocks {
        let (block, kind) = typed_entry(Some(b), "an Anthropic block")?;
        match kind {
            "text" => {
                if let Some(t) = b.get("text").and_then(Value::as_str)
                    && !t.is_empty()
                {
                    let citations = b
                        .get("citations")
                        .and_then(Value::as_array)
                        .map(|c| c.iter().filter_map(parse_citation).collect())
                        .unwrap_or_default();
                    content.push(ContentBlock::Text {
                        text: t.to_string(),
                        citations,
                        phase: None,
                        signature: None,
                    });
                }
            }
            "thinking" => {
                let text = b
                    .get("thinking")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let signature = b
                    .get("signature")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);
                if !text.is_empty() || signature.is_some() {
                    content.push(ContentBlock::Thinking {
                        provider: signature.is_some().then_some(ProviderKind::Anthropic),
                        text,
                        signature,
                        encrypted: None,
                    });
                }
            }
            "redacted_thinking" => {
                if let Some(data) = b.get("data").and_then(Value::as_str) {
                    content.push(ContentBlock::RedactedThinking {
                        data: data.to_string(),
                    });
                }
            }
            "tool_use" => {
                let id = b
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let name = b
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let input = tool_use_input(b)?;
                content.push(ContentBlock::ToolUse {
                    id,
                    name,
                    input,
                    toolset: non_empty(b, "toolset_name"),
                    signature: None,
                    namespace: None,
                });
            }
            // Every other block is kept whole, whatever its type is (spec §7).
            _ => content.push(ContentBlock::ProviderTool {
                provider: ProviderKind::Anthropic,
                data: block.clone(),
            }),
        }
    }

    let stop_reason =
        non_empty(val, "stop_reason").ok_or_else(|| no_answer("Anthropic", "stop_reason"))?;
    let mut finish_reason = map_anthropic_stop_reason(&stop_reason, val.get("stop_details"));
    let is_called = content
        .iter()
        .any(|block| matches!(block, ContentBlock::ToolUse { .. }));
    if is_called && finish_reason == FinishReason::EndTurn {
        finish_reason = FinishReason::ToolUse;
    }
    // A call cut off by the token limit: a stream never closes its block (spec §7).
    let is_call = |block: &Value| {
        block.get("type").and_then(Value::as_str) == Some("tool_use")
            || block.get("input").is_some()
    };
    if finish_reason == FinishReason::MaxTokens && blocks.last().is_some_and(is_call) {
        content.pop();
    }
    if let Some(data) = container_data(Some(val)) {
        content.push(ContentBlock::ProviderTool {
            provider: ProviderKind::Anthropic,
            data,
        });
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
        usage: parse_anthropic_usage(val.get("usage")),
        model_id,
        upstream_route: None,
    })
}

/// An open `tool_use` block, or one that is kept whole: as it started, and the joined pieces of its input.
struct OpenBlock {
    block: Map<String, Value>,
    input: String,
}

impl OpenBlock {
    fn kind(&self) -> &str {
        self.block
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
    }

    fn is_tool_use(&self) -> bool {
        self.kind() == "tool_use"
    }

    /// Puts a delta into a block that is kept whole. One it has no place for fails the call: the block would
    /// not be what `dispatch` gives (spec §7).
    fn add(&mut self, delta: &Value) -> Result<(), LlmProviderError> {
        match (self.kind(), non_empty(delta, "type").as_deref()) {
            (_, Some("input_json_delta")) => {
                self.input
                    .push_str(tool_arguments(delta.get("partial_json"))?);
            }
            ("compaction", Some("compaction_delta")) => {
                for name in ["content", "encrypted_content"] {
                    put(&mut self.block, name, delta.get(name));
                }
            }
            (kind, delta) => {
                return Err(LlmProviderError::parse(format!(
                    "a delta of type {} for an Anthropic block of type {kind}, which has no place for it",
                    delta.unwrap_or("(none)"),
                )));
            }
        }
        Ok(())
    }

    /// The chunks that end the block.
    fn close(mut self, chunks: &mut Vec<StreamingChunk>) -> Result<(), LlmProviderError> {
        if self.is_tool_use() {
            // Without a piece the input is the one the block started with.
            if self.input.is_empty()
                && let Some(Value::Object(input)) = self.block.remove("input")
                && !input.is_empty()
            {
                chunks.push(StreamingChunk::ToolUseDelta {
                    partial_args: canonical_json(input),
                });
            }
            chunks.push(StreamingChunk::ToolUseStop);
            return Ok(());
        }
        if !self.input.is_empty() {
            let input: Map<String, Value> = serde_json::from_str(&self.input).map_err(|_| {
                LlmProviderError::parse("the input of an Anthropic block must be a JSON object")
            })?;
            self.block.insert("input".into(), Value::Object(input));
        }
        chunks.push(StreamingChunk::ProviderTool {
            provider: ProviderKind::Anthropic,
            data: self.block,
        });
        Ok(())
    }
}

#[derive(Default)]
struct AnthropicStreamTranslator {
    model: String,
    /// The `usage` object so far: counts of `message_delta` replace those of `message_start`.
    usage: Map<String, Value>,
    /// The open calls and the open blocks that are kept whole, by the index of their block.
    open: BTreeMap<u64, OpenBlock>,
    blocks: StreamBlocks<u64>,
    /// The citations not sent yet, by the index of their text block: they arrive before the text they follow.
    citations: Vec<(u64, Citation)>,
}

impl AnthropicStreamTranslator {
    /// `content_block_start`: a block opens, with what it already has.
    fn block_start(
        &mut self,
        val: &Value,
        chunks: &mut Vec<StreamingChunk>,
    ) -> Result<(), LlmProviderError> {
        let idx = val.get("index").and_then(Value::as_u64).unwrap_or(0);
        let (block, kind) = typed_entry(val.get("content_block"), "an Anthropic block")?;
        if let Some(cb) = val.get("content_block") {
            self.send_citations(chunks);
            match kind {
                "text" => {
                    let citations = cb.get("citations").and_then(Value::as_array);
                    let citations = citations.into_iter().flatten().filter_map(parse_citation);
                    self.citations.extend(citations.map(|c| (idx, c)));
                    if let Some(text) = non_empty(cb, "text") {
                        self.blocks.push(chunks, idx, &text);
                    }
                }
                "thinking" => {
                    if let Some(text) = non_empty(cb, "thinking") {
                        chunks.push(StreamingChunk::ThinkingDelta { text });
                    }
                    if let Some(signature) = non_empty(cb, "signature") {
                        chunks.push(StreamingChunk::ThinkingSignature {
                            provider: ProviderKind::Anthropic,
                            signature,
                        });
                    }
                }
                "tool_use" => {
                    tool_use_input(cb)?;
                    self.open_block(idx, block);
                    let id = cb
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let name = cb
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    chunks.push(StreamingChunk::ToolUseStart {
                        id,
                        name,
                        toolset: non_empty(cb, "toolset_name"),
                        namespace: None,
                    });
                }
                "redacted_thinking" => {
                    if let Some(d) = cb.get("data").and_then(Value::as_str) {
                        chunks.push(StreamingChunk::RedactedThinking {
                            data: d.to_string(),
                        });
                    }
                }
                // Every other block is kept whole, whatever its type is (spec §7).
                _ => self.open_block(idx, block),
            }
        }
        Ok(())
    }

    /// Sends the citations of the text that is still open, before a block that starts or ends closes it.
    fn send_citations(&mut self, chunks: &mut Vec<StreamingChunk>) {
        let (open, held): (Vec<_>, Vec<_>) = std::mem::take(&mut self.citations)
            .into_iter()
            .partition(|(idx, _)| self.blocks.is_open(idx));
        self.citations = held;
        chunks.extend(
            open.into_iter()
                .map(|(_, citation)| StreamingChunk::Citation { citation }),
        );
    }

    fn open_block(&mut self, idx: u64, block: &Map<String, Value>) {
        let open = OpenBlock {
            block: block.clone(),
            input: String::new(),
        };
        self.open.insert(idx, open);
    }

    /// `content_block_delta`: a piece of the open block, by its delta type.
    fn block_delta(
        &mut self,
        val: &Value,
        chunks: &mut Vec<StreamingChunk>,
    ) -> Result<(), LlmProviderError> {
        let idx = val.get("index").and_then(Value::as_u64).unwrap_or(0);
        if let Some(open) = self.open.get_mut(&idx).filter(|open| !open.is_tool_use()) {
            return open.add(val.get("delta").unwrap_or(&Value::Null));
        }
        if let Some(delta) = val.get("delta") {
            match delta.get("type").and_then(Value::as_str) {
                Some("text_delta") => {
                    if let Some(t) = delta.get("text").and_then(Value::as_str)
                        && !t.is_empty()
                    {
                        self.blocks.push(chunks, idx, t);
                    }
                }
                Some("citations_delta") => {
                    let citation = delta.get("citation").and_then(parse_citation);
                    self.citations.extend(citation.map(|c| (idx, c)));
                }
                Some("thinking_delta") => {
                    if let Some(t) = delta.get("thinking").and_then(Value::as_str)
                        && !t.is_empty()
                    {
                        chunks.push(StreamingChunk::ThinkingDelta {
                            text: t.to_string(),
                        });
                    }
                }
                Some("signature_delta") => {
                    if let Some(s) = delta.get("signature").and_then(Value::as_str)
                        && !s.is_empty()
                    {
                        chunks.push(StreamingChunk::ThinkingSignature {
                            provider: ProviderKind::Anthropic,
                            signature: s.to_string(),
                        });
                    }
                }
                Some("input_json_delta") => {
                    let p = tool_arguments(delta.get("partial_json"))?;
                    if !p.is_empty() {
                        let call = self.open.get_mut(&idx).ok_or_else(no_open_call)?;
                        call.input.push_str(p);
                        chunks.push(StreamingChunk::ToolUseDelta {
                            partial_args: p.to_string(),
                        });
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn translate(&mut self, ev: SseEvent) -> Result<Vec<StreamingChunk>, LlmProviderError> {
        let data = ev.data.trim();
        if data.is_empty() {
            return Ok(Vec::new());
        }
        let val = event_object(data, "Anthropic")?;
        let ty = val
            .get("type")
            .and_then(Value::as_str)
            .or(ev.event.as_deref())
            .unwrap_or("");

        let mut chunks = Vec::new();
        match ty {
            "message_start" => {
                if let Some(msg) = val.get("message") {
                    if let Some(m) = msg.get("model").and_then(Value::as_str)
                        && !m.is_empty()
                    {
                        chunks.push(StreamingChunk::ModelId {
                            model: m.to_string(),
                        });
                    }
                    if let Some(usage) = msg.get("usage").and_then(Value::as_object) {
                        merge_counts(&mut self.usage, usage);
                    }
                }
            }
            "content_block_start" => self.block_start(&val, &mut chunks)?,
            "content_block_delta" => self.block_delta(&val, &mut chunks)?,
            "content_block_stop" => {
                let idx = val.get("index").and_then(Value::as_u64).unwrap_or(0);
                self.send_citations(&mut chunks);
                self.citations.retain(|(of, _)| *of != idx);
                if let Some(open) = self.open.remove(&idx) {
                    open.close(&mut chunks)?;
                }
            }
            "message_delta" => {
                let delta = val.get("delta");
                if let Some(data) = container_data(delta) {
                    chunks.push(StreamingChunk::ProviderTool {
                        provider: ProviderKind::Anthropic,
                        data,
                    });
                }
                let stop_reason = delta.and_then(|d| non_empty(d, "stop_reason"));
                let stop_details = delta.and_then(|d| d.get("stop_details"));
                let finish_reason =
                    stop_reason.map(|sr| map_anthropic_stop_reason(&sr, stop_details));
                let stated = val.get("usage").and_then(Value::as_object);
                if let Some(usage) = stated {
                    merge_counts(&mut self.usage, usage);
                }
                // Without a new count those of `message_start` stand (spec §7).
                let usage = (stated.is_some() || !self.usage.is_empty())
                    .then(|| parse_anthropic_usage(Some(&Value::Object(self.usage.clone()))));
                chunks.push(StreamingChunk::MessageDelta {
                    finish_reason,
                    usage,
                });
            }
            "error" => return Err(stream_error(&val, &self.model)),
            _ => {}
        }
        let block = val.get("index").and_then(Value::as_u64).unwrap_or(0);
        self.blocks.after(&mut chunks, block);
        Ok(chunks)
    }
}

/// The error of an `error` event, or of a unary `2xx` body with an `error` object (spec §7).
fn stream_error(val: &Value, model: &str) -> LlmProviderError {
    let err_obj = val.get("error").and_then(Value::as_object);
    let err_ty = err_obj
        .and_then(|o| o.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let msg = err_obj
        .and_then(|o| o.get("message"))
        .and_then(Value::as_str)
        .unwrap_or(NO_ERROR_MESSAGE);
    match err_ty {
        "overloaded_error" => LlmProviderError::Transient {
            status: 529,
            detail: format!("{err_ty}: {msg}"),
        },
        "api_error" => LlmProviderError::Transient {
            status: 500,
            detail: format!("{err_ty}: {msg}"),
        },
        "timeout_error" => LlmProviderError::Transient {
            status: 504,
            detail: format!("{err_ty}: {msg}"),
        },
        "rate_limit_error" => LlmProviderError::RateLimited {
            reason: rate_limit_reason(ProviderKind::Anthropic, val.to_string().as_bytes()),
            retry_after_seconds: None,
        },
        "invalid_request_error" if is_anthropic_context_overflow(msg) => {
            LlmProviderError::ContextExceeded {
                model: model.to_string(),
            }
        }
        _ => {
            let formatted = if err_ty.is_empty() {
                msg.to_string()
            } else {
                format!("{err_ty}: {msg}")
            };
            LlmProviderError::Status {
                status: 400,
                message: formatted,
            }
        }
    }
}

fn is_anthropic_context_overflow(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.starts_with("prompt is too long")
        || lower.starts_with("input is too long")
        || lower.starts_with("input length and `max_tokens` exceed context limit")
}

fn classify_anthropic_error(resp: &ErrorResponse<'_>, model: &str) -> LlmProviderError {
    let raw = String::from_utf8_lossy(resp.body);
    if let Ok(val) = serde_json::from_str::<Value>(&raw)
        && let Some(err) = val.get("error").and_then(Value::as_object)
    {
        let ty = err.get("type").and_then(Value::as_str).unwrap_or("");
        let msg = err.get("message").and_then(Value::as_str).unwrap_or(&raw);
        if resp.status == 400 && ty == "invalid_request_error" && is_anthropic_context_overflow(msg)
        {
            return LlmProviderError::ContextExceeded {
                model: model.to_string(),
            };
        }
        let formatted = if ty.is_empty() {
            msg.to_string()
        } else {
            format!("{ty}: {msg}")
        };
        return classify_generic_status(resp, formatted);
    }
    classify_generic_status(resp, raw.into_owned())
}

/// `capabilities.{path}.supported` of a listed model, when it is a boolean.
fn supported(model: &Value, path: &str) -> Option<bool> {
    model
        .pointer(&format!("/capabilities/{path}/supported"))?
        .as_bool()
}

/// The input kinds Anthropic publishes (spec §7.1): text, which every model takes, and two flags.
fn published_input(model: &Value) -> Option<Vec<String>> {
    let (image, document) = (
        supported(model, "image_input")?,
        supported(model, "pdf_input")?,
    );
    let kinds = [("text", true), ("image", image), ("document", document)];
    Some(
        kinds
            .iter()
            .filter(|(_, taken)| *taken)
            .map(|(kind, _)| (*kind).to_string())
            .collect(),
    )
}

/// The levels `LlmRequest.reasoning` can set (spec §7.1). A level goes out with adaptive thinking.
fn published_efforts(model: &Value) -> Option<Vec<ReasoningEffort>> {
    model.pointer("/capabilities/effort")?.as_object()?;
    model.pointer("/capabilities/thinking/types")?.as_object()?;
    let accepted = |path: &str| supported(model, path) == Some(true);
    let mut efforts = Vec::new();
    if accepted("thinking/types/disabled") {
        efforts.push(ReasoningEffort::None);
    }
    if accepted("thinking/types/adaptive") {
        let levels = [
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
            ReasoningEffort::Xhigh,
            ReasoningEffort::Max,
        ];
        efforts.extend(
            levels
                .into_iter()
                .filter(|level| accepted(&format!("effort/{}", level.as_str()))),
        );
    }
    Some(efforts)
}
