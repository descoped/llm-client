use crate::adapters::provider_options::with_options;
use crate::adapters::{
    StreamBlocks, StreamUsage, UsageForm, canonical_json, embeddings, encode_path_segment,
    encode_query_value, event_object, images, json_entry, json_object, no_answer, non_empty, put,
    speech, split_opening_system, token_count, token_sum, transcription, upstream_error,
};
use crate::aggregator::push_to_last_text;
use crate::credential::{ProviderAuthMode, ProviderCredential};
use crate::egress::{
    CallSpec, ErrorResponse, HttpEgress, Translator, classify_generic_status,
    sensitive_header_value,
};
use crate::error::LlmProviderError;
use crate::profile::{ProviderKind, ProviderProfile};
use crate::provider::{
    Chat, ChunkStream, ClientOptions, Embedder, ImageGenerator, MAX_MODEL_LIST_PAGES, Provider,
    SpeechGenerator, SpeechStream, Transcriber, preflight_check,
};
use crate::sse::SseEvent;
use crate::types::{
    ChatCapability, Citation, ComputerEnvironment, ContentBlock, EmbeddingRequest,
    EmbeddingResponse, FinishReason, ImageRequest, ImageResponse, ImageUsage, LlmRequest,
    LlmResponse, Mcp, MediaSource, ModelInfo, ProviderTool, ReasoningEffort, ResponseFormat, Role,
    SafetyCategory, SpeechRequest, SpeechResponse, SpeechUsage, StreamingChunk, TimeRange,
    TokenUsage, ToolChoice, TranscriptionRequest, TranscriptionResponse, TranscriptionUsage,
};
use serde_json::{Map, Value, json};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;
use zeroize::Zeroizing;

pub(crate) const GEMINI_DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com";
pub(crate) const VERTEX_GLOBAL_DEFAULT_BASE_URL: &str = "https://aiplatform.googleapis.com";

/// What every call needs: where the provider is, the credential and the egress. The provider and what it
/// gives out share one, so there is one copy of the secret, wiped when the last of them is dropped.
struct Connection {
    profile: ProviderProfile,
    credential: ProviderCredential,
    egress: HttpEgress,
    capabilities: BTreeSet<ChatCapability>,
}

pub struct GeminiProvider {
    connection: Arc<Connection>,
}

impl GeminiProvider {
    pub fn new(
        profile: ProviderProfile,
        credential: Option<ProviderCredential>,
        options: ClientOptions,
    ) -> Result<Self, LlmProviderError> {
        if profile.kind() != ProviderKind::Gemini {
            return Err(LlmProviderError::configuration(
                "GeminiProvider requires ProviderKind::Gemini",
            ));
        }
        let cred = credential.ok_or_else(|| {
            LlmProviderError::configuration("gemini provider requires a credential")
        })?;
        // Validate credential compatibility and header syntax eagerly without caching secret bytes.
        Connection::materialize_auth_header(&cred)?;
        let capabilities = options
            .chat_capabilities_override
            .clone()
            .unwrap_or_else(|| {
                let mut advertised = BTreeSet::from([
                    ChatCapability::Streaming,
                    ChatCapability::ToolUse,
                    ChatCapability::StructuredOutputs,
                    ChatCapability::PromptCaching,
                    ChatCapability::WebSearch,
                    ChatCapability::WebFetch,
                    ChatCapability::CodeExecution,
                    ChatCapability::ComputerUse,
                    ChatCapability::FileSearch,
                    ChatCapability::MultipleOpeningSystemMessages,
                ]);
                // Vertex AI has no MCP servers in `generateContent` (spec §2.5).
                if cred.expose_gcp_adc().is_none() {
                    advertised.insert(ChatCapability::Mcp);
                }
                advertised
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
    ) -> Result<(&'static str, reqwest::header::HeaderValue), LlmProviderError> {
        if let Some(key) = cred.expose_api_key() {
            Ok((
                "x-goog-api-key",
                sensitive_header_value(Zeroizing::new(key.to_string()))?,
            ))
        } else if let Some(tok) = cred.expose_oauth_bearer() {
            Ok((
                "authorization",
                sensitive_header_value(Zeroizing::new(format!("Bearer {tok}")))?,
            ))
        } else if let Some((_, _, Some(tok))) = cred.expose_gcp_adc() {
            Ok((
                "authorization",
                sensitive_header_value(Zeroizing::new(format!("Bearer {tok}")))?,
            ))
        } else {
            Err(LlmProviderError::configuration(
                "gcp_adc credential requires an access_token",
            ))
        }
    }

    fn endpoint_url(&self, model: &str, stream: bool) -> String {
        let action = if stream {
            "streamGenerateContent?alt=sse"
        } else {
            "generateContent"
        };
        let encoded_model = encode_path_segment(model);
        if let Some((project, location, _)) = self.credential.expose_gcp_adc() {
            let default_vertex = if location == "global" {
                VERTEX_GLOBAL_DEFAULT_BASE_URL.to_string()
            } else {
                format!("https://{location}-aiplatform.googleapis.com")
            };
            let base = self.profile.base_url().unwrap_or(&default_vertex);
            format!(
                "{base}/v1/projects/{project}/locations/{location}/publishers/google/models/{encoded_model}:{action}"
            )
        } else {
            let base = self.profile.base_url().unwrap_or(GEMINI_DEFAULT_BASE_URL);
            format!("{base}/v1beta/models/{encoded_model}:{action}")
        }
    }

    fn embeddings_url(&self, model: &str) -> String {
        let base = self.profile.base_url().unwrap_or(GEMINI_DEFAULT_BASE_URL);
        let encoded_model = encode_path_segment(model);
        format!("{base}/v1beta/models/{encoded_model}:batchEmbedContents")
    }

    fn models_url(&self, page_token: Option<&str>) -> String {
        let base = self.profile.base_url().unwrap_or(GEMINI_DEFAULT_BASE_URL);
        match page_token {
            Some(tok) => format!(
                "{base}/v1beta/models?pageSize=1000&pageToken={}",
                encode_query_value(tok)
            ),
            None => format!("{base}/v1beta/models?pageSize=1000"),
        }
    }

    fn apply_auth_header(
        &self,
        req: reqwest::RequestBuilder,
    ) -> Result<reqwest::RequestBuilder, LlmProviderError> {
        let (header_name, header_val) = Self::materialize_auth_header(&self.credential)?;
        Ok(req.header(header_name, header_val))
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
impl Provider for GeminiProvider {
    fn name(&self) -> &str {
        self.connection.profile.id()
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Gemini
    }

    fn auth_mode(&self) -> ProviderAuthMode {
        self.connection.auth_mode()
    }

    fn chat(&self) -> Option<Arc<dyn Chat>> {
        Some(self.connection.clone())
    }

    /// Without embeddings when the credential is `gcp_adc` (spec §7.2).
    fn embedder(&self) -> Option<Arc<dyn Embedder>> {
        match self.connection.credential.expose_gcp_adc() {
            Some(_) => None,
            None => Some(self.connection.clone()),
        }
    }

    /// Without image generation when the credential is `gcp_adc` (spec §7.4).
    fn image_generator(&self) -> Option<Arc<dyn ImageGenerator>> {
        match self.connection.credential.expose_gcp_adc() {
            Some(_) => None,
            None => Some(self.connection.clone()),
        }
    }

    /// Without text to speech when the credential is `gcp_adc` (spec §7.5).
    fn speech_generator(&self) -> Option<Arc<dyn SpeechGenerator>> {
        match self.connection.credential.expose_gcp_adc() {
            Some(_) => None,
            None => Some(self.connection.clone()),
        }
    }

    /// Without speech to text when the credential is `gcp_adc` (spec §7.3).
    fn transcriber(&self) -> Option<Arc<dyn Transcriber>> {
        match self.connection.credential.expose_gcp_adc() {
            Some(_) => None,
            None => Some(self.connection.clone()),
        }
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
            ProviderKind::Gemini,
            self.auth_mode(),
            &request,
            false,
            cancel,
        )?;
        let body = build_gemini_body(&request)?;
        let url = self.endpoint_url(&request.model, false);

        let model = request.model.as_str();
        self.egress
            .unary(
                cancel,
                &CallSpec::dispatch(model, read_counts).with_mcp_tokens(&request),
                |client| Ok(self.apply_headers(client.post(&url), false)?.json(&body)),
                |resp| classify_gemini_error(resp, model),
                |raw_body| {
                    let val = answer_object(raw_body, "Gemini", model)?;
                    parse_gemini_body(&val, model)
                },
                |response| response.usage.as_ref().map(TokenUsage::counts),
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
            ProviderKind::Gemini,
            self.auth_mode(),
            &request,
            true,
            cancel,
        )?;
        let body = build_gemini_body(&request)?;
        let url = self.endpoint_url(&request.model, true);

        let head = self
            .egress
            .stream(
                cancel,
                &CallSpec::dispatch_stream(&request.model).with_mcp_tokens(&request),
                |client| Ok(self.apply_headers(client.post(&url), true)?.json(&body)),
                |resp| classify_gemini_error(resp, &request.model),
            )
            .await?;

        let initial = vec![StreamingChunk::ModelId {
            model: request.model.clone(),
        }];
        let translator = GeminiStreamTranslator {
            model: request.model,
            grounding: Grounding::default(),
            blocks: StreamBlocks::default(),
            usage: StreamUsage::default(),
            signatures: 0,
            text_signed: false,
        };
        Ok(self
            .egress
            .spawn_sse_stream(head, initial, cancel.clone(), translator))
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
        if self.credential.expose_gcp_adc().is_some() {
            return Err(LlmProviderError::configuration(
                "list_models is not supported for Gemini Vertex (gcp_adc)",
            ));
        }

        let mut models = Vec::new();
        let mut seen_tokens: HashSet<String> = HashSet::new();
        let mut page_token: Option<String> = None;
        let call = CallSpec::list_models();

        for page in 1..=MAX_MODEL_LIST_PAGES {
            let url = self.models_url(page_token.as_deref());
            let val: Value = self
                .egress
                .unary(
                    cancel,
                    &call,
                    |client| self.apply_auth_header(client.get(&url)),
                    |resp| classify_gemini_error(resp, ""),
                    |raw_body| {
                        let page: Value = serde_json::from_slice(raw_body).map_err(|e| {
                            LlmProviderError::parse(format!("invalid Gemini models JSON: {e}"))
                        })?;
                        upstream_error(ProviderKind::Gemini, page.get("error"), |resp| {
                            classify_gemini_error(resp, "")
                        })?;
                        Ok(page)
                    },
                    |_| None,
                )
                .await?;
            let items = val.get("models").and_then(Value::as_array).ok_or_else(|| {
                LlmProviderError::parse("Gemini models response missing 'models' array")
            })?;

            for item in items {
                let obj = item.as_object().ok_or_else(|| {
                    LlmProviderError::parse("Gemini models entry must be an object")
                })?;
                let raw_name = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        LlmProviderError::parse("Gemini models entry missing non-empty 'name'")
                    })?;
                let id = raw_name.strip_prefix("models/").unwrap_or(raw_name);
                if id.is_empty() {
                    return Err(LlmProviderError::parse(
                        "Gemini models entry 'name' resolves to empty id",
                    ));
                }
                let display_name = obj
                    .get("displayName")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);
                models.push(ModelInfo {
                    id: id.to_string(),
                    display_name,
                    context_window: obj.get("inputTokenLimit").and_then(token_count),
                    max_output: obj.get("outputTokenLimit").and_then(token_count),
                    ..ModelInfo::default()
                });
            }

            let next = val
                .get("nextPageToken")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            match next {
                None => return Ok(models),
                Some(tok) => {
                    if !seen_tokens.insert(tok.clone()) {
                        return Err(LlmProviderError::parse(
                            "Gemini models list repeated nextPageToken",
                        ));
                    }
                    if page >= MAX_MODEL_LIST_PAGES {
                        return Err(LlmProviderError::parse(format!(
                            "Gemini models list exceeded maximum of {MAX_MODEL_LIST_PAGES} pages"
                        )));
                    }
                    page_token = Some(tok);
                }
            }
        }

        Err(LlmProviderError::parse(format!(
            "Gemini models list exceeded maximum of {MAX_MODEL_LIST_PAGES} pages"
        )))
    }
}

#[async_trait::async_trait]
impl ImageGenerator for Connection {
    async fn generate_image(
        &self,
        request: ImageRequest,
        cancel: &CancellationToken,
    ) -> Result<ImageResponse, LlmProviderError> {
        images::preflight(ProviderKind::Gemini, &request, cancel)?;
        let body = images::gemini_body(&request)?;
        let url = self.endpoint_url(&request.model, false);
        self.egress
            .unary(
                cancel,
                &CallSpec::generate_image(&request.model, read_token_counts),
                |client| Ok(self.apply_headers(client.post(&url), false)?.json(&body)),
                |resp| classify_gemini_error(resp, &request.model),
                |raw_body| images::parse_gemini(raw_body, &request),
                |response| response.usage.and_then(ImageUsage::tokens),
            )
            .await
    }
}

#[async_trait::async_trait]
impl SpeechGenerator for Connection {
    async fn generate_speech(
        &self,
        request: SpeechRequest,
        cancel: &CancellationToken,
    ) -> Result<SpeechResponse, LlmProviderError> {
        speech::preflight(ProviderKind::Gemini, &request, cancel)?;
        let body = speech::gemini_body(&request)?;
        let url = self.endpoint_url(&request.model, false);
        self.egress
            .unary(
                cancel,
                &CallSpec::generate_speech(&request.model, read_token_counts),
                |client| Ok(self.apply_headers(client.post(&url), false)?.json(&body)),
                |resp| classify_gemini_error(resp, &request.model),
                |raw_body| speech::parse_gemini(raw_body, &request),
                |response| response.usage.and_then(SpeechUsage::tokens),
            )
            .await
    }

    async fn generate_speech_stream(
        &self,
        request: SpeechRequest,
        cancel: &CancellationToken,
    ) -> Result<SpeechStream, LlmProviderError> {
        speech::preflight_stream(ProviderKind::Gemini, &request, cancel)?;
        let body = speech::gemini_body(&request)?;
        let url = self.endpoint_url(&request.model, true);
        let head = self
            .egress
            .stream(
                cancel,
                &CallSpec::generate_speech_stream(&request.model),
                |client| Ok(self.apply_headers(client.post(&url), true)?.json(&body)),
                |resp| classify_gemini_error(resp, &request.model),
            )
            .await?;
        Ok(self.egress.spawn_stream(
            head,
            Vec::new(),
            cancel.clone(),
            speech::GeminiSpeechDecoder::new(request.model),
        ))
    }
}

#[async_trait::async_trait]
impl Transcriber for Connection {
    async fn transcribe(
        &self,
        request: TranscriptionRequest,
        cancel: &CancellationToken,
    ) -> Result<TranscriptionResponse, LlmProviderError> {
        let audio = transcription::preflight(ProviderKind::Gemini, &request, cancel)?;
        let body = transcription::gemini_body(&request, &audio)?;
        let url = self.endpoint_url(&request.model, false);
        self.egress
            .unary(
                cancel,
                &CallSpec::transcribe(&request.model, read_token_counts),
                |client| Ok(self.apply_headers(client.post(&url), false)?.json(&body)),
                |resp| classify_gemini_error(resp, &request.model),
                |raw_body| transcription::parse_gemini(raw_body, &request),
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
        embeddings::preflight(ProviderKind::Gemini, &request, cancel)?;
        let body = embeddings::gemini_body(&request)?;
        let url = self.embeddings_url(&request.model);
        self.egress
            .unary(
                cancel,
                &CallSpec::embed(&request.model, |answer| {
                    embeddings::gemini_usage(answer).map(Into::into)
                }),
                |client| Ok(self.apply_headers(client.post(&url), false)?.json(&body)),
                |resp| embeddings::gemini_error(resp, &request.model),
                |raw_body| embeddings::parse_gemini(raw_body, &request),
                |response| response.usage.map(Into::into),
            )
            .await
    }
}

/// A minted id is `gemini:<name>:<uuid>`. The name may itself contain colons and a UUID never does, so the UUID is the
/// text after the last colon.
fn is_minted_gemini_id(id: &str) -> bool {
    id.strip_prefix("gemini:")
        .and_then(|rest| rest.rsplit_once(':'))
        .is_some_and(|(name, uuid)| !name.is_empty() && is_uuid_text(uuid))
}

/// The text form of RFC 9562 section 4, the only one of 36 characters that `parse_str` takes.
fn is_uuid_text(text: &str) -> bool {
    text.len() == 36 && uuid::Uuid::parse_str(text).is_ok()
}

fn outbound_call_id(id: &str) -> Option<&str> {
    if id.is_empty() || is_minted_gemini_id(id) {
        None
    } else {
        Some(id)
    }
}

/// An image or a document as one part; `None` for any other block.
fn block_media(block: &ContentBlock) -> Option<Value> {
    match block {
        ContentBlock::Image { source } => Some(media_part(source, None)),
        ContentBlock::Document { source, .. } => Some(media_part(source, Some("application/pdf"))),
        ContentBlock::Text { .. }
        | ContentBlock::ToolUse { .. }
        | ContentBlock::ToolResult { .. }
        | ContentBlock::Thinking { .. }
        | ContentBlock::RedactedThinking { .. }
        | ContentBlock::ProviderTool { .. } => None,
    }
}

/// A source as one part. `url_type` is the media type sent with a URL, when the block tells it.
fn media_part(source: &MediaSource, url_type: Option<&str>) -> Value {
    match source {
        MediaSource::Base64 { media_type, data } => {
            json!({ "inlineData": { "mimeType": media_type, "data": data } })
        }
        MediaSource::Url { url } => {
            let mut file = json!({ "fileUri": url });
            if let Some(media_type) = url_type {
                file["mimeType"] = json!(media_type);
            }
            json!({ "fileData": file })
        }
    }
}

/// The `thoughtSignature` that Google documents for a call Gemini did not make (spec §7). Gemini
/// refuses a conversation whose first call of an answer has none.
const FOREIGN_CALL_SIGNATURE: &str = "skip_thought_signature_validator";

fn put_signature(part: &mut Value, signature: Option<&str>) {
    if let Some(signature) = signature.filter(|s| !s.is_empty()) {
        part["thoughtSignature"] = json!(signature);
    }
}

/// The Gemini part of one content block, `None` for a block that only another provider reads.
fn wire_part(
    block: &ContentBlock,
    id_to_name: &HashMap<&str, &str>,
) -> Result<Option<Value>, LlmProviderError> {
    Ok(match block {
        ContentBlock::Text {
            text, signature, ..
        } => {
            let mut p = json!({ "text": text });
            put_signature(&mut p, signature.as_deref());
            Some(p)
        }
        ContentBlock::Image { .. } | ContentBlock::Document { .. } => block_media(block),
        ContentBlock::Thinking {
            text,
            signature,
            provider: None | Some(ProviderKind::Gemini),
            ..
        } => {
            let mut p = json!({ "thought": true, "text": text });
            put_signature(&mut p, signature.as_deref());
            Some(p)
        }
        ContentBlock::ToolUse {
            id,
            name,
            input,
            signature,
            ..
        } => {
            let mut fc = Map::new();
            if let Some(real_id) = outbound_call_id(id) {
                fc.insert("id".into(), json!(real_id));
            }
            fc.insert("name".into(), json!(name));
            fc.insert("args".into(), Value::Object(input.clone()));
            let mut p = json!({ "functionCall": fc });
            put_signature(&mut p, signature.as_deref());
            Some(p)
        }
        ContentBlock::ToolResult {
            tool_use_id,
            output,
            is_error,
            media,
            data,
        } => {
            let name = id_to_name
                .get(tool_use_id.as_str())
                .copied()
                .ok_or_else(|| {
                    LlmProviderError::configuration(format!(
                        "unknown tool_use_id '{tool_use_id}' in tool_result"
                    ))
                })?;
            let mut fr = Map::new();
            if let Some(real_id) = outbound_call_id(tool_use_id) {
                fr.insert("id".into(), json!(real_id));
            }
            fr.insert("name".into(), json!(name));
            let mut response = data.clone().unwrap_or_default();
            response.insert("name".into(), json!(name));
            let key = if *is_error { "error" } else { "content" };
            response.insert(key.into(), json!(output));
            fr.insert("response".into(), Value::Object(response));
            if !media.is_empty() {
                let files: Vec<Value> = media.iter().filter_map(block_media).collect();
                fr.insert("parts".into(), Value::Array(files));
            }
            Some(json!({ "functionResponse": Value::Object(fr) }))
        }
        ContentBlock::Thinking { .. } | ContentBlock::RedactedThinking { .. } => None,
        ContentBlock::ProviderTool { provider, data } => {
            // The metadata of an answer is not a part, and Gemini refuses an MCP call back
            // (spec §7), so neither is sent.
            (*provider == ProviderKind::Gemini && !is_metadata(data) && !is_untyped_tool_part(data))
                .then(|| Value::Object(data.clone()))
        }
    })
}

fn build_gemini_body(request: &LlmRequest) -> Result<Value, LlmProviderError> {
    let (opening, conversation) = split_opening_system(&request.messages)?;

    let id_to_name: HashMap<&str, &str> = request
        .messages
        .iter()
        .flat_map(|msg| &msg.content)
        .filter_map(|block| {
            let ContentBlock::ToolUse { id, name, .. } = block else {
                return None;
            };
            Some((id.as_str(), name.as_str()))
        })
        .collect();

    let mut contents: Vec<Value> = Vec::new();
    for msg in conversation {
        let role = match msg.role {
            // Refused pre-flight (spec §2.5 step 5): `contents` has no role for a later one.
            Role::System => {
                return Err(LlmProviderError::CapabilityUnsupported {
                    capability: ChatCapability::LaterSystemMessage,
                });
            }
            Role::User => "user",
            Role::Assistant => "model",
        };
        let mut parts: Vec<Value> = Vec::new();
        let mut called = false;
        for block in &msg.content {
            let mut part = wire_part(block, &id_to_name)?;
            if let ContentBlock::ToolUse { signature, .. } = block
                && let Some(call) = &mut part
                && !std::mem::replace(&mut called, true)
                && signature.as_deref().is_none_or(str::is_empty)
            {
                put_signature(call, Some(FOREIGN_CALL_SIGNATURE));
            }
            parts.extend(part);
        }
        contents.push(json!({ "role": role, "parts": parts }));
    }

    let mut gen_cfg = Map::new();
    gen_cfg.insert("maxOutputTokens".into(), json!(request.max_tokens));
    put(
        &mut gen_cfg,
        "temperature",
        request.sampling.temperature.as_ref(),
    );
    put(&mut gen_cfg, "topP", request.sampling.top_p.as_ref());
    put(&mut gen_cfg, "topK", request.sampling.top_k.as_ref());
    if let Some(effort) = request.reasoning {
        let tc = match effort {
            // Refused pre-flight (spec §2.5 step 7): Gemini has no level that turns thinking off.
            ReasoningEffort::None => {
                return Err(LlmProviderError::configuration(
                    "reasoning none is not supported by Gemini: thinkingLevel cannot turn thinking off",
                ));
            }
            ReasoningEffort::Minimal => {
                json!({ "includeThoughts": true, "thinkingLevel": "MINIMAL" })
            }
            ReasoningEffort::Low => json!({ "includeThoughts": true, "thinkingLevel": "LOW" }),
            ReasoningEffort::Medium => {
                json!({ "includeThoughts": true, "thinkingLevel": "MEDIUM" })
            }
            ReasoningEffort::High => json!({ "includeThoughts": true, "thinkingLevel": "HIGH" }),
            ReasoningEffort::Xhigh => json!({ "includeThoughts": true, "thinkingLevel": "XHIGH" }),
            ReasoningEffort::Max => json!({ "includeThoughts": true, "thinkingLevel": "MAX" }),
        };
        gen_cfg.insert("thinkingConfig".into(), tc);
    }
    match &request.response_format {
        ResponseFormat::Auto => {}
        ResponseFormat::JsonSchema { schema, .. } => {
            gen_cfg.insert("responseMimeType".into(), json!("application/json"));
            gen_cfg.insert("responseJsonSchema".into(), schema.clone());
        }
    }

    let mut body = Map::new();
    body.insert("contents".into(), Value::Array(contents));
    body.insert("generationConfig".into(), Value::Object(gen_cfg));
    if !opening.is_empty() {
        let parts: Vec<Value> = opening.iter().map(|text| json!({ "text": text })).collect();
        body.insert("systemInstruction".into(), json!({ "parts": parts }));
    }
    let mut tools = Vec::new();
    if !request.tools.is_empty() {
        let decls: Vec<Value> = request
            .tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "parametersJsonSchema": t.input_schema,
                })
            })
            .collect();
        tools.push(json!({ "functionDeclarations": decls }));
    }
    for tool in &request.provider_tools {
        tools.push(provider_tool(tool)?);
    }
    if let Some(computer_use) = &request.computer_use {
        let environment = match computer_use.environment {
            ComputerEnvironment::Browser => "ENVIRONMENT_BROWSER",
            ComputerEnvironment::Mobile => "ENVIRONMENT_MOBILE",
            ComputerEnvironment::Desktop => "ENVIRONMENT_DESKTOP",
        };
        let mut wire = json!({ "environment": environment });
        if !computer_use.excluded_actions.is_empty() {
            wire["excludedPredefinedFunctions"] = json!(computer_use.excluded_actions);
        }
        tools.push(json!({ "computerUse": wire }));
    }
    if !tools.is_empty() {
        body.insert("tools".into(), Value::Array(tools));
    }
    let mut tool_config = Map::new();
    if let Some(ref tc) = request.tool_choice {
        let cfg = match tc {
            ToolChoice::Auto => json!({ "mode": "AUTO" }),
            ToolChoice::None => json!({ "mode": "NONE" }),
            ToolChoice::Required => json!({ "mode": "ANY" }),
            ToolChoice::Tool { name } => json!({ "mode": "ANY", "allowedFunctionNames": [name] }),
        };
        tool_config.insert("functionCallingConfig".into(), cfg);
    }
    let has_mcp = request
        .provider_tools
        .iter()
        .any(|tool| matches!(tool, ProviderTool::Mcp(_)));
    if (!request.tools.is_empty() || request.computer_use.is_some())
        && !request.provider_tools.is_empty()
        || has_mcp
    {
        // Without it Gemini answers 400 to its own tools beside those the caller runs, and
        // answers an MCP server's calls with text alone, without a record of them.
        tool_config.insert("includeServerSideToolInvocations".into(), json!(true));
    }
    if !tool_config.is_empty() {
        body.insert("toolConfig".into(), Value::Object(tool_config));
    }

    with_options(Value::Object(body), &request.provider_options)
}

/// The `tools` entry of one provider tool.
fn provider_tool(tool: &ProviderTool) -> Result<Value, LlmProviderError> {
    Ok(match tool {
        ProviderTool::WebSearch(search) => match &search.time_range {
            Some(TimeRange { start, end }) => json!({
                "googleSearch": { "timeRangeFilter": { "startTime": start, "endTime": end } }
            }),
            None => json!({ "googleSearch": {} }),
        },
        ProviderTool::WebFetch(_) => json!({ "urlContext": {} }),
        ProviderTool::CodeExecution(_) => json!({ "codeExecution": {} }),
        ProviderTool::FileSearch(search) => {
            let mut wire = Map::new();
            wire.insert("fileSearchStoreNames".into(), json!(search.stores));
            put(&mut wire, "topK", search.max_results.as_ref());
            put(&mut wire, "metadataFilter", search.filter.as_ref());
            json!({ "fileSearch": wire })
        }
        ProviderTool::Mcp(mcp) => mcp_servers(mcp)?,
        // Refused pre-flight (spec §2.5 step 5): generateContent has no tool search.
        ProviderTool::ToolSearch(_) => {
            return Err(LlmProviderError::CapabilityUnsupported {
                capability: tool.capability(),
            });
        }
    })
}

/// One `tools` entry with every MCP server, the token as a bearer header (spec §7).
fn mcp_servers(mcp: &Mcp) -> Result<Value, LlmProviderError> {
    let servers = mcp
        .servers
        .iter()
        .map(|server| {
            let mut transport = Map::new();
            transport.insert("url".into(), json!(server.url));
            if let Some(credential) = &server.authorization {
                let bearer = format!("Bearer {}", super::mcp_token(credential)?);
                transport.insert("headers".into(), json!({ "Authorization": bearer }));
            }
            Ok(json!({ "name": server.name, "streamableHttpTransport": transport }))
        })
        .collect::<Result<Vec<_>, LlmProviderError>>()?;
    Ok(json!({ "mcpServers": servers }))
}

/// The JSON object of a unary `2xx` body about `what`, or the error its `error` object is.
pub(super) fn answer_object(
    raw: &[u8],
    what: &str,
    model: &str,
) -> Result<Value, LlmProviderError> {
    let answer = json_object(raw, what)?;
    upstream_error(ProviderKind::Gemini, answer.get("error"), |resp| {
        classify_gemini_error(resp, model)
    })?;
    Ok(answer)
}

/// The first candidate of an answer or of a stream's event, and whether it says that it is finished;
/// or the error that says why there is none. `what` names the answer.
pub(super) fn read_candidate<'a>(
    answer: &'a Value,
    what: &str,
) -> Result<(&'a Value, bool), LlmProviderError> {
    let candidate = answer.pointer("/candidates/0");
    let reason = match candidate {
        Some(candidate) => {
            non_empty(candidate, "finishReason").map(|reason| map_gemini_finish_reason(&reason))
        }
        None => block_reason(answer),
    };
    match &reason {
        Some(FinishReason::Filtered { reason }) => {
            return Err(LlmProviderError::Filtered {
                reason: reason.clone(),
            });
        }
        Some(FinishReason::MaxTokens) => {
            return Err(LlmProviderError::parse(format!(
                "the {what} is cut off at the model's output limit"
            )));
        }
        Some(FinishReason::MalformedOutput) => {
            return Err(LlmProviderError::parse(format!(
                "Gemini says that the {what} is malformed"
            )));
        }
        Some(
            FinishReason::EndTurn
            | FinishReason::ToolUse
            | FinishReason::StopSequence
            | FinishReason::Paused,
        )
        | None => {}
    }
    let candidate = candidate.ok_or_else(|| no_answer(what, "candidate"))?;
    Ok((candidate, reason.is_some()))
}

/// The first candidate of a complete answer; one without a `finishReason` is not finished (spec §7).
pub(super) fn finished_candidate<'a>(
    answer: &'a Value,
    what: &str,
) -> Result<&'a Value, LlmProviderError> {
    match read_candidate(answer, what)? {
        (candidate, true) => Ok(candidate),
        (_, false) => Err(no_answer(what, "finishReason")),
    }
}

/// The input and output tokens of an answer, each `None` when the answer counts none.
pub(super) fn gemini_token_counts(answer: &Value) -> (Option<u64>, Option<u64>) {
    answer
        .get("usageMetadata")
        .and_then(Value::as_object)
        .map_or((None, None), metadata_token_counts)
}

fn metadata_token_counts(metadata: &Map<String, Value>) -> (Option<u64>, Option<u64>) {
    let sum =
        |names: [&str; 2]| token_sum(&names.map(|name| metadata.get(name).and_then(token_count)));
    (
        sum(["promptTokenCount", "toolUsePromptTokenCount"]),
        sum(["candidatesTokenCount", "thoughtsTokenCount"]),
    )
}

fn map_gemini_finish_reason(raw: &str) -> FinishReason {
    match raw {
        "STOP" => FinishReason::EndTurn,
        "MAX_TOKENS" | "CONTINUATION" => FinishReason::MaxTokens,
        "MALFORMED_FUNCTION_CALL" | "UNEXPECTED_TOOL_CALL" | "MALFORMED_RESPONSE" => {
            FinishReason::MalformedOutput
        }
        "SAFETY" => FinishReason::Filtered {
            reason: SafetyCategory::Safety,
        },
        "RECITATION" => FinishReason::Filtered {
            reason: SafetyCategory::Recitation,
        },
        "BLOCKLIST" => FinishReason::Filtered {
            reason: SafetyCategory::Blocklist,
        },
        "PROHIBITED_CONTENT" => FinishReason::Filtered {
            reason: SafetyCategory::ProhibitedContent,
        },
        "SPII" => FinishReason::Filtered {
            reason: SafetyCategory::SensitivePii,
        },
        other => FinishReason::Filtered {
            reason: SafetyCategory::Other {
                reason: other.to_string(),
            },
        },
    }
}

/// The input and output tokens of an answer that is an image, speech or a transcript.
fn read_token_counts(answer: &Value) -> Option<TokenUsage> {
    let (input_tokens, output_tokens) = gemini_token_counts(answer);
    super::reported(TokenUsage {
        input_tokens,
        output_tokens,
        ..TokenUsage::default()
    })
}

/// `toolUsePromptTokenCount` and `thoughtsTokenCount` stay in `vendor`: the totals do not show them.
const USAGE: UsageForm = UsageForm {
    counts: usage_counts,
    named: &[
        ("promptTokenCount", &[]),
        ("candidatesTokenCount", &[]),
        ("cachedContentTokenCount", &[]),
        ("serviceTier", &[]),
    ],
};

/// The counts of a unary answer.
fn read_counts(answer: &Value) -> Option<TokenUsage> {
    USAGE.counts(answer.get("usageMetadata"))
}

fn usage_counts(metadata: &Map<String, Value>) -> Option<TokenUsage> {
    let (input_tokens, output_tokens) = metadata_token_counts(metadata);
    super::reported(TokenUsage {
        input_tokens,
        output_tokens,
        cached_tokens: metadata
            .get("cachedContentTokenCount")
            .and_then(token_count),
        ..TokenUsage::default()
    })
}

/// A `toolCall` or `toolResponse` part without a `toolType`: a call of an MCP server's tool.
fn is_untyped_tool_part(part: &Map<String, Value>) -> bool {
    ["toolCall", "toolResponse"].into_iter().any(|name| {
        part.get(name)
            .is_some_and(|call| call.get("toolType").is_none())
    })
}

/// Whether the data of a `provider_tool` block is the metadata of an answer, which is no part of it (spec §7).
fn is_metadata(data: &Map<String, Value>) -> bool {
    data.keys()
        .all(|name| matches!(name.as_str(), "groundingMetadata" | "urlContextMetadata"))
}

/// What a part of an answer is (spec §7).
enum PartForm<'a> {
    Thought(&'a str),
    Call(&'a Map<String, Value>),
    Text(&'a str),
    /// A part that no other kind of block holds: it is kept whole.
    Whole(&'a Map<String, Value>),
    Empty,
}

/// Reads what `part` is. A field that is `null` counts as absent, and a part with no field but the marks of
/// a thought holds nothing.
fn part_form(part: &Value) -> Result<PartForm<'_>, LlmProviderError> {
    let object = json_entry(Some(part), "a Gemini part")?;
    let is_thought = part.get("thought").and_then(Value::as_bool) == Some(true);
    let text = part.get("text").and_then(Value::as_str);
    let call = part.get("functionCall").and_then(Value::as_object);
    let holds_more = object.iter().any(|(name, value)| {
        !value.is_null() && !matches!(name.as_str(), "thought" | "thoughtSignature")
    });
    Ok(match (is_thought, call, text) {
        (true, _, Some(text)) => PartForm::Thought(text),
        (true, _, None) if !holds_more => PartForm::Thought(""),
        (false, Some(call), _) => PartForm::Call(call),
        (false, None, Some(text)) => PartForm::Text(text),
        _ if holds_more => PartForm::Whole(object),
        _ => PartForm::Empty,
    })
}

/// The source a grounding chunk names: a web page, or text of a stored file.
fn chunk_source(chunk: &Value) -> Option<Citation> {
    if let Some(web) = chunk.get("web") {
        return Some(Citation {
            url: Some(non_empty(web, "uri")?),
            title: non_empty(web, "title"),
            ..Citation::default()
        });
    }
    let retrieved = chunk.get("retrievedContext")?;
    let (url, title) = (non_empty(retrieved, "uri"), non_empty(retrieved, "title"));
    (url.is_some() || title.is_some()).then(|| Citation {
        url,
        title,
        cited_text: non_empty(retrieved, "text"),
        page: retrieved.get("pageNumber").and_then(token_count),
        ..Citation::default()
    })
}

/// What a candidate says about its sources (spec §7), collected over the events of a stream, and
/// the answer's text, which the places in it refer to.
#[derive(Default)]
struct Grounding {
    metadata: Map<String, Value>,
    text: String,
    /// Where the last text block begins in `text`.
    block_start: usize,
    block_open: bool,
}

impl Grounding {
    fn add_text(&mut self, text: &str) {
        if !self.block_open {
            self.block_start = self.text.len();
            self.block_open = true;
        }
        self.text.push_str(text);
    }

    fn close_text(&mut self) {
        self.block_open = false;
    }

    /// Joins the lists and lets any other later value replace the earlier one.
    fn add(&mut self, candidate: &Value) {
        for name in ["groundingMetadata", "urlContextMetadata"] {
            let Some(new) = candidate.get(name).and_then(Value::as_object) else {
                continue;
            };
            let held = self
                .metadata
                .entry(name)
                .or_insert_with(|| Value::Object(Map::new()));
            for (key, value) in new {
                match (held.get_mut(key), value) {
                    (Some(Value::Array(list)), Value::Array(more)) => {
                        list.extend(more.iter().cloned());
                    }
                    _ => held[key.as_str()] = value.clone(),
                }
            }
        }
    }

    fn citations(&self) -> Vec<Citation> {
        let list = |name: &str| {
            self.metadata
                .get("groundingMetadata")
                .and_then(|m| m.get(name))
                .and_then(Value::as_array)
                .map_or(&[][..], Vec::as_slice)
        };
        let chunks = list("groundingChunks");
        let mut citations = Vec::new();
        for support in list("groundingSupports") {
            let span = support.get("segment").and_then(|s| self.span(s));
            let indices = support
                .get("groundingChunkIndices")
                .and_then(Value::as_array);
            for index in indices.into_iter().flatten() {
                let source = index
                    .as_u64()
                    .and_then(|i| usize::try_from(i).ok())
                    .and_then(|i| chunks.get(i))
                    .and_then(chunk_source);
                citations.extend(source.map(|source| Citation {
                    start: span.map(|(start, _)| start),
                    end: span.map(|(_, end)| end),
                    ..source
                }));
            }
        }
        citations
    }

    /// A segment's bytes of the answer as characters of the last text block.
    fn span(&self, segment: &Value) -> Option<(u64, u64)> {
        let place = |v: &Value| token_count(v).and_then(|n| usize::try_from(n).ok());
        let start = match segment.get("startIndex") {
            None | Some(Value::Null) => 0,
            Some(v) => place(v)?,
        };
        let end = place(segment.get("endIndex")?)?;
        let cited = self
            .text
            .get(start..end)
            .filter(|cited| !cited.is_empty())?;
        let before = self.text.get(self.block_start..start)?;
        if segment
            .get("text")
            .and_then(Value::as_str)
            .is_some_and(|stated| stated != cited)
        {
            return None;
        }
        let first = before.chars().count() as u64;
        Some((first, first + cited.chars().count() as u64))
    }
}

/// The `args` of a `functionCall`: an object, or nothing for an empty one.
fn call_args(call: &Map<String, Value>) -> Result<Map<String, Value>, LlmProviderError> {
    match call.get("args") {
        None | Some(Value::Null) => Ok(Map::new()),
        Some(Value::Object(args)) => Ok(args.clone()),
        Some(_) => Err(LlmProviderError::parse(
            "Gemini functionCall.args must be a JSON object",
        )),
    }
}

/// Why Gemini blocked a prompt that it gave no candidate for, when it says so.
fn block_reason(val: &Value) -> Option<FinishReason> {
    let reason = non_empty(val.get("promptFeedback")?, "blockReason")?;
    Some(map_gemini_finish_reason(&reason))
}

fn parse_gemini_body(val: &Value, fallback_model: &str) -> Result<LlmResponse, LlmProviderError> {
    let model_id = val
        .get("modelVersion")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_model)
        .to_string();
    let metadata = val.get("usageMetadata");
    let usage = USAGE.read(metadata);
    let service_tier = metadata.and_then(|metadata| non_empty(metadata, "serviceTier"));

    let candidates = val.get("candidates").and_then(Value::as_array);
    if candidates.is_none() && !val.get("promptFeedback").is_some_and(Value::is_object) {
        return Err(no_answer("Gemini", "candidates"));
    }
    let Some(cand) = candidates.and_then(|c| c.first()) else {
        let finish_reason =
            block_reason(val).ok_or_else(|| no_answer("Gemini", "candidate or blockReason"))?;
        return Ok(LlmResponse {
            content: Vec::new(),
            finish_reason,
            usage,
            model_id,
            service_tier,
            upstream_route: None,
        });
    };

    let mut content = Vec::new();
    let mut grounding = Grounding::default();
    let mut saw_tool_call = false;

    if let Some(parts) = cand
        .get("content")
        .and_then(|c| c.get("parts"))
        .and_then(Value::as_array)
    {
        for p in parts {
            let sig = non_empty(p, "thoughtSignature");
            match part_form(p)? {
                PartForm::Thought(text) => {
                    // Parts up to a signature are one block (spec §7).
                    if let Some(ContentBlock::Thinking {
                        text: open,
                        signature: signature @ None,
                        provider,
                        ..
                    }) = content.last_mut()
                    {
                        open.push_str(text);
                        *provider = sig.is_some().then_some(ProviderKind::Gemini);
                        *signature = sig;
                    } else if !text.is_empty() || sig.is_some() {
                        grounding.close_text();
                        content.push(ContentBlock::Thinking {
                            text: text.to_string(),
                            provider: sig.is_some().then_some(ProviderKind::Gemini),
                            signature: sig,
                            encrypted: None,
                        });
                    }
                }
                PartForm::Call(fc) => {
                    saw_tool_call = true;
                    grounding.close_text();
                    let name = fc
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let id = fc
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned)
                        .unwrap_or_else(|| format!("gemini:{name}:{}", uuid::Uuid::now_v7()));
                    let input = call_args(fc)?;
                    content.push(ContentBlock::ToolUse {
                        id,
                        name,
                        input,
                        toolset: None,
                        namespace: None,
                        signature: sig,
                    });
                }
                PartForm::Text(text) if !text.is_empty() || sig.is_some() => {
                    grounding.add_text(text);
                    // A signature ends the block, as in a thought.
                    if sig.is_some() {
                        grounding.close_text();
                    }
                    if let Some(ContentBlock::Text {
                        text: open,
                        signature: signature @ None,
                        ..
                    }) = content.last_mut()
                    {
                        open.push_str(text);
                        *signature = sig;
                    } else {
                        content.push(ContentBlock::Text {
                            text: text.to_string(),
                            citations: Vec::new(),
                            phase: None,
                            signature: sig,
                        });
                    }
                }
                PartForm::Whole(part) => {
                    grounding.close_text();
                    content.push(ContentBlock::ProviderTool {
                        provider: ProviderKind::Gemini,
                        data: part.clone(),
                    });
                }
                PartForm::Text(_) | PartForm::Empty => {}
            }
        }
    }
    grounding.add(cand);
    for citation in grounding.citations() {
        push_to_last_text(&mut content, citation);
    }
    if !grounding.metadata.is_empty() {
        content.push(ContentBlock::ProviderTool {
            provider: ProviderKind::Gemini,
            data: grounding.metadata,
        });
    }

    let finish =
        non_empty(cand, "finishReason").ok_or_else(|| no_answer("Gemini", "finishReason"))?;
    let mut finish_reason = map_gemini_finish_reason(&finish);
    if saw_tool_call && matches!(finish_reason, FinishReason::EndTurn) {
        finish_reason = FinishReason::ToolUse;
    }

    Ok(LlmResponse {
        content,
        finish_reason,
        usage,
        model_id,
        service_tier,
        upstream_route: None,
    })
}

struct GeminiStreamTranslator {
    model: String,
    grounding: Grounding,
    blocks: StreamBlocks<()>,
    /// What the `usageMetadata` of the events have said so far.
    usage: StreamUsage,
    /// How many signatures the thoughts had: each ends a thinking block.
    signatures: u64,
    /// Whether the last block is a text that its signature ended.
    text_signed: bool,
}

impl GeminiStreamTranslator {
    /// One part of a candidate's content.
    fn part(
        &mut self,
        p: &Value,
        chunks: &mut Vec<StreamingChunk>,
    ) -> Result<(), LlmProviderError> {
        let sig = p
            .get("thoughtSignature")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        match part_form(p)? {
            PartForm::Thought(text) => {
                if !text.is_empty() {
                    self.grounding.close_text();
                    chunks.push(StreamingChunk::ThinkingDelta {
                        text: text.to_string(),
                    });
                }
                if let Some(s) = sig {
                    self.grounding.close_text();
                    chunks.push(StreamingChunk::ThinkingSignature {
                        provider: ProviderKind::Gemini,
                        signature: s.to_string(),
                    });
                }
            }
            PartForm::Call(fc) => {
                let name = fc
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let id = fc
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| format!("gemini:{name}:{}", uuid::Uuid::now_v7()));
                let args_str = canonical_json(call_args(fc)?);
                self.grounding.close_text();
                chunks.push(StreamingChunk::ToolUseStart {
                    id,
                    name,
                    toolset: None,
                    namespace: None,
                });
                chunks.push(StreamingChunk::ToolUseDelta {
                    partial_args: args_str,
                });
                if let Some(s) = sig {
                    chunks.push(StreamingChunk::ToolUseSignature {
                        signature: s.to_string(),
                    });
                }
                chunks.push(StreamingChunk::ToolUseStop);
            }
            PartForm::Text(text) if !text.is_empty() || sig.is_some() => {
                if std::mem::take(&mut self.text_signed) {
                    chunks.push(StreamingChunk::TextStop);
                }
                self.grounding.add_text(text);
                if !text.is_empty() {
                    chunks.push(StreamingChunk::TextDelta {
                        text: text.to_string(),
                        phase: None,
                    });
                }
                if let Some(s) = sig {
                    self.grounding.close_text();
                    self.text_signed = true;
                    chunks.push(StreamingChunk::TextSignature {
                        signature: s.to_string(),
                    });
                }
                return Ok(());
            }
            PartForm::Whole(part) => {
                self.grounding.close_text();
                chunks.push(StreamingChunk::ProviderTool {
                    provider: ProviderKind::Gemini,
                    data: part.clone(),
                });
            }
            PartForm::Text(_) | PartForm::Empty => {}
        }
        if !chunks.is_empty() {
            self.text_signed = false;
        }
        Ok(())
    }
}

impl Translator<StreamingChunk> for GeminiStreamTranslator {
    fn usage(&self) -> Option<TokenUsage> {
        self.usage.counts(&USAGE)
    }

    fn translate(&mut self, ev: SseEvent) -> Result<Vec<StreamingChunk>, LlmProviderError> {
        let data = ev.data.trim();
        if data.is_empty() {
            return Ok(Vec::new());
        }
        let val = event_object(data, "Gemini")?;
        // Before anything that can fail: an event that fails states its usage too (spec §6.5).
        let metadata = val.get("usageMetadata").and_then(Value::as_object);
        if let Some(metadata) = metadata {
            self.usage.add(metadata);
            self.usage
                .name_tier(non_empty(&val["usageMetadata"], "serviceTier"));
        }

        upstream_error(ProviderKind::Gemini, val.get("error"), |resp| {
            classify_gemini_error(resp, &self.model)
        })?;

        let mut chunks = Vec::new();
        if let Some(mv) = val.get("modelVersion").and_then(Value::as_str)
            && !mv.is_empty()
        {
            chunks.push(StreamingChunk::ModelId {
                model: mv.to_string(),
            });
        }

        let mut finish_reason: Option<FinishReason> = None;
        if let Some(cand) = val
            .get("candidates")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
        {
            if let Some(parts) = cand
                .get("content")
                .and_then(|c| c.get("parts"))
                .and_then(Value::as_array)
            {
                for p in parts {
                    let mut part = Vec::new();
                    self.part(p, &mut part)?;
                    self.blocks.after(&mut part, self.signatures);
                    if let Some(StreamingChunk::ThinkingSignature { .. }) = part.last() {
                        self.signatures += 1;
                    }
                    chunks.append(&mut part);
                }
            }
            self.grounding.add(cand);
            if let Some(fr) = non_empty(cand, "finishReason") {
                finish_reason = Some(map_gemini_finish_reason(&fr));
                let citations = self.grounding.citations();
                chunks.extend(
                    citations
                        .into_iter()
                        .map(|citation| StreamingChunk::Citation { citation }),
                );
                let data = std::mem::take(&mut self.grounding.metadata);
                if !data.is_empty() {
                    chunks.push(StreamingChunk::ProviderTool {
                        provider: ProviderKind::Gemini,
                        data,
                    });
                }
            }
        } else {
            finish_reason = block_reason(&val);
        }

        let usage = metadata.and_then(|_| self.usage.read(&USAGE));

        if finish_reason.is_some() || usage.is_some() {
            chunks.push(StreamingChunk::MessageDelta {
                finish_reason,
                usage,
                service_tier: self.usage.service_tier(),
            });
        }

        Ok(chunks)
    }
}

pub(super) fn classify_gemini_error(resp: &ErrorResponse<'_>, model: &str) -> LlmProviderError {
    let raw = String::from_utf8_lossy(resp.body);
    if let Ok(val) = serde_json::from_str::<Value>(&raw)
        && let Some(err) = val.get("error").and_then(Value::as_object)
    {
        let err_status = err.get("status").and_then(Value::as_str).unwrap_or("");
        let msg = err.get("message").and_then(Value::as_str).unwrap_or(&raw);
        let lower = msg.to_ascii_lowercase();
        if resp.status == 400
            && err_status == "INVALID_ARGUMENT"
            && lower.contains("input token count")
            && lower.contains("exceeds the maximum number of tokens")
        {
            return LlmProviderError::ContextExceeded {
                model: model.to_string(),
            };
        }
        let formatted = if err_status.is_empty() {
            msg.to_string()
        } else {
            format!("{err_status}: {msg}")
        };
        return classify_generic_status(resp, formatted);
    }
    classify_generic_status(resp, raw.into_owned())
}

#[cfg(test)]
mod tests {
    use super::GeminiProvider;
    use crate::credential::ProviderCredential;
    use crate::profile::{ProviderKind, ProviderProfile, ProviderProfileParams};
    use crate::provider::ClientOptions;

    #[test]
    fn vertex_global_location_uses_global_host() {
        let profile = ProviderProfile::new(ProviderProfileParams::new(
            "vertex-global",
            ProviderKind::Gemini,
        ))
        .unwrap();
        let cred =
            ProviderCredential::gcp_adc("my-project", "global", Some("tok-123".into())).unwrap();
        let provider = GeminiProvider::new(profile, Some(cred), ClientOptions::default()).unwrap();
        assert_eq!(
            provider.connection.endpoint_url("gemini-3.8-flash", false),
            "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/publishers/google/models/gemini-3.8-flash:generateContent"
        );
    }

    #[test]
    fn vertex_regional_location_uses_regional_host() {
        let profile = ProviderProfile::new(ProviderProfileParams::new(
            "vertex-region",
            ProviderKind::Gemini,
        ))
        .unwrap();
        let cred = ProviderCredential::gcp_adc("my-project", "us-central1", Some("tok-123".into()))
            .unwrap();
        let provider = GeminiProvider::new(profile, Some(cred), ClientOptions::default()).unwrap();
        assert_eq!(
            provider.connection.endpoint_url("gemini-3.8-flash", true),
            "https://us-central1-aiplatform.googleapis.com/v1/projects/my-project/locations/us-central1/publishers/google/models/gemini-3.8-flash:streamGenerateContent?alt=sse"
        );
    }
}
