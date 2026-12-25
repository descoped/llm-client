use crate::adapters::errors::with_provider_message;
use crate::adapters::multipart::Body;
use crate::adapters::provider_options::with_options;
use crate::adapters::{
    DEFAULT_DOCUMENT_NAME, StreamBlocks, StreamUsage, UsageForm, canonical_json, embeddings,
    encode_path_segment, encode_query_value, event_object, images, json_entry, json_object,
    media_url, no_answer, no_open_call, non_empty, openai_dialect_error, parse_openai_models_list,
    put, speech, system_one, tool_arguments, tool_result_output, transcription, typed_entry,
    upstream_error, url_citation, wire_location,
};
use crate::cassette::jcs_canonicalize;
use crate::credential::{ProviderAuthMode, ProviderCredential};
use crate::decision::{
    DecisionCapabilities, DecisionRequest, DecisionResponse, check_decision_request,
};
use crate::egress::{CallSpec, ErrorResponse, HttpEgress, Translator, sensitive_header_value};
use crate::error::LlmProviderError;
use crate::profile::{ProviderKind, ProviderProfile, ReasoningField};
use crate::provider::{
    Chat, ChunkStream, ClientOptions, Decider, Embedder, ImageGenerator, Provider, SpeechGenerator,
    SpeechStream, Transcriber, preflight_check,
};
use crate::schema::is_strict_conformant;
use crate::sse::SseEvent;
use crate::types::{
    ChatCapability, Citation, ContentBlock, EmbeddingRequest, EmbeddingResponse, FinishReason,
    ImageRequest, ImageResponse, ImageUsage, LlmRequest, LlmResponse, Message, ModelInfo,
    ProviderTool, ResponseFormat, Role, SafetyCategory, SpeechRequest, SpeechResponse, SpeechUsage,
    StreamingChunk, TokenUsage, ToolChoice, TranscriptionRequest, TranscriptionResponse,
    TranscriptionUsage, UpstreamRoute,
};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;
use url::form_urlencoded;
use zeroize::Zeroizing;

pub(crate) const OPENROUTER_DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1";

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChatDialect {
    GenericCompat,
    Azure,
    OpenRouter,
}

/// What every call needs: where the provider is, the credential and the egress. The provider and what it
/// gives out share one, so there is one copy of the secret, wiped when the last of them is dropped.
struct Connection {
    profile: ProviderProfile,
    credential: Option<ProviderCredential>,
    dialect: ChatDialect,
    egress: HttpEgress,
    capabilities: BTreeSet<ChatCapability>,
}

pub struct OpenAiChatProvider {
    connection: Arc<Connection>,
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
        if credential.is_none() && !profile.allows_authless() {
            return Err(LlmProviderError::configuration(
                "profile requires a credential",
            ));
        }
        if let Some(ref cred) = credential {
            Connection::materialize_auth_header(cred, dialect, "openai_compatible")?;
        }
        let capabilities = options
            .chat_capabilities_override
            .clone()
            .unwrap_or_else(|| {
                BTreeSet::from([
                    ChatCapability::Streaming,
                    ChatCapability::ToolUse,
                    ChatCapability::StructuredOutputs,
                    ChatCapability::MultipleOpeningSystemMessages,
                    ChatCapability::LaterSystemMessage,
                ])
            });
        let egress = HttpEgress::new(options, &profile, credential.as_ref())?;
        Ok(Self {
            connection: Arc::new(Connection {
                profile,
                credential,
                dialect,
                egress,
                capabilities,
            }),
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
        Connection::materialize_auth_header(&cred, ChatDialect::OpenRouter, "openrouter")?;
        let capabilities = options
            .chat_capabilities_override
            .clone()
            .unwrap_or_else(|| {
                BTreeSet::from([
                    ChatCapability::Streaming,
                    ChatCapability::ToolUse,
                    ChatCapability::StructuredOutputs,
                    ChatCapability::WebSearch,
                    ChatCapability::WebFetch,
                    ChatCapability::MultipleOpeningSystemMessages,
                    ChatCapability::LaterSystemMessage,
                ])
            });
        let egress = HttpEgress::new(options, &profile, Some(&cred))?;
        Ok(Self {
            connection: Arc::new(Connection {
                profile,
                credential: Some(cred),
                dialect: ChatDialect::OpenRouter,
                egress,
                capabilities,
            }),
        })
    }
}

impl Connection {
    fn materialize_auth_header(
        cred: &ProviderCredential,
        dialect: ChatDialect,
        provider_label: &str,
    ) -> Result<(&'static str, reqwest::header::HeaderValue), LlmProviderError> {
        let Some(key) = cred.expose_api_key() else {
            return Err(LlmProviderError::configuration(format!(
                "{provider_label} requires api_key credential, got {}",
                cred.auth_mode().as_str()
            )));
        };
        match dialect {
            ChatDialect::Azure => Ok((
                "api-key",
                sensitive_header_value(Zeroizing::new(key.to_string()))?,
            )),
            ChatDialect::GenericCompat | ChatDialect::OpenRouter => Ok((
                "authorization",
                sensitive_header_value(Zeroizing::new(format!("Bearer {key}")))?,
            )),
        }
    }

    /// The URL of `operation`, such as `chat/completions`.
    fn endpoint_url(&self, operation: &str) -> Result<String, LlmProviderError> {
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
                    "{base}/openai/deployments/{encoded_deployment}/{operation}?api-version={encoded_version}"
                ))
            }
            ChatDialect::GenericCompat => {
                let base = self.profile.base_url().ok_or_else(|| {
                    LlmProviderError::configuration("missing openai_compatible base_url")
                })?;
                Ok(format!("{base}/v1/{operation}"))
            }
            ChatDialect::OpenRouter => {
                let base = self
                    .profile
                    .base_url()
                    .unwrap_or(OPENROUTER_DEFAULT_BASE_URL);
                Ok(format!("{base}/{operation}"))
            }
        }
    }

    fn models_url(&self) -> Result<String, LlmProviderError> {
        match self.dialect {
            ChatDialect::Azure => {
                let base = self
                    .profile
                    .base_url()
                    .ok_or_else(|| LlmProviderError::configuration("missing Azure base_url"))?;
                let api_version = self
                    .profile
                    .api_version()
                    .ok_or_else(|| LlmProviderError::configuration("missing Azure api_version"))?;
                let encoded_version = encode_query_value(api_version);
                Ok(format!(
                    "{base}/openai/models?api-version={encoded_version}"
                ))
            }
            ChatDialect::GenericCompat => {
                let base = self.profile.base_url().ok_or_else(|| {
                    LlmProviderError::configuration("missing openai_compatible base_url")
                })?;
                Ok(format!("{base}/v1/models"))
            }
            ChatDialect::OpenRouter => {
                let base = self
                    .profile
                    .base_url()
                    .unwrap_or(OPENROUTER_DEFAULT_BASE_URL);
                Ok(format!("{base}/models"))
            }
        }
    }

    fn apply_auth_and_vendor_headers(
        &self,
        mut req: reqwest::RequestBuilder,
    ) -> Result<reqwest::RequestBuilder, LlmProviderError> {
        if let Some(ref cred) = self.credential {
            let label = match self.dialect {
                ChatDialect::OpenRouter => "openrouter",
                ChatDialect::Azure | ChatDialect::GenericCompat => "openai_compatible",
            };
            let (header_name, header_val) =
                Self::materialize_auth_header(cred, self.dialect, label)?;
            req = req.header(header_name, header_val);
        }
        if self.dialect == ChatDialect::OpenRouter {
            if let Some(ref referer) = self.egress.options().openrouter_referer {
                req = req.header("http-referer", referer);
            }
            if let Some(ref title) = self.egress.options().openrouter_title {
                req = req.header("x-title", title);
            }
        }
        Ok(req)
    }

    fn apply_headers(
        &self,
        mut req: reqwest::RequestBuilder,
        stream: bool,
    ) -> Result<reqwest::RequestBuilder, LlmProviderError> {
        req = req.header("content-type", "application/json");
        if stream {
            req = req.header("accept", "text/event-stream");
        }
        self.apply_auth_and_vendor_headers(req)
    }

    /// A call that may upload files.
    fn post(
        &self,
        client: &reqwest::Client,
        url: &str,
        body: &Body,
    ) -> Result<reqwest::RequestBuilder, LlmProviderError> {
        match body {
            Body::Json(body) => Ok(self.apply_headers(client.post(url), false)?.json(body)),
            Body::Form(form) => {
                let request = client.post(url).header("content-type", &form.content_type);
                let request = self.apply_auth_and_vendor_headers(request)?;
                Ok(request.body(form.body.clone()))
            }
        }
    }
}

#[async_trait::async_trait]
impl Provider for OpenAiChatProvider {
    fn name(&self) -> &str {
        self.connection.profile.id()
    }

    fn kind(&self) -> ProviderKind {
        self.connection.profile.kind()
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

    fn speech_generator(&self) -> Option<Arc<dyn SpeechGenerator>> {
        Some(self.connection.clone())
    }

    /// OpenRouter's decision route; Chat Completions has none.
    fn decider(&self) -> Option<Arc<dyn Decider>> {
        match self.connection.dialect {
            ChatDialect::OpenRouter => Some(self.connection.clone()),
            ChatDialect::GenericCompat | ChatDialect::Azure => None,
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
            self.profile.kind(),
            self.auth_mode(),
            &request,
            false,
            cancel,
        )?;
        let body = build_chat_body(
            &request,
            false,
            self.dialect,
            &self.profile,
            self.egress.options(),
        )?;
        let url = self.endpoint_url("chat/completions")?;

        let model = request.model.as_str();
        let is_openrouter = self.dialect == ChatDialect::OpenRouter;
        self.egress
            .unary(
                cancel,
                &CallSpec::dispatch(model, read_counts),
                |client| Ok(self.apply_headers(client.post(&url), false)?.json(&body)),
                |resp| openai_dialect_error(resp, model),
                |raw_body| {
                    let val = json_object(raw_body, "Chat Completions")?;
                    let kind = self.profile.kind();
                    let classify = |resp: &ErrorResponse<'_>| openai_dialect_error(resp, model);
                    upstream_error(kind, val.get("error"), classify)?;
                    // A provider that failed after part of the answer: the error is on the choice.
                    if is_openrouter {
                        upstream_error(kind, val.pointer("/choices/0/error"), classify)?;
                    }
                    parse_chat_body(&val, model, kind)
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
            self.profile.kind(),
            self.auth_mode(),
            &request,
            true,
            cancel,
        )?;
        let body = build_chat_body(
            &request,
            true,
            self.dialect,
            &self.profile,
            self.egress.options(),
        )?;
        let url = self.endpoint_url("chat/completions")?;

        let head = self
            .egress
            .stream(
                cancel,
                &CallSpec::dispatch_stream(&request.model),
                |client| Ok(self.apply_headers(client.post(&url), true)?.json(&body)),
                |resp| openai_dialect_error(resp, &request.model),
            )
            .await?;

        let initial = vec![StreamingChunk::ModelId {
            model: request.model.clone(),
        }];
        let translator = ChatStreamTranslator::new(self.profile.kind(), request.model);
        Ok(self
            .egress
            .spawn_sse_stream(head, initial, cancel.clone(), translator))
    }
}

impl Connection {
    fn auth_mode(&self) -> ProviderAuthMode {
        self.credential
            .as_ref()
            .map_or(ProviderAuthMode::Unspecified, ProviderCredential::auth_mode)
    }

    async fn list_models(
        &self,
        cancel: &CancellationToken,
    ) -> Result<Vec<ModelInfo>, LlmProviderError> {
        if cancel.is_cancelled() {
            return Err(LlmProviderError::Cancelled);
        }
        let url = self.models_url()?;
        self.egress
            .unary(
                cancel,
                &CallSpec::list_models(),
                |client| self.apply_auth_and_vendor_headers(client.get(&url)),
                |resp| openai_dialect_error(resp, ""),
                |raw_body| parse_openai_models_list(self.profile.kind(), raw_body),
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
        images::preflight(self.profile.kind(), &request, cancel)?;
        let preferences = &self.egress.options().openrouter_provider_preferences;
        let making = if request.images.is_empty() {
            "images/generations"
        } else {
            "images/edits"
        };
        let (operation, body) = match self.dialect {
            ChatDialect::OpenRouter => (
                "images",
                Body::Json(images::openrouter_body(&request, preferences.as_ref())?),
            ),
            ChatDialect::GenericCompat => (making, images::compat_body(&request, true)?),
            ChatDialect::Azure => (making, images::compat_body(&request, false)?),
        };
        let url = self.endpoint_url(operation)?;
        let kind = self.profile.kind();
        self.egress
            .unary(
                cancel,
                &CallSpec::generate_image(&request.model, |answer| {
                    images::openai_usage(answer).and_then(ImageUsage::tokens)
                }),
                |client| self.post(client, &url, &body),
                |resp| openai_dialect_error(resp, &request.model),
                |raw_body| images::parse_openai(kind, raw_body, &request),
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
        speech::preflight(self.profile.kind(), &request, cancel)?;
        let openrouter = self.dialect == ChatDialect::OpenRouter;
        let preferences = &self.egress.options().openrouter_provider_preferences;
        let preferences = preferences.as_ref().filter(|_| openrouter);
        let body = Body::Json(speech::openai_body(&request, preferences)?);
        let url = self.endpoint_url("audio/speech")?;
        self.egress
            .unary_typed(
                cancel,
                &CallSpec::generate_speech(&request.model, |_| None),
                |client| self.post(client, &url, &body),
                |resp| openai_dialect_error(resp, &request.model),
                |content_type, raw_body| {
                    speech::parse_audio(self.profile.kind(), content_type, raw_body, &request)
                },
                |response| response.usage.and_then(SpeechUsage::tokens),
            )
            .await
    }

    async fn generate_speech_stream(
        &self,
        request: SpeechRequest,
        cancel: &CancellationToken,
    ) -> Result<SpeechStream, LlmProviderError> {
        speech::preflight_stream(self.profile.kind(), &request, cancel)?;
        let openrouter = self.dialect == ChatDialect::OpenRouter;
        let preferences = &self.egress.options().openrouter_provider_preferences;
        let preferences = preferences.as_ref().filter(|_| openrouter);
        let body = Body::Json(speech::openai_body(&request, preferences)?);
        let url = self.endpoint_url("audio/speech")?;
        let call = CallSpec::generate_speech_stream(&request.model);
        let head = self
            .egress
            .stream(
                cancel,
                &call,
                |client| self.post(client, &url, &body),
                |resp| openai_dialect_error(resp, &request.model),
            )
            .await?;
        let content_type = head.content_type();
        match speech::audio_type(content_type.as_deref(), request.format) {
            Some(media_type) => Ok(self.egress.spawn_stream(
                head,
                Vec::new(),
                cancel.clone(),
                speech::AudioDecoder::new(media_type),
            )),
            None => Err(self
                .egress
                .refuse_stream(cancel, &call, head, |raw_body| {
                    match speech::parse_audio(
                        self.profile.kind(),
                        content_type.as_deref(),
                        raw_body,
                        &request,
                    ) {
                        Err(error) => error,
                        Ok(_) => LlmProviderError::parse("the answer is not audio"),
                    }
                })
                .await),
        }
    }
}

#[async_trait::async_trait]
impl Transcriber for Connection {
    async fn transcribe(
        &self,
        request: TranscriptionRequest,
        cancel: &CancellationToken,
    ) -> Result<TranscriptionResponse, LlmProviderError> {
        let audio = transcription::preflight(self.profile.kind(), &request, cancel)?;
        let url = self.endpoint_url("audio/transcriptions")?;
        let kind = self.profile.kind();
        let body = match self.dialect {
            ChatDialect::OpenRouter => {
                let preferences = &self.egress.options().openrouter_provider_preferences;
                let preferences = preferences.as_ref();
                Body::Json(transcription::openrouter_body(
                    &request,
                    &audio,
                    preferences,
                )?)
            }
            ChatDialect::GenericCompat | ChatDialect::Azure => {
                Body::Form(transcription::openai_body(&request, &audio, "language")?)
            }
        };
        self.egress
            .unary(
                cancel,
                &CallSpec::transcribe(&request.model, |answer| {
                    transcription::openai_usage(answer).and_then(TranscriptionUsage::tokens)
                }),
                |client| self.post(client, &url, &body),
                |resp| openai_dialect_error(resp, &request.model),
                |raw_body| transcription::parse_openai(kind, raw_body, &request),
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
        let kind = self.profile.kind();
        embeddings::preflight(kind, &request, cancel)?;
        let body = match self.dialect {
            ChatDialect::OpenRouter => embeddings::openai_body(
                &request,
                "base64",
                self.egress
                    .options()
                    .openrouter_provider_preferences
                    .as_ref(),
            )?,
            ChatDialect::GenericCompat | ChatDialect::Azure => {
                embeddings::openai_body(&request, "float", None)?
            }
        };
        let url = self.endpoint_url("embeddings")?;
        self.egress
            .unary(
                cancel,
                &CallSpec::embed(&request.model, |answer| {
                    embeddings::openai_usage(answer).map(Into::into)
                }),
                |client| Ok(self.apply_headers(client.post(&url), false)?.json(&body)),
                |resp| embeddings::openai_error(resp, &request.model),
                |raw_body| embeddings::parse_openai(kind, raw_body, &request),
                |response| response.usage.map(Into::into),
            )
            .await
    }
}

/// OpenRouter's decision route, which speaks the System One protocol (`spec/v0.3.md` §7.6, OpenRouter). Only an
/// `openrouter` provider gives it out.
#[async_trait::async_trait]
impl Decider for Connection {
    fn capabilities(&self) -> DecisionCapabilities {
        system_one::capabilities()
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
        let preferences = self
            .egress
            .options()
            .openrouter_provider_preferences
            .as_ref();
        let body = system_one::request_body(&request, preferences)?;
        let url = self.endpoint_url("decisions")?;
        self.egress
            .unary(
                cancel,
                &CallSpec::decide(&request.model, system_one::answer_usage),
                |client| {
                    let req = client.post(&url).body(body.clone());
                    self.apply_headers(req, false)
                },
                |resp| decision_error(resp, &request.model),
                |raw| parse_decision_answer(&request, raw),
                |response| response.usage.as_ref().map(Into::into),
            )
            .await
    }
}

/// The error of OpenRouter's decision route: System One's phrases, then the mapping of its chat.
fn decision_error(resp: &ErrorResponse<'_>, model: &str) -> LlmProviderError {
    system_one::context_exceeded(resp.status, &error_message(resp.body), model)
        .unwrap_or_else(|| openai_dialect_error(resp, model))
}

/// The answer to `request` in the body of a `2xx` answer from OpenRouter's decision route: System One's, with
/// the cost and the receipt in `upstream_route` as on its chat.
pub(crate) fn parse_decision_answer(
    request: &DecisionRequest,
    raw: &[u8],
) -> Result<DecisionResponse, LlmProviderError> {
    let body = system_one::read_body(raw)?;
    upstream_error(ProviderKind::Openrouter, body.get("error"), |resp| {
        decision_error(resp, &request.model)
    })?;
    let upstream_route = openrouter_route(&body);
    Ok(DecisionResponse {
        upstream_route,
        ..system_one::read_decision(request, body)?
    })
}

/// The message of an OpenRouter error body: `error.message` with the provider's text after it, or the body's own
/// text when it has no `error.message` string.
fn error_message(body: &[u8]) -> String {
    let named = with_provider_message(body);
    let body = named.as_deref().unwrap_or(body);
    serde_json::from_slice::<Value>(body)
        .ok()
        .as_ref()
        .and_then(|v| v.pointer("/error/message"))
        .and_then(Value::as_str)
        .map_or_else(
            || String::from_utf8_lossy(body).into_owned(),
            ToOwned::to_owned,
        )
}

/// A tool OpenRouter runs; no other Chat Completions provider advertises one (spec §7).
fn openrouter_tool(tool: &ProviderTool) -> Result<Value, LlmProviderError> {
    let mut parameters = Map::new();
    let name = match tool {
        ProviderTool::WebSearch(search) => {
            put(&mut parameters, "max_uses", search.max_uses.as_ref());
            let (allowed, blocked) = (&search.allowed_domains, &search.blocked_domains);
            put(&mut parameters, "allowed_domains", allowed.as_ref());
            // OpenRouter ignores a parameter it does not know, and this is its name for search.
            put(&mut parameters, "excluded_domains", blocked.as_ref());
            let location = search.user_location.as_ref().map(wire_location);
            put(&mut parameters, "user_location", location.as_ref());
            "openrouter:web_search"
        }
        ProviderTool::WebFetch(fetch) => {
            put(&mut parameters, "max_uses", fetch.max_uses.as_ref());
            let (allowed, blocked) = (&fetch.allowed_domains, &fetch.blocked_domains);
            put(&mut parameters, "allowed_domains", allowed.as_ref());
            put(&mut parameters, "blocked_domains", blocked.as_ref());
            let limit = fetch.max_content_tokens.as_ref();
            put(&mut parameters, "max_content_tokens", limit);
            "openrouter:web_fetch"
        }
        // Refused pre-flight (spec §2.5 step 5): OpenRouter has none of these here.
        ProviderTool::CodeExecution(_)
        | ProviderTool::FileSearch(_)
        | ProviderTool::Mcp(_)
        | ProviderTool::ToolSearch(_) => {
            return Err(LlmProviderError::CapabilityUnsupported {
                capability: tool.capability(),
            });
        }
    };
    let mut wire = json!({ "type": name });
    if !parameters.is_empty() {
        wire["parameters"] = Value::Object(parameters);
    }
    Ok(wire)
}

/// The URL citations in a message's or a delta's `annotations`.
fn annotations(obj: &Value) -> impl Iterator<Item = Citation> {
    obj.get("annotations")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|a| a.get("type").and_then(Value::as_str) == Some("url_citation"))
        .filter_map(|a| a.get("url_citation").and_then(url_citation))
}

/// An image or a document as one content part; `None` for any other block.
fn media_part(block: &ContentBlock, dialect: ChatDialect) -> Option<Value> {
    Some(match block {
        ContentBlock::Image { source } => {
            json!({ "type": "image_url", "image_url": { "url": media_url(source) } })
        }
        ContentBlock::Document { source, filename } => {
            let mut file = json!({ "file_data": media_url(source) });
            let name = match dialect {
                ChatDialect::OpenRouter => filename.as_deref(),
                ChatDialect::GenericCompat | ChatDialect::Azure => {
                    Some(filename.as_deref().unwrap_or(DEFAULT_DOCUMENT_NAME))
                }
            };
            if let Some(name) = name {
                file["filename"] = json!(name);
            }
            json!({ "type": "file", "file": file })
        }
        ContentBlock::Text { .. }
        | ContentBlock::ToolUse { .. }
        | ContentBlock::ToolResult { .. }
        | ContentBlock::Thinking { .. }
        | ContentBlock::RedactedThinking { .. }
        | ContentBlock::ProviderTool { .. } => return None,
    })
}

/// The Chat form of a system message, whose blocks are all text.
fn system_message(msg: &Message) -> Result<Value, LlmProviderError> {
    let mut text = String::new();
    for block in &msg.content {
        match block {
            ContentBlock::Text { text: t, .. } => text.push_str(t),
            ContentBlock::Image { .. }
            | ContentBlock::Document { .. }
            | ContentBlock::ToolUse { .. }
            | ContentBlock::ToolResult { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::ProviderTool { .. } => {
                return Err(LlmProviderError::configuration(
                    "system message may contain only text content blocks",
                ));
            }
        }
    }
    Ok(json!({ "role": "system", "content": text }))
}

/// The Chat messages of a user message: a `tool` message for each tool result, then a `user` message
/// with its text and media.
fn user_messages(
    msg: &Message,
    dialect: ChatDialect,
    wire_messages: &mut Vec<Value>,
) -> Result<(), LlmProviderError> {
    let mut text_parts = String::new();
    let mut parts: Vec<Value> = Vec::new();
    let mut has_media = false;
    for block in &msg.content {
        match block {
            ContentBlock::ToolResult {
                tool_use_id,
                output,
                is_error,
                media,
                ..
            } => {
                let content = tool_result_output(
                    output,
                    *is_error,
                    "text",
                    media.iter().filter_map(|item| media_part(item, dialect)),
                );
                wire_messages.push(json!({
                    "role": "tool",
                    "tool_call_id": tool_use_id,
                    "content": content,
                }));
            }
            ContentBlock::Text { text, .. } => {
                text_parts.push_str(text);
                parts.push(json!({ "type": "text", "text": text }));
            }
            ContentBlock::Image { .. } | ContentBlock::Document { .. } => {
                has_media = true;
                parts.extend(media_part(block, dialect));
            }
            ContentBlock::ToolUse { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::ProviderTool { .. } => {
                return Err(LlmProviderError::internal(
                    "a user message with a block of another role passed the pre-flight",
                ));
            }
        }
    }
    if has_media {
        wire_messages.push(json!({ "role": "user", "content": parts }));
    } else if !text_parts.is_empty() {
        wire_messages.push(json!({ "role": "user", "content": text_parts }));
    }
    Ok(())
}

/// A `thinking` part of an assistant message's `content`.
fn thinking_part(text: &str, signature: Option<&str>) -> Value {
    let entries = if text.is_empty() {
        json!([])
    } else {
        json!([{ "type": "text", "text": text }])
    };
    let mut part = json!({ "type": "thinking", "thinking": entries });
    if let Some(signature) = signature {
        part["signature"] = json!(signature);
    }
    part
}

/// The Chat form of an assistant message: its text, its tool calls and its reasoning. The `content` is a
/// list of parts when a block of this provider kind goes back only as a part, or when the profile's
/// `reasoning_field` is `content` and the message has reasoning to send (spec §7).
fn assistant_message(
    msg: &Message,
    dialect: ChatDialect,
    profile: &ProviderProfile,
) -> Result<Value, LlmProviderError> {
    let mut text_parts = String::new();
    let mut parts: Vec<Value> = Vec::new();
    let mut needs_parts = false;
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut reasoning = String::new();
    let mut reasoning_details: Vec<Value> = Vec::new();
    for block in &msg.content {
        match block {
            ContentBlock::Text { text, .. } => {
                text_parts.push_str(text);
                if !text.is_empty() {
                    parts.push(json!({ "type": "text", "text": text }));
                }
            }
            ContentBlock::ToolUse {
                id, name, input, ..
            } => {
                let args = canonical_json(input.clone());
                tool_calls.push(json!({
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": args },
                }));
            }
            // What another provider signed or encrypted is left out.
            ContentBlock::Thinking {
                text,
                signature,
                encrypted,
                provider,
            } => {
                let is_signed_here = signature.is_some() && *provider == Some(profile.kind());
                if is_signed_here {
                    needs_parts = true;
                    parts.push(thinking_part(text, signature.as_deref()));
                } else if signature.is_none() && encrypted.is_none() && !text.is_empty() {
                    needs_parts |= profile.reasoning_field() == Some(ReasoningField::Content);
                    reasoning.push_str(text);
                    parts.push(thinking_part(text, None));
                }
                if let Some(encrypted) = encrypted
                    && *provider == Some(ProviderKind::Openrouter)
                    && let Some(details) = parse_reasoning_details(encrypted)
                {
                    reasoning_details.extend(details);
                }
            }
            ContentBlock::ProviderTool { provider, data } => {
                if *provider == profile.kind() {
                    needs_parts = true;
                    parts.push(Value::Object(data.clone()));
                }
            }
            ContentBlock::RedactedThinking { .. } => {}
            ContentBlock::Image { .. }
            | ContentBlock::Document { .. }
            | ContentBlock::ToolResult { .. } => {
                return Err(LlmProviderError::internal(
                    "an assistant message with a block of another role passed the pre-flight",
                ));
            }
        }
    }
    let mut obj = Map::new();
    obj.insert("role".into(), json!("assistant"));
    if needs_parts {
        obj.insert("content".into(), Value::Array(parts));
        // The parts hold it.
        reasoning.clear();
    } else if !text_parts.is_empty() || tool_calls.is_empty() {
        obj.insert("content".into(), json!(text_parts));
    }
    if !tool_calls.is_empty() {
        obj.insert("tool_calls".into(), Value::Array(tool_calls));
    }
    let reasoning_field = match dialect {
        ChatDialect::OpenRouter => Some(ReasoningField::Reasoning),
        ChatDialect::GenericCompat | ChatDialect::Azure => profile.reasoning_field(),
    };
    if dialect == ChatDialect::OpenRouter && !reasoning_details.is_empty() {
        obj.insert("reasoning_details".into(), Value::Array(reasoning_details));
    } else if let Some(field) = reasoning_field
        && !reasoning.is_empty()
    {
        obj.insert(field.as_str().into(), json!(reasoning));
    }
    Ok(Value::Object(obj))
}

fn build_chat_body(
    request: &LlmRequest,
    stream: bool,
    dialect: ChatDialect,
    profile: &ProviderProfile,
    options: &ClientOptions,
) -> Result<Value, LlmProviderError> {
    let mut wire_messages: Vec<Value> = Vec::new();
    for msg in &request.messages {
        match msg.role {
            Role::System => wire_messages.push(system_message(msg)?),
            Role::User => user_messages(msg, dialect, &mut wire_messages)?,
            Role::Assistant => wire_messages.push(assistant_message(msg, dialect, profile)?),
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

    if !request.tools.is_empty() || !request.provider_tools.is_empty() {
        let mut tools: Vec<Value> = request
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                        "strict": t.strict.unwrap_or_else(|| is_strict_conformant(&t.input_schema)),
                    }
                })
            })
            .collect();
        for tool in &request.provider_tools {
            tools.push(openrouter_tool(tool)?);
        }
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
    if let Some(top_k) = request.sampling.top_k {
        body.insert("top_k".into(), json!(top_k));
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

    with_options(Value::Object(body), &request.provider_options)
}

/// OpenRouter's `reasoning_details` as this adapter returned them in a thinking block's `encrypted`
/// value, or `None` for another vendor's value.
fn parse_reasoning_details(encrypted: &str) -> Option<Vec<Value>> {
    match serde_json::from_str::<Value>(encrypted) {
        Ok(Value::Array(items)) if items.iter().all(Value::is_object) => Some(items),
        _ => None,
    }
}

/// The reasoning text of a message or a delta: `reasoning_content` (DeepSeek) or `reasoning`
/// (OpenRouter, vLLM).
fn reasoning_text(obj: &Value) -> Option<&str> {
    ["reasoning_content", "reasoning"]
        .iter()
        .find_map(|key| obj.get(key)?.as_str().filter(|s| !s.is_empty()))
}

/// Collects OpenRouter's `reasoning_details` (spec §7): pieces of one streamed item are joined, every
/// other item and field is kept as it came.
#[derive(Default)]
struct ReasoningDetails(Vec<Map<String, Value>>);

impl ReasoningDetails {
    fn items(obj: &Value) -> impl Iterator<Item = &Map<String, Value>> {
        obj.get("reasoning_details")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_object)
    }

    fn from_message(msg: &Value) -> Self {
        Self(Self::items(msg).cloned().collect())
    }

    fn add_delta(&mut self, delta: &Value) {
        for item in Self::items(delta) {
            let text_key = match item.get("type").and_then(Value::as_str) {
                Some("reasoning.text") => Some("text"),
                Some("reasoning.summary") => Some("summary"),
                _ => None,
            };
            match (text_key, self.0.last_mut()) {
                (Some(text_key), Some(last))
                    if last.get("type") == item.get("type")
                        && last.get("index") == item.get("index") =>
                {
                    for (key, value) in item {
                        match (last.get_mut(key), value) {
                            (_, Value::Null) => {}
                            (Some(Value::String(text)), Value::String(more)) if key == text_key => {
                                text.push_str(more);
                            }
                            _ => {
                                last.insert(key.clone(), value.clone());
                            }
                        }
                    }
                }
                _ => self.0.push(item.clone()),
            }
        }
    }

    /// The opaque value that replays the items, or `None` when there are none.
    fn take(&mut self) -> Result<Option<String>, LlmProviderError> {
        if self.0.is_empty() {
            return Ok(None);
        }
        let items = std::mem::take(&mut self.0);
        jcs_canonicalize(&Value::Array(
            items.into_iter().map(Value::Object).collect(),
        ))
        .map(Some)
    }
}

const USAGE: UsageForm = UsageForm {
    counts: usage_counts,
    named: &[
        ("prompt_tokens", &[]),
        ("completion_tokens", &[]),
        (
            "prompt_tokens_details",
            &["cached_tokens", "cache_write_tokens"],
        ),
        ("server_tool_use_details", &["web_search_requests"]),
    ],
};

/// The counts of a unary answer.
fn read_counts(answer: &Value) -> Option<TokenUsage> {
    USAGE.counts(answer.get("usage"))
}

fn usage_counts(usage: &Map<String, Value>) -> Option<TokenUsage> {
    let count = |name: &str| usage.get(name).and_then(super::token_count);
    let detail = |name: &str| super::count_in(usage, "prompt_tokens_details", name);
    super::reported(TokenUsage {
        input_tokens: count("prompt_tokens"),
        output_tokens: count("completion_tokens"),
        cached_tokens: detail("cached_tokens"),
        cache_write_tokens: detail("cache_write_tokens"),
        web_search_requests: super::count_in(
            usage,
            "server_tool_use_details",
            "web_search_requests",
        ),
        ..TokenUsage::default()
    })
}

pub(super) fn parse_openrouter_route(val: &Value) -> Option<UpstreamRoute> {
    val.as_object().and_then(openrouter_route)
}

/// `usage.cost` as the settled cost and the response `id` as the receipt (spec §7, OpenRouter); `None` when the
/// body has neither.
fn openrouter_route(val: &Map<String, Value>) -> Option<UpstreamRoute> {
    let settled_cost_usd = val.get("usage").and_then(|u| u.get("cost")).and_then(|c| {
        if let Some(s) = c.as_str() {
            (!s.is_empty()).then(|| s.to_string())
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

/// Whether an answer with this `finish_reason` may stop in the middle of a tool call: at the token
/// limit, or where a content filter cut it (spec §7).
fn ends_mid_call(finish_reason: &str) -> bool {
    matches!(finish_reason, "length" | "content_filter")
}

/// The id of a call the server gave none (spec §7).
fn minted_call_id() -> String {
    format!("chat-call:{}", uuid::Uuid::now_v7())
}

/// A piece of the `content` of a message or a delta.
enum ContentPiece {
    Text(String),
    Thinking {
        text: String,
        signature: Option<String>,
    },
    /// A part without a kind of its own.
    Other(Map<String, Value>),
}

/// The `content` of a message or a delta: a string, a list of typed parts, or `null` or absent when there
/// is none (spec §7).
fn message_content(message: &Value) -> Result<Vec<ContentPiece>, LlmProviderError> {
    let pieces = match message.get("content") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(text)) => vec![ContentPiece::Text(text.clone())],
        Some(Value::Array(parts)) => parts.iter().map(content_part).collect::<Result<_, _>>()?,
        Some(Value::Bool(_) | Value::Number(_) | Value::Object(_)) => {
            return Err(LlmProviderError::parse(
                "the content of a Chat Completions message is neither a string nor a list",
            ));
        }
    };
    Ok(pieces
        .into_iter()
        .filter(|piece| match piece {
            ContentPiece::Text(text) => !text.is_empty(),
            ContentPiece::Thinking { text, signature } => !text.is_empty() || signature.is_some(),
            ContentPiece::Other(_) => true,
        })
        .collect())
}

/// One part of a `content` list.
fn content_part(part: &Value) -> Result<ContentPiece, LlmProviderError> {
    let (object, kind) = typed_entry(Some(part), "a Chat Completions content part")?;
    match kind {
        "text" => object
            .get("text")
            .and_then(Value::as_str)
            .map(|text| ContentPiece::Text(text.to_owned()))
            .ok_or_else(|| {
                LlmProviderError::parse("a Chat Completions text part has no string text")
            }),
        "thinking" => Ok(match thinking_text(object) {
            Some(text) => ContentPiece::Thinking {
                text,
                signature: non_empty(part, "signature"),
            },
            None => ContentPiece::Other(object.clone()),
        }),
        _ => Ok(ContentPiece::Other(object.clone())),
    }
}

/// The joined text of a `thinking` part, or `None` when it holds anything but text entries.
fn thinking_text(part: &Map<String, Value>) -> Option<String> {
    part.get("thinking")?
        .as_array()?
        .iter()
        .map(|entry| {
            entry
                .get("text")
                .and_then(Value::as_str)
                .filter(|_| non_empty(entry, "type").as_deref() == Some("text"))
                .map(ToOwned::to_owned)
        })
        .collect()
}

/// Adds the pieces of a message's `content` to its blocks as the aggregator does (spec §4.2), the
/// `citations` to the last text among them.
fn push_content(
    content: &mut Vec<ContentBlock>,
    pieces: Vec<ContentPiece>,
    kind: ProviderKind,
    citations: Vec<Citation>,
) {
    // A refusal before the content is a text block of its own.
    let start = content.len();
    for piece in pieces {
        let is_first = content.len() == start;
        match (piece, content.last_mut()) {
            (ContentPiece::Text(more), Some(ContentBlock::Text { text, .. })) if !is_first => {
                text.push_str(&more);
            }
            (ContentPiece::Text(text), _) => content.push(ContentBlock::text(text)),
            (
                ContentPiece::Thinking {
                    text: more,
                    signature: more_signature,
                },
                Some(ContentBlock::Thinking {
                    text,
                    signature: signature @ None,
                    provider,
                    ..
                }),
            ) => {
                text.push_str(&more);
                *provider = more_signature.as_ref().map(|_| kind);
                *signature = more_signature;
            }
            (ContentPiece::Thinking { text, signature }, _) => {
                content.push(ContentBlock::Thinking {
                    text,
                    provider: signature.as_ref().map(|_| kind),
                    signature,
                    encrypted: None,
                });
            }
            (ContentPiece::Other(data), _) => content.push(ContentBlock::ProviderTool {
                provider: kind,
                data,
            }),
        }
    }
    if let Some(ContentBlock::Text { citations: own, .. }) = content[start..]
        .iter_mut()
        .rev()
        .find(|block| matches!(block, ContentBlock::Text { .. }))
    {
        *own = citations;
    }
}

/// The `function` of an entry of `tool_calls`, which must be a function call (spec §7).
fn called_function(call: &Value) -> Result<Option<&Value>, LlmProviderError> {
    json_entry(Some(call), "a Chat Completions tool call")?;
    match non_empty(call, "type") {
        Some(kind) if kind != "function" => Err(LlmProviderError::parse(format!(
            "a Chat Completions tool call has the type {kind}, which the client does not know"
        ))),
        Some(_) | None => match call.get("function").filter(|f| !f.is_null()) {
            Some(function) if !function.is_object() => Err(LlmProviderError::parse(
                "the function of a Chat Completions tool call is not a JSON object",
            )),
            function => Ok(function),
        },
    }
}

/// Whether an entry of `tool_calls` names a tool: one that does not is no call (spec §7).
fn is_named_call(tc: &Value) -> bool {
    tc.get("function")
        .is_some_and(|f| non_empty(f, "name").is_some())
}

/// A message's `tool_calls` as tool uses (spec §7). Arguments that are not a JSON object fail, except in
/// the last call when the finish reason cut the answer off: that call is dropped.
fn message_tool_calls(
    msg: &Value,
    is_cut_off: bool,
) -> Result<Vec<ContentBlock>, LlmProviderError> {
    let tcs = msg
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let mut calls = Vec::with_capacity(tcs.len());
    for (i, tc) in tcs.iter().enumerate() {
        // Only the last call can be cut off (spec §7).
        let cut_off = is_cut_off && i + 1 == tcs.len();
        let func = called_function(tc)?;
        if func.is_none() {
            return Err(LlmProviderError::parse(
                "a Chat Completions tool call has no function",
            ));
        }
        let name = func
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let args_str = tool_arguments(func.and_then(|f| f.get("arguments")))?;
        if name.is_empty() {
            if args_str.is_empty() {
                continue;
            }
            return Err(no_open_call());
        }
        let input = if args_str.is_empty() && !cut_off {
            Map::new()
        } else {
            match serde_json::from_str::<Value>(args_str) {
                Ok(Value::Object(m)) => m,
                _ if cut_off => continue,
                // A tool without arguments (spec §7).
                Ok(Value::Null) => Map::new(),
                _ => {
                    return Err(LlmProviderError::parse(
                        "Chat Completions tool arguments must be a JSON object",
                    ));
                }
            }
        };
        let id = tc
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map_or_else(minted_call_id, ToOwned::to_owned);
        calls.push(ContentBlock::ToolUse {
            id,
            name,
            input,
            toolset: None,
            namespace: None,
            signature: None,
        });
    }
    Ok(calls)
}

fn parse_chat_body(
    val: &Value,
    fallback_model: &str,
    kind: ProviderKind,
) -> Result<LlmResponse, LlmProviderError> {
    let is_openrouter = kind == ProviderKind::Openrouter;
    let mut content = Vec::new();
    let mut saw_refusal = false;

    let choice = val
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .ok_or_else(|| no_answer("Chat Completions", "choices"))?;
    let raw_finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let is_cut_off = raw_finish_reason.is_some_and(ends_mid_call);

    let msg = choice
        .get("message")
        .filter(|message| message.is_object())
        .ok_or_else(|| no_answer("Chat Completions", "message"))?;
    if let Some(text) = reasoning_text(msg) {
        content.push(ContentBlock::Thinking {
            text: text.to_string(),
            signature: None,
            encrypted: None,
            provider: None,
        });
    }
    if let Some(refusal) = msg.get("refusal").and_then(Value::as_str)
        && !refusal.is_empty()
    {
        saw_refusal = true;
        content.push(ContentBlock::text(refusal));
    }
    push_content(
        &mut content,
        message_content(msg)?,
        kind,
        annotations(msg).collect(),
    );
    let calls = message_tool_calls(msg, is_cut_off)?;
    let saw_tool_call = !calls.is_empty();
    content.extend(calls);

    if is_openrouter && let Some(replay) = ReasoningDetails::from_message(msg).take()? {
        // As the aggregator does: an encrypted value joins the thinking block it follows, and a
        // tool call ends that block even when it is dropped as truncated.
        let called = msg
            .get("tool_calls")
            .and_then(Value::as_array)
            .is_some_and(|calls| calls.iter().any(is_named_call));
        if !called
            && let Some(ContentBlock::Thinking {
                encrypted,
                provider,
                ..
            }) = content.last_mut()
        {
            *encrypted = Some(replay);
            *provider = Some(ProviderKind::Openrouter);
        } else {
            content.push(ContentBlock::Thinking {
                text: String::new(),
                signature: None,
                encrypted: Some(replay),
                provider: Some(ProviderKind::Openrouter),
            });
        }
    }

    let mut finish_reason = if saw_refusal {
        FinishReason::Filtered {
            reason: SafetyCategory::Safety,
        }
    } else {
        map_chat_finish_reason(raw_finish_reason)
    };
    if saw_tool_call && matches!(finish_reason, FinishReason::EndTurn) {
        finish_reason = FinishReason::ToolUse;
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
        usage: USAGE.read(val.get("usage")),
        model_id,
        service_tier: non_empty(val, "service_tier"),
        upstream_route: if is_openrouter {
            parse_openrouter_route(val)
        } else {
            None
        },
    })
}

struct ChatStreamTranslator {
    kind: ProviderKind,
    is_openrouter: bool,
    model: String,
    /// The index, id and arguments so far of the tool call being streamed.
    open_tool: Option<(u64, String, String)>,
    /// The last id of each call that has no name yet, by index.
    early_ids: BTreeMap<u64, String>,
    saw_refusal: bool,
    finish_emitted: bool,
    reasoning_details: ReasoningDetails,
    blocks: StreamBlocks<ChatText>,
    /// What the events have said of the usage and the tier so far.
    usage: StreamUsage,
}

/// The two texts of a message, a block each.
#[derive(Debug, PartialEq)]
enum ChatText {
    Refusal,
    Content,
}

impl ChatStreamTranslator {
    fn new(kind: ProviderKind, model: String) -> Self {
        Self {
            kind,
            is_openrouter: kind == ProviderKind::Openrouter,
            model,
            open_tool: None,
            early_ids: BTreeMap::new(),
            saw_refusal: false,
            finish_emitted: false,
            reasoning_details: ReasoningDetails::default(),
            blocks: StreamBlocks::default(),
            usage: StreamUsage::default(),
        }
    }

    /// The collected `reasoning_details`, once the answer's last block has ended.
    fn push_reasoning_details(
        &mut self,
        chunks: &mut Vec<StreamingChunk>,
    ) -> Result<(), LlmProviderError> {
        if let Some(encrypted) = self.reasoning_details.take()? {
            chunks.push(StreamingChunk::ThinkingEncrypted {
                provider: ProviderKind::Openrouter,
                encrypted,
            });
        }
        Ok(())
    }

    /// `[DONE]`: the stream ends. A call still open closes, and a finish not yet sent goes out.
    fn done(&mut self, chunks: &mut Vec<StreamingChunk>) -> Result<(), LlmProviderError> {
        if self.open_tool.take().is_some() {
            chunks.push(StreamingChunk::ToolUseStop);
        }
        self.push_reasoning_details(chunks)?;
        if !self.finish_emitted {
            self.finish_emitted = true;
            let finish_reason = if self.saw_refusal {
                FinishReason::Filtered {
                    reason: SafetyCategory::Safety,
                }
            } else {
                FinishReason::EndTurn
            };
            chunks.push(StreamingChunk::MessageDelta {
                finish_reason: Some(finish_reason),
                usage: None,
                service_tier: self.usage.service_tier(),
            });
        }
        Ok(())
    }

    fn content_piece(&mut self, piece: ContentPiece, chunks: &mut Vec<StreamingChunk>) {
        match piece {
            ContentPiece::Text(text) => self.blocks.push(chunks, ChatText::Content, &text),
            ContentPiece::Thinking { text, signature } => {
                chunks.push(StreamingChunk::ThinkingDelta { text });
                if let Some(signature) = signature {
                    chunks.push(StreamingChunk::ThinkingSignature {
                        provider: self.kind,
                        signature,
                    });
                }
            }
            ContentPiece::Other(data) => chunks.push(StreamingChunk::ProviderTool {
                provider: self.kind,
                data,
            }),
        }
    }

    /// One entry of a delta's `tool_calls`: a name starts a call unless it continues the open one, with the
    /// last id its index had, and argument pieces go to the open call, which must be the one they name.
    fn tool_call_delta(
        &mut self,
        tc: &Value,
        chunks: &mut Vec<StreamingChunk>,
    ) -> Result<(), LlmProviderError> {
        let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0);
        let tc_id = tc
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let func = called_function(tc)?;
        if let Some(name) = func.and_then(|f| f.get("name")).and_then(Value::as_str)
            && !name.is_empty()
        {
            let same_open = match &self.open_tool {
                Some((open_idx, open_id, _)) if *open_idx == idx => {
                    tc_id.is_none() || tc_id == Some(open_id.as_str())
                }
                _ => false,
            };
            if !same_open {
                if self.open_tool.take().is_some() {
                    chunks.push(StreamingChunk::ToolUseStop);
                }
                let early_id = self.early_ids.remove(&idx);
                let id = tc_id
                    .map(ToOwned::to_owned)
                    .or(early_id)
                    .unwrap_or_else(minted_call_id);
                self.open_tool = Some((idx, id.clone(), String::new()));
                chunks.push(StreamingChunk::ToolUseStart {
                    id,
                    name: name.to_string(),
                    toolset: None,
                    namespace: None,
                });
            }
        } else if let Some(id) = tc_id
            && !matches!(&self.open_tool, Some((open_idx, _, _)) if *open_idx == idx)
        {
            self.early_ids.insert(idx, id.to_owned());
        }
        let args = tool_arguments(func.and_then(|f| f.get("arguments")))?;
        if !args.is_empty() {
            match &mut self.open_tool {
                Some((open_idx, _, open_args)) if *open_idx == idx => open_args.push_str(args),
                _ => return Err(no_open_call()),
            }
            chunks.push(StreamingChunk::ToolUseDelta {
                partial_args: args.to_string(),
            });
        }
        Ok(())
    }

    /// A choice's `finish_reason`: the open call closes unless it was cut off mid-arguments, and the
    /// finish goes out.
    fn finish(
        &mut self,
        fr_str: &str,
        chunks: &mut Vec<StreamingChunk>,
    ) -> Result<(), LlmProviderError> {
        if let Some((_, _, args)) = self.open_tool.take()
            && (!ends_mid_call(fr_str) || serde_json::from_str::<Map<String, Value>>(&args).is_ok())
        {
            chunks.push(StreamingChunk::ToolUseStop);
        }
        self.push_reasoning_details(chunks)?;
        self.finish_emitted = true;
        let finish_reason = if self.saw_refusal {
            FinishReason::Filtered {
                reason: SafetyCategory::Safety,
            }
        } else {
            map_chat_finish_reason(Some(fr_str))
        };
        chunks.push(StreamingChunk::MessageDelta {
            finish_reason: Some(finish_reason),
            usage: None,
            service_tier: self.usage.service_tier(),
        });
        Ok(())
    }
}

impl Translator<StreamingChunk> for ChatStreamTranslator {
    fn usage(&self) -> Option<TokenUsage> {
        self.usage.counts(&USAGE)
    }

    fn translate(&mut self, ev: SseEvent) -> Result<Vec<StreamingChunk>, LlmProviderError> {
        let data = ev.data.trim();
        if data.is_empty() {
            return Ok(Vec::new());
        }
        let mut chunks = Vec::new();
        if data == "[DONE]" {
            self.done(&mut chunks)?;
            return Ok(chunks);
        }

        let val = event_object(data, "Chat")?;
        // Before anything that can fail: an event that fails states its usage too (spec §6.5).
        let usage = val.get("usage").and_then(Value::as_object);
        if let Some(usage) = usage {
            self.usage.add(usage);
        }
        self.usage.name_tier(non_empty(&val, "service_tier"));

        upstream_error(self.kind, val.get("error"), |resp| {
            openai_dialect_error(resp, &self.model)
        })?;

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

        let choice = val
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first());
        if let Some(delta) = choice.and_then(|c| c.get("delta")) {
            if let Some(text) = reasoning_text(delta) {
                chunks.push(StreamingChunk::ThinkingDelta {
                    text: text.to_string(),
                });
            }
            if self.is_openrouter && !self.finish_emitted {
                self.reasoning_details.add_delta(delta);
            }
            if let Some(refusal) = delta.get("refusal").and_then(Value::as_str)
                && !refusal.is_empty()
            {
                self.saw_refusal = true;
                self.blocks.push(&mut chunks, ChatText::Refusal, refusal);
            }
            for piece in message_content(delta)? {
                self.content_piece(piece, &mut chunks);
            }
            chunks.extend(annotations(delta).map(|citation| StreamingChunk::Citation { citation }));
            for tc in delta
                .get("tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                self.tool_call_delta(tc, &mut chunks)?;
            }
            self.blocks.after(&mut chunks, 0);
        }

        if let Some(fr_str) = choice
            .and_then(|c| c.get("finish_reason"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            self.finish(fr_str, &mut chunks)?;
        }

        if let Some(usage) = usage.and_then(|_| self.usage.read(&USAGE)) {
            chunks.push(StreamingChunk::MessageDelta {
                finish_reason: None,
                usage: Some(usage),
                service_tier: self.usage.service_tier(),
            });
        }

        Ok(chunks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decision::DecisionState;

    fn request() -> DecisionRequest {
        DecisionRequest::new(
            "m",
            DecisionState::text("s"),
            vec![crate::decision::Question::yes_no("q", "Q?")],
        )
    }

    #[test]
    fn the_default_base_url_of_openrouter_is_its_own() {
        assert_eq!(OPENROUTER_DEFAULT_BASE_URL, "https://openrouter.ai/api/v1");
    }

    #[test]
    fn only_openrouter_gives_out_a_decider() {
        let openrouter = crate::adapters::openrouter("sk-or-canary").unwrap();
        assert!(openrouter.decider().is_some());
        assert!(openrouter.chat().is_some());
        let compatible = crate::adapters::openai_compatible("http://127.0.0.1:8080", None).unwrap();
        assert!(compatible.decider().is_none());
    }

    #[test]
    fn the_decision_answer_carries_the_cost_and_the_receipt() {
        let body = br#"{"model":"m-1","answers":{"q":{"type":"noul","noul":0.5}},"usage":{"input_tokens":3,"cost":1.1e-7},"id":"gen-dec-1","provider":"P"}"#;
        let response = parse_decision_answer(&request(), body).unwrap();
        assert_eq!(
            response.upstream_route,
            Some(UpstreamRoute {
                settled_cost_usd: Some("0.00000011".into()),
                provider_receipt: Some("gen-dec-1".into()),
            })
        );
        assert_eq!(response.usage.unwrap().vendor["cost"], json!(1.1e-7));
        assert_eq!(response.vendor["id"], json!("gen-dec-1"));
        let system_one = system_one::parse_answer(&request(), body).unwrap();
        assert_eq!(system_one.upstream_route, None);
    }

    #[test]
    fn the_error_message_holds_the_provider_text() {
        let raw = br#"{"error":{"message":"Provider returned error","code":400,"metadata":{"raw":"{\"error\":{\"message\":\"9 prompt tokens exceed max_num_batched_tokens=8\"}}"}}}"#;
        assert_eq!(
            error_message(raw),
            "Provider returned error: 9 prompt tokens exceed max_num_batched_tokens=8"
        );
        assert_eq!(error_message(b"Bad Gateway"), "Bad Gateway");
    }
}
