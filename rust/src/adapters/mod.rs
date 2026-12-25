pub mod anthropic;
mod embeddings;
mod errors;
pub mod gemini;
mod images;
mod multipart;
pub mod openai_chat;
pub(crate) mod openai_decisions;
pub mod openai_responses;
mod provider_options;
mod speech;
pub mod system_one;
mod transcription;

pub(crate) use errors::{openai_dialect_error, upstream_error};

use crate::adapters::errors::is_openai_quota_code;
use crate::credential::ProviderCredential;
use crate::egress::parse_unsigned;
use crate::error::{LlmProviderError, RateLimitReason};
use crate::profile::{ProviderKind, ProviderProfile, ProviderProfileParams};
use crate::provider::{ClientOptions, Provider};
use crate::types::{
    Citation, ContentBlock, MediaSource, Message, ModelInfo, ReasoningEffort, Role, StreamingChunk,
    TokenUsage, UserLocation,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use url::form_urlencoded;

/// `value` as JSON text with the keys of every object in code-point order (`spec/v0.3.md` §7). A `Map` keeps
/// the order its entries came in, as this crate turns on `serde_json`'s `preserve_order` for the schemas of a request.
pub(crate) fn canonical_json(value: impl Into<Value>) -> String {
    let mut sorted = value.into();
    sorted.sort_all_objects();
    sorted.to_string()
}

/// The largest token count a vendor body can carry exactly in every language: 2^53 − 1, the
/// I-JSON interoperable range (RFC 7493 §2.2). A larger count is unreported (spec §7).
pub(crate) const MAX_TOKEN_COUNT: u64 = (1 << 53) - 1;

/// Takes a key out of an object and keeps the order of the others, whether `serde_json` keeps an order or sorts.
pub(crate) fn take_key(object: &mut Map<String, Value>, key: &str) -> Option<Value> {
    let value = object.get_mut(key).map(Value::take)?;
    object.retain(|name, _| name != key);
    Some(value)
}

/// Takes the token counts of `next`, the later of two `usage` objects of one stream, into `counts`: a
/// count it leaves out, or that is no token count, keeps its earlier value (spec §7).
pub(crate) fn merge_counts(counts: &mut Map<String, Value>, next: &Map<String, Value>) {
    for (name, value) in next {
        if let Some(nested) = value.as_object() {
            let mut held = match counts.remove(name) {
                Some(Value::Object(held)) => held,
                _ => Map::new(),
            };
            merge_counts(&mut held, nested);
            counts.insert(name.clone(), Value::Object(held));
        } else if token_count(value).is_some() {
            counts.insert(name.clone(), value.clone());
        }
    }
}

/// Takes the fields of `next`, the later of two `usage` objects of one stream, into `fields`: a value replaces the
/// earlier one of its name, `null` replaces nothing, and an object is read together with the earlier one (spec §7).
fn merge_fields(fields: &mut Map<String, Value>, next: &Map<String, Value>) {
    for (name, value) in next {
        match (fields.get_mut(name), value) {
            (Some(Value::Object(held)), Value::Object(nested)) => merge_fields(held, nested),
            (Some(_), Value::Null) => {}
            _ => {
                fields.insert(name.clone(), value.clone());
            }
        }
    }
}

/// How a provider's `usage` of a chat answer is read.
pub(crate) struct UsageForm {
    pub(crate) counts: fn(&Map<String, Value>) -> Option<TokenUsage>,
    /// The fields that a count or the service tier is read from, which `vendor` leaves out (spec §2.4): a whole field,
    /// or with names the ones of an object.
    pub(crate) named: &'static [(&'static str, &'static [&'static str])],
}

impl UsageForm {
    /// The counts of a `usage`; `None` when it has none.
    pub(crate) fn counts(&self, usage: Option<&Value>) -> Option<TokenUsage> {
        (self.counts)(usage?.as_object()?)
    }

    /// The counts of a `usage` with its `vendor`; `None` when it has no count.
    pub(crate) fn read(&self, usage: Option<&Value>) -> Option<TokenUsage> {
        let usage = usage?.as_object()?;
        self.with_vendor(usage, usage)
    }

    fn with_vendor(
        &self,
        counts: &Map<String, Value>,
        fields: &Map<String, Value>,
    ) -> Option<TokenUsage> {
        let mut usage = (self.counts)(counts)?;
        for (name, value) in fields {
            let kept = match self.named.iter().find(|(named, _)| named == name) {
                None => Some(value.clone()),
                Some((_, inner)) => value.as_object().and_then(|object| {
                    let rest: Map<_, _> = object
                        .iter()
                        .filter(|(key, _)| !inner.is_empty() && !inner.contains(&key.as_str()))
                        .map(|(key, value)| (key.clone(), value.clone()))
                        .collect();
                    (!rest.is_empty()).then_some(Value::Object(rest))
                }),
            };
            if let Some(value) = kept {
                usage.vendor.insert(name.clone(), value);
            }
        }
        Some(usage)
    }
}

/// What the events of one chat stream have said of its usage and its service tier so far.
#[derive(Default)]
pub(crate) struct StreamUsage {
    counts: Map<String, Value>,
    fields: Map<String, Value>,
    service_tier: Option<String>,
}

impl StreamUsage {
    /// Reads a later `usage` object together with the earlier ones.
    pub(crate) fn add(&mut self, usage: &Map<String, Value>) {
        merge_counts(&mut self.counts, usage);
        merge_fields(&mut self.fields, usage);
    }

    /// Notes the tier an event names; an event that names none leaves the earlier one.
    pub(crate) fn name_tier(&mut self, service_tier: Option<String>) {
        if service_tier.is_some() {
            self.service_tier = service_tier;
        }
    }

    pub(crate) fn service_tier(&self) -> Option<String> {
        self.service_tier.clone()
    }

    pub(crate) fn counts(&self, form: &UsageForm) -> Option<TokenUsage> {
        (form.counts)(&self.counts)
    }

    pub(crate) fn read(&self, form: &UsageForm) -> Option<TokenUsage> {
        form.with_vendor(&self.counts, &self.fields)
    }
}

/// A vendor usage count: a non-negative integer up to [`MAX_TOKEN_COUNT`], else unreported.
pub(crate) fn token_count(v: &serde_json::Value) -> Option<u64> {
    v.as_u64().filter(|n| *n <= MAX_TOKEN_COUNT)
}

/// The count `name` of the object `object` of a `usage`.
pub(crate) fn count_in(usage: &Map<String, Value>, object: &str, name: &str) -> Option<u64> {
    usage.get(object)?.get(name).and_then(token_count)
}

/// A total of the vendor usage counts that are reported, at most [`MAX_TOKEN_COUNT`]; `None` when none of
/// them is (spec §2.4, §7).
pub(crate) fn token_sum(counts: &[Option<u64>]) -> Option<u64> {
    counts
        .iter()
        .flatten()
        .copied()
        .reduce(u64::saturating_add)
        .map(|sum| sum.min(MAX_TOKEN_COUNT))
}

/// The counts of a `usage`; `None` when it has none (spec §7).
pub(crate) fn reported(usage: TokenUsage) -> Option<TokenUsage> {
    (usage != TokenUsage::default()).then_some(usage)
}

/// Constructs the concrete `Provider` for any validated `ProviderProfile` and optional
/// `ProviderCredential`, failing closed on incompatible credential kinds.
pub fn create_provider(
    profile: ProviderProfile,
    credential: Option<ProviderCredential>,
    mut options: ClientOptions,
) -> Result<Arc<dyn Provider>, LlmProviderError> {
    let observer = options.observer.take();
    let provider = build_provider(profile, credential, options)?;
    Ok(match observer {
        Some(observer) => crate::observer::observed(provider, observer),
        None => provider,
    })
}

fn build_provider(
    profile: ProviderProfile,
    credential: Option<ProviderCredential>,
    options: ClientOptions,
) -> Result<Arc<dyn Provider>, LlmProviderError> {
    match profile.kind() {
        ProviderKind::Openai => Ok(Arc::new(openai_responses::OpenAiResponsesProvider::new(
            profile, credential, options,
        )?)),
        ProviderKind::OpenaiCompatible => Ok(Arc::new(
            openai_chat::OpenAiChatProvider::new_compatible(profile, credential, options)?,
        )),
        ProviderKind::Openrouter => Ok(Arc::new(openai_chat::OpenAiChatProvider::new_openrouter(
            profile, credential, options,
        )?)),
        ProviderKind::Gemini => Ok(Arc::new(gemini::GeminiProvider::new(
            profile, credential, options,
        )?)),
        ProviderKind::Anthropic => Ok(Arc::new(anthropic::AnthropicProvider::new(
            profile, credential, options,
        )?)),
        ProviderKind::SystemOne => Ok(Arc::new(system_one::SystemOneProvider::new(
            profile, credential, options,
        )?)),
    }
}

/// Direct factory for OpenAI (Responses API) with default options.
pub fn openai(api_key: impl Into<String>) -> Result<Arc<dyn Provider>, LlmProviderError> {
    openai_with(api_key, None, ClientOptions::default())
}

/// Direct factory for OpenAI (Responses API) with optional base URL override and client options.
pub fn openai_with(
    api_key: impl Into<String>,
    base_url: Option<String>,
    options: ClientOptions,
) -> Result<Arc<dyn Provider>, LlmProviderError> {
    let mut params = ProviderProfileParams::new("openai", ProviderKind::Openai);
    if let Some(url) = base_url {
        params = params.with_base_url(url);
    }
    let profile =
        ProviderProfile::new(params).map_err(|e| LlmProviderError::configuration(e.to_string()))?;
    let cred = ProviderCredential::api_key(api_key)?;
    create_provider(profile, Some(cred), options)
}

/// Direct factory for Google Gemini (Developer API) with default options.
pub fn gemini(api_key: impl Into<String>) -> Result<Arc<dyn Provider>, LlmProviderError> {
    gemini_with(api_key, None, ClientOptions::default())
}

/// Direct factory for Google Gemini (Developer API) with optional base URL override and options.
pub fn gemini_with(
    api_key: impl Into<String>,
    base_url: Option<String>,
    options: ClientOptions,
) -> Result<Arc<dyn Provider>, LlmProviderError> {
    let mut params = ProviderProfileParams::new("gemini", ProviderKind::Gemini);
    if let Some(url) = base_url {
        params = params.with_base_url(url);
    }
    let profile =
        ProviderProfile::new(params).map_err(|e| LlmProviderError::configuration(e.to_string()))?;
    let cred = ProviderCredential::api_key(api_key)?;
    create_provider(profile, Some(cred), options)
}

/// Direct factory for Google Gemini on Vertex AI (`gcp_adc`; requires non-empty `access_token`).
pub fn gemini_vertex(
    project: impl Into<String>,
    location: impl Into<String>,
    access_token: impl Into<String>,
) -> Result<Arc<dyn Provider>, LlmProviderError> {
    gemini_vertex_with(
        project,
        location,
        access_token,
        None,
        ClientOptions::default(),
    )
}

/// Direct factory for Google Gemini on Vertex AI with optional base URL override and options.
pub fn gemini_vertex_with(
    project: impl Into<String>,
    location: impl Into<String>,
    access_token: impl Into<String>,
    base_url: Option<String>,
    options: ClientOptions,
) -> Result<Arc<dyn Provider>, LlmProviderError> {
    let token = access_token.into();
    if token.trim().is_empty() {
        return Err(LlmProviderError::configuration(
            "gemini_vertex requires a non-empty access_token",
        ));
    }
    let mut params = ProviderProfileParams::new("gemini-vertex", ProviderKind::Gemini);
    if let Some(url) = base_url {
        params = params.with_base_url(url);
    }
    let profile =
        ProviderProfile::new(params).map_err(|e| LlmProviderError::configuration(e.to_string()))?;
    let cred = ProviderCredential::gcp_adc(project, location, Some(token))?;
    create_provider(profile, Some(cred), options)
}

/// Direct factory for Anthropic (Messages API) with default options.
pub fn anthropic(api_key: impl Into<String>) -> Result<Arc<dyn Provider>, LlmProviderError> {
    anthropic_with(api_key, None, ClientOptions::default())
}

/// Direct factory for Anthropic (Messages API) with optional base URL override and options.
pub fn anthropic_with(
    api_key: impl Into<String>,
    base_url: Option<String>,
    options: ClientOptions,
) -> Result<Arc<dyn Provider>, LlmProviderError> {
    let mut params = ProviderProfileParams::new("anthropic", ProviderKind::Anthropic);
    if let Some(url) = base_url {
        params = params.with_base_url(url);
    }
    let profile =
        ProviderProfile::new(params).map_err(|e| LlmProviderError::configuration(e.to_string()))?;
    let cred = ProviderCredential::api_key(api_key)?;
    create_provider(profile, Some(cred), options)
}

/// Direct factory for OpenRouter with default options.
pub fn openrouter(api_key: impl Into<String>) -> Result<Arc<dyn Provider>, LlmProviderError> {
    openrouter_with(api_key, None, ClientOptions::default())
}

/// Direct factory for OpenRouter with optional base URL override and options.
pub fn openrouter_with(
    api_key: impl Into<String>,
    base_url: Option<String>,
    options: ClientOptions,
) -> Result<Arc<dyn Provider>, LlmProviderError> {
    let mut params = ProviderProfileParams::new("openrouter", ProviderKind::Openrouter);
    if let Some(url) = base_url {
        params = params.with_base_url(url);
    }
    let profile =
        ProviderProfile::new(params).map_err(|e| LlmProviderError::configuration(e.to_string()))?;
    let cred = ProviderCredential::api_key(api_key)?;
    create_provider(profile, Some(cred), options)
}

/// Direct factory for OpenAI-compatible endpoints (optional `api_key` allowed only on loopback).
pub fn openai_compatible(
    base_url: impl Into<String>,
    api_key: Option<String>,
) -> Result<Arc<dyn Provider>, LlmProviderError> {
    openai_compatible_with(base_url, api_key, ClientOptions::default())
}

/// Direct factory for OpenAI-compatible endpoints with custom client options.
pub fn openai_compatible_with(
    base_url: impl Into<String>,
    api_key: Option<String>,
    options: ClientOptions,
) -> Result<Arc<dyn Provider>, LlmProviderError> {
    let params = ProviderProfileParams::new("openai-compatible", ProviderKind::OpenaiCompatible)
        .with_base_url(base_url);
    let cred = match api_key {
        Some(key) => Some(ProviderCredential::api_key(key)?),
        None => None,
    };
    let profile =
        ProviderProfile::new(params).map_err(|e| LlmProviderError::configuration(e.to_string()))?;
    create_provider(profile, cred, options)
}

/// Direct factory for TypeSafe's System One decisions (spec §7.6) at `https://api.typesafe.ai`, with default
/// options. A `system_one` provider gives out a [`Decider`](crate::Decider) and no chat.
pub fn system_one(api_key: impl Into<String>) -> Result<Arc<dyn Provider>, LlmProviderError> {
    system_one_with(Some(api_key.into()), None, ClientOptions::default())
}

/// Direct factory for a System One server: TypeSafe's without a `base_url`, or one that speaks its protocol,
/// such as a local server. Without an `api_key` the `base_url` must be an exact loopback address. An
/// `oauth_bearer` token goes through [`create_provider`], as for the other kinds that take one.
pub fn system_one_with(
    api_key: Option<String>,
    base_url: Option<String>,
    options: ClientOptions,
) -> Result<Arc<dyn Provider>, LlmProviderError> {
    let mut params = ProviderProfileParams::new("system-one", ProviderKind::SystemOne);
    if let Some(url) = base_url {
        params = params.with_base_url(url);
    }
    let cred = match api_key {
        Some(key) => Some(ProviderCredential::api_key(key)?),
        None => None,
    };
    let profile =
        ProviderProfile::new(params).map_err(|e| LlmProviderError::configuration(e.to_string()))?;
    create_provider(profile, cred, options)
}

/// Direct factory for Azure OpenAI (Chat Completions + `/openai/models`).
pub fn azure_openai(
    endpoint: impl Into<String>,
    deployment: impl Into<String>,
    api_version: impl Into<String>,
    api_key: impl Into<String>,
) -> Result<Arc<dyn Provider>, LlmProviderError> {
    azure_openai_with(
        endpoint,
        deployment,
        api_version,
        api_key,
        ClientOptions::default(),
    )
}

/// Direct factory for Azure OpenAI with custom client options.
pub fn azure_openai_with(
    endpoint: impl Into<String>,
    deployment: impl Into<String>,
    api_version: impl Into<String>,
    api_key: impl Into<String>,
    options: ClientOptions,
) -> Result<Arc<dyn Provider>, LlmProviderError> {
    let mut params = ProviderProfileParams::new("azure-openai", ProviderKind::OpenaiCompatible)
        .with_base_url(endpoint);
    params.deployment = Some(deployment.into());
    params.api_version = Some(api_version.into());
    let profile =
        ProviderProfile::new(params).map_err(|e| LlmProviderError::configuration(e.to_string()))?;
    let cred = ProviderCredential::api_key(api_key)?;
    create_provider(profile, Some(cred), options)
}

pub(crate) fn encode_query_value(value: &str) -> String {
    form_urlencoded::byte_serialize(value.as_bytes()).collect()
}

pub(crate) fn parse_openai_models_list(
    kind: ProviderKind,
    raw_body: &[u8],
) -> Result<Vec<ModelInfo>, LlmProviderError> {
    let val: Value = serde_json::from_slice(raw_body)
        .map_err(|e| LlmProviderError::parse(format!("invalid models list JSON: {e}")))?;
    upstream_error(kind, val.get("error"), |resp| {
        openai_dialect_error(resp, "")
    })?;
    let data = val
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| LlmProviderError::parse("models list response missing 'data' array"))?;
    let mut models = Vec::with_capacity(data.len());
    for item in data {
        let obj = item
            .as_object()
            .ok_or_else(|| LlmProviderError::parse("models list entry must be an object"))?;
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| LlmProviderError::parse("models list entry missing non-empty 'id'"))?;
        let mut info = ModelInfo {
            id: id.to_string(),
            ..ModelInfo::default()
        };
        if kind == ProviderKind::Openrouter {
            let parameters = obj.get("supported_parameters").and_then(Value::as_array);
            let has = |name: &str| parameters.map(|p| p.iter().any(|v| v.as_str() == Some(name)));
            info.display_name = obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            info.context_window = obj.get("context_length").and_then(token_count);
            info.max_output = item
                .pointer("/top_provider/max_completion_tokens")
                .and_then(token_count);
            info.input_modalities =
                openrouter_modalities(item.pointer("/architecture/input_modalities"));
            info.output_modalities =
                openrouter_modalities(item.pointer("/architecture/output_modalities"));
            info.reasoning_efforts = item
                .pointer("/reasoning/supported_efforts")
                .and_then(Value::as_array)
                .map(|levels| {
                    levels
                        .iter()
                        .filter_map(|v| ReasoningEffort::deserialize(v).ok())
                        .collect()
                });
            info.tool_use = has("tools");
            info.structured_outputs = has("structured_outputs");
        }
        models.push(info);
    }
    Ok(models)
}

/// OpenRouter's kinds of data under their standard names (spec §7.1), in its order.
fn openrouter_modalities(value: Option<&Value>) -> Option<Vec<String>> {
    let names = value?.as_array()?.iter().filter_map(Value::as_str);
    Some(
        names
            .map(|name| if name == "file" { "document" } else { name }.to_string())
            .collect(),
    )
}

/// The filename OpenAI is sent for a document that has none: it refuses file data without one.
pub(crate) const DEFAULT_DOCUMENT_NAME: &str = "document.pdf";

/// The output of a tool result in an OpenAI dialect: the text, wrapped when it is an error, and the
/// media after it (spec §7, "Images and documents in a tool result").
pub(crate) fn tool_result_output(
    output: &str,
    is_error: bool,
    text_type: &str,
    media: impl Iterator<Item = Value>,
) -> Value {
    let text = if is_error {
        json!({ "error": output }).to_string()
    } else {
        output.to_owned()
    };
    text_and_media(text, text_type, media)
}

/// `text` as a plain string without media, otherwise a list: the text, when there is any, then the
/// media.
pub(crate) fn text_and_media(
    text: String,
    text_type: &str,
    media: impl Iterator<Item = Value>,
) -> Value {
    let mut media = media.peekable();
    if media.peek().is_none() {
        return Value::String(text);
    }
    let first = (!text.is_empty()).then(|| json!({ "type": text_type, "text": text }));
    Value::Array(first.into_iter().chain(media).collect())
}

/// A source as the one string the OpenAI wires take: a data URL, or the URL itself.
pub(crate) fn media_url(source: &MediaSource) -> String {
    match source {
        MediaSource::Base64 { media_type, data } => format!("data:{media_type};base64,{data}"),
        MediaSource::Url { url } => url.clone(),
    }
}

/// The token of an MCP server's `authorization`, which pre-flight has checked is `oauth_bearer`.
pub(crate) fn mcp_token(credential: &ProviderCredential) -> Result<&str, LlmProviderError> {
    credential.expose_oauth_bearer().ok_or_else(|| {
        LlmProviderError::configuration(
            "an MCP server's authorization must be an oauth_bearer credential",
        )
    })
}

/// A location as Anthropic, OpenAI and OpenRouter take it.
pub(crate) fn wire_location(location: &UserLocation) -> Value {
    let mut wire = Map::new();
    wire.insert("type".into(), "approximate".into());
    for (name, value) in [
        ("city", &location.city),
        ("region", &location.region),
        ("country", &location.country),
        ("timezone", &location.timezone),
    ] {
        if let Some(value) = value {
            wire.insert(name.into(), value.as_str().into());
        }
    }
    Value::Object(wire)
}

/// Adds `name` to a wire object when the option is set.
pub(crate) fn put<T: Into<Value> + Clone>(
    tool: &mut Map<String, Value>,
    name: &str,
    value: Option<&T>,
) {
    if let Some(value) = value {
        tool.insert(name.into(), value.clone().into());
    }
}

/// Tool arguments as a vendor sends them, JSON inside a string: `null` or nothing is empty, and
/// anything else is `parse` (spec §7).
pub(crate) fn tool_arguments(value: Option<&Value>) -> Result<&str, LlmProviderError> {
    match value {
        None | Some(Value::Null) => Ok(""),
        Some(Value::String(args)) => Ok(args),
        Some(_) => Err(LlmProviderError::parse("tool arguments must be a string")),
    }
}

/// A piece of tool arguments for a call that has ended or never started (spec §7).
pub(crate) fn no_open_call() -> LlmProviderError {
    LlmProviderError::parse("a piece of tool arguments for a call that is not open")
}

/// A string field that is present and not empty.
pub(crate) fn non_empty(obj: &Value, name: &str) -> Option<String> {
    obj.get(name)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

/// `start_index` and `end_index`, kept only together and in order (spec §7).
pub(crate) fn citation_span(obj: &Value) -> Option<(u64, u64)> {
    let place = |name| obj.get(name).and_then(token_count);
    place("start_index")
        .zip(place("end_index"))
        .filter(|(start, end)| start < end)
}

/// A `url_citation` object of the OpenAI wires, `None` without a URL (spec §7).
pub(crate) fn url_citation(obj: &Value) -> Option<Citation> {
    let span = citation_span(obj);
    Some(Citation {
        url: Some(non_empty(obj, "url")?),
        title: non_empty(obj, "title"),
        cited_text: non_empty(obj, "content"),
        start: span.map(|(start, _)| start),
        end: span.map(|(_, end)| end),
        ..Citation::default()
    })
}

/// Keeps apart the text blocks of a stream that follow each other directly, and its thinking blocks:
/// it knows which block the last text or thinking came from, until another kind ends it (spec §7).
#[derive(Debug)]
pub(crate) struct StreamBlocks<K> {
    text: Option<K>,
    thinking: Option<u64>,
}

impl<K> Default for StreamBlocks<K> {
    fn default() -> Self {
        Self {
            text: None,
            thinking: None,
        }
    }
}

impl<K: PartialEq> StreamBlocks<K> {
    /// Adds text of the block `key`, after a `text_stop` when another text block is still open.
    pub(crate) fn push(&mut self, chunks: &mut Vec<StreamingChunk>, key: K, text: &str) {
        self.push_in_phase(chunks, key, text, None);
    }

    /// Adds text as `push` does, with the `phase` of its block.
    pub(crate) fn push_in_phase(
        &mut self,
        chunks: &mut Vec<StreamingChunk>,
        key: K,
        text: &str,
        phase: Option<String>,
    ) {
        self.close_text(chunks);
        if self.text.as_ref().is_some_and(|open| *open != key) {
            chunks.push(StreamingChunk::TextStop);
        }
        self.text = Some(key);
        chunks.push(StreamingChunk::TextDelta {
            text: text.to_string(),
            phase,
        });
    }

    pub(crate) fn is_open(&self, key: &K) -> bool {
        self.text.as_ref() == Some(key)
    }

    /// Leaves no text open when a chunk of another kind follows the last text among the event's
    /// `chunks`.
    fn close_text(&mut self, chunks: &[StreamingChunk]) {
        for chunk in chunks.iter().rev() {
            match chunk {
                StreamingChunk::TextDelta { .. } => return,
                StreamingChunk::ThinkingDelta { .. }
                | StreamingChunk::ThinkingSignature { .. }
                | StreamingChunk::ThinkingEncrypted { .. }
                | StreamingChunk::RedactedThinking { .. }
                | StreamingChunk::ProviderTool { .. }
                | StreamingChunk::ToolUseStart { .. } => {
                    self.text = None;
                    return;
                }
                StreamingChunk::TextSignature { .. }
                | StreamingChunk::TextStop
                | StreamingChunk::ThinkingStop
                | StreamingChunk::Citation { .. }
                | StreamingChunk::ToolUseDelta { .. }
                | StreamingChunk::ToolUseSignature { .. }
                | StreamingChunk::ToolUseStop
                | StreamingChunk::MessageDelta { .. }
                | StreamingChunk::ModelId { .. }
                | StreamingChunk::UpstreamRoute { .. } => {}
            }
        }
    }

    /// Looks at the chunks of one event, whose thinking is of the block `thinking`: a
    /// `thinking_stop` goes before it when another thinking block is still open, and a chunk of
    /// another kind leaves no block open.
    pub(crate) fn after(&mut self, chunks: &mut Vec<StreamingChunk>, thinking: u64) {
        self.close_text(chunks);
        let mut stop_at = None;
        for (at, chunk) in chunks.iter().enumerate() {
            match chunk {
                StreamingChunk::ThinkingDelta { .. }
                | StreamingChunk::ThinkingSignature { .. }
                | StreamingChunk::ThinkingEncrypted { .. } => {
                    if self.thinking.is_some_and(|open| open != thinking) {
                        stop_at = Some(at);
                    }
                    self.thinking = Some(thinking);
                }
                StreamingChunk::RedactedThinking { .. }
                | StreamingChunk::ProviderTool { .. }
                | StreamingChunk::ToolUseStart { .. }
                | StreamingChunk::TextDelta { .. } => self.thinking = None,
                StreamingChunk::TextSignature { .. }
                | StreamingChunk::TextStop
                | StreamingChunk::ThinkingStop
                | StreamingChunk::Citation { .. }
                | StreamingChunk::ToolUseDelta { .. }
                | StreamingChunk::ToolUseSignature { .. }
                | StreamingChunk::ToolUseStop
                | StreamingChunk::MessageDelta { .. }
                | StreamingChunk::ModelId { .. }
                | StreamingChunk::UpstreamRoute { .. } => {}
            }
        }
        if let Some(at) = stop_at {
            chunks.insert(at, StreamingChunk::ThinkingStop);
        }
    }
}

/// The text of each opening `system` message, and the messages from the first `user` or `assistant` message
/// on, which hold the later `system` messages in their places (`spec/v0.3.md` §2.4). Every `system` message
/// holds text alone.
pub(crate) fn split_opening_system(
    messages: &[Message],
) -> Result<(Vec<String>, &[Message]), LlmProviderError> {
    let start = messages
        .iter()
        .position(|msg| msg.role != Role::System)
        .unwrap_or(messages.len());
    let (opening, conversation) = messages.split_at(start);
    for msg in conversation.iter().filter(|msg| msg.role == Role::System) {
        system_text(msg)?;
    }
    let texts = opening.iter().map(system_text).collect::<Result<_, _>>()?;
    Ok((texts, conversation))
}

/// The text blocks of a `system` message, joined; any other block is refused.
fn system_text(msg: &Message) -> Result<String, LlmProviderError> {
    let mut buf = String::new();
    for block in &msg.content {
        match block {
            ContentBlock::Text { text, .. } => buf.push_str(text),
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
    Ok(buf)
}

/// Percent-encodes a single URL path segment per RFC 3986 unreserved characters so
/// caller-controlled model/deployment names cannot inject path traversal or query delimiters.
pub(crate) fn encode_path_segment(segment: &str) -> String {
    if segment == "." {
        return "%2E".to_string();
    }
    if segment == ".." {
        return "%2E%2E".to_string();
    }
    let mut out = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(byte as char);
        } else {
            use std::fmt::Write;
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

/// The `reason` of a `429` (`spec/v0.3.md` §6.2.4): `quota` when the error body says the account's
/// credit, spend or billing limit is reached, else `rate`. A body that is not JSON, or lacks the
/// vendor's field, gives `rate`.
pub fn rate_limit_reason(kind: ProviderKind, body: &[u8]) -> RateLimitReason {
    let parsed = || serde_json::from_slice::<Value>(body).ok();
    let quota = match kind {
        ProviderKind::Openai | ProviderKind::OpenaiCompatible => parsed().is_some_and(|v| {
            v.pointer("/error/code")
                .and_then(Value::as_str)
                .is_some_and(is_openai_quota_code)
        }),
        ProviderKind::Anthropic => parsed().is_some_and(|v| {
            v.pointer("/error/details/error_code")
                .and_then(Value::as_str)
                == Some("enforced_spend_limit_reached")
        }),
        ProviderKind::Gemini => parsed().is_some_and(|v| gemini_quota(&v)),
        ProviderKind::Openrouter | ProviderKind::SystemOne => false,
    };
    if quota {
        RateLimitReason::Quota
    } else {
        RateLimitReason::Rate
    }
}

const GEMINI_QUOTA_FAILURE: &str = "type.googleapis.com/google.rpc.QuotaFailure";
const GEMINI_RETRY_INFO: &str = "type.googleapis.com/google.rpc.RetryInfo";
/// The `limit_source`s of an OpenRouter `429` whose limit resets at the next full minute.
const OPENROUTER_MINUTE_LIMITS: [&str; 2] =
    ["openrouter_free_tier_per_minute", "openrouter_new_account"];
/// The largest protobuf `Duration`, in seconds.
const MAX_PROTO_DURATION_SECONDS: u64 = 315_576_000_000;

/// The entries of a Google error body's `error.details[]` with this `@type`.
fn google_details<'a>(body: &'a Value, type_url: &'a str) -> impl Iterator<Item = &'a Value> {
    body.pointer("/error/details")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(move |d| d.get("@type").and_then(Value::as_str) == Some(type_url))
}

/// A Gemini `429` is a quota when a `QuotaFailure` violation names the daily quota (`quotaId`
/// containing `PerDay`) or a quota of `"0"` for the model on the caller's tier (spec §6.2.4).
fn gemini_quota(body: &Value) -> bool {
    google_details(body, GEMINI_QUOTA_FAILURE)
        .filter_map(|d| d.get("violations").and_then(Value::as_array))
        .flatten()
        .any(|v| {
            v.get("quotaId")
                .and_then(Value::as_str)
                .is_some_and(|id| id.contains("PerDay"))
                || v.get("quotaValue").and_then(Value::as_str) == Some("0")
        })
}

/// The delay hint a `429`'s body gives when its headers give none (spec §6.2.4): a Gemini
/// `RetryInfo.retryDelay` on a rate limit, rounded up to whole milliseconds, or the time from `now`
/// until a per-minute limit of OpenRouter resets. Everything else gives none.
pub fn body_delay_hint(kind: ProviderKind, body: &[u8], now: SystemTime) -> Option<Duration> {
    match kind {
        ProviderKind::Gemini => {
            let body = serde_json::from_slice::<Value>(body).ok()?;
            if gemini_quota(&body) {
                return None;
            }
            let delay = google_details(&body, GEMINI_RETRY_INFO)
                .next()?
                .get("retryDelay")?
                .as_str()?;
            parse_proto_duration(delay)
        }
        ProviderKind::Openrouter => {
            let body = serde_json::from_slice::<Value>(body).ok()?;
            let metadata = body.pointer("/error/metadata")?;
            if !OPENROUTER_MINUTE_LIMITS.contains(&metadata.get("limit_source")?.as_str()?) {
                return None;
            }
            let reset = metadata.pointer("/headers/X-RateLimit-Reset")?.as_str()?;
            let now = now.duration_since(UNIX_EPOCH).ok()?.as_millis();
            let wait = u128::from(parse_unsigned(reset)?).checked_sub(now)?;
            (wait > 0).then(|| Duration::from_millis(u64::try_from(wait).unwrap_or(u64::MAX)))
        }
        ProviderKind::Openai
        | ProviderKind::OpenaiCompatible
        | ProviderKind::Anthropic
        | ProviderKind::SystemOne => None,
    }
}

/// A protobuf JSON duration (`"39s"`, `"39.844676573s"`): whole seconds in ASCII digits, an
/// optional `.` and one to nine digits, then `s`; at most the protobuf range. Rounded up to whole
/// milliseconds.
fn parse_proto_duration(text: &str) -> Option<Duration> {
    let number = text.strip_suffix('s')?;
    let (whole, fraction) = match number.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (number, None),
    };
    if whole.is_empty() || !whole.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let seconds = whole
        .parse::<u64>()
        .ok()
        .filter(|s| *s <= MAX_PROTO_DURATION_SECONDS)?;
    let nanos = match fraction {
        None => 0,
        Some(f) if (1..=9).contains(&f.len()) && f.bytes().all(|b| b.is_ascii_digit()) => {
            format!("{f:0<9}").parse::<u64>().ok()?
        }
        Some(_) => return None,
    };
    let millis = seconds * 1000 + nanos.div_ceil(1_000_000);
    Some(Duration::from_millis(millis))
}

/// An SSE event's data as the JSON object it must be (spec §7).
pub(crate) fn event_object(data: &str, what: &str) -> Result<Value, LlmProviderError> {
    let event: Value = serde_json::from_str(data)
        .map_err(|e| LlmProviderError::parse(format!("invalid {what} SSE JSON: {e}")))?;
    if event.is_object() {
        Ok(event)
    } else {
        Err(LlmProviderError::parse(format!(
            "a {what} SSE event is not a JSON object"
        )))
    }
}

/// The error of a `2xx` answer that lacks the field its content is in (spec §7).
pub(crate) fn no_answer(what: &str, field: &str) -> LlmProviderError {
    LlmProviderError::parse(format!("the {what} answer has no {field}"))
}

/// One entry of an answer's content, as `what` calls it: the object it must be (spec §7).
pub(crate) fn json_entry<'a>(
    entry: Option<&'a Value>,
    what: &str,
) -> Result<&'a Map<String, Value>, LlmProviderError> {
    entry
        .and_then(Value::as_object)
        .ok_or_else(|| LlmProviderError::parse(format!("{what} is not a JSON object")))
}

/// An entry that must state its type, and that type.
pub(crate) fn typed_entry<'a>(
    entry: Option<&'a Value>,
    what: &str,
) -> Result<(&'a Map<String, Value>, &'a str), LlmProviderError> {
    let object = json_entry(entry, what)?;
    let kind = object
        .get("type")
        .and_then(Value::as_str)
        .filter(|kind| !kind.is_empty())
        .ok_or_else(|| LlmProviderError::parse(format!("{what} has no type")))?;
    Ok((object, kind))
}

/// The JSON object an answer about `what` must be.
pub(crate) fn json_object(raw: &[u8], what: &str) -> Result<Value, LlmProviderError> {
    let answer: Value = serde_json::from_slice(raw)
        .map_err(|e| LlmProviderError::parse(format!("invalid {what} JSON: {e}")))?;
    if answer.is_object() {
        Ok(answer)
    } else {
        Err(LlmProviderError::parse(format!(
            "the {what} answer is not a JSON object"
        )))
    }
}

/// The seconds of a protobuf JSON duration, as written.
pub(crate) fn parse_proto_seconds(text: &str) -> Option<f64> {
    parse_proto_duration(text)?;
    text.strip_suffix('s')?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::encode_path_segment;

    #[test]
    fn encode_path_segment_handles_dot_segments_and_reserved_bytes() {
        assert_eq!(encode_path_segment("."), "%2E");
        assert_eq!(encode_path_segment(".."), "%2E%2E");
        assert_eq!(encode_path_segment("gemini-3.8-flash"), "gemini-3.8-flash");
        assert_eq!(encode_path_segment("gpt-6.2-sol"), "gpt-6.2-sol");
        assert_eq!(encode_path_segment("../secret?x=1"), "..%2Fsecret%3Fx%3D1");
    }
}
