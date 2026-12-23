//! `embed` for every adapter that has it (`spec/v0.3.md` §7.2): the pre-flight, the request bodies and
//! the answer, which is read without building a JSON value for each number.

use crate::adapters::errors::with_provider_message;
use crate::adapters::gemini::classify_gemini_error;
use crate::adapters::openai_chat::parse_openrouter_route;
use crate::adapters::provider_options::with_options;
use crate::adapters::{openai_dialect_error, token_count, upstream_error};
use crate::egress::ErrorResponse;
use crate::error::LlmProviderError;
use crate::profile::ProviderKind;
use crate::provider::check_json_depth;
use crate::types::{EmbeddingRequest, EmbeddingResponse, EmbeddingUsage, MAX_COUNT};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde::de::{DeserializeSeed, Deserializer, Error as _, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value, json};
use std::fmt;
use tokio_util::sync::CancellationToken;

/// The checks before any HTTP call, in the spec's order.
pub(crate) fn preflight(
    kind: ProviderKind,
    request: &EmbeddingRequest,
    cancel: &CancellationToken,
) -> Result<(), LlmProviderError> {
    if cancel.is_cancelled() {
        return Err(LlmProviderError::Cancelled);
    }
    let refuse = |message: &str| Err(LlmProviderError::configuration(message));
    if request.model.trim().is_empty() {
        return refuse("request.model must not be empty");
    }
    check_json_depth(
        "request.provider_options",
        request.provider_options.values(),
    )?;
    if request.inputs.is_empty() {
        return refuse("request.inputs must not be empty");
    }
    if request.inputs.iter().any(String::is_empty) {
        return refuse("request.inputs must not hold an empty text");
    }
    if request
        .dimensions
        .is_some_and(|n| !(1..=MAX_COUNT).contains(&n))
    {
        return refuse(&format!("request.dimensions must be from 1 to {MAX_COUNT}"));
    }
    let has_input_type = match kind {
        ProviderKind::Openrouter | ProviderKind::Gemini => true,
        ProviderKind::Openai
        | ProviderKind::OpenaiCompatible
        | ProviderKind::Anthropic
        | ProviderKind::SystemOne => false,
    };
    match &request.input_type {
        Some(_) if !has_input_type => refuse("this provider has no field for request.input_type"),
        Some(t) if t.is_empty() => refuse("request.input_type must not be empty"),
        Some(_) | None => Ok(()),
    }
}

/// The error of an embeddings answer in OpenAI's dialect. `OpenRouter`'s message is read with the provider's.
pub(crate) fn openai_error(resp: &ErrorResponse<'_>, model: &str) -> LlmProviderError {
    let named = match resp.kind {
        ProviderKind::Openrouter => with_provider_message(resp.body),
        ProviderKind::Openai
        | ProviderKind::OpenaiCompatible
        | ProviderKind::Gemini
        | ProviderKind::Anthropic
        | ProviderKind::SystemOne => None,
    };
    let body = named.as_deref().unwrap_or(resp.body);
    openai_text_too_long(&ErrorResponse { body, ..*resp }, model)
        .unwrap_or_else(|| openai_dialect_error(resp, model))
}

/// The error of an embeddings answer of Gemini.
pub(crate) fn gemini_error(resp: &ErrorResponse<'_>, model: &str) -> LlmProviderError {
    gemini_text_too_long(resp, model).unwrap_or_else(|| classify_gemini_error(resp, model))
}

/// A text too long for the model, refused in OpenAI's dialect. `type` is absent (`OpenRouter`) or names only a
/// bad request, and `code` is absent or the number of the status (`OpenRouter`), so the message decides.
fn openai_text_too_long(resp: &ErrorResponse<'_>, model: &str) -> Option<LlmProviderError> {
    let body: Value = serde_json::from_slice(resp.body).ok()?;
    let error = body.get("error")?;
    let named = |key: &str| {
        error
            .get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
    };
    let message = named("message")?.to_lowercase();
    let too_long = resp.status == 400
        && named("code").is_none()
        && matches!(named("type"), None | Some("invalid_request_error"))
        && (message.contains("maximum input length") || message.contains("maximum context length"));
    too_long.then(|| context_exceeded(model))
}

/// A text too long for a Gemini model that was told not to cut it.
fn gemini_text_too_long(resp: &ErrorResponse<'_>, model: &str) -> Option<LlmProviderError> {
    let body: Value = serde_json::from_slice(resp.body).ok()?;
    let error = body.get("error")?;
    let too_long = resp.status == 400
        && error.get("status").and_then(Value::as_str) == Some("INVALID_ARGUMENT")
        && error
            .get("message")
            .and_then(Value::as_str)?
            .to_lowercase()
            .contains("exceeds the maximum number of tokens");
    too_long.then(|| context_exceeded(model))
}

fn context_exceeded(model: &str) -> LlmProviderError {
    LlmProviderError::ContextExceeded {
        model: model.to_string(),
    }
}

/// The body of OpenAI's dialect; `preferences` is `OpenRouter`'s `provider` object.
pub(crate) fn openai_body(
    request: &EmbeddingRequest,
    encoding_format: &str,
    preferences: Option<&Value>,
) -> Result<Value, LlmProviderError> {
    let mut body = json!({
        "model": request.model,
        "input": request.inputs,
        "encoding_format": encoding_format,
    });
    if let Some(dimensions) = request.dimensions {
        body["dimensions"] = json!(dimensions);
    }
    if let Some(input_type) = &request.input_type {
        body["input_type"] = json!(input_type);
    }
    if let Some(preferences) = preferences {
        body["provider"] = preferences.clone();
    }
    with_options(body, &request.provider_options)
}

/// One entry per text: several texts as parts of one `content` come back as one vector.
pub(crate) fn gemini_body(request: &EmbeddingRequest) -> Result<Value, LlmProviderError> {
    let entries = request
        .inputs
        .iter()
        .map(|text| {
            let mut entry = json!({
                "model": format!("models/{}", request.model),
                "content": { "parts": [{ "text": text }] },
                "embedContentConfig": { "autoTruncate": false },
            });
            // Marked deprecated by Google, but the only place that every embedding model reads.
            if let Some(input_type) = &request.input_type {
                entry["taskType"] = json!(input_type);
            }
            if let Some(dimensions) = request.dimensions {
                entry["outputDimensionality"] = json!(dimensions);
            }
            with_options(entry, &request.provider_options)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(json!({ "requests": entries }))
}

/// Reads an answer of OpenAI's dialect.
pub(crate) fn parse_openai(
    kind: ProviderKind,
    raw: &[u8],
    request: &EmbeddingRequest,
) -> Result<EmbeddingResponse, LlmProviderError> {
    let classify = |resp: &ErrorResponse<'_>| openai_error(resp, &request.model);
    let answer = read_answer(raw, "data", "embedding")
        .map_err(|error| stated_error(kind, raw, classify).unwrap_or(error))?;
    let rest = Value::Object(answer.rest);
    upstream_error(kind, rest.get("error"), classify)?;
    Ok(EmbeddingResponse {
        embeddings: in_order(answer.entries, request)?,
        model: rest
            .get("model")
            .and_then(Value::as_str)
            .filter(|m| !m.is_empty())
            .map(ToOwned::to_owned),
        usage: openai_usage(&rest),
        upstream_route: (kind == ProviderKind::Openrouter)
            .then(|| parse_openrouter_route(&rest))
            .flatten(),
    })
}

/// The error that an answer states beside vectors that cannot be read.
fn stated_error(
    kind: ProviderKind,
    raw: &[u8],
    classify: impl Fn(&ErrorResponse<'_>) -> LlmProviderError,
) -> Option<LlmProviderError> {
    let answer: Value = serde_json::from_slice(raw).ok()?;
    upstream_error(kind, answer.get("error"), classify).err()
}

pub(crate) fn parse_gemini(
    raw: &[u8],
    request: &EmbeddingRequest,
) -> Result<EmbeddingResponse, LlmProviderError> {
    let kind = ProviderKind::Gemini;
    let classify = |resp: &ErrorResponse<'_>| gemini_error(resp, &request.model);
    let answer = read_answer(raw, "embeddings", "values")
        .map_err(|error| stated_error(kind, raw, classify).unwrap_or(error))?;
    upstream_error(kind, answer.rest.get("error"), classify)?;
    let rest = Value::Object(answer.rest);
    Ok(EmbeddingResponse {
        embeddings: in_order(answer.entries, request)?,
        model: None,
        usage: gemini_usage(&rest),
        upstream_route: None,
    })
}

pub(crate) fn openai_usage(answer: &Value) -> Option<EmbeddingUsage> {
    usage(answer.pointer("/usage/prompt_tokens"))
}

pub(crate) fn gemini_usage(answer: &Value) -> Option<EmbeddingUsage> {
    usage(answer.pointer("/usageMetadata/promptTokenCount"))
}

fn usage(count: Option<&Value>) -> Option<EmbeddingUsage> {
    let input_tokens = count.and_then(token_count)?;
    Some(EmbeddingUsage { input_tokens })
}

/// The vectors in the order of the texts, or `parse`: a wrong vector cannot be told from a right one.
fn in_order(
    entries: Option<Vec<Entry>>,
    request: &EmbeddingRequest,
) -> Result<Vec<Vec<f32>>, LlmProviderError> {
    let entries = entries
        .ok_or_else(|| LlmProviderError::parse("the embeddings answer has no list of vectors"))?;
    let count = request.inputs.len();
    if entries.len() != count {
        return Err(LlmProviderError::parse(format!(
            "{} vectors for {count} texts",
            entries.len()
        )));
    }
    let indexed = entries.iter().any(|e| e.index.is_some());
    let mut ordered: Vec<Option<Vec<f32>>> = vec![None; count];
    for (position, entry) in entries.into_iter().enumerate() {
        let place = if indexed {
            entry
                .index
                .as_ref()
                .and_then(Value::as_u64)
                .and_then(|i| usize::try_from(i).ok())
        } else {
            Some(position)
        };
        match place.and_then(|p| ordered.get_mut(p)) {
            Some(slot @ None) => *slot = Some(entry.vector),
            Some(Some(_)) | None => {
                return Err(LlmProviderError::parse(
                    "the index values of the vectors are not one for each text",
                ));
            }
        }
    }
    let vectors: Vec<Vec<f32>> = ordered.into_iter().flatten().collect();
    let length = request
        .dimensions
        .and_then(|d| usize::try_from(d).ok())
        .or_else(|| vectors.first().map(Vec::len))
        .unwrap_or(0);
    if length == 0 || vectors.iter().any(|v| v.len() != length) {
        return Err(LlmProviderError::parse(match request.dimensions {
            Some(d) => format!("a vector does not have the {d} dimensions asked for"),
            None => "the vectors are empty or of unequal length".to_string(),
        }));
    }
    Ok(vectors)
}

struct Entry {
    vector: Vec<f32>,
    index: Option<Value>,
}

struct Answer {
    entries: Option<Vec<Entry>>,
    rest: Map<String, Value>,
}

fn read_answer(raw: &[u8], list: &str, vector: &str) -> Result<Answer, LlmProviderError> {
    let mut reader = serde_json::Deserializer::from_slice(raw);
    AnswerSeed { list, vector }
        .deserialize(&mut reader)
        .and_then(|answer| reader.end().map(|()| answer))
        .map_err(|e| LlmProviderError::parse(format!("invalid embeddings JSON: {e}")))
}

/// Reads the answer's object: the list named `list` as entries, every other field as a JSON value.
struct AnswerSeed<'a> {
    list: &'a str,
    vector: &'a str,
}

impl<'de> DeserializeSeed<'de> for AnswerSeed<'_> {
    type Value = Answer;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Answer, D::Error> {
        deserializer.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for AnswerSeed<'_> {
    type Value = Answer;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Answer, A::Error> {
        let mut answer = Answer {
            entries: None,
            rest: Map::new(),
        };
        while let Some(key) = map.next_key::<String>()? {
            if key == self.list {
                answer.entries = map.next_value_seed(EntriesSeed(self.vector))?;
            } else {
                answer.rest.insert(key, map.next_value()?);
            }
        }
        Ok(answer)
    }
}

/// The list of entries; `null` is no list.
struct EntriesSeed<'a>(&'a str);

impl<'de> DeserializeSeed<'de> for EntriesSeed<'_> {
    type Value = Option<Vec<Entry>>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for EntriesSeed<'_> {
    type Value = Option<Vec<Entry>>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a list of vectors")
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut entries = Vec::new();
        while let Some(entry) = seq.next_element_seed(EntrySeed(self.0))? {
            entries.push(entry);
        }
        Ok(Some(entries))
    }
}

struct EntrySeed<'a>(&'a str);

impl<'de> DeserializeSeed<'de> for EntrySeed<'_> {
    type Value = Entry;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Entry, D::Error> {
        deserializer.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for EntrySeed<'_> {
    type Value = Entry;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an object with a vector")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Entry, A::Error> {
        let (mut vector, mut index) = (None, None);
        while let Some(key) = map.next_key::<String>()? {
            if key == self.0 {
                vector = Some(map.next_value_seed(VectorSeed)?);
            } else if key == "index" {
                index = map.next_value::<Option<Value>>()?;
            } else {
                map.next_value::<Value>()?;
            }
        }
        let vector =
            vector.ok_or_else(|| A::Error::custom(format!("an entry has no `{}`", self.0)))?;
        Ok(Entry { vector, index })
    }
}

/// One vector: a list of numbers, or base64 of little-endian 32-bit floats.
struct VectorSeed;

impl<'de> DeserializeSeed<'de> for VectorSeed {
    type Value = Vec<f32>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Vec<f32>, D::Error> {
        deserializer.deserialize_any(self)
    }
}

fn finite<E: serde::de::Error>(value: f32) -> Result<f32, E> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(E::custom("a vector holds a value that is not finite"))
    }
}

impl<'de> Visitor<'de> for VectorSeed {
    type Value = Vec<f32>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a list of numbers or a base64 string")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<f32>, A::Error> {
        let mut vector = Vec::new();
        while let Some(value) = seq.next_element::<f64>()? {
            #[allow(clippy::cast_possible_truncation)]
            vector.push(finite(value as f32)?);
        }
        Ok(vector)
    }

    fn visit_str<E: serde::de::Error>(self, text: &str) -> Result<Vec<f32>, E> {
        let bytes = STANDARD
            .decode(text)
            .map_err(|e| E::custom(format!("invalid base64: {e}")))?;
        let (floats, rest) = bytes.as_chunks::<4>();
        if !rest.is_empty() {
            return Err(E::custom("base64 that does not hold whole 32-bit floats"));
        }
        floats
            .iter()
            .map(|b| finite(f32::from_le_bytes(*b)))
            .collect()
    }
}
