//! `generate_speech` for every adapter that has it (`spec/v0.1.md` §7.5): the pre-flight, the request bodies
//! and the answer.

use crate::adapters::gemini::{finished_candidate, gemini_token_counts};
use crate::adapters::non_empty;
use crate::adapters::openai_chat::classify_chat_error_body;
use crate::adapters::provider_options::with_options;
use crate::error::LlmProviderError;
use crate::profile::ProviderKind;
use crate::types::{SpeechFormat, SpeechRequest, SpeechResponse, SpeechUsage};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

/// The checks before any HTTP call, in the spec's order.
pub(crate) fn preflight(
    kind: ProviderKind,
    request: &SpeechRequest,
    cancel: &CancellationToken,
) -> Result<(), LlmProviderError> {
    if cancel.is_cancelled() {
        return Err(LlmProviderError::Cancelled);
    }
    let refuse = |message: &str| Err(LlmProviderError::configuration(message));
    if request.model.trim().is_empty() {
        return refuse("request.model must not be empty");
    }
    if request.input.is_empty() {
        return refuse("request.input must not be empty");
    }
    if request.voice.as_deref() == Some("") {
        return refuse("request.voice must not be empty");
    }
    if request.instructions.as_deref() == Some("") {
        return refuse("request.instructions must not be empty");
    }
    if request.speed.is_some_and(|s| !s.is_finite() || s <= 0.0) {
        return refuse("request.speed must be a finite number above 0");
    }
    if request.speed.is_some() && kind == ProviderKind::Gemini {
        return refuse(
            "this provider has no field for request.speed; ask for a pace in request.instructions",
        );
    }
    Ok(())
}

/// The body of `openai_compatible` and `OpenRouter`; `preferences` is `OpenRouter`'s `provider` object.
pub(crate) fn openai_body(
    request: &SpeechRequest,
    preferences: Option<&Value>,
) -> Result<Value, LlmProviderError> {
    let mut body = Map::from_iter([
        ("model".to_string(), json!(request.model)),
        ("input".to_string(), json!(request.input)),
        (
            "response_format".to_string(),
            json!(request.format.as_str()),
        ),
    ]);
    let optional = [
        ("voice", request.voice.clone().map(Value::from)),
        (
            "instructions",
            request.instructions.clone().map(Value::from),
        ),
        ("speed", request.speed.map(Value::from)),
        ("provider", preferences.cloned()),
    ];
    for (name, value) in optional {
        if let Some(value) = value {
            body.insert(name.into(), value);
        }
    }
    with_options(Value::Object(body), &request.provider_options)
}

pub(crate) fn gemini_body(request: &SpeechRequest) -> Result<Value, LlmProviderError> {
    let mut part = Map::from_iter([("text".to_string(), json!(request.input))]);
    if let Some(style) = &request.instructions {
        part.insert("speechMetadata".into(), json!({ "style": style }));
    }
    let mime_type = match request.format {
        SpeechFormat::Wav => "AUDIO_WAV",
        SpeechFormat::Pcm => "AUDIO_L16",
        SpeechFormat::Mp3 => "AUDIO_MP3",
    };
    let mut config = Map::from_iter([("responseModalities".to_string(), json!(["AUDIO"]))]);
    if let Some(voice) = &request.voice {
        config.insert(
            "speechConfig".into(),
            json!({ "voiceConfig": { "prebuiltVoiceConfig": { "voiceName": voice } } }),
        );
    }
    config.insert(
        "responseFormat".into(),
        json!({ "audio": { "mimeType": mime_type } }),
    );
    let body = json!({
        "contents": [{ "role": "user", "parts": [part] }],
        "generationConfig": config,
    });
    with_options(body, &request.provider_options)
}

/// Reads an answer of `OpenAI`'s dialect: the body is the audio, and its `Content-Type` says what it is.
/// A body not stated as audio that is a JSON object with a top-level `error` object is the
/// upstream failure of spec §7, classified as on every other call of the dialect.
pub(crate) fn parse_audio(
    content_type: Option<&str>,
    body: &[u8],
    request: &SpeechRequest,
    is_openrouter: bool,
) -> Result<SpeechResponse, LlmProviderError> {
    let format = request.format;
    let content_type = content_type.map(str::trim).filter(|t| !t.is_empty());
    let essence = content_type.map(|t| {
        t.split(';')
            .next()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
    });
    if !essence.as_deref().is_some_and(|e| e.starts_with("audio/"))
        && let Ok(answer) = serde_json::from_slice::<Value>(body)
        && answer.get("error").is_some_and(Value::is_object)
    {
        return Err(classify_chat_error_body(
            &answer,
            body,
            &request.model,
            is_openrouter,
        ));
    }
    let media_type = match essence.as_deref() {
        // RFC 9110 §8.3: what a recipient assumes without a type.
        None | Some("application/octet-stream") => format.media_type().to_owned(),
        Some(essence) if essence.starts_with("audio/") => {
            content_type.unwrap_or_default().to_owned()
        }
        Some(_) => {
            return Err(LlmProviderError::parse(format!(
                "the answer is {}, not audio",
                essence.unwrap_or_default()
            )));
        }
    };
    if body.is_empty() {
        return Err(LlmProviderError::parse("the answer has no audio"));
    }
    Ok(SpeechResponse {
        audio: body.to_vec(),
        media_type,
        model: None,
        usage: None,
    })
}

pub(crate) fn parse_gemini(raw: &[u8]) -> Result<SpeechResponse, LlmProviderError> {
    let answer = crate::adapters::json_object(raw, "speech")?;
    let candidate = finished_candidate(&answer, "speech")?;
    let parts = candidate
        .pointer("/content/parts")
        .and_then(Value::as_array);
    let files: Vec<&Value> = parts
        .into_iter()
        .flatten()
        .filter_map(|part| part.get("inlineData"))
        .collect();
    let [file] = files.as_slice() else {
        return Err(LlmProviderError::parse(format!(
            "the answer has {} parts with audio, not one",
            files.len()
        )));
    };
    let media_type = non_empty(file, "mimeType")
        .ok_or_else(|| LlmProviderError::parse("the answer does not say what type the audio is"))?;
    let data = file.get("data").and_then(Value::as_str).unwrap_or_default();
    let audio = STANDARD
        .decode(data)
        .map_err(|e| LlmProviderError::parse(format!("the audio is not base64: {e}")))?;
    if audio.is_empty() {
        return Err(LlmProviderError::parse("the audio of the answer is empty"));
    }
    let (input_tokens, output_tokens) = gemini_token_counts(&answer);
    let usage = SpeechUsage {
        input_tokens,
        output_tokens,
    };
    Ok(SpeechResponse {
        audio,
        media_type,
        model: non_empty(&answer, "modelVersion"),
        usage: (usage != SpeechUsage::default()).then_some(usage),
    })
}
