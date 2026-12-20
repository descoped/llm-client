//! `transcribe` for every adapter that has it (`spec/v0.1.md` §7.3): the pre-flight, the request bodies and
//! the answer.

use crate::adapters::gemini::map_gemini_finish_reason;
use crate::adapters::openai_chat::{classify_chat_error_body, parse_openrouter_route};
use crate::adapters::{non_empty, parse_proto_seconds, token_count, token_sum};
use crate::error::LlmProviderError;
use crate::profile::ProviderKind;
use crate::types::{
    FinishReason, MediaSource, TranscriptSegment, TranscriptWord, TranscriptionRequest,
    TranscriptionResponse, TranscriptionUsage,
};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

/// The recording after the pre-flight.
pub(crate) enum Audio<'a> {
    Data {
        media_type: &'a str,
        base64: &'a str,
        bytes: Vec<u8>,
    },
    Url(&'a str),
}

/// The checks before any HTTP call, in the spec's order.
pub(crate) fn preflight<'a>(
    kind: ProviderKind,
    request: &'a TranscriptionRequest,
    cancel: &CancellationToken,
) -> Result<Audio<'a>, LlmProviderError> {
    if cancel.is_cancelled() {
        return Err(LlmProviderError::Cancelled);
    }
    let refuse = |message: &str| Err(LlmProviderError::configuration(message));
    if request.model.trim().is_empty() {
        return refuse("request.model must not be empty");
    }
    if request.languages.iter().any(String::is_empty) {
        return refuse("request.languages must not hold an empty code");
    }
    if request.vocabulary.iter().any(String::is_empty) {
        return refuse("request.vocabulary must not hold an empty word");
    }
    if request.prompt.as_deref() == Some("") {
        return refuse("request.prompt must not be empty");
    }
    // What the provider has no field for.
    let (url, one_language, vocabulary, prompt, speakers) = match kind {
        ProviderKind::Openai => (false, false, true, true, false),
        ProviderKind::OpenaiCompatible => (false, true, false, true, false),
        ProviderKind::Openrouter => (true, true, true, true, true),
        ProviderKind::Gemini => (true, false, true, false, true),
        ProviderKind::Anthropic => return refuse("anthropic has no speech to text"),
    };
    if one_language && request.languages.len() > 1 {
        return refuse("this provider takes one language");
    }
    if !vocabulary && !request.vocabulary.is_empty() {
        return refuse("this provider has no field for request.vocabulary");
    }
    if !prompt && request.prompt.is_some() {
        return refuse("this provider has no field for request.prompt");
    }
    if !speakers && request.speakers {
        return refuse("this provider has no field for request.speakers");
    }
    match &request.audio {
        MediaSource::Url { .. } if !url => {
            refuse("this provider takes a recording only as base64 data, not by URL")
        }
        MediaSource::Url { url } if url.trim().is_empty() => {
            refuse("the url of a recording must not be empty")
        }
        MediaSource::Url { url } => Ok(Audio::Url(url)),
        MediaSource::Base64 { media_type, data } => {
            let audio = media_type.split_once('/').is_some_and(|(top, subtype)| {
                top.eq_ignore_ascii_case("audio")
                    && !subtype.is_empty()
                    && subtype
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"!#$&-^_.+".contains(&b))
            });
            if !audio {
                return refuse("a recording must have an audio media type, such as audio/wav");
            }
            if kind != ProviderKind::Gemini && format(media_type).is_none() {
                return refuse(
                    "this provider reads the format from the file name, and the recording's media type has none",
                );
            }
            match STANDARD.decode(data) {
                Ok(bytes) if !bytes.is_empty() => Ok(Audio::Data {
                    media_type,
                    base64: data,
                    bytes,
                }),
                Ok(_) => refuse("the data of a recording must not be empty"),
                Err(_) => refuse("the data of a recording must be base64"),
            }
        }
    }
}

/// The ending of a file of this media type, which is also `OpenRouter`'s `format`.
fn format(media_type: &str) -> Option<&'static str> {
    Some(match media_type.to_ascii_lowercase().as_str() {
        "audio/mpeg" | "audio/mp3" => "mp3",
        "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave" => "wav",
        "audio/flac" | "audio/x-flac" => "flac",
        "audio/ogg" => "ogg",
        "audio/webm" => "webm",
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" => "m4a",
        _ => return None,
    })
}

/// A `multipart/form-data` body (RFC 7578) and its `Content-Type`.
pub(crate) struct Multipart {
    pub content_type: String,
    pub body: Vec<u8>,
}

/// The body of OpenAI's dialect; `language_field` is `languages[]` (OpenAI) or `language`.
pub(crate) fn openai_body(
    request: &TranscriptionRequest,
    audio: &Audio<'_>,
    language_field: &str,
) -> Result<Multipart, LlmProviderError> {
    let Audio::Data {
        media_type, bytes, ..
    } = audio
    else {
        return Err(LlmProviderError::configuration(
            "this provider takes a recording only as base64 data, not by URL",
        ));
    };
    let mut fields = vec![("model", request.model.as_str())];
    fields.extend(request.prompt.iter().map(|p| ("prompt", p.as_str())));
    fields.extend(
        request
            .languages
            .iter()
            .map(|l| (language_field, l.as_str())),
    );
    fields.extend(
        request
            .vocabulary
            .iter()
            .map(|w| ("keywords[]", w.as_str())),
    );
    if request.word_timestamps {
        fields.push(("response_format", "verbose_json"));
        fields.push(("timestamp_granularities[]", "word"));
    }

    // A version 4 UUID has 122 random bits, and the spec asks for 128.
    let boundary = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
    let mut body = Vec::with_capacity(bytes.len() + 1024);
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    let ending = format(media_type).unwrap_or_default();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.{ending}\"\r\nContent-Type: {media_type}\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    Ok(Multipart {
        content_type: format!("multipart/form-data; boundary={boundary}"),
        body,
    })
}

/// `preferences` is `OpenRouter`'s `provider` object.
pub(crate) fn openrouter_body(
    request: &TranscriptionRequest,
    audio: &Audio<'_>,
    preferences: Option<&Value>,
) -> Value {
    let input_audio = match audio {
        Audio::Data {
            media_type, base64, ..
        } => json!({ "data": base64, "format": format(media_type) }),
        Audio::Url(url) => json!({ "url": url }),
    };
    let mut body = json!({ "model": request.model, "input_audio": input_audio });
    if let Some(language) = request.languages.first() {
        body["language"] = json!(language);
    }
    if !request.vocabulary.is_empty() {
        body["keyterms"] = json!(request.vocabulary);
    }
    if let Some(prompt) = &request.prompt {
        body["prompt"] = json!(prompt);
    }
    if request.word_timestamps || request.speakers {
        body["response_format"] = json!("verbose_json");
    }
    if request.word_timestamps {
        body["timestamp_granularities"] = json!(["word"]);
    }
    if request.speakers {
        body["diarize"] = json!(true);
    }
    if let Some(preferences) = preferences {
        body["provider"] = preferences.clone();
    }
    body
}

pub(crate) fn gemini_body(request: &TranscriptionRequest, audio: &Audio<'_>) -> Value {
    let part = match audio {
        Audio::Data {
            media_type, base64, ..
        } => json!({ "inlineData": { "mimeType": media_type, "data": base64 } }),
        Audio::Url(url) => json!({ "fileData": { "fileUri": url } }),
    };
    let mut config = Map::new();
    if !request.languages.is_empty() {
        config.insert("languageCodes".into(), json!(request.languages));
    }
    if !request.vocabulary.is_empty() {
        config.insert("customVocabulary".into(), json!(request.vocabulary));
    }
    if request.word_timestamps {
        config.insert("wordTimestamp".into(), json!(true));
    }
    if request.speakers {
        config.insert("diarization".into(), json!(true));
    }
    json!({
        "contents": [{ "role": "user", "parts": [part] }],
        "generationConfig": { "audioTranscriptionConfig": config },
    })
}

/// Reads an answer of OpenAI's dialect.
pub(crate) fn parse_openai(
    raw: &[u8],
    request: &TranscriptionRequest,
    is_openrouter: bool,
) -> Result<TranscriptionResponse, LlmProviderError> {
    let answer = answer(raw)?;
    if answer.get("error").is_some_and(Value::is_object) {
        return Err(classify_chat_error_body(
            &answer,
            raw,
            &request.model,
            is_openrouter,
        ));
    }
    let text = answer
        .get("text")
        .and_then(Value::as_str)
        .ok_or_else(|| LlmProviderError::parse("the transcription answer has no text"))?;
    let codes = list(&answer, "languages")
        .iter()
        .filter_map(|l| non_empty(l, "code"));
    let mut languages: Vec<String> = codes.collect();
    if languages.is_empty() {
        languages.extend(non_empty(&answer, "language"));
    }
    let segments = list(&answer, "segments")
        .iter()
        .map(|s| {
            Ok(TranscriptSegment {
                text: s
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| LlmProviderError::parse("a segment has no text"))?
                    .to_string(),
                start: seconds(s.get("start"))?,
                end: seconds(s.get("end"))?,
                speaker: speaker(s),
                language: None,
            })
        })
        .collect::<Result<_, LlmProviderError>>()?;
    let words = list(&answer, "words")
        .iter()
        .map(|w| {
            word(
                w,
                seconds(w.get("start"))?,
                seconds(w.get("end"))?,
                speaker(w),
            )
        })
        .collect::<Result<_, _>>()?;
    let count = |key: &str| answer.pointer(&format!("/usage/{key}"));
    complete(
        request,
        TranscriptionResponse {
            text: text.to_string(),
            languages,
            segments,
            words,
            model: non_empty(&answer, "model"),
            usage: usage(
                count("seconds")
                    .and_then(Value::as_f64)
                    .filter(|s| *s >= 0.0),
                count("input_tokens").and_then(token_count),
                count("output_tokens").and_then(token_count),
            ),
            upstream_route: is_openrouter
                .then(|| parse_openrouter_route(&answer))
                .flatten(),
        },
    )
}

pub(crate) fn parse_gemini(
    raw: &[u8],
    request: &TranscriptionRequest,
) -> Result<TranscriptionResponse, LlmProviderError> {
    let answer = answer(raw)?;
    let candidate = answer.pointer("/candidates/0");
    let reason = match candidate {
        Some(candidate) => candidate.get("finishReason"),
        None => Some(
            answer
                .pointer("/promptFeedback/blockReason")
                .ok_or_else(|| {
                    LlmProviderError::parse("the transcription answer has no candidate")
                })?,
        ),
    };
    match map_gemini_finish_reason(reason.and_then(Value::as_str)) {
        FinishReason::Filtered { reason } => return Err(LlmProviderError::Filtered { reason }),
        FinishReason::MaxTokens => {
            return Err(LlmProviderError::parse(
                "the transcript is cut off at the model's output limit",
            ));
        }
        FinishReason::EndTurn
        | FinishReason::ToolUse
        | FinishReason::StopSequence
        | FinishReason::Paused => {}
    }
    let parts = candidate
        .and_then(|c| c.pointer("/content/parts"))
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let mut response = TranscriptionResponse {
        model: non_empty(&answer, "modelVersion"),
        usage: usage(
            None,
            tokens(&answer, &["promptTokenCount", "toolUsePromptTokenCount"]),
            tokens(&answer, &["candidatesTokenCount", "thoughtsTokenCount"]),
        ),
        ..TranscriptionResponse::default()
    };
    for part in parts {
        let Some(heard) = part.get("audioTranscription") else {
            if non_empty(part, "text").is_some() {
                return Err(LlmProviderError::parse(
                    "the model answered with text instead of a transcript: it does not transcribe",
                ));
            }
            continue;
        };
        let segment = TranscriptSegment {
            text: non_empty(heard, "text").unwrap_or_default(),
            start: None,
            end: None,
            speaker: non_empty(heard, "speakerLabel"),
            language: non_empty(heard, "languageCode"),
        };
        for w in list(heard, "words") {
            let offset = |key: &str| {
                w.get(key)
                    .and_then(Value::as_str)
                    .and_then(parse_proto_seconds)
            };
            response.words.push(word(
                w,
                offset("startOffset"),
                offset("endOffset"),
                segment.speaker.clone(),
            )?);
        }
        if let Some(language) = &segment.language
            && !response.languages.contains(language)
        {
            response.languages.push(language.clone());
        }
        response.segments.push(segment);
    }
    let texts: Vec<&str> = response
        .segments
        .iter()
        .map(|s| s.text.as_str())
        .filter(|t| !t.is_empty())
        .collect();
    response.text = texts.join(" ");
    complete(request, response)
}

/// Refuses a transcript without what was asked for: a server may ignore a field it does not know.
fn complete(
    request: &TranscriptionRequest,
    response: TranscriptionResponse,
) -> Result<TranscriptionResponse, LlmProviderError> {
    let said = !response.text.is_empty();
    if said && request.word_timestamps && response.words.is_empty() {
        return Err(LlmProviderError::parse(
            "the transcript has no word times, which were asked for",
        ));
    }
    let names_speaker = response.segments.iter().any(|s| s.speaker.is_some())
        || response.words.iter().any(|w| w.speaker.is_some());
    if said && request.speakers && !names_speaker {
        return Err(LlmProviderError::parse(
            "the transcript names no speaker, which was asked for",
        ));
    }
    Ok(response)
}

fn answer(raw: &[u8]) -> Result<Value, LlmProviderError> {
    let answer: Value = serde_json::from_slice(raw)
        .map_err(|e| LlmProviderError::parse(format!("invalid transcription JSON: {e}")))?;
    if answer.is_object() {
        Ok(answer)
    } else {
        Err(LlmProviderError::parse(
            "the transcription answer is not a JSON object",
        ))
    }
}

/// The list named `key`, empty when there is none.
fn list<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value
        .get(key)
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

/// Seconds as a JSON number; absent when there is none.
fn seconds(value: Option<&Value>) -> Result<Option<f64>, LlmProviderError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(s) if s >= 0.0 => Ok(Some(s)),
            _ => Err(LlmProviderError::parse(
                "a time of the transcript is no time",
            )),
        },
    }
}

fn word(
    value: &Value,
    start: Option<f64>,
    end: Option<f64>,
    speaker: Option<String>,
) -> Result<TranscriptWord, LlmProviderError> {
    match (non_empty(value, "word"), start, end) {
        (Some(text), Some(start), Some(end)) => Ok(TranscriptWord {
            text,
            start,
            end,
            speaker,
        }),
        _ => Err(LlmProviderError::parse(
            "a word of the transcript lacks its text or a time",
        )),
    }
}

/// The provider's label, or else its number for the speaker.
fn speaker(value: &Value) -> Option<String> {
    non_empty(value, "speaker_label")
        .or_else(|| non_empty(value, "speaker"))
        .or_else(|| {
            value
                .get("speaker")
                .and_then(token_count)
                .map(|n| n.to_string())
        })
}

/// The sum of the named counts of Gemini's `usageMetadata`; `None` when it has none of them.
fn tokens(answer: &Value, names: &[&str]) -> Option<u64> {
    let metadata = answer.get("usageMetadata")?;
    let counts: Vec<u64> = names
        .iter()
        .filter_map(|name| metadata.get(name).and_then(token_count))
        .collect();
    (!counts.is_empty()).then(|| token_sum(&counts))
}

fn usage(
    audio_seconds: Option<f64>,
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
) -> Option<TranscriptionUsage> {
    let usage = TranscriptionUsage {
        audio_seconds,
        input_tokens,
        output_tokens,
    };
    (usage != TranscriptionUsage::default()).then_some(usage)
}
