//! `generate_speech` and `generate_speech_stream` for every adapter that has them (`spec/v0.3.md` §7.5): the pre-flight, the request bodies
//! and the answer.

use crate::adapters::gemini::{
    answer_object, classify_gemini_error, finished_candidate, gemini_token_counts, read_candidate,
};
use crate::adapters::provider_options::with_options;
use crate::adapters::{
    event_object, merge_counts, no_answer, non_empty, openai_dialect_error, upstream_error,
};
use crate::egress::{Decoder, Stated};
use crate::error::LlmProviderError;
use crate::profile::ProviderKind;
use crate::provider::check_json_depth;
use crate::sse::{SseEvent, SseParser};
use crate::types::{
    SpeechChunk, SpeechFormat, SpeechRequest, SpeechResponse, SpeechUsage, TokenUsage,
};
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
    check_json_depth(
        "request.provider_options",
        request.provider_options.values(),
    )?;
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

/// Gemini's name of an audio format; it has none for every format.
fn gemini_mime_type(format: SpeechFormat) -> Result<&'static str, LlmProviderError> {
    match format {
        SpeechFormat::Wav => Ok("AUDIO_WAV"),
        SpeechFormat::Pcm => Ok("AUDIO_L16"),
        SpeechFormat::Mp3 => Ok("AUDIO_MP3"),
        SpeechFormat::Opus | SpeechFormat::Aac | SpeechFormat::Flac => {
            Err(LlmProviderError::configuration(format!(
                "this provider cannot make {}; ask for wav, pcm or mp3",
                format.as_str()
            )))
        }
    }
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
    let mime_type = gemini_mime_type(request.format)?;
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

/// The media type the head of an answer of `OpenAI`'s dialect gives the audio, or `None` when the
/// head says the answer is not audio.
pub(crate) fn audio_type(content_type: Option<&str>, format: SpeechFormat) -> Option<String> {
    let stated = content_type.map(str::trim).filter(|t| !t.is_empty());
    match essence(stated).as_deref() {
        // RFC 9110 §8.3: what a recipient assumes without a type.
        None | Some("application/octet-stream") => Some(format.media_type().to_owned()),
        Some(essence) if essence.starts_with("audio/") => stated.map(ToOwned::to_owned),
        Some(_) => None,
    }
}

/// The type and subtype of a media type, in lower case (RFC 9110 §8.3.1).
fn essence(stated: Option<&str>) -> Option<String> {
    stated.map(|t| {
        t.split(';')
            .next()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
    })
}

/// Reads an answer of `OpenAI`'s dialect: the body is the audio, and its `Content-Type` says what it is.
/// A body not stated as audio that is a JSON object with a top-level `error` object is the
/// upstream failure of spec §7, classified as on every other call of the dialect.
pub(crate) fn parse_audio(
    kind: ProviderKind,
    content_type: Option<&str>,
    body: &[u8],
    request: &SpeechRequest,
) -> Result<SpeechResponse, LlmProviderError> {
    let stated = content_type.map(str::trim).filter(|t| !t.is_empty());
    let stated_audio = essence(stated).is_some_and(|e| e.starts_with("audio/"));
    if !stated_audio && let Ok(answer) = serde_json::from_slice::<Value>(body) {
        upstream_error(kind, answer.get("error"), |resp| {
            openai_dialect_error(resp, &request.model)
        })?;
    }
    let Some(media_type) = audio_type(content_type, request.format) else {
        return Err(LlmProviderError::parse(format!(
            "the answer is {}, not audio",
            essence(stated).unwrap_or_default()
        )));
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

pub(crate) fn parse_gemini(
    raw: &[u8],
    request: &SpeechRequest,
) -> Result<SpeechResponse, LlmProviderError> {
    let answer = answer_object(raw, "speech", &request.model)?;
    let candidate = finished_candidate(&answer, "speech")?;
    let files: Vec<&Value> = inline_data(candidate).collect();
    let [file] = files.as_slice() else {
        return Err(LlmProviderError::parse(format!(
            "the answer has {} parts with audio, not one",
            files.len()
        )));
    };
    let (media_type, audio) = read_audio_part(file)?;
    Ok(SpeechResponse {
        audio,
        media_type,
        model: non_empty(&answer, "modelVersion"),
        usage: speech_usage(&answer),
    })
}

/// The `inlineData` of each part of a Gemini candidate.
fn inline_data(candidate: &Value) -> impl Iterator<Item = &Value> {
    candidate
        .pointer("/content/parts")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|part| part.get("inlineData"))
        .filter(|file| file.is_object())
}

/// The media type and the bytes of one Gemini `inlineData` part.
fn read_audio_part(file: &Value) -> Result<(String, Vec<u8>), LlmProviderError> {
    let media_type = non_empty(file, "mimeType")
        .ok_or_else(|| LlmProviderError::parse("the answer does not say what type the audio is"))?;
    let data = file.get("data").and_then(Value::as_str).unwrap_or_default();
    let audio = STANDARD
        .decode(data)
        .map_err(|e| LlmProviderError::parse(format!("the audio is not base64: {e}")))?;
    if audio.is_empty() {
        return Err(LlmProviderError::parse("the audio of the answer is empty"));
    }
    Ok((media_type, audio))
}

/// The tokens of a Gemini answer, `None` when it counts none.
fn speech_usage(answer: &Value) -> Option<SpeechUsage> {
    let (input_tokens, output_tokens) = gemini_token_counts(answer);
    let usage = SpeechUsage {
        input_tokens,
        output_tokens,
    };
    (usage != SpeechUsage::default()).then_some(usage)
}

/// The check of `generate_speech_stream` before any HTTP call: that of `generate_speech`, and wav on
/// Gemini, whose pieces do not join into one file.
pub(crate) fn preflight_stream(
    kind: ProviderKind,
    request: &SpeechRequest,
    cancel: &CancellationToken,
) -> Result<(), LlmProviderError> {
    preflight(kind, request, cancel)?;
    if kind == ProviderKind::Gemini && request.format == SpeechFormat::Wav {
        return Err(LlmProviderError::configuration(
            "this provider cannot stream wav: the first piece of its stream is a whole WAV file and \
             every later piece raw samples; ask for pcm or mp3",
        ));
    }
    Ok(())
}

/// Reads the body of an answer of `OpenAI`'s dialect as audio of one media type.
pub(crate) struct AudioDecoder {
    media_type: String,
    heard: bool,
}

impl AudioDecoder {
    pub(crate) fn new(media_type: String) -> Self {
        Self {
            media_type,
            heard: false,
        }
    }
}

impl Decoder<SpeechChunk> for AudioDecoder {
    fn push(
        &mut self,
        bytes: &[u8],
        out: &mut Vec<Stated<SpeechChunk>>,
    ) -> Result<(), LlmProviderError> {
        self.heard = true;
        out.push(Stated {
            item: SpeechChunk::Audio {
                data: bytes.to_vec(),
                media_type: self.media_type.clone(),
            },
            usage: None,
        });
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<Stated<SpeechChunk>>) -> Result<(), LlmProviderError> {
        if !self.heard {
            return Err(LlmProviderError::parse("the answer has no audio"));
        }
        out.push(Stated {
            item: SpeechChunk::End {
                model: None,
                usage: None,
            },
            usage: None,
        });
        Ok(())
    }

    /// Audio states no usage.
    fn usage(&self) -> Option<TokenUsage> {
        None
    }
}

/// Reads Gemini's `streamGenerateContent` events: each `inlineData` part is a piece of the audio.
pub(crate) struct GeminiSpeechDecoder {
    parser: SseParser,
    model: String,
    answer_model: Option<String>,
    /// The counts of `usageMetadata` so far.
    usage: Map<String, Value>,
    heard: bool,
    finished: bool,
}

impl GeminiSpeechDecoder {
    pub(crate) fn new(model: String) -> Self {
        Self {
            parser: SseParser::new(),
            model,
            answer_model: None,
            usage: Map::new(),
            heard: false,
            finished: false,
        }
    }

    fn speech_usage(&self) -> Option<SpeechUsage> {
        speech_usage(&json!({ "usageMetadata": self.usage }))
    }

    fn events(
        &mut self,
        events: Vec<SseEvent>,
        out: &mut Vec<Stated<SpeechChunk>>,
    ) -> Result<(), LlmProviderError> {
        for event in events {
            let data = event.data.trim();
            if data.is_empty() {
                continue;
            }
            let val = event_object(data, "Gemini")?;
            // Before anything that can fail: an event that fails states its usage too (spec §6.5).
            if let Some(usage) = val.get("usageMetadata").and_then(Value::as_object) {
                merge_counts(&mut self.usage, usage);
            }
            upstream_error(ProviderKind::Gemini, val.get("error"), |resp| {
                classify_gemini_error(resp, &self.model)
            })?;
            if let Some(model) = non_empty(&val, "modelVersion") {
                self.answer_model = Some(model);
            }
            if val.get("candidates").is_none() && val.get("promptFeedback").is_none() {
                continue;
            }
            let (candidate, finished) = read_candidate(&val, "speech")?;
            // An event that fails gives none of its audio (spec §7).
            let audio = inline_data(candidate)
                .map(read_audio_part)
                .collect::<Result<Vec<_>, _>>()?;
            self.finished |= finished;
            self.heard |= !audio.is_empty();
            let usage = self.usage();
            out.extend(audio.into_iter().map(|(media_type, data)| Stated {
                item: SpeechChunk::Audio { data, media_type },
                usage: usage.clone(),
            }));
        }
        Ok(())
    }
}

impl Decoder<SpeechChunk> for GeminiSpeechDecoder {
    fn push(
        &mut self,
        bytes: &[u8],
        out: &mut Vec<Stated<SpeechChunk>>,
    ) -> Result<(), LlmProviderError> {
        let events = self.parser.push_bytes(bytes)?;
        self.events(events, out)
    }

    fn finish(&mut self, out: &mut Vec<Stated<SpeechChunk>>) -> Result<(), LlmProviderError> {
        let events = self.parser.finish()?;
        self.events(events, out)?;
        if !self.heard {
            return Err(LlmProviderError::parse("the answer has no audio"));
        }
        if !self.finished {
            return Err(no_answer("speech", "finishReason"));
        }
        let usage = self.speech_usage();
        out.push(Stated {
            item: SpeechChunk::End {
                model: self.answer_model.take(),
                usage,
            },
            usage: usage.and_then(SpeechUsage::tokens),
        });
        Ok(())
    }

    fn usage(&self) -> Option<TokenUsage> {
        self.speech_usage().and_then(SpeechUsage::tokens)
    }
}
