//! `generate_image` for every adapter that has it (`spec/v0.3.md` §7.4): the pre-flight, the request bodies
//! and the answer.

use crate::adapters::gemini::{answer_object, finished_candidate, gemini_token_counts};
use crate::adapters::multipart::{Body, FilePart, form};
use crate::adapters::openai_chat::parse_openrouter_route;
use crate::adapters::provider_options::{form_text, with_options};
use crate::adapters::{
    json_object, media_url, non_empty, openai_dialect_error, put, token_count, upstream_error,
};
use crate::error::LlmProviderError;
use crate::profile::ProviderKind;
use crate::provider::{check_json_depth, is_image_type};
use crate::types::{
    GeneratedImage, ImageFormat, ImageRequest, ImageResponse, ImageUsage, MAX_COUNT, MAX_INTEGER,
    MediaSource,
};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

/// The checks before any HTTP call, in the spec's order.
pub(crate) fn preflight(
    kind: ProviderKind,
    request: &ImageRequest,
    cancel: &CancellationToken,
) -> Result<(), LlmProviderError> {
    if cancel.is_cancelled() {
        return Err(LlmProviderError::Cancelled);
    }
    let refuse = |message: String| Err(LlmProviderError::configuration(message));
    if request.model.trim().is_empty() {
        return refuse("request.model must not be empty".into());
    }
    check_json_depth(
        "request.provider_options",
        request.provider_options.values(),
    )?;
    if request.prompt.is_empty() {
        return refuse("request.prompt must not be empty".into());
    }
    let counts = 1..=MAX_COUNT;
    if request
        .size
        .is_some_and(|s| !counts.contains(&s.width) || !counts.contains(&s.height))
    {
        return refuse(format!(
            "request.size must be from 1 to {MAX_COUNT} pixels each way"
        ));
    }
    for (name, value) in [
        ("aspect_ratio", &request.aspect_ratio),
        ("resolution", &request.resolution),
        ("quality", &request.quality),
    ] {
        if value.as_deref() == Some("") {
            return refuse(format!("request.{name} must not be empty"));
        }
    }
    if request.count.is_some_and(|n| !counts.contains(&n)) {
        return refuse(format!("request.count must be from 1 to {MAX_COUNT}"));
    }
    if request.seed.is_some_and(|seed| seed > MAX_INTEGER) {
        return refuse(format!("request.seed must be from 0 to {MAX_INTEGER}"));
    }
    // What the provider has no field for.
    let openai = matches!(kind, ProviderKind::Openai | ProviderKind::OpenaiCompatible);
    let gemini = kind == ProviderKind::Gemini;
    for (name, missing) in [
        ("size", request.size.is_some() && gemini),
        ("aspect_ratio", request.aspect_ratio.is_some() && openai),
        ("resolution", request.resolution.is_some() && openai),
        ("quality", request.quality.is_some() && gemini),
        (
            "output_format webp",
            request.output_format == Some(ImageFormat::Webp) && gemini,
        ),
        (
            "count above 1",
            request.count.is_some_and(|n| n > 1) && gemini,
        ),
        (
            "seed",
            request.seed.is_some() && (gemini || kind == ProviderKind::Openai),
        ),
    ] {
        if missing {
            return refuse(format!("this provider has no field for request.{name}"));
        }
    }
    for image in &request.images {
        match image {
            MediaSource::Url { .. } if kind == ProviderKind::OpenaiCompatible => {
                return refuse(
                    "this provider takes an image only as base64 data, not by URL".into(),
                );
            }
            MediaSource::Url { url } if url.trim().is_empty() => {
                return refuse("the url of an image must not be empty".into());
            }
            MediaSource::Url { .. } => {}
            MediaSource::Base64 { media_type, .. } if !is_image_type(media_type) => {
                return refuse("an image must have an image media type, such as image/png".into());
            }
            MediaSource::Base64 { data, .. } => match STANDARD.decode(data) {
                Ok(bytes) if !bytes.is_empty() => {}
                Ok(_) => return refuse("the data of an image must not be empty".into()),
                Err(_) => return refuse("the data of an image must be base64".into()),
            },
        }
    }
    Ok(())
}

/// The fields of OpenAI's dialect, in the order a form has them.
fn fields(request: &ImageRequest) -> Vec<(&'static str, Value)> {
    let size = request.size.map(|s| format!("{}x{}", s.width, s.height));
    let optional = [
        ("size", size.map(Value::from)),
        ("quality", request.quality.clone().map(Value::from)),
        (
            "background",
            request.background.map(|b| Value::from(b.as_str())),
        ),
        (
            "output_format",
            request.output_format.map(|f| Value::from(f.as_str())),
        ),
        ("n", request.count.map(Value::from)),
        ("seed", request.seed.map(Value::from)),
    ];
    let mut fields = vec![
        ("model", json!(request.model)),
        ("prompt", json!(request.prompt)),
    ];
    fields.extend(
        optional
            .into_iter()
            .filter_map(|(name, value)| Some((name, value?))),
    );
    fields
}

fn object(fields: Vec<(&'static str, Value)>) -> Map<String, Value> {
    let fields = fields.into_iter();
    fields
        .map(|(name, value)| (name.to_owned(), value))
        .collect()
}

/// The body for `OpenAI`'s own API; with images it goes to `images/edits`.
pub(crate) fn openai_body(request: &ImageRequest) -> Result<Value, LlmProviderError> {
    let mut body = object(fields(request));
    if !request.images.is_empty() {
        let images = request.images.iter();
        let images: Vec<Value> = images
            .map(|i| json!({ "image_url": media_url(i) }))
            .collect();
        body.insert("images".into(), json!(images));
    }
    with_options(Value::Object(body), &request.provider_options)
}

/// The body for another server of `OpenAI`'s dialect: JSON, or a form when it holds images. `response_format`
/// asks the server for the image instead of its URL; Azure's models refuse the field.
pub(crate) fn compat_body(
    request: &ImageRequest,
    response_format: bool,
) -> Result<Body, LlmProviderError> {
    let mut fields = fields(request);
    if response_format {
        fields.push(("response_format", json!("b64_json")));
    }
    if request.images.is_empty() {
        let body = Value::Object(object(fields));
        return with_options(body, &request.provider_options).map(Body::Json);
    }
    let images = request.images.iter().map(|image| match image {
        MediaSource::Base64 { media_type, data } => STANDARD
            .decode(data)
            .map(|bytes| (media_type.as_str(), bytes))
            .map_err(|_| LlmProviderError::configuration("the data of an image must be base64")),
        MediaSource::Url { .. } => Err(LlmProviderError::configuration(
            "this provider takes an image only as base64 data, not by URL",
        )),
    });
    let images: Vec<(&str, Vec<u8>)> = images.collect::<Result<_, _>>()?;
    let name = if images.len() == 1 {
        "image"
    } else {
        "image[]"
    };
    let files: Vec<FilePart<'_>> = images
        .iter()
        .map(|(media_type, bytes)| FilePart {
            name,
            filename: media_type.to_ascii_lowercase().replacen('/', ".", 1),
            media_type,
            bytes,
        })
        .collect();
    let texts: Vec<(&str, String)> = fields.iter().map(|(n, v)| (*n, form_text(v))).collect();
    let texts: Vec<(&str, &str)> = texts.iter().map(|(n, v)| (*n, v.as_str())).collect();
    form(&texts, &request.provider_options, &files).map(Body::Form)
}

/// `preferences` is `OpenRouter`'s `provider` object.
pub(crate) fn openrouter_body(
    request: &ImageRequest,
    preferences: Option<&Value>,
) -> Result<Value, LlmProviderError> {
    let mut body = object(fields(request));
    put(&mut body, "aspect_ratio", request.aspect_ratio.as_ref());
    put(&mut body, "resolution", request.resolution.as_ref());
    if !request.images.is_empty() {
        let images = request.images.iter();
        let references: Vec<Value> = images
            .map(|i| json!({ "type": "image_url", "image_url": { "url": media_url(i) } }))
            .collect();
        body.insert("input_references".into(), json!(references));
    }
    put(&mut body, "provider", preferences);
    with_options(Value::Object(body), &request.provider_options)
}

pub(crate) fn gemini_body(request: &ImageRequest) -> Result<Value, LlmProviderError> {
    let mut parts = vec![json!({ "text": request.prompt })];
    parts.extend(request.images.iter().map(|image| match image {
        MediaSource::Base64 { media_type, data } => {
            json!({ "inlineData": { "mimeType": media_type, "data": data } })
        }
        MediaSource::Url { url } => json!({ "fileData": { "fileUri": url } }),
    }));
    let mut image = Map::new();
    put(&mut image, "aspectRatio", request.aspect_ratio.as_ref());
    put(&mut image, "imageSize", request.resolution.as_ref());
    let background = request.background.map(|b| b.as_str().to_uppercase());
    put(&mut image, "background", background.as_ref());
    // With TEXT beside it, a model that makes no image answers with a sentence and STOP.
    let mut config = Map::from_iter([("responseModalities".to_string(), json!(["IMAGE"]))]);
    if !image.is_empty() {
        config.insert("imageConfig".into(), Value::Object(image));
    }
    if let Some(format) = request.output_format {
        let mime_type = format!("IMAGE_{}", format.as_str().to_uppercase());
        config.insert(
            "responseFormat".into(),
            json!({ "image": { "mimeType": mime_type } }),
        );
    }
    let body = json!({
        "contents": [{ "role": "user", "parts": parts }],
        "generationConfig": config,
    });
    with_options(body, &request.provider_options)
}

/// Reads an answer of `OpenAI`'s dialect.
pub(crate) fn parse_openai(
    kind: ProviderKind,
    raw: &[u8],
    request: &ImageRequest,
) -> Result<ImageResponse, LlmProviderError> {
    let answer = json_object(raw, "image")?;
    upstream_error(kind, answer.get("error"), |resp| {
        openai_dialect_error(resp, &request.model)
    })?;
    let format = answer.get("output_format").and_then(Value::as_str);
    let stated = format
        .filter(|f| matches!(*f, "png" | "jpeg" | "webp"))
        .map(|f| format!("image/{f}"));
    let data = answer.get("data").and_then(Value::as_array);
    let images = data
        .into_iter()
        .flatten()
        .map(|entry| {
            let data = entry.get("b64_json").and_then(Value::as_str);
            let data =
                data.ok_or_else(|| LlmProviderError::parse("an entry of the answer has no image"))?;
            image(
                data,
                non_empty(entry, "media_type").or_else(|| stated.clone()),
            )
        })
        .collect::<Result<_, _>>()?;
    response(
        images,
        ImageResponse {
            model: non_empty(&answer, "model"),
            usage: openai_usage(&answer),
            upstream_route: (kind == ProviderKind::Openrouter)
                .then(|| parse_openrouter_route(&answer))
                .flatten(),
            ..ImageResponse::default()
        },
    )
}

pub(crate) fn parse_gemini(
    raw: &[u8],
    request: &ImageRequest,
) -> Result<ImageResponse, LlmProviderError> {
    let answer = answer_object(raw, "image", &request.model)?;
    let candidate = finished_candidate(&answer, "image")?;
    let parts = candidate
        .pointer("/content/parts")
        .and_then(Value::as_array);
    let images = parts
        .into_iter()
        .flatten()
        // A thought is a draft.
        .filter(|part| part.get("thought") != Some(&Value::Bool(true)))
        .filter_map(|part| part.get("inlineData"))
        .filter(|file| file.is_object())
        .map(|file| {
            let data = file.get("data").and_then(Value::as_str).unwrap_or_default();
            image(data, non_empty(file, "mimeType"))
        })
        .collect::<Result<_, _>>()?;
    let (input_tokens, output_tokens) = gemini_token_counts(&answer);
    response(
        images,
        ImageResponse {
            model: non_empty(&answer, "modelVersion"),
            usage: usage(input_tokens, output_tokens),
            ..ImageResponse::default()
        },
    )
}

fn response(
    images: Vec<GeneratedImage>,
    rest: ImageResponse,
) -> Result<ImageResponse, LlmProviderError> {
    if images.is_empty() {
        return Err(LlmProviderError::parse("the answer has no image"));
    }
    Ok(ImageResponse { images, ..rest })
}

/// An image of the type the provider states, or else of the type its first bytes show.
fn image(data: &str, stated: Option<String>) -> Result<GeneratedImage, LlmProviderError> {
    let data = STANDARD
        .decode(data)
        .map_err(|e| LlmProviderError::parse(format!("an image is not base64: {e}")))?;
    if data.is_empty() {
        return Err(LlmProviderError::parse("an image of the answer is empty"));
    }
    let media_type = stated
        .or_else(|| sniff(&data).map(ToOwned::to_owned))
        .ok_or_else(|| LlmProviderError::parse("the answer does not say what type an image is"))?;
    Ok(GeneratedImage { media_type, data })
}

/// The image type patterns of the WHATWG MIME Sniffing Standard, for the formats a request can name.
fn sniff(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if data.starts_with(b"\xff\xd8\xff") {
        Some("image/jpeg")
    } else if data.starts_with(b"RIFF") && data.get(8..14) == Some(b"WEBPVP") {
        Some("image/webp")
    } else {
        None
    }
}

/// The usage of an answer of OpenAI's dialect.
pub(crate) fn openai_usage(answer: &Value) -> Option<ImageUsage> {
    let counts = answer.get("usage")?;
    let count = |names: [&str; 2]| {
        names
            .iter()
            .find_map(|name| counts.get(name).and_then(token_count))
    };
    usage(
        count(["input_tokens", "prompt_tokens"]),
        count(["output_tokens", "completion_tokens"]),
    )
}

fn usage(input_tokens: Option<u64>, output_tokens: Option<u64>) -> Option<ImageUsage> {
    let usage = ImageUsage {
        input_tokens,
        output_tokens,
    };
    (usage != ImageUsage::default()).then_some(usage)
}
