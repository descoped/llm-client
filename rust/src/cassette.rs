use crate::credential::ProviderAuthMode;
use crate::error::LlmProviderError;
use crate::profile::ProviderKind;
use crate::provider::{
    Chat, ChunkStream, Decider, Embedder, ImageGenerator, Provider, SpeechGenerator, Transcriber,
    check_request_depth,
};
use crate::types::{ChatCapability, LlmRequest, LlmResponse, ModelInfo};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

/// Serializes any JSON value according to RFC 8785 (JCS): UTF-16 code-unit key order and
/// ECMAScript `Number::toString` formatting.
pub fn jcs_canonicalize(value: &Value) -> Result<String, LlmProviderError> {
    let mut out = String::new();
    write_jcs(value, &mut out)?;
    Ok(out)
}

fn write_jcs(value: &Value, out: &mut String) -> Result<(), LlmProviderError> {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(num) => {
            if let Some(i) = num.as_i64()
                && (-9_007_199_254_740_991..=9_007_199_254_740_991).contains(&i)
            {
                out.push_str(&i.to_string());
                return Ok(());
            } else if let Some(u) = num.as_u64()
                && u <= 9_007_199_254_740_991
            {
                out.push_str(&u.to_string());
                return Ok(());
            }
            let f = num
                .as_f64()
                .ok_or_else(|| LlmProviderError::internal("non-f64 JSON number"))?;
            write_jcs_f64(f, out)?;
        }
        Value::String(s) => {
            let escaped = serde_json::to_string(s)
                .map_err(|e| LlmProviderError::internal(format!("string escape failed: {e}")))?;
            out.push_str(&escaped);
        }
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_jcs(item, out)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|(a, _), (b, _)| a.encode_utf16().cmp(b.encode_utf16()));
            out.push('{');
            for (i, (k, v)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let escaped_k = serde_json::to_string(k)
                    .map_err(|e| LlmProviderError::internal(format!("key escape failed: {e}")))?;
                out.push_str(&escaped_k);
                out.push(':');
                write_jcs(v, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn write_jcs_f64(val: f64, out: &mut String) -> Result<(), LlmProviderError> {
    if !val.is_finite() {
        return Err(LlmProviderError::internal(
            "non-finite floating point number not allowed in JCS",
        ));
    }
    if val == 0.0 {
        out.push('0');
        return Ok(());
    }
    let sign = if val.is_sign_negative() { "-" } else { "" };
    let a = val.abs();
    // Integers up to 2^53 are exact in a double and print as plain digits. Above that, ECMAScript
    // Number::toString (and so RFC 8785) prints the shortest round-trip digits padded with zeros, which
    // the ryu path below produces; printing the exact binary expansion would not match.
    if a.fract() == 0.0 && a <= 9_007_199_254_740_992.0 {
        out.push_str(sign);
        out.push_str(&format!("{a:.0}"));
        return Ok(());
    }
    let mut buf = ryu::Buffer::new();
    let s = buf.format_finite(a);
    // Normalize ryu output to ES/JCS rules (strip `.0` for integers; fixed notation in [1e-6, 1e21)).
    if let Some((mant, exp_str)) = s.split_once('e') {
        let exp: i32 = exp_str.parse().unwrap_or(0);
        let digits: String = mant.chars().filter(|&c| c != '.').collect();
        if (-6..21).contains(&exp) {
            out.push_str(sign);
            if exp >= 0 {
                let int_len = (exp + 1) as usize;
                if int_len >= digits.len() {
                    out.push_str(&digits);
                    out.extend(std::iter::repeat_n('0', int_len - digits.len()));
                } else {
                    out.push_str(&digits[..int_len]);
                    out.push('.');
                    out.push_str(&digits[int_len..]);
                }
            } else {
                out.push_str("0.");
                out.extend(std::iter::repeat_n('0', (-exp - 1) as usize));
                out.push_str(&digits);
            }
        } else {
            let trimmed_mant = mant.strip_suffix(".0").unwrap_or(mant);
            out.push_str(sign);
            out.push_str(trimmed_mant);
            // ECMAScript writes the exponent's sign either way: e+21, e-7.
            out.push_str(&format!("e{exp:+}"));
        }
    } else {
        out.push_str(sign);
        out.push_str(s.strip_suffix(".0").unwrap_or(s));
    }
    Ok(())
}

/// Computes the deterministic cross-language RFC 8785 (JCS) SHA-256 request digest.
pub fn request_digest(request: &LlmRequest) -> Result<String, LlmProviderError> {
    // serde_json would write such a number as null.
    if [request.sampling.temperature, request.sampling.top_p]
        .into_iter()
        .flatten()
        .any(|v| !v.is_finite())
    {
        return Err(LlmProviderError::internal(
            "a number that is not finite has no JCS form",
        ));
    }
    check_request_depth(request)?;
    let val = serde_json::to_value(request)
        .map_err(|e| LlmProviderError::internal(format!("serialize request failed: {e}")))?;
    let canonical = jcs_canonicalize(&val)?;
    let digest = Sha256::digest(canonical.as_bytes());
    Ok(hex::encode(digest))
}

object_form!("CassetteEntry", {
    #[derive(Debug, Clone, PartialEq)]
    #[serde(deny_unknown_fields)]
    pub struct CassetteEntry {
        pub request_digest: String,
        pub response: LlmResponse,
    }
});

object_form!("LlmCassette", {
    #[derive(Debug, Clone, PartialEq)]
    #[serde(deny_unknown_fields)]
    pub struct LlmCassette {
        pub scenario: String,
        pub capabilities: BTreeSet<ChatCapability>,
        pub entries: Vec<CassetteEntry>,
    }
});

/// Wraps a provider and records the successful unary `dispatch` responses of its chat as cassette entries
/// (`spec/v0.3.md` §6.4). It gives out what the inner provider gives out; only the chat's calls are recorded.
pub struct RecordingProvider {
    inner: Arc<dyn Provider>,
    chat: Option<Arc<RecordingChat>>,
}

struct RecordingChat {
    inner: Arc<dyn Chat>,
    entries: Mutex<Vec<CassetteEntry>>,
}

impl RecordingProvider {
    pub fn new(inner: Arc<dyn Provider>) -> Self {
        let chat = inner.chat().map(|inner| {
            Arc::new(RecordingChat {
                inner,
                entries: Mutex::new(Vec::new()),
            })
        });
        Self { inner, chat }
    }

    /// The entries recorded so far, with the inner chat's capabilities; none without a chat.
    pub fn into_cassette(&self, scenario: impl Into<String>) -> LlmCassette {
        let (capabilities, entries) = self.chat.as_ref().map_or_else(Default::default, |chat| {
            (
                chat.inner.capabilities(),
                chat.entries.lock().unwrap().clone(),
            )
        });
        LlmCassette {
            scenario: scenario.into(),
            capabilities,
            entries,
        }
    }
}

#[async_trait::async_trait]
impl Provider for RecordingProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn kind(&self) -> ProviderKind {
        self.inner.kind()
    }

    fn auth_mode(&self) -> ProviderAuthMode {
        self.inner.auth_mode()
    }

    async fn list_models(
        &self,
        cancel: &CancellationToken,
    ) -> Result<Vec<ModelInfo>, LlmProviderError> {
        self.inner.list_models(cancel).await
    }

    /// The inner provider's chat, whose unary responses are recorded.
    fn chat(&self) -> Option<Arc<dyn Chat>> {
        self.chat.clone().map(|chat| chat as Arc<dyn Chat>)
    }

    /// The inner provider's; its calls are not recorded.
    fn embedder(&self) -> Option<Arc<dyn Embedder>> {
        self.inner.embedder()
    }

    /// The inner provider's; its calls are not recorded.
    fn image_generator(&self) -> Option<Arc<dyn ImageGenerator>> {
        self.inner.image_generator()
    }

    /// The inner provider's; its calls are not recorded.
    fn speech_generator(&self) -> Option<Arc<dyn SpeechGenerator>> {
        self.inner.speech_generator()
    }

    /// The inner provider's; its calls are not recorded.
    fn transcriber(&self) -> Option<Arc<dyn Transcriber>> {
        self.inner.transcriber()
    }

    /// The inner provider's; its calls are not recorded.
    fn decider(&self) -> Option<Arc<dyn Decider>> {
        self.inner.decider()
    }
}

#[async_trait::async_trait]
impl Chat for RecordingChat {
    fn capabilities(&self) -> BTreeSet<ChatCapability> {
        self.inner.capabilities()
    }

    fn min_output_tokens(&self) -> u32 {
        self.inner.min_output_tokens()
    }

    async fn dispatch(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
    ) -> Result<LlmResponse, LlmProviderError> {
        // Judged after the provider, so that a request it refuses fails with its error.
        let digest = request_digest(&request);
        let resp = self.inner.dispatch(request, cancel).await?;
        self.entries.lock().unwrap().push(CassetteEntry {
            request_digest: digest?,
            response: resp.clone(),
        });
        Ok(resp)
    }

    async fn dispatch_stream(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
    ) -> Result<ChunkStream, LlmProviderError> {
        self.inner.dispatch_stream(request, cancel).await
    }
}

/// Serves a cassette's entries with no network access (`spec/v0.3.md` §6.4). Its chat replays them; it
/// gives out no other call interface.
pub struct ReplayProvider {
    kind: ProviderKind,
    chat: Arc<ReplayChat>,
}

struct ReplayChat {
    capabilities: BTreeSet<ChatCapability>,
    queues: Mutex<HashMap<String, VecDeque<LlmResponse>>>,
}

impl ReplayProvider {
    pub fn from_cassette(kind: ProviderKind, cassette: &LlmCassette) -> Self {
        let mut queues: HashMap<String, VecDeque<LlmResponse>> = HashMap::new();
        for entry in &cassette.entries {
            queues
                .entry(entry.request_digest.clone())
                .or_default()
                .push_back(entry.response.clone());
        }
        Self {
            kind,
            chat: Arc::new(ReplayChat {
                capabilities: cassette.capabilities.clone(),
                queues: Mutex::new(queues),
            }),
        }
    }
}

#[async_trait::async_trait]
impl Provider for ReplayProvider {
    fn name(&self) -> &str {
        "cassette-replay"
    }

    fn kind(&self) -> ProviderKind {
        self.kind
    }

    fn auth_mode(&self) -> ProviderAuthMode {
        ProviderAuthMode::Unspecified
    }

    async fn list_models(
        &self,
        cancel: &CancellationToken,
    ) -> Result<Vec<ModelInfo>, LlmProviderError> {
        if cancel.is_cancelled() {
            return Err(LlmProviderError::Cancelled);
        }
        Err(LlmProviderError::configuration(
            "ReplayProvider does not support list_models",
        ))
    }

    fn chat(&self) -> Option<Arc<dyn Chat>> {
        Some(self.chat.clone())
    }
}

#[async_trait::async_trait]
impl Chat for ReplayChat {
    fn capabilities(&self) -> BTreeSet<ChatCapability> {
        self.capabilities.clone()
    }

    async fn dispatch(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
    ) -> Result<LlmResponse, LlmProviderError> {
        if cancel.is_cancelled() {
            return Err(LlmProviderError::Cancelled);
        }
        let digest = request_digest(&request)?;
        let mut queues = self.queues.lock().unwrap();
        if let Some(queue) = queues.get_mut(&digest)
            && let Some(resp) = queue.pop_front()
        {
            return Ok(resp);
        }
        Err(LlmProviderError::internal(format!(
            "cassette miss for request digest {digest}"
        )))
    }

    /// Cassettes record unary responses only, so replaying a stream is refused (after the cancel check).
    async fn dispatch_stream(
        &self,
        _request: LlmRequest,
        cancel: &CancellationToken,
    ) -> Result<ChunkStream, LlmProviderError> {
        if cancel.is_cancelled() {
            return Err(LlmProviderError::Cancelled);
        }
        Err(LlmProviderError::CapabilityUnsupported {
            capability: ChatCapability::Streaming,
        })
    }
}
