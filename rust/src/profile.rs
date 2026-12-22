use crate::error::ProfileError;
use crate::punycode::is_ascii_or_punycode;
use crate::types::ReasoningEffort;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::net::{Ipv4Addr, Ipv6Addr};
use url::Url;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    Openai,
    OpenaiCompatible,
    Gemini,
    Anthropic,
    Openrouter,
    /// TypeSafe's System One decision protocol (spec §7.6): decisions and no chat.
    SystemOne,
}

impl ProviderKind {
    pub const ALL: [ProviderKind; 6] = [
        ProviderKind::Openai,
        ProviderKind::OpenaiCompatible,
        ProviderKind::Gemini,
        ProviderKind::Anthropic,
        ProviderKind::Openrouter,
        ProviderKind::SystemOne,
    ];

    pub fn catalog_provider(self) -> &'static str {
        match self {
            Self::Openai | Self::OpenaiCompatible => "openai",
            Self::Gemini => "gemini",
            Self::Anthropic => "anthropic",
            Self::Openrouter => "openrouter",
            Self::SystemOne => "system_one",
        }
    }
}

/// The assistant message field in which an `openai_compatible` server takes its reasoning text
/// back. Servers differ, and some refuse a field they do not know.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningField {
    ReasoningContent,
    Reasoning,
}

impl ReasoningField {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReasoningContent => "reasoning_content",
            Self::Reasoning => "reasoning",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderProfileParams {
    pub id: String,
    pub kind: ProviderKind,
    pub base_url: Option<String>,
    pub api_version: Option<String>,
    pub deployment: Option<String>,
    pub reasoning_field: Option<ReasoningField>,
    pub serves: Vec<String>,
    pub default_model: Option<String>,
    pub default_reasoning: Option<ReasoningEffort>,
}

impl ProviderProfileParams {
    pub fn new(id: impl Into<String>, kind: ProviderKind) -> Self {
        Self {
            id: id.into(),
            kind,
            base_url: None,
            api_version: None,
            deployment: None,
            reasoning_field: None,
            serves: Vec::new(),
            default_model: None,
            default_reasoning: None,
        }
    }

    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    pub fn with_azure(
        mut self,
        deployment: impl Into<String>,
        api_version: impl Into<String>,
    ) -> Self {
        self.deployment = Some(deployment.into());
        self.api_version = Some(api_version.into());
        self
    }

    pub fn with_reasoning_field(mut self, field: ReasoningField) -> Self {
        self.reasoning_field = Some(field);
        self
    }

    pub fn with_serves(mut self, serves: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.serves = serves.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = Some(model.into());
        self
    }

    pub fn with_default_reasoning(mut self, reasoning: ReasoningEffort) -> Self {
        self.default_reasoning = Some(reasoning);
        self
    }
}

/// Validated, immutable, secret-free provider profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProviderProfile {
    id: String,
    kind: ProviderKind,
    base_url: Option<String>,
    api_version: Option<String>,
    deployment: Option<String>,
    reasoning_field: Option<ReasoningField>,
    serves: Vec<String>,
    default_model: Option<String>,
    default_reasoning: Option<ReasoningEffort>,
    #[serde(skip)]
    allows_authless: bool,
}

impl ProviderProfile {
    pub fn new(params: ProviderProfileParams) -> Result<Self, ProfileError> {
        if !is_valid_identifier(&params.id) {
            return Err(ProfileError::InvalidId {
                detail: "id must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$".into(),
            });
        }

        // Fields allowed ONLY on openai_compatible
        if params.kind != ProviderKind::OpenaiCompatible {
            if params.api_version.is_some() {
                return Err(ProfileError::FieldNotHonoured {
                    field: "api_version".into(),
                    provider_kind: params.kind,
                });
            }
            if params.deployment.is_some() {
                return Err(ProfileError::FieldNotHonoured {
                    field: "deployment".into(),
                    provider_kind: params.kind,
                });
            }
            if params.reasoning_field.is_some() {
                return Err(ProfileError::FieldNotHonoured {
                    field: "reasoning_field".into(),
                    provider_kind: params.kind,
                });
            }
        }

        let (api_version, deployment) = match (params.api_version, params.deployment) {
            (Some(v), Some(d)) => {
                if v.trim().is_empty() || d.trim().is_empty() {
                    return Err(ProfileError::InvalidAzureConfig {
                        detail: "api_version and deployment must be non-empty".into(),
                    });
                }
                if matches!(d.trim(), "." | "..") {
                    return Err(ProfileError::InvalidAzureConfig {
                        detail: "deployment must not be '.' or '..'".into(),
                    });
                }
                if params.reasoning_field.is_some() {
                    return Err(ProfileError::InvalidAzureConfig {
                        detail: "reasoning_field cannot be set with the Azure fields".into(),
                    });
                }
                (Some(v), Some(d))
            }
            (None, None) => (None, None),
            _ => {
                return Err(ProfileError::InvalidAzureConfig {
                    detail: "api_version and deployment must both be set or both omitted".into(),
                });
            }
        };

        let (base_url, is_loopback) = match params.base_url {
            Some(raw) => {
                let (normalized, loopback) = validate_and_normalize_base_url(&raw)?;
                (Some(normalized), loopback)
            }
            None => {
                if params.kind == ProviderKind::OpenaiCompatible {
                    return Err(ProfileError::MissingBaseUrl {
                        profile_id: params.id,
                    });
                }
                (None, false)
            }
        };

        // A local server often runs without a key (spec §2.2).
        let allows_authless = match params.kind {
            ProviderKind::OpenaiCompatible => is_loopback && api_version.is_none(),
            ProviderKind::SystemOne => is_loopback,
            ProviderKind::Openai
            | ProviderKind::Gemini
            | ProviderKind::Anthropic
            | ProviderKind::Openrouter => false,
        };

        let mut seen_serves = HashSet::with_capacity(params.serves.len());
        let mut serves = Vec::with_capacity(params.serves.len());
        for model in params.serves {
            if seen_serves.insert(model.clone()) {
                serves.push(model);
            }
        }

        Ok(Self {
            id: params.id,
            kind: params.kind,
            base_url,
            api_version,
            deployment,
            reasoning_field: params.reasoning_field,
            serves,
            default_model: params.default_model,
            default_reasoning: params.default_reasoning,
            allows_authless,
        })
    }

    /// Strict parser from a plain JSON object/map, refusing unknown keys fail-closed.
    pub fn from_json_value(value: &Value) -> Result<Self, ProfileError> {
        const KNOWN: &[&str] = &[
            "id",
            "kind",
            "base_url",
            "api_version",
            "deployment",
            "reasoning_field",
            "serves",
            "default_model",
            "default_reasoning",
        ];
        let obj = value.as_object().ok_or_else(|| ProfileError::InvalidId {
            detail: "profile must be a JSON object".into(),
        })?;
        for k in obj.keys() {
            if !KNOWN.contains(&k.as_str()) {
                return Err(ProfileError::UnknownField { field: k.clone() });
            }
        }
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| ProfileError::InvalidId {
                detail: "missing string field 'id'".into(),
            })?
            .to_string();
        let kind_val = obj.get("kind").ok_or_else(|| ProfileError::InvalidId {
            detail: "missing field 'kind'".into(),
        })?;
        let kind: ProviderKind =
            serde_json::from_value(kind_val.clone()).map_err(|_| ProfileError::InvalidId {
                detail: "invalid kind".into(),
            })?;
        let base_url = opt_string(obj.get("base_url"), "base_url")?;
        let api_version = opt_string(obj.get("api_version"), "api_version")?;
        let deployment = opt_string(obj.get("deployment"), "deployment")?;
        let reasoning_field =
            match obj.get("reasoning_field") {
                None | Some(Value::Null) => None,
                Some(v) => Some(serde_json::from_value(v.clone()).map_err(|_| {
                    ProfileError::InvalidId {
                        detail: "invalid reasoning_field".into(),
                    }
                })?),
            };
        let default_model = opt_string(obj.get("default_model"), "default_model")?;
        let serves = match obj.get("serves") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(arr)) => {
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item.as_str().ok_or_else(|| ProfileError::InvalidId {
                        detail: "serves entries must be strings".into(),
                    })?;
                    out.push(s.to_string());
                }
                out
            }
            _ => {
                return Err(ProfileError::InvalidId {
                    detail: "serves must be an array of strings".into(),
                });
            }
        };
        let default_reasoning =
            match obj.get("default_reasoning") {
                None | Some(Value::Null) => None,
                Some(v) => Some(serde_json::from_value(v.clone()).map_err(|_| {
                    ProfileError::InvalidId {
                        detail: "invalid default_reasoning".into(),
                    }
                })?),
            };

        Self::new(ProviderProfileParams {
            id,
            kind,
            base_url,
            api_version,
            deployment,
            reasoning_field,
            serves,
            default_model,
            default_reasoning,
        })
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn kind(&self) -> ProviderKind {
        self.kind
    }

    /// Whether a provider may be built without a credential: a loopback `system_one`, or a loopback
    /// `openai_compatible` that is not Azure.
    pub fn allows_authless(&self) -> bool {
        self.allows_authless
    }

    pub fn base_url(&self) -> Option<&str> {
        self.base_url.as_deref()
    }

    pub fn api_version(&self) -> Option<&str> {
        self.api_version.as_deref()
    }

    pub fn deployment(&self) -> Option<&str> {
        self.deployment.as_deref()
    }

    /// The assistant message field in which the server takes its reasoning text back.
    pub fn reasoning_field(&self) -> Option<ReasoningField> {
        self.reasoning_field
    }

    pub fn is_azure(&self) -> bool {
        self.api_version.is_some() && self.deployment.is_some()
    }

    pub fn serves(&self) -> &[String] {
        &self.serves
    }

    pub fn default_model(&self) -> Option<&str> {
        self.default_model.as_deref()
    }

    pub fn default_reasoning(&self) -> Option<ReasoningEffort> {
        self.default_reasoning
    }
}

fn opt_string(val: Option<&Value>, field: &str) -> Result<Option<String>, ProfileError> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        _ => Err(ProfileError::InvalidId {
            detail: format!("field '{field}' must be a string"),
        }),
    }
}

fn invalid_base_url(detail: &str) -> ProfileError {
    ProfileError::InvalidBaseUrl {
        detail: detail.into(),
    }
}

/// The authority of `after_scheme` (up to the first `/`, `?` or `#`), exactly as written, and what
/// follows it.
fn split_authority(after_scheme: &str) -> (&str, &str) {
    after_scheme.split_at(
        after_scheme
            .find(['/', '?', '#'])
            .unwrap_or(after_scheme.len()),
    )
}

/// The host of an authority without userinfo, as written, an IPv6 one with its brackets. Refused:
/// no host, an open bracket, and a port that is not empty or a number from 1 to 65535.
fn host_of(authority: &str) -> Result<&str, ProfileError> {
    let host_end = if authority.starts_with('[') {
        authority
            .find(']')
            .map(|at| at + 1)
            .ok_or_else(|| invalid_base_url("base_url host is not a valid IPv6 address"))?
    } else {
        authority.find(':').unwrap_or(authority.len())
    };
    let (host, rest) = authority.split_at(host_end);
    if host.is_empty() {
        return Err(invalid_base_url("base_url must have a host"));
    }
    if !rest.is_empty() && !rest.strip_prefix(':').is_some_and(is_port) {
        return Err(invalid_base_url(
            "base_url port must be a number from 1 to 65535",
        ));
    }
    Ok(host)
}

/// An empty port is the scheme's own (RFC 3986 §3.2.3); port 0 is reserved (RFC 6335 §6).
fn is_port(port: &str) -> bool {
    port.is_empty()
        || (port.bytes().all(|b| b.is_ascii_digit())
            && port.parse::<u16>().is_ok_and(|number| number != 0))
}

/// Exact loopback hosts only (spec §2.3), judged on the host as written: `localhost`
/// (case-insensitive), `127.0.0.1` and `[::1]`. The URL parser's normal forms (`127.1`,
/// `2130706433`, `0x7f.0.0.1`, `[0:0:0:0:0:0:0:1]`) are refused.
fn is_loopback_host(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "[::1]"
}

/// The longest label and host name DNS carries (RFC 1035 section 2.3.4).
const MAX_LABEL: usize = 63;
const MAX_NAME: usize = 253;

/// Whether `host` is an IPv6 address in brackets, an IPv4 address, or a name (spec §2.3): labels of
/// letters, digits, `-` and `_`, with no `-` at either end, and one trailing dot allowed. A host
/// whose last label is a number, in decimal or as `0x` hex, can only be an IPv4 address.
fn is_host(host: &str) -> bool {
    if let Some(address) = host.strip_prefix('[') {
        return address
            .strip_suffix(']')
            .is_some_and(|a| a.parse::<Ipv6Addr>().is_ok());
    }
    let name = host.strip_suffix('.').unwrap_or(host);
    if name.rsplit('.').next().is_some_and(is_number) {
        return host.parse::<Ipv4Addr>().is_ok();
    }
    name.len() <= MAX_NAME
        && name.split('.').all(|label| {
            (1..=MAX_LABEL).contains(&label.len())
                && is_ascii_or_punycode(label)
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        })
}

/// Whether URL parsers read a host's last label as a number, and the host as an IPv4 address
/// (WHATWG URL, "ends in a number").
fn is_number(label: &str) -> bool {
    match label.strip_prefix("0x").or(label.strip_prefix("0X")) {
        Some(hex) => hex.bytes().all(|b| b.is_ascii_hexdigit()),
        None => !label.is_empty() && label.bytes().all(|b| b.is_ascii_digit()),
    }
}

/// Whether `path` holds only the characters of an RFC 3986 path, each `%` with its two hex digits.
fn is_path(path: &str) -> bool {
    let mut bytes = path.bytes();
    while let Some(b) = bytes.next() {
        let allowed = match b {
            b'%' => (0..2).all(|_| bytes.next().is_some_and(|h| h.is_ascii_hexdigit())),
            _ => b.is_ascii_alphanumeric() || b"-._~!$&'()*+,;=:@/".contains(&b),
        };
        if !allowed {
            return false;
        }
    }
    true
}

/// An RFC 3986 scheme: an ASCII letter, then ASCII letters, digits, `+`, `-` or `.`.
fn is_bare_scheme(s: &str) -> bool {
    let mut chars = s.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
}

/// Checks a base URL as written (spec §2.3), so what is judged is what the request goes to, and
/// every language refuses the same ones. No message but `insecure_base_url`'s echoes `raw`: it may
/// carry `user:password@` userinfo.
fn validate_and_normalize_base_url(raw: &str) -> Result<(String, bool), ProfileError> {
    // `char::is_whitespace` is the Unicode White_Space property (spec §2.5). The URL parser
    // would strip or percent-encode both these and the C0 controls and DEL, never refuse them.
    if raw.chars().any(char::is_whitespace) {
        return Err(invalid_base_url("base_url must not contain whitespace"));
    }
    if raw.chars().any(|c| c.is_ascii_control()) {
        return Err(invalid_base_url(
            "base_url must not contain control characters",
        ));
    }
    // The scheme must be followed directly by `//`: the authority judged below is then the
    // one the URL parser connects to (`http:evil.example/://localhost` is refused).
    let Some((scheme, after_scheme)) = raw
        .split_once("://")
        .filter(|(scheme, _)| is_bare_scheme(scheme))
    else {
        return Err(invalid_base_url(
            "base_url must be an absolute URL with scheme://authority",
        ));
    };
    // ASCII only (an IDNA mapping would turn it into another host), and no `\` (read as a path
    // delimiter) or `%` (decoded into the host).
    let (authority, path) = split_authority(after_scheme);
    if !authority.is_ascii() {
        return Err(invalid_base_url(
            "base_url host must be ASCII; write an internationalized host in its IDNA form (xn--)",
        ));
    }
    if authority.contains(['\\', '%']) {
        return Err(invalid_base_url(
            "base_url authority must not contain '\\' or '%'",
        ));
    }
    if authority.contains('@') {
        return Err(invalid_base_url("base_url must not contain userinfo"));
    }
    if path.contains(['?', '#']) {
        return Err(invalid_base_url(
            "base_url must not contain query or fragment",
        ));
    }
    let host = host_of(authority)?;
    let loopback = is_loopback_host(host);
    if scheme.eq_ignore_ascii_case("http") {
        if !loopback {
            return Err(ProfileError::InsecureBaseUrl {
                url: raw.to_string(),
            });
        }
    } else if !scheme.eq_ignore_ascii_case("https") {
        return Err(invalid_base_url(&format!("unsupported scheme '{scheme}'")));
    }
    if !is_host(host) {
        return Err(invalid_base_url("base_url host is not a valid host name"));
    }
    if !is_path(path) {
        return Err(invalid_base_url(
            "base_url path must be percent-encoded (RFC 3986)",
        ));
    }
    // What passes above can still be a host the HTTP library does not address, such as an `xn--`
    // label that is no Punycode.
    Url::parse(raw).map_err(|_| invalid_base_url("malformed URL"))?;
    let normalized = raw.trim_end_matches('/').to_string();
    Ok((normalized, loopback))
}

/// Validated ASCII identifier matching `^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`.
fn is_valid_identifier(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    if !bytes[0].is_ascii_alphanumeric() {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}
