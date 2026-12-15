use crate::error::ProfileError;
use crate::types::ReasoningEffort;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use url::{Host, Url};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    Openai,
    OpenaiCompatible,
    Gemini,
    Anthropic,
    Openrouter,
}

impl ProviderKind {
    pub const ALL: [ProviderKind; 5] = [
        ProviderKind::Openai,
        ProviderKind::OpenaiCompatible,
        ProviderKind::Gemini,
        ProviderKind::Anthropic,
        ProviderKind::Openrouter,
    ];

    pub fn catalog_provider(self) -> &'static str {
        match self {
            Self::Openai | Self::OpenaiCompatible => "openai",
            Self::Gemini => "gemini",
            Self::Anthropic => "anthropic",
            Self::Openrouter => "openrouter",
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
                detail: format!(
                    "id '{}' must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{{0,63}}$",
                    params.id
                ),
            });
        }

        // Azure fields allowed ONLY on openai_compatible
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

        let allows_authless =
            params.kind == ProviderKind::OpenaiCompatible && is_loopback && api_version.is_none();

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
            serde_json::from_value(kind_val.clone()).map_err(|e| ProfileError::InvalidId {
                detail: format!("invalid kind: {e}"),
            })?;
        let base_url = opt_string(obj.get("base_url"), "base_url")?;
        let api_version = opt_string(obj.get("api_version"), "api_version")?;
        let deployment = opt_string(obj.get("deployment"), "deployment")?;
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
                Some(v) => Some(serde_json::from_value(v.clone()).map_err(|e| {
                    ProfileError::InvalidId {
                        detail: format!("invalid default_reasoning: {e}"),
                    }
                })?),
            };

        Self::new(ProviderProfileParams {
            id,
            kind,
            base_url,
            api_version,
            deployment,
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

    /// Whether a provider may be built without a credential: loopback `openai_compatible` only.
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

fn is_loopback_host(host: &Host<&str>) -> bool {
    match host {
        Host::Domain(d) => d.eq_ignore_ascii_case("localhost"),
        Host::Ipv4(ip) => ip.octets() == [127, 0, 0, 1],
        Host::Ipv6(ip) => ip.is_loopback(),
    }
}

fn validate_and_normalize_base_url(raw: &str) -> Result<(String, bool), ProfileError> {
    if raw.trim() != raw {
        return Err(ProfileError::InvalidBaseUrl {
            detail: "base_url must not contain leading or trailing whitespace".into(),
        });
    }
    let parsed = Url::parse(raw).map_err(|e| ProfileError::InvalidBaseUrl {
        detail: format!("malformed URL '{raw}': {e}"),
    })?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(ProfileError::InvalidBaseUrl {
            detail: "base_url must not contain userinfo".into(),
        });
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(ProfileError::InvalidBaseUrl {
            detail: "base_url must not contain query or fragment".into(),
        });
    }
    let host = parsed.host().ok_or_else(|| ProfileError::InvalidBaseUrl {
        detail: "base_url must have a host".into(),
    })?;
    let loopback = is_loopback_host(&host);
    match parsed.scheme() {
        "https" => {}
        "http" => {
            if !loopback {
                return Err(ProfileError::InsecureBaseUrl {
                    url: raw.to_string(),
                });
            }
        }
        other => {
            return Err(ProfileError::InvalidBaseUrl {
                detail: format!("unsupported scheme '{other}'"),
            });
        }
    }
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
