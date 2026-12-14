use crate::error::LlmProviderError;
use serde::{Deserialize, Serialize};
use std::fmt;
use zeroize::Zeroize;

/// Secret-free projection of outbound credential kind, safe for health/status output and logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderAuthMode {
    Unspecified,
    ApiKey,
    OauthBearer,
    GcpAdc,
}

impl ProviderAuthMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unspecified => "unspecified",
            Self::ApiKey => "api_key",
            Self::OauthBearer => "oauth_bearer",
            Self::GcpAdc => "gcp_adc",
        }
    }
}

/// Validated ASCII identifier matching `^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct CredentialRef(String);

impl CredentialRef {
    pub fn new(raw: impl Into<String>) -> Result<Self, String> {
        let s = raw.into();
        if !is_valid_identifier(&s) {
            return Err(format!(
                "identifier '{s}' must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{{0,63}}$"
            ));
        }
        Ok(Self(s))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for CredentialRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

pub(crate) fn is_valid_identifier(s: &str) -> bool {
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

fn is_valid_gcp_label(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes.len() > 63 {
        return false;
    }
    if !(bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit()) {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-')
}

fn validate_header_secret(val: &str, label: &str) -> Result<(), LlmProviderError> {
    if val.trim().is_empty() {
        return Err(LlmProviderError::configuration(format!(
            "{label} must not be empty or whitespace"
        )));
    }
    if val
        .bytes()
        .any(|b| b == b'\r' || b == b'\n' || b == 0 || b < 0x20 || b == 0x7f)
    {
        return Err(LlmProviderError::configuration(format!(
            "{label} contains forbidden control characters"
        )));
    }
    Ok(())
}

/// Closed, non-`Serialize`, redacting credential holding outbound provider auth material.
///
/// Secret bytes are wiped on drop via `zeroize`. `Debug` and `Display` always emit
/// `<redacted:kind>` and never reveal any secret bytes.
#[derive(Clone)]
pub enum ProviderCredential {
    ApiKey {
        key: String,
    },
    OauthBearer {
        token: String,
    },
    GcpAdc {
        project: String,
        location: String,
        access_token: Option<String>,
    },
}

impl ProviderCredential {
    pub fn api_key(key: impl Into<String>) -> Result<Self, LlmProviderError> {
        let key = key.into();
        validate_header_secret(&key, "api_key")?;
        Ok(Self::ApiKey { key })
    }

    pub fn oauth_bearer(token: impl Into<String>) -> Result<Self, LlmProviderError> {
        let token = token.into();
        validate_header_secret(&token, "oauth_bearer")?;
        Ok(Self::OauthBearer { token })
    }

    pub fn gcp_adc(
        project: impl Into<String>,
        location: impl Into<String>,
        access_token: Option<String>,
    ) -> Result<Self, LlmProviderError> {
        let project = project.into();
        let location = location.into();
        if !is_valid_gcp_label(&project) {
            return Err(LlmProviderError::configuration(
                "gcp_adc project must match ^[a-z0-9][a-z0-9-]{0,62}$",
            ));
        }
        if !is_valid_gcp_label(&location) {
            return Err(LlmProviderError::configuration(
                "gcp_adc location must match ^[a-z0-9][a-z0-9-]{0,62}$",
            ));
        }
        if let Some(ref tok) = access_token {
            validate_header_secret(tok, "gcp_adc.access_token")?;
        }
        Ok(Self::GcpAdc {
            project,
            location,
            access_token,
        })
    }

    pub fn auth_mode(&self) -> ProviderAuthMode {
        match self {
            Self::ApiKey { .. } => ProviderAuthMode::ApiKey,
            Self::OauthBearer { .. } => ProviderAuthMode::OauthBearer,
            Self::GcpAdc { .. } => ProviderAuthMode::GcpAdc,
        }
    }

    pub fn redacted_string(&self) -> &'static str {
        match self {
            Self::ApiKey { .. } => "<redacted:api_key>",
            Self::OauthBearer { .. } => "<redacted:oauth_bearer>",
            Self::GcpAdc { .. } => "<redacted:gcp_adc>",
        }
    }

    pub(crate) fn expose_api_key(&self) -> Option<&str> {
        match self {
            Self::ApiKey { key } => Some(key.as_str()),
            Self::OauthBearer { .. } | Self::GcpAdc { .. } => None,
        }
    }

    pub(crate) fn expose_oauth_bearer(&self) -> Option<&str> {
        match self {
            Self::OauthBearer { token } => Some(token.as_str()),
            Self::ApiKey { .. } | Self::GcpAdc { .. } => None,
        }
    }

    pub(crate) fn expose_gcp_adc(&self) -> Option<(&str, &str, Option<&str>)> {
        match self {
            Self::GcpAdc {
                project,
                location,
                access_token,
            } => Some((project.as_str(), location.as_str(), access_token.as_deref())),
            Self::ApiKey { .. } | Self::OauthBearer { .. } => None,
        }
    }
}

impl fmt::Debug for ProviderCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.redacted_string())
    }
}

impl fmt::Display for ProviderCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.redacted_string())
    }
}

impl Drop for ProviderCredential {
    fn drop(&mut self) {
        match self {
            Self::ApiKey { key } => key.zeroize(),
            Self::OauthBearer { token } => token.zeroize(),
            Self::GcpAdc { access_token, .. } => {
                if let Some(tok) = access_token {
                    tok.zeroize();
                }
            }
        }
    }
}
