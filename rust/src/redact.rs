//! Keeps the secrets a call sent out of its errors, when the vendor repeats them (`spec/v0.3.md` §2.6).

use crate::credential::ProviderCredential;
use crate::error::LlmProviderError;
use crate::types::SafetyCategory;
use std::fmt;
use zeroize::Zeroizing;

/// The secrets a call sends, each with the text that replaces it. Wiped on drop.
#[derive(Clone, Default)]
pub(crate) struct Secrets(Vec<(Zeroizing<String>, &'static str)>);

impl Secrets {
    /// The secrets of `credentials`.
    pub(crate) fn of<'a>(credentials: impl IntoIterator<Item = &'a ProviderCredential>) -> Self {
        Self::longest_first(
            credentials
                .into_iter()
                .filter_map(|credential| {
                    let secret = Zeroizing::new(credential.expose_secret()?.to_owned());
                    Some((secret, credential.redacted_string()))
                })
                .collect(),
        )
    }

    /// These secrets and those of `other`.
    pub(crate) fn with(&self, other: &Self) -> Self {
        Self::longest_first(self.0.iter().chain(&other.0).cloned().collect())
    }

    /// The longer first, so that a secret that holds another is replaced whole.
    fn longest_first(mut secrets: Vec<(Zeroizing<String>, &'static str)>) -> Self {
        secrets.sort_by_key(|(secret, _)| std::cmp::Reverse(secret.len()));
        Self(secrets)
    }

    /// `text` with every secret in it replaced. One pass from the left, so a replacement is never
    /// itself searched.
    fn redact(&self, text: String) -> String {
        if !self
            .0
            .iter()
            .any(|(secret, _)| text.contains(secret.as_str()))
        {
            return text;
        }
        let mut out = String::with_capacity(text.len());
        let mut rest = text.as_str();
        while let Some(next) = rest.chars().next() {
            match self
                .0
                .iter()
                .find(|(secret, _)| rest.starts_with(secret.as_str()))
            {
                Some((secret, redacted)) => {
                    out.push_str(redacted);
                    rest = &rest[secret.len()..];
                }
                None => {
                    out.push(next);
                    rest = &rest[next.len_utf8()..];
                }
            }
        }
        out
    }

    /// `error` without any of the secrets in its text.
    pub(crate) fn clean(&self, error: LlmProviderError) -> LlmProviderError {
        match error {
            LlmProviderError::Configuration { message } => LlmProviderError::Configuration {
                message: self.redact(message),
            },
            LlmProviderError::Transient { status, detail } => LlmProviderError::Transient {
                status,
                detail: self.redact(detail),
            },
            LlmProviderError::Status { status, message } => LlmProviderError::Status {
                status,
                message: self.redact(message),
            },
            LlmProviderError::RateLimited {
                reason,
                retry_after_seconds,
                message,
            } => LlmProviderError::RateLimited {
                reason,
                retry_after_seconds,
                message: message.map(|message| self.redact(message)),
            },
            LlmProviderError::Parse { detail } => LlmProviderError::Parse {
                detail: self.redact(detail),
            },
            LlmProviderError::Http { detail } => LlmProviderError::Http {
                detail: self.redact(detail),
            },
            LlmProviderError::Internal { detail } => LlmProviderError::Internal {
                detail: self.redact(detail),
            },
            LlmProviderError::Filtered {
                reason: SafetyCategory::Other { reason },
            } => LlmProviderError::Filtered {
                reason: SafetyCategory::Other {
                    reason: self.redact(reason),
                },
            },
            // No text of the vendor's: a model the caller named, or a closed value.
            LlmProviderError::Cancelled
            | LlmProviderError::CapabilityUnsupported { .. }
            | LlmProviderError::ContextExceeded { .. }
            | LlmProviderError::Filtered { .. }
            | LlmProviderError::UpstreamTimeout { .. } => error,
        }
    }
}

impl fmt::Debug for Secrets {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted>")
    }
}

#[cfg(test)]
mod tests {
    use super::Secrets;
    use crate::credential::ProviderCredential;

    #[test]
    fn replaces_the_longer_secret_first_and_never_searches_a_replacement() {
        let key = ProviderCredential::api_key("api").unwrap();
        let token = ProviderCredential::oauth_bearer("api-token").unwrap();
        let secrets = Secrets::of([&key, &token]);
        assert_eq!(
            secrets.redact("api-token, api; café".to_owned()),
            "<redacted:oauth_bearer>, <redacted:api_key>; café"
        );
        assert_eq!(format!("{secrets:?}"), "<redacted>");
    }
}
