//! Trust anchors and client identity (`spec/v0.3.md` §6.6), given as PEM text.

use crate::error::LlmProviderError;
use reqwest::{Certificate, Client, ClientBuilder, Identity};
use std::fmt;
use zeroize::Zeroizing;

const CERTIFICATE: &str = "CERTIFICATE";
/// The unencrypted private keys: PKCS#8, PKCS#1 and SEC1.
const PRIVATE_KEYS: [&str; 3] = ["PRIVATE KEY", "RSA PRIVATE KEY", "EC PRIVATE KEY"];
/// OpenSSL writes it before an EC key; the key names its curve itself.
const EC_PARAMETERS: &str = "EC PARAMETERS";
const BYTE_ORDER_MARK: char = '\u{feff}';

/// The certificate and private key a provider presents to a server that asks for a client certificate.
///
/// The key is wiped on drop. `Debug` and `Display` emit `<redacted:client_identity>`, and there is no
/// serialization.
#[derive(Clone)]
pub struct ClientIdentity {
    certificate_chain_pem: String,
    private_key_pem: Zeroizing<String>,
}

impl ClientIdentity {
    /// `certificate_chain_pem` starts with the client's own certificate; `private_key_pem` is its
    /// unencrypted key as PKCS#8, PKCS#1 or SEC1.
    pub fn new(
        certificate_chain_pem: impl Into<String>,
        private_key_pem: impl Into<String>,
    ) -> Result<Self, LlmProviderError> {
        let mut identity = Self {
            certificate_chain_pem: certificate_chain_pem.into(),
            private_key_pem: Zeroizing::new(private_key_pem.into()),
        };
        if identity.private_key_pem.starts_with(BYTE_ORDER_MARK) {
            identity.private_key_pem.remove(0);
        }
        let certificates = read_certificates(
            "ClientIdentity.certificate_chain_pem",
            &identity.certificate_chain_pem,
        )?;
        let mut keys = 0;
        for label in block_labels(&identity.private_key_pem) {
            if PRIVATE_KEYS.contains(&label) {
                keys += 1;
            } else if label != EC_PARAMETERS {
                return Err(refused("ClientIdentity.private_key_pem", KEY_RULE));
            }
        }
        // OpenSSL's older encrypted form keeps the label and says so in a header.
        if keys != 1 || identity.private_key_pem.contains("Proc-Type:") {
            return Err(refused("ClientIdentity.private_key_pem", KEY_RULE));
        }
        // Building a client is what checks that the key belongs to the certificate. It trusts nothing
        // but the chain, so that no root store of the machine is read.
        Client::builder()
            .tls_certs_only(certificates)
            .identity(identity.load()?)
            .build()
            .map_err(|_| {
                refused(
                    "ClientIdentity",
                    "has a key that does not belong to its certificate",
                )
            })?;
        Ok(identity)
    }

    fn load(&self) -> Result<Identity, LlmProviderError> {
        let pem = Zeroizing::new(format!(
            "{}\n{}",
            without_mark(&self.certificate_chain_pem),
            *self.private_key_pem
        ));
        Identity::from_pem(pem.as_bytes())
            .map_err(|_| refused("ClientIdentity", "holds a block that cannot be read"))
    }
}

impl fmt::Debug for ClientIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted:client_identity>")
    }
}

impl fmt::Display for ClientIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

const KEY_RULE: &str = "must be one unencrypted private key";

fn refused(option: &str, rule: &str) -> LlmProviderError {
    LlmProviderError::configuration(format!("{option} {rule}"))
}

/// The text after a byte order mark, which would hide the first block from the parser.
fn without_mark(pem: &str) -> &str {
    pem.strip_prefix(BYTE_ORDER_MARK).unwrap_or(pem)
}

/// The label of each PEM block, in order. Text outside the blocks is ignored.
fn block_labels(pem: &str) -> impl Iterator<Item = &str> {
    pem.lines().filter_map(|line| {
        line.trim()
            .strip_prefix("-----BEGIN ")?
            .strip_suffix("-----")
    })
}

/// The certificates of `pem`, every one of them readable.
fn read_certificates(option: &str, pem: &str) -> Result<Vec<Certificate>, LlmProviderError> {
    let pem = without_mark(pem);
    let mut labels = block_labels(pem).peekable();
    if labels.peek().is_none() || labels.any(|label| label != CERTIFICATE) {
        return Err(refused(option, "must be one or more PEM certificates"));
    }
    let unreadable = || refused(option, "holds a certificate that cannot be read");
    let certificates = Certificate::from_pem_bundle(pem.as_bytes()).map_err(|_| unreadable())?;
    // The parser passes over a block that is cut off or indented.
    if certificates.len() != block_labels(pem).count() {
        return Err(unreadable());
    }
    // A block of base64 is only known to be a certificate once a client takes it.
    Client::builder()
        .tls_certs_only(certificates.clone())
        .build()
        .map_err(|_| unreadable())?;
    Ok(certificates)
}

/// Puts the options into the client: the anchors replace the platform's roots.
pub(crate) fn configure(
    mut builder: ClientBuilder,
    trust_anchors_pem: Option<&str>,
    client_identity: Option<&ClientIdentity>,
) -> Result<ClientBuilder, LlmProviderError> {
    if let Some(pem) = trust_anchors_pem {
        builder =
            builder.tls_certs_only(read_certificates("ClientOptions.trust_anchors_pem", pem)?);
    }
    if let Some(identity) = client_identity {
        builder = builder.identity(identity.load()?);
    }
    Ok(builder)
}
