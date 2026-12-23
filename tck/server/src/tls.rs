//! TLS for the scenarios that ask for it, with the certificates of `tck/tls`.

use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::server::WebPkiClientVerifier;
use rustls::{RootCertStore, ServerConfig, ServerConnection, StreamOwned};
use std::io;
use std::net::TcpStream;
use std::sync::Arc;

const AUTHORITY: &[u8] = include_bytes!("../../tls/authority.pem");
const SERVER: (&[u8], &[u8]) = (
    include_bytes!("../../tls/server.pem"),
    include_bytes!("../../tls/server.key"),
);
const OTHER_HOST: (&[u8], &[u8]) = (
    include_bytes!("../../tls/other-host.pem"),
    include_bytes!("../../tls/other-host.key"),
);

const BELOW_INTERMEDIATE: (&[u8], &[u8]) = (
    include_bytes!("../../tls/below-intermediate.pem"),
    include_bytes!("../../tls/below-intermediate.key"),
);
const INTERMEDIATE: &[u8] = include_bytes!("../../tls/intermediate.pem");
const OTHER_AUTHORITY: &[u8] = include_bytes!("../../tls/other-authority.pem");

/// A scenario's `tls`: what the server shows and what it asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TlsMode {
    /// A certificate for `127.0.0.1` from the test authority.
    Server,
    /// The same, and the client must present a certificate from that authority.
    ClientCertificate,
    /// As `ClientCertificate`, but the request names only the other authority as acceptable.
    ClientCertificateOtherNames,
    /// A certificate from the test authority for another host.
    OtherHost,
    /// A certificate from an intermediate authority, which the server sends along.
    Intermediate,
}

impl TlsMode {
    pub const ALL: [Self; 5] = [
        Self::Server,
        Self::ClientCertificate,
        Self::ClientCertificateOtherNames,
        Self::OtherHost,
        Self::Intermediate,
    ];

    pub fn parse(name: Option<&str>) -> Result<Self, String> {
        match name {
            Some("server") => Ok(Self::Server),
            Some("client_certificate") => Ok(Self::ClientCertificate),
            Some("client_certificate_other_names") => Ok(Self::ClientCertificateOtherNames),
            Some("other_host") => Ok(Self::OtherHost),
            Some("intermediate") => Ok(Self::Intermediate),
            other => Err(format!("unknown tls mode {other:?}")),
        }
    }
}

pub fn server_config(mode: TlsMode) -> Result<Arc<ServerConfig>, String> {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let builder = ServerConfig::builder_with_provider(Arc::clone(&provider))
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("TLS versions: {e}"))?;
    let asks = matches!(
        mode,
        TlsMode::ClientCertificate | TlsMode::ClientCertificateOtherNames
    );
    let builder = if asks {
        let mut roots = RootCertStore::empty();
        for certificate in certificates(AUTHORITY)? {
            roots
                .add(certificate)
                .map_err(|e| format!("test authority: {e}"))?;
        }
        let mut verifier = WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider);
        if mode == TlsMode::ClientCertificateOtherNames {
            let mut other = RootCertStore::empty();
            for certificate in certificates(OTHER_AUTHORITY)? {
                other
                    .add(certificate)
                    .map_err(|e| format!("other authority: {e}"))?;
            }
            verifier = verifier
                .clear_root_hint_subjects()
                .add_root_hint_subjects(other.subjects());
        }
        let verifier = verifier
            .build()
            .map_err(|e| format!("client verifier: {e}"))?;
        builder.with_client_cert_verifier(verifier)
    } else {
        builder.with_no_client_auth()
    };
    let (chain, key) = match mode {
        TlsMode::Server | TlsMode::ClientCertificate | TlsMode::ClientCertificateOtherNames => {
            SERVER
        }
        TlsMode::OtherHost => OTHER_HOST,
        TlsMode::Intermediate => BELOW_INTERMEDIATE,
    };
    let mut chain = certificates(chain)?;
    if mode == TlsMode::Intermediate {
        chain.extend(certificates(INTERMEDIATE)?);
    }
    let key = PrivateKeyDer::from_pem_slice(key).map_err(|e| format!("server key: {e}"))?;
    builder
        .with_single_cert(chain, key)
        .map(Arc::new)
        .map_err(|e| format!("server certificate: {e}"))
}

fn certificates(pem: &[u8]) -> Result<Vec<CertificateDer<'static>>, String> {
    CertificateDer::pem_slice_iter(pem)
        .collect::<Result<_, _>>()
        .map_err(|e| format!("test certificate: {e}"))
}

/// Completes the handshake, the client's certificate included.
pub fn accept(
    mut stream: TcpStream,
    config: &Arc<ServerConfig>,
) -> io::Result<StreamOwned<ServerConnection, TcpStream>> {
    let mut connection = ServerConnection::new(Arc::clone(config)).map_err(io::Error::other)?;
    while connection.is_handshaking() {
        connection.complete_io(&mut stream)?;
    }
    Ok(StreamOwned::new(connection, stream))
}
