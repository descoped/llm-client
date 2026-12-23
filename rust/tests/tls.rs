//! Trust anchors and client identity (`spec/v0.3.md` §6.6): what is refused, and what the errors show.

use descoped_llm_client::{
    ClientIdentity, ClientOptions, LlmProviderError, ProviderCredential, ProviderKind,
    ProviderProfile, ProviderProfileParams, create_provider,
};

macro_rules! pem {
    ($name:literal) => {
        include_str!(concat!("../../tck/tls/", $name))
    };
}

fn build(base_url: &str, options: ClientOptions) -> Result<(), LlmProviderError> {
    let profile = ProviderProfile::new(
        ProviderProfileParams::new("p", ProviderKind::OpenaiCompatible).with_base_url(base_url),
    )
    .unwrap();
    create_provider(
        profile,
        Some(ProviderCredential::api_key("k").unwrap()),
        options,
    )
    .map(|_| ())
}

fn message(result: Result<impl Sized, LlmProviderError>) -> String {
    match result {
        Err(LlmProviderError::Configuration { message }) => message,
        Err(other) => panic!("expected configuration, got {other:?}"),
        Ok(_) => panic!("expected configuration"),
    }
}

fn with_anchors(pem: &str) -> ClientOptions {
    ClientOptions {
        trust_anchors_pem: Some(pem.to_owned()),
        ..ClientOptions::default()
    }
}

#[test]
fn every_unencrypted_key_form_is_accepted() {
    let ec = pem!("client-ec.pem");
    let with_parameters = format!(
        "-----BEGIN EC PARAMETERS-----\nBggqhkjOPQMBBw==\n-----END EC PARAMETERS-----\n{}",
        pem!("client-ec.sec1.key")
    );
    for (chain, key) in [
        (ec, pem!("client-ec.pkcs8.key")),
        (ec, pem!("client-ec.sec1.key")),
        (ec, with_parameters.as_str()),
        (pem!("client-rsa.pem"), pem!("client-rsa.pkcs1.key")),
    ] {
        let options = ClientOptions {
            client_identity: Some(ClientIdentity::new(chain, key).unwrap()),
            ..with_anchors(pem!("authority.pem"))
        };
        build("https://127.0.0.1:1", options).unwrap();
    }
}

#[test]
fn an_unusable_identity_is_refused_without_its_text() {
    let (chain, key) = (pem!("client-ec.pem"), pem!("client-ec.pkcs8.key"));
    let two_keys = format!("{key}{key}");
    let secret = key.lines().nth(1).unwrap();
    let broken = format!("-----BEGIN PRIVATE KEY-----\n{secret}\n-----END PRIVATE KEY-----\n");
    let one_unreadable =
        format!("{chain}-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n");
    for (chain, key) in [
        ("", key),
        (chain, ""),
        (chain, "not PEM"),
        (chain, chain),
        (key, key),
        (chain, two_keys.as_str()),
        (chain, pem!("client-ec.encrypted.key")),
        (chain, broken.as_str()),
        (one_unreadable.as_str(), key),
        (chain, pem!("client-rsa.pkcs1.key")),
    ] {
        let text = message(ClientIdentity::new(chain, key));
        assert!(text.starts_with("ClientIdentity"), "{text}");
        assert!(!text.contains(secret), "{text}");
    }
}

#[test]
fn unusable_trust_anchors_are_refused() {
    let not_a_certificate = "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n";
    let cut_off = pem!("authority.pem").split("-----END").next().unwrap();
    for pem in [
        "",
        "not PEM",
        pem!("server.key"),
        not_a_certificate,
        cut_off,
    ] {
        let text = message(build("https://127.0.0.1:1", with_anchors(pem)));
        assert!(text.contains("trust_anchors_pem"), "{text}");
    }
}

#[test]
fn text_around_the_certificates_is_ignored() {
    let bundle = format!(
        "# a comment\n{}\n# another\n{}",
        pem!("authority.pem"),
        pem!("other-authority.pem")
    );
    build("https://127.0.0.1:1", with_anchors(&bundle)).unwrap();
}

#[test]
fn tls_options_are_refused_on_an_http_base_url() {
    message(build(
        "http://127.0.0.1:1",
        with_anchors(pem!("authority.pem")),
    ));
}

/// Runs the test `name` of this file again, in a process that finds no root certificates, as in a minimal
/// container. True in that process.
fn runs_without_roots(name: &str) -> bool {
    if std::env::var_os("LLM_CLIENT_TEST_NO_ROOTS").is_some() {
        return true;
    }
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name])
        .env("LLM_CLIENT_TEST_NO_ROOTS", "1")
        .env("SSL_CERT_FILE", "/nonexistent")
        .env("SSL_CERT_DIR", "/nonexistent")
        .status()
        .unwrap();
    assert!(status.success());
    false
}

#[test]
fn checking_an_identity_reads_no_trust_store() {
    if runs_without_roots("checking_an_identity_reads_no_trust_store") {
        ClientIdentity::new(pem!("client-ec.pem"), pem!("client-ec.pkcs8.key")).unwrap();
    }
}

#[test]
fn a_provider_on_http_needs_no_root_certificates() {
    if runs_without_roots("a_provider_on_http_needs_no_root_certificates") {
        build("http://127.0.0.1:11434", ClientOptions::default()).unwrap();
    }
}

/// macOS and Windows verify with the system's own store, which these variables do not hide.
#[cfg(target_os = "linux")]
#[test]
fn a_machine_without_root_certificates_is_named_in_the_error() {
    if runs_without_roots("a_machine_without_root_certificates_is_named_in_the_error") {
        let error = message(build("https://gateway.example", ClientOptions::default()));
        assert!(error.contains("No CA certificates"), "{error}");
        build(
            "https://gateway.example",
            with_anchors(pem!("authority.pem")),
        )
        .unwrap();
    }
}

#[test]
fn an_identity_prints_redacted() {
    let identity = ClientIdentity::new(pem!("client-ec.pem"), pem!("client-ec.pkcs8.key")).unwrap();
    assert_eq!(
        format!("{identity} {identity:?}"),
        "<redacted:client_identity> <redacted:client_identity>"
    );
    let options = ClientOptions {
        client_identity: Some(identity),
        ..ClientOptions::default()
    };
    assert!(format!("{options:?}").contains("<redacted:client_identity>"));
    assert!(!format!("{options:?}").contains("PRIVATE KEY"));
}
