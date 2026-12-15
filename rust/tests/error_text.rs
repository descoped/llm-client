//! Error text must never echo caller-supplied URLs or identifiers (`user:password@` userinfo, a key pasted
//! into a reference field).

use descoped_llm_client::{CredentialRef, ProviderKind, ProviderProfile, ProviderProfileParams};

const CANARY: &str = "pw-canary-4711";

#[test]
fn malformed_base_url_error_does_not_echo_the_url() {
    for raw in [
        format!("https://user:{CANARY}@host:99999"),
        format!("https://user:{CANARY}@"),
        format!("https://user:{CANARY}@exa mple.com"),
    ] {
        let err = ProviderProfile::new(
            ProviderProfileParams::new("p", ProviderKind::OpenaiCompatible)
                .with_base_url(raw)
                .with_credential_ref("key"),
        )
        .expect_err("malformed base_url must be refused");
        let text = format!("{err} {err:?}");
        assert!(!text.contains(CANARY), "error leaked the URL: {text}");
    }
}

#[test]
fn invalid_identifiers_are_not_echoed() {
    let bad = format!("sk-{CANARY} ");
    let err = ProviderProfile::new(ProviderProfileParams::new(
        bad.clone(),
        ProviderKind::Openai,
    ))
    .expect_err("invalid id must be refused");
    assert!(!format!("{err} {err:?}").contains(CANARY));

    let err = CredentialRef::new(bad).expect_err("invalid credential_ref must be refused");
    assert!(!err.contains(CANARY));
}
