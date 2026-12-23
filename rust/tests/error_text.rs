//! Error text must never echo caller-supplied URLs or identifiers (`user:password@` userinfo, a key pasted
//! into a reference field).

use descoped_llm_client::{LlmProviderError, ProviderKind, ProviderProfile, ProviderProfileParams};

const CANARY: &str = "pw-canary-4711";

#[test]
fn malformed_base_url_error_does_not_echo_the_url() {
    for raw in [
        format!("https://user:{CANARY}@host:99999"),
        format!("https://user:{CANARY}@"),
        format!("https://user:{CANARY}@exa mple.com"),
    ] {
        let err = ProviderProfile::new(
            ProviderProfileParams::new("p", ProviderKind::OpenaiCompatible).with_base_url(raw),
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
}

/// A transport failure (here: nothing listens on the port) must not carry the request URL, which holds the
/// caller's `base_url` and, on `list_models`, a page token.
#[tokio::test]
async fn transport_error_does_not_echo_the_request_url() {
    use descoped_llm_client::{CancellationToken, LlmRequest, Message, openai_compatible};

    let provider = openai_compatible("http://127.0.0.1:1", None).expect("loopback provider");
    let err = provider
        .chat()
        .expect("a chat provider")
        .dispatch(
            LlmRequest::new("m", vec![Message::user("hi")], 16),
            &CancellationToken::new(),
        )
        .await
        .expect_err("nothing listens on port 1");
    let text = format!("{err} {err:?}");
    assert!(!text.contains("127.0.0.1"), "error leaked the URL: {text}");
    assert!(
        !text.contains("/v1/chat/completions"),
        "error leaked the path: {text}"
    );
    assert!(
        text.to_lowercase().contains("refused"),
        "the error does not say what went wrong: {text}"
    );
}

#[test]
fn an_error_without_a_status_prints_no_number() {
    let text = |status| {
        [
            LlmProviderError::Status {
                status,
                message: "boom".into(),
            }
            .to_string(),
            LlmProviderError::Transient {
                status,
                detail: "busy".into(),
            }
            .to_string(),
        ]
    };
    assert_eq!(
        text(None),
        ["upstream error: boom", "transient upstream error: busy"]
    );
    assert_eq!(
        text(Some(503)),
        [
            "unexpected HTTP status 503: boom",
            "transient upstream error (503): busy"
        ]
    );
}
