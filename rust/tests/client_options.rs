//! `ClientOptions` validation (spec §6.1): unusable options fail closed before any provider exists.

use descoped_llm_client::adapters::openai_chat::OpenAiChatProvider;
use descoped_llm_client::{
    CancellationToken, ClientOptions, LlmProviderError, LlmRequest, Message, ProviderCredential,
    ProviderKind, ProviderProfile, ProviderProfileParams, RateLimitRetry, RetryParams,
    openai_compatible_with,
};
use std::time::Duration;

fn assert_configuration(options: ClientOptions) {
    match options.validate() {
        Err(LlmProviderError::Configuration { .. }) => {}
        other => panic!("expected configuration error, got {:?}", other.err()),
    }
}

fn loopback_profile() -> ProviderProfile {
    ProviderProfile::new(
        ProviderProfileParams::new("loopback", ProviderKind::OpenaiCompatible)
            .with_base_url("http://127.0.0.1:1"),
    )
    .unwrap()
}

/// A concrete adapter, the only public way to build the egress.
fn build_adapter(options: ClientOptions) -> Result<OpenAiChatProvider, LlmProviderError> {
    OpenAiChatProvider::new_compatible(loopback_profile(), None, options)
}

#[test]
fn zero_timeouts_are_refused() {
    for set in [
        (|o: &mut ClientOptions| o.connect_timeout = Duration::ZERO) as fn(&mut ClientOptions),
        |o| o.unary_deadline = Duration::ZERO,
        |o| o.awaiting_response = Duration::ZERO,
        |o| o.stream_idle = Duration::ZERO,
    ] {
        let mut options = ClientOptions::default();
        set(&mut options);
        assert_configuration(options);
    }
}

#[test]
fn blank_or_multiline_openrouter_headers_are_refused() {
    for bad in ["", "   ", "a\nb", "caf\u{e9}"] {
        let options = ClientOptions {
            openrouter_referer: Some(bad.into()),
            ..ClientOptions::default()
        };
        assert_configuration(options);
        let options = ClientOptions {
            openrouter_title: Some(bad.into()),
            ..ClientOptions::default()
        };
        assert_configuration(options);
    }
}

#[test]
fn defaults_and_zero_backoff_are_accepted() {
    assert!(ClientOptions::default().validate().is_ok());
    assert!(build_adapter(ClientOptions::default()).is_ok());
    let policy = RateLimitRetry::new(RetryParams {
        backoff_base: Duration::ZERO,
        max_retries: 0,
        ..RetryParams::default()
    })
    .unwrap();
    let options = ClientOptions {
        retry_policy: std::sync::Arc::new(policy),
        openrouter_referer: Some("https://example.test/app".into()),
        openrouter_title: Some("My App".into()),
        ..ClientOptions::default()
    };
    assert!(options.validate().is_ok());
    assert!(build_adapter(options).is_ok());
}

#[derive(Debug)]
struct Silent;
impl descoped_llm_client::LlmObserver for Silent {}

#[test]
fn a_concrete_adapter_refuses_an_observer_the_factory_would_attach() {
    let options = ClientOptions {
        observer: Some(std::sync::Arc::new(Silent)),
        ..ClientOptions::default()
    };
    match build_adapter(options.clone()) {
        Err(LlmProviderError::Configuration { .. }) => {}
        other => panic!("expected configuration error, got {:?}", other.err()),
    }

    // The factory strips it before building the adapter and wraps the result instead.
    let credential = ProviderCredential::api_key("k").unwrap();
    descoped_llm_client::create_provider(loopback_profile(), Some(credential), options).unwrap();
}

/// A server that takes the connection and never answers the TLS handshake: `connect_timeout` ends the call, long
/// before the deadline, as the phase of a unary call and of a stream (spec §6.1).
#[tokio::test]
async fn connect_timeout_ends_a_stalled_handshake() {
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let provider = openai_compatible_with(
        format!("https://{}", server.local_addr().unwrap()),
        Some("k".into()),
        ClientOptions {
            connect_timeout: Duration::from_millis(100),
            ..ClientOptions::default()
        },
    )
    .unwrap();
    let chat = provider.chat().unwrap();
    let request = || LlmRequest::new("m", vec![Message::user("hi")], 16);
    let none = CancellationToken::new();
    let unary = chat.dispatch(request(), &none).await.unwrap_err();
    assert_eq!(
        serde_json::to_value(&unary).unwrap(),
        serde_json::json!({"kind": "upstream_timeout", "phase": "request_deadline"})
    );
    let Err(stream) = chat.dispatch_stream(request(), &none).await else {
        panic!("the stream has no head");
    };
    assert_eq!(
        serde_json::to_value(&stream).unwrap(),
        serde_json::json!({"kind": "upstream_timeout", "phase": "awaiting_response"})
    );
}
