//! `ClientOptions` validation (spec §6.1): unusable options fail closed before any provider exists.

use descoped_llm_client::egress::HttpEgress;
use descoped_llm_client::{ClientOptions, LlmProviderError};
use std::time::Duration;

fn assert_configuration(options: ClientOptions) {
    match HttpEgress::new(options) {
        Err(LlmProviderError::Configuration { .. }) => {}
        other => panic!("expected configuration error, got {:?}", other.err()),
    }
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
    assert!(HttpEgress::new(ClientOptions::default()).is_ok());
    let options = ClientOptions {
        retry_backoff_base: Duration::ZERO,
        max_rate_limit_retries: 0,
        openrouter_referer: Some("https://example.test/app".into()),
        openrouter_title: Some("My App".into()),
        ..ClientOptions::default()
    };
    assert!(HttpEgress::new(options).is_ok());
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
    assert_configuration(options.clone());

    // The factory strips it before building the adapter and wraps the result instead.
    let profile = descoped_llm_client::ProviderProfile::new(
        descoped_llm_client::ProviderProfileParams::new(
            "loopback",
            descoped_llm_client::ProviderKind::OpenaiCompatible,
        )
        .with_base_url("http://127.0.0.1:1"),
    )
    .unwrap();
    let credential = descoped_llm_client::ProviderCredential::api_key("k").unwrap();
    descoped_llm_client::create_provider(profile, Some(credential), options).unwrap();
}
