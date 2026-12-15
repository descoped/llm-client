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
