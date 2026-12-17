//! A non-finite sampling value is refused pre-flight (spec §2.5 step 7): JSON cannot carry it, and
//! `serde_json` would otherwise send it as `null`.

use descoped_llm_client::{
    CancellationToken, LlmProviderError, LlmRequest, Message, Sampling, anthropic,
    openai_compatible, preflight_check,
};

#[test]
fn non_finite_sampling_is_refused_as_configuration() {
    let providers = [
        openai_compatible("http://127.0.0.1:1", None).expect("loopback provider"),
        anthropic("sk-ant-preflight-test").expect("anthropic provider"),
    ];
    let invalid = [
        Sampling {
            temperature: Some(f64::NAN),
            ..Sampling::default()
        },
        Sampling {
            temperature: Some(f64::INFINITY),
            ..Sampling::default()
        },
        Sampling {
            top_p: Some(f64::NEG_INFINITY),
            ..Sampling::default()
        },
        Sampling {
            top_p: Some(f64::NAN),
            ..Sampling::default()
        },
    ];
    for provider in &providers {
        for sampling in &invalid {
            let mut request = LlmRequest::new("m", vec![Message::user("hi")], 16);
            request.sampling = sampling.clone();
            let err = preflight_check(
                provider.as_ref(),
                &request,
                false,
                &CancellationToken::new(),
            )
            .expect_err("a non-finite sampling value must be refused");
            assert!(
                matches!(err, LlmProviderError::Configuration { .. }),
                "{sampling:?}: expected configuration, got {err:?}"
            );
        }
        let mut request = LlmRequest::new("m", vec![Message::user("hi")], 16);
        request.sampling = Sampling {
            temperature: Some(0.7),
            top_p: Some(1.0),
            top_k: None,
        };
        preflight_check(
            provider.as_ref(),
            &request,
            false,
            &CancellationToken::new(),
        )
        .expect("finite sampling values pass");
    }
}
