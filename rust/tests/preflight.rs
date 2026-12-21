//! Pre-flight refusals of values that the JSON form of a request cannot carry. A non-finite sampling
//! value (spec §2.5 step 7) would otherwise be sent by `serde_json` as `null`.

use descoped_llm_client::{
    CancellationToken, ContentBlock, LlmProviderError, LlmRequest, Message, Sampling, anthropic,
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
        let chat = provider.chat().expect("a chat provider");
        for sampling in &invalid {
            let mut request = LlmRequest::new("m", vec![Message::user("hi")], 16);
            request.sampling = sampling.clone();
            let err = preflight_check(
                chat.as_ref(),
                provider.kind(),
                provider.auth_mode(),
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
            chat.as_ref(),
            provider.kind(),
            provider.auth_mode(),
            &request,
            false,
            &CancellationToken::new(),
        )
        .expect("finite sampling values pass");
    }
}

/// The type of `media` lets a caller put any block there; JSON decoding refuses it already.
#[test]
fn a_text_block_in_the_media_of_a_tool_result_is_refused() {
    let provider = anthropic("sk-ant-preflight-test").expect("anthropic provider");
    let result = ContentBlock::tool_result_with_media("c1", "ok", vec![ContentBlock::text("more")]);
    let message = Message::tool_results(vec![result]).expect("one result");
    let request = LlmRequest::new("m", vec![message], 16);
    let chat = provider.chat().expect("a chat provider");
    let err = preflight_check(
        chat.as_ref(),
        provider.kind(),
        provider.auth_mode(),
        &request,
        false,
        &CancellationToken::new(),
    )
    .expect_err("a text block is not media");
    assert!(
        matches!(err, LlmProviderError::Configuration { .. }),
        "expected configuration, got {err:?}"
    );
}
