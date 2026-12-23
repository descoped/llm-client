//! Pre-flight refusals of values that the JSON form of a request cannot carry. A non-finite sampling
//! value (spec §2.5 step 6) would otherwise be sent by `serde_json` as `null`.

use std::sync::Arc;

use descoped_llm_client::{
    CancellationToken, Citation, ContentBlock, EmbeddingRequest, ImageRequest, LlmProviderError,
    LlmRequest, Message, Provider, ProviderTool, RecordingProvider, Role, Sampling, WebFetch,
    WebSearch, anthropic, openai_compatible, openrouter, preflight_check, request_digest,
};

#[test]
fn non_finite_sampling_is_refused_as_configuration() {
    let providers = [
        openai_compatible("http://127.0.0.1:1", None).expect("loopback provider"),
        openrouter("sk-or-preflight-test").expect("openrouter provider"),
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

/// The integers of a request are bounded alike in every language (spec §2.4), also when code sets
/// them; the shared cases read them from JSON.
#[test]
fn a_count_above_the_bound_is_refused_as_configuration() {
    const BOUND: u32 = i32::MAX as u32;
    // Anthropic has every counted option of the provider tools, and no top_k.
    let anthropic = anthropic("sk-ant-preflight-test").expect("anthropic provider");
    let openrouter = openrouter("sk-or-preflight-test").expect("openrouter provider");
    type SetCount<'a> = &'a dyn Fn(&mut LlmRequest, u32);
    let check = |provider: &Arc<dyn Provider>, set: SetCount, value: u32| {
        let chat = provider.chat().expect("a chat provider");
        let mut request = LlmRequest::new("m", vec![Message::user("hi")], 16);
        set(&mut request, value);
        preflight_check(
            chat.as_ref(),
            provider.kind(),
            provider.auth_mode(),
            &request,
            false,
            &CancellationToken::new(),
        )
    };
    let fields: [(&Arc<dyn Provider>, SetCount); 5] = [
        (&anthropic, &|request, n| request.max_tokens = n),
        (&openrouter, &|request, n| request.sampling.top_k = Some(n)),
        (&anthropic, &|request, n| {
            request.provider_tools = vec![ProviderTool::WebSearch(WebSearch {
                max_uses: Some(n),
                ..WebSearch::default()
            })];
        }),
        (&anthropic, &|request, n| {
            request.provider_tools = vec![ProviderTool::WebFetch(WebFetch {
                max_uses: Some(n),
                ..WebFetch::default()
            })];
        }),
        (&anthropic, &|request, n| {
            request.provider_tools = vec![ProviderTool::WebFetch(WebFetch {
                max_content_tokens: Some(n),
                ..WebFetch::default()
            })];
        }),
    ];
    for (at, (provider, set)) in fields.into_iter().enumerate() {
        check(provider, set, BOUND).unwrap_or_else(|e| panic!("field {at} at the bound: {e}"));
        assert!(
            matches!(
                check(provider, set, BOUND + 1),
                Err(LlmProviderError::Configuration { .. })
            ),
            "field {at} above the bound"
        );
    }
}

/// The integers that an [`LlmRequest`] does not count by, and those of the other requests, set in code.
#[tokio::test]
async fn an_integer_of_a_citation_an_embedding_or_an_image_outside_its_range_is_refused() {
    const COUNT: u32 = i32::MAX as u32;
    const INTEGER: u64 = (1 << 53) - 1;
    // Nothing listens there, so a request that passes the checks ends in a transport error.
    let provider = openai_compatible("http://127.0.0.1:1", None).expect("loopback provider");
    let cancel = CancellationToken::new();
    let refused = |result: Result<(), LlmProviderError>| {
        matches!(result, Err(LlmProviderError::Configuration { .. }))
    };

    let chat = provider.chat().expect("a chat provider");
    let cited = |citation: Citation| {
        let text = ContentBlock::Text {
            text: "hi".into(),
            citations: vec![citation],
            phase: None,
            signature: None,
        };
        let answer = Message {
            role: Role::Assistant,
            content: vec![text],
        };
        let request = LlmRequest::new("m", vec![Message::user("hi"), answer], 16);
        let (kind, mode) = (provider.kind(), provider.auth_mode());
        preflight_check(chat.as_ref(), kind, mode, &request, false, &cancel)
    };
    let sets: [fn(&mut Citation, u64); 3] = [
        |c, n| c.page = Some(n),
        |c, n| c.start = Some(n),
        |c, n| c.end = Some(n),
    ];
    for (at, set) in sets.into_iter().enumerate() {
        for (n, above) in [(INTEGER, false), (INTEGER + 1, true)] {
            let mut citation = Citation::default();
            set(&mut citation, n);
            assert_eq!(refused(cited(citation)), above, "citation field {at}: {n}");
        }
    }

    let embedder = provider.embedder().expect("an embedder");
    for (n, above) in [(COUNT, false), (COUNT + 1, true)] {
        let request = EmbeddingRequest::new("m", ["hi"]).with_dimensions(n);
        let result = embedder.embed(request, &cancel).await.map(drop);
        assert_eq!(refused(result), above, "dimensions: {n}");
    }

    let generator = provider.image_generator().expect("an image generator");
    let image = || ImageRequest::new("m", "a circle");
    for (request, above) in [
        (image().with_count(COUNT), false),
        (image().with_count(COUNT + 1), true),
        (image().with_size(COUNT, COUNT), false),
        (image().with_size(COUNT + 1, 1), true),
        (image().with_size(1, COUNT + 1), true),
        (image().with_seed(INTEGER), false),
        (image().with_seed(INTEGER + 1), true),
    ] {
        let case = format!("{request:?}");
        let result = generator.generate_image(request, &cancel).await.map(drop);
        assert_eq!(refused(result), above, "{case}");
    }
}

/// The recorder leaves the refusal of a request to the provider it wraps.
#[tokio::test]
async fn a_recorder_refuses_with_the_error_of_its_provider() {
    let provider = openai_compatible("http://127.0.0.1:1", None).expect("loopback provider");
    let recorder = RecordingProvider::new(provider);
    let chat = recorder.chat().expect("a chat provider");
    let mut request = LlmRequest::new("m", vec![Message::user("hi")], 16);
    request.sampling.temperature = Some(f64::NAN);
    assert!(matches!(
        request_digest(&request),
        Err(LlmProviderError::Internal { .. })
    ));
    let err = chat
        .dispatch(request.clone(), &CancellationToken::new())
        .await
        .expect_err("a NaN temperature must be refused");
    assert!(matches!(err, LlmProviderError::Configuration { .. }));
    let cancelled = CancellationToken::new();
    cancelled.cancel();
    let err = chat.dispatch(request, &cancelled).await.unwrap_err();
    assert!(matches!(err, LlmProviderError::Cancelled));
}
