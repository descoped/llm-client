//! JSON of a request that is nested too deeply is `configuration` (`spec/v0.3.md` §2.6). The deepest that is taken is
//! written on a test's thread, whose stack is that of a tokio worker: one that is too small would end the process.

use descoped_llm_client::{
    CancellationToken, ClientOptions, ContentBlock, DecisionRequest, DecisionState,
    EmbeddingRequest, ImageRequest, LlmProviderError, LlmRequest, MediaSource, Message, Provider,
    ProviderCredential, ProviderKind, ProviderProfile, ProviderProfileParams, Question,
    ResponseFormat, Role, SpeechFormat, SpeechRequest, ToolDefinition, TranscriptionRequest,
    create_provider, request_digest,
};
use serde_json::{Map, Value, json};
use std::net::TcpListener;
use std::sync::Arc;

const DEEPEST: usize = 500;

/// An object of `depth` levels.
fn nested(depth: usize) -> Value {
    (1..depth).fold(json!({}), |inner, _| json!({ "a": inner }))
}

fn fields(depth: usize) -> Map<String, Value> {
    match nested(depth + 1) {
        Value::Object(map) => map,
        other => panic!("{other}"),
    }
}

/// A provider whose server refuses every connection, so that a request that is sent ends as `http`.
fn provider(kind: ProviderKind) -> Arc<dyn Provider> {
    let port = {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    };
    let params = ProviderProfileParams::new("loopback", kind)
        .with_base_url(format!("http://127.0.0.1:{port}"));
    let key = ProviderCredential::api_key("k").unwrap();
    create_provider(
        ProviderProfile::new(params).unwrap(),
        Some(key),
        ClientOptions::default(),
    )
    .unwrap()
}

/// A request for each place that holds JSON of the caller.
fn requests(kind: ProviderKind, depth: usize) -> Vec<(&'static str, LlmRequest)> {
    let base = |messages| LlmRequest::new("m", messages, 64);
    let ask = || vec![Message::user("hi")];
    let call = ContentBlock::ToolUse {
        id: "call_1".into(),
        name: "t".into(),
        input: fields(depth),
        toolset: None,
        signature: None,
        namespace: None,
    };
    let answered = |block| {
        vec![
            Message::user("hi"),
            Message {
                role: Role::Assistant,
                content: vec![block],
            },
            Message::user("go on"),
        ]
    };
    let mut called = answered(call);
    called[2] = Message::tool_results(vec![ContentBlock::tool_result("call_1", "ok")]).unwrap();
    let mut resulted = called.clone();
    if let ContentBlock::ToolUse { input, .. } = &mut resulted[1].content[0] {
        input.clear();
    }
    if let ContentBlock::ToolResult { data, .. } = &mut resulted[2].content[0] {
        *data = Some(fields(depth));
    }
    let mut formatted = base(ask());
    formatted.response_format = ResponseFormat::JsonSchema {
        name: "s".into(),
        schema: nested(depth),
    };
    let mut requests = vec![
        (
            "provider_options",
            base(ask()).with_provider_options(fields(depth)),
        ),
        (
            "tool",
            base(ask()).with_tools(vec![ToolDefinition::new("t", "d", nested(depth))]),
        ),
        ("response_format", formatted),
        ("tool_use", base(called)),
        (
            "provider_tool",
            base(answered(ContentBlock::ProviderTool {
                provider: kind,
                data: fields(depth),
            })),
        ),
    ];
    // Chat Completions has no place for the data of a result.
    if !matches!(
        kind,
        ProviderKind::OpenaiCompatible | ProviderKind::Openrouter
    ) {
        requests.push(("tool_result", base(resulted)));
    }
    requests
}

const CHATS: [ProviderKind; 5] = [
    ProviderKind::Openai,
    ProviderKind::OpenaiCompatible,
    ProviderKind::Gemini,
    ProviderKind::Anthropic,
    ProviderKind::Openrouter,
];

#[tokio::test]
async fn the_deepest_json_that_is_taken_is_written() {
    let cancel = CancellationToken::new();
    for kind in CHATS {
        let provider = provider(kind);
        let chat = provider.chat().unwrap();
        for (place, request) in requests(kind, DEEPEST) {
            request_digest(&request).unwrap();
            let sent = chat.dispatch(request, &cancel).await.unwrap_err();
            assert!(
                matches!(sent, LlmProviderError::Http { .. }),
                "{kind:?} {place}: {sent:?}"
            );
        }
    }
}

#[tokio::test]
async fn a_request_that_is_nested_too_deeply_is_configuration() {
    let cancel = CancellationToken::new();
    let refused = |error: LlmProviderError, place: &str| {
        assert!(
            matches!(&error, LlmProviderError::Configuration { .. })
                && error.to_string().contains("nested too deeply"),
            "{place}: {error:?}"
        );
    };
    for kind in CHATS {
        let provider = provider(kind);
        let chat = provider.chat().unwrap();
        for (place, request) in requests(kind, DEEPEST + 1) {
            refused(request_digest(&request).unwrap_err(), place);
            refused(chat.dispatch(request, &cancel).await.unwrap_err(), place);
        }
    }
    let provider = provider(ProviderKind::Openai);
    let options = || fields(DEEPEST + 1);
    let embed = EmbeddingRequest::new("m", vec!["a"]).with_provider_options(options());
    let error = provider.embedder().unwrap().embed(embed, &cancel).await;
    refused(error.unwrap_err(), "embed");
    let image = ImageRequest::new("m", "a cat").with_provider_options(options());
    let maker = provider.image_generator().unwrap();
    let error = maker.generate_image(image, &cancel).await;
    refused(error.unwrap_err(), "generate_image");
    let speech = SpeechRequest::new("m", "hi", SpeechFormat::Wav).with_provider_options(options());
    let gemini = self::provider(ProviderKind::Gemini);
    let speaker = gemini.speech_generator().unwrap();
    let error = speaker.generate_speech(speech, &cancel).await;
    refused(error.unwrap_err(), "generate_speech");
    let audio = MediaSource::Base64 {
        media_type: "audio/wav".into(),
        data: "UklGRg==".into(),
    };
    let transcription = TranscriptionRequest::new("m", audio).with_provider_options(options());
    let transcriber = provider.transcriber().unwrap();
    let error = transcriber.transcribe(transcription, &cancel).await;
    refused(error.map(|_| ()).unwrap_err(), "transcribe");
    let mut decision = DecisionRequest::new(
        "m",
        DecisionState::Text { text: "a".into() },
        vec![Question::YesNo {
            id: "q".into(),
            instructions: "Is it?".into(),
            true_means: None,
            false_means: None,
        }],
    );
    decision.provider_options = options();
    let error = provider.decider().unwrap().decide(decision, &cancel).await;
    refused(error.map(|_| ()).unwrap_err(), "decide");
    let preferences = ClientOptions {
        openrouter_provider_preferences: Some(nested(DEEPEST + 1)),
        ..ClientOptions::default()
    };
    refused(preferences.validate().unwrap_err(), "preferences");
}
