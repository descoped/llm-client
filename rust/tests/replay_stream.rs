//! `ReplayProvider` records unary responses only: `dispatch_stream` is refused, and a cancelled token wins
//! over that refusal (spec §6.4: cancel is checked first), like in the other four languages.

use descoped_llm_client::{
    CancellationToken, Chat, ChatCapability, LlmCassette, LlmProviderError, LlmRequest, Message,
    Provider, ProviderKind, ReplayProvider,
};
use std::collections::BTreeSet;
use std::sync::Arc;

fn replayer() -> Arc<dyn Chat> {
    let cassette = LlmCassette {
        scenario: "stream".into(),
        capabilities: BTreeSet::from([ChatCapability::Streaming]),
        entries: vec![],
    };
    ReplayProvider::from_cassette(ProviderKind::Openai, &cassette)
        .chat()
        .expect("a replay provider has a chat")
}

fn request() -> LlmRequest {
    LlmRequest::new("gpt-6-luna", vec![Message::user("hi")], 16)
}

#[tokio::test]
async fn cancelled_token_wins_over_the_streaming_refusal() {
    let cancel = CancellationToken::new();
    cancel.cancel();
    match replayer().dispatch_stream(request(), &cancel).await {
        Err(LlmProviderError::Cancelled) => {}
        other => panic!("expected cancelled, got {:?}", other.err()),
    }
}

#[tokio::test]
async fn streaming_is_refused_as_unsupported() {
    let cancel = CancellationToken::new();
    match replayer().dispatch_stream(request(), &cancel).await {
        Err(LlmProviderError::CapabilityUnsupported {
            capability: ChatCapability::Streaming,
        }) => {}
        other => panic!(
            "expected capability_unsupported(streaming), got {:?}",
            other.err()
        ),
    }
}
