//! Unit variants of the internally tagged enums refuse unknown keys (spec §1.5), like their
//! struct variants do. The request's own cases are TCK vectors (`tck/vectors/request-decoding.json`);
//! these cover the enums a request does not carry.

use descoped_llm_client::error::LlmProviderError;
use descoped_llm_client::types::{
    FinishReason, ResponseFormat, SafetyCategory, StreamingChunk, ToolChoice,
};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

fn refused<T: DeserializeOwned + std::fmt::Debug>(value: Value) {
    let text = value.to_string();
    let res = serde_json::from_value::<T>(value);
    assert!(res.is_err(), "{text} was accepted as {res:?}");
    assert!(
        serde_json::from_str::<T>(&text).is_err(),
        "{text} was accepted from a string"
    );
}

#[test]
fn unit_variants_refuse_unknown_keys() {
    for kind in ["auto", "none", "required"] {
        refused::<ToolChoice>(json!({ "kind": kind, "name": "get_weather" }));
        refused::<ToolChoice>(json!({ "name": "get_weather", "kind": kind }));
    }
    refused::<ResponseFormat>(json!({ "kind": "auto", "name": "n", "schema": {} }));
    for kind in [
        "safety",
        "recitation",
        "blocklist",
        "prohibited_content",
        "sensitive_pii",
        "cyber",
        "bio",
        "frontier_llm",
        "general_harms",
    ] {
        refused::<SafetyCategory>(json!({ "kind": kind, "reason": "x" }));
    }
    for kind in [
        "end_turn",
        "max_tokens",
        "stop_sequence",
        "tool_use",
        "paused",
        "malformed_output",
    ] {
        refused::<FinishReason>(json!({ "kind": kind, "x": 1 }));
    }
    refused::<StreamingChunk>(json!({ "kind": "tool_use_stop", "id": "call_1" }));
    refused::<LlmProviderError>(json!({ "kind": "cancelled", "x": 1 }));
}

#[test]
fn unit_variants_still_decode_and_serialize_as_kind_only() {
    let cases: [(Value, Value); 4] = [
        (
            serde_json::to_value(ToolChoice::Required).unwrap(),
            json!({ "kind": "required" }),
        ),
        (
            serde_json::to_value(FinishReason::Filtered {
                reason: SafetyCategory::Safety,
            })
            .unwrap(),
            json!({ "kind": "filtered", "reason": { "kind": "safety" } }),
        ),
        (
            serde_json::to_value(StreamingChunk::ToolUseStop).unwrap(),
            json!({ "kind": "tool_use_stop" }),
        ),
        (
            serde_json::to_value(LlmProviderError::Cancelled).unwrap(),
            json!({ "kind": "cancelled" }),
        ),
    ];
    for (got, want) in cases {
        assert_eq!(got, want);
    }
    assert_eq!(
        serde_json::from_value::<FinishReason>(
            json!({ "kind": "filtered", "reason": { "kind": "bio" } })
        )
        .unwrap(),
        FinishReason::Filtered {
            reason: SafetyCategory::Bio
        }
    );
    assert_eq!(
        serde_json::from_value::<StreamingChunk>(json!({ "kind": "tool_use_stop" })).unwrap(),
        StreamingChunk::ToolUseStop
    );
    assert_eq!(
        serde_json::from_value::<LlmProviderError>(json!({ "kind": "cancelled" })).unwrap(),
        LlmProviderError::Cancelled
    );
}
