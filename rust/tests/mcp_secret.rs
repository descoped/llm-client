//! An MCP server's `authorization` is a secret inside a request (spec §1.6, §2.4): it prints
//! redacted, the JSON form leaves it out, and so the `request_digest` does not hold it. The TCK
//! cannot state this, because the JSON form of a request has no place for the token.

use descoped_llm_client::cassette::request_digest;
use descoped_llm_client::credential::ProviderCredential;
use descoped_llm_client::types::{LlmRequest, McpServer, Message, ProviderTool};

const TOKEN: &str = "mcp-secret-token-0451";

fn request(token: Option<&str>) -> LlmRequest {
    let mut server = McpServer::new("docs", "https://mcp.example.com/mcp");
    server.authorization = token.map(|t| ProviderCredential::oauth_bearer(t).unwrap());
    let mut request = LlmRequest::new("claude-haiku-5-5", vec![Message::user("Hi")], 64);
    request.provider_tools = vec![ProviderTool::mcp(vec![server])];
    request
}

#[test]
fn debug_output_shows_the_token_redacted() {
    let shown = format!("{:?}", request(Some(TOKEN)));
    assert!(!shown.contains(TOKEN), "{shown}");
    assert!(shown.contains("<redacted:oauth_bearer>"), "{shown}");
}

#[test]
fn json_form_leaves_the_token_out() {
    let json = serde_json::to_string(&request(Some(TOKEN))).unwrap();
    assert!(!json.contains(TOKEN), "{json}");
    assert!(!json.contains("authorization"), "{json}");
}

#[test]
fn digest_is_the_same_with_and_without_a_token() {
    assert_eq!(
        request_digest(&request(Some(TOKEN))).unwrap(),
        request_digest(&request(None)).unwrap()
    );
}
