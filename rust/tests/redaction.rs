//! A server that repeats a credential in its error text (`spec/v0.3.md` §2.6): neither the caller nor
//! the limiter gets it.

use descoped_llm_client::{
    AttemptOutcome, CallInfo, CancellationToken, ClientOptions, Limiter, LlmProviderError,
    LlmRequest, McpServer, Message, Permit, ProviderCredential, ProviderKind, ProviderProfile,
    ProviderProfileParams, ProviderTool, StreamAggregator, StreamingChunk, create_provider,
};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

const KEY: &str = "gateway-key-4711";
const TOKEN: &str = "mcp-token-0451";

#[derive(Debug, Clone, Default)]
struct Recording(Arc<Mutex<Vec<AttemptOutcome>>>);

#[async_trait::async_trait]
impl Limiter for Recording {
    async fn acquire(
        &self,
        _info: &CallInfo,
        _cancel: &CancellationToken,
    ) -> Result<Box<dyn Permit>, LlmProviderError> {
        Ok(Box::new(self.clone()))
    }
}

impl Permit for Recording {
    fn release(self: Box<Self>, outcome: AttemptOutcome) {
        self.0.lock().unwrap().push(outcome);
    }
}

/// Answers one request on loopback with a `400` whose JSON body is `body`; returns the base URL.
fn refuse_once(body: String) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        let (mut conn, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(conn.try_clone().unwrap());
        let mut length = 0;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line.trim_end().is_empty() {
                break;
            }
            if let Some((name, value)) = line.split_once(':')
                && name.eq_ignore_ascii_case("content-length")
            {
                length = value.trim().parse().unwrap();
            }
        }
        reader.read_exact(&mut vec![0; length]).unwrap();
        write!(
            conn,
            "HTTP/1.1 400 Bad Request\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
    });
    base_url
}

#[tokio::test]
async fn neither_the_key_nor_an_mcp_token_reaches_the_error_or_the_limiter() {
    let base_url = refuse_once(format!(
        r#"{{"type":"error","error":{{"type":"invalid_request_error","message":"key {KEY}, server token {TOKEN}"}}}}"#
    ));
    let limiter = Recording::default();
    let provider = create_provider(
        ProviderProfile::new(
            ProviderProfileParams::new("gateway", ProviderKind::Anthropic).with_base_url(base_url),
        )
        .unwrap(),
        Some(ProviderCredential::api_key(KEY).unwrap()),
        ClientOptions {
            limiter: Some(Arc::new(limiter.clone())),
            ..ClientOptions::default()
        },
    )
    .unwrap();
    let mut server = McpServer::new("docs", "https://mcp.example.com/mcp");
    server.authorization = Some(ProviderCredential::oauth_bearer(TOKEN).unwrap());
    let mut request = LlmRequest::new("claude-haiku-5-5", vec![Message::user("Hi")], 64);
    request.provider_tools = vec![ProviderTool::mcp(vec![server])];

    let error = provider
        .chat()
        .expect("a chat provider")
        .dispatch(request, &CancellationToken::new())
        .await
        .expect_err("the server refuses the request");

    assert_eq!(
        error,
        LlmProviderError::Status {
            status: Some(400),
            message: "invalid_request_error: key <redacted:api_key>, server token <redacted:oauth_bearer>"
                .to_owned(),
        }
    );
    let released: Vec<_> = limiter
        .0
        .lock()
        .unwrap()
        .iter()
        .map(|o| o.error.clone())
        .collect();
    assert_eq!(released, [Some(error)]);
}

/// The aggregator knows no secret, so its error quotes nothing of the arguments (spec §4.2).
#[test]
fn an_error_about_tool_arguments_quotes_none_of_them() {
    for args in [
        format!("\"{KEY}\""),
        format!("[\"{KEY}\"]"),
        KEY.to_owned(),
        format!("{{\"a\":{KEY}}}"),
        format!("{{\"a\":\"{KEY}"),
        format!("{{}}{KEY}"),
        "4711".to_owned(),
    ] {
        let mut aggregator = StreamAggregator::new();
        for chunk in [
            StreamingChunk::ToolUseStart {
                id: "t".into(),
                name: "f".into(),
                toolset: None,
                namespace: None,
            },
            StreamingChunk::ToolUseDelta {
                partial_args: args.clone(),
            },
        ] {
            aggregator
                .push(chunk)
                .expect("the arguments are read at the end");
        }
        let error = aggregator
            .push(StreamingChunk::ToolUseStop)
            .expect_err("the arguments are not a JSON object")
            .to_string();
        for piece in ["gate", "key-", "4711"] {
            assert!(!error.contains(piece), "{args}: {error}");
        }
    }
}
