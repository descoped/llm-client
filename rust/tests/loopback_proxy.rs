//! A plain `http://` request (loopback only) goes direct, never through an environment proxy
//! (spec §6.1). Its own test binary: the proxy variables are set before any thread starts.

use descoped_llm_client::{CancellationToken, LlmRequest, Message, openai_compatible};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::thread;

/// Accepts one connection, sends its request head on `seen` and answers `500`.
fn serve_once(listener: TcpListener, seen: mpsc::Sender<String>) {
    thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                head.push(byte[0]);
            }
            // Report before answering, so the head is on `seen` by the time the call returns.
            let _ = seen.send(String::from_utf8_lossy(&head).into_owned());
            let _ = stream.write_all(
                b"HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
            );
        }
    });
}

#[test]
fn loopback_http_request_bypasses_environment_proxy() {
    let proxy = TcpListener::bind("127.0.0.1:0").unwrap();
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy_url = format!("http://{}", proxy.local_addr().unwrap());
    let base_url = format!("http://127.0.0.1:{}", server.local_addr().unwrap().port());
    // SAFETY: the only test in this binary, and no other thread exists yet.
    unsafe {
        for name in ["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"] {
            std::env::set_var(name, &proxy_url);
        }
        for name in ["NO_PROXY", "no_proxy"] {
            std::env::remove_var(name);
        }
    }
    let (proxy_seen, proxy_rx) = mpsc::channel();
    let (server_seen, server_rx) = mpsc::channel();
    serve_once(proxy, proxy_seen);
    serve_once(server, server_seen);

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let provider = openai_compatible(base_url, Some("sk-canary-proxy".into())).unwrap();
    let request = LlmRequest::new("m", vec![Message::user("hi")], 16);
    let result = runtime.block_on(
        provider
            .chat()
            .expect("a chat provider")
            .dispatch(request, &CancellationToken::new()),
    );

    // serve_once sends the request head on its channel before it writes the 500, so once
    // block_on has returned, a listener that got the request has already reported it.
    assert!(
        proxy_rx.try_recv().is_err(),
        "the loopback request reached the proxy"
    );
    let head = server_rx
        .try_recv()
        .expect("the loopback server got no request");
    assert!(head.starts_with("POST /v1/chat/completions "), "{head}");
    assert!(result.is_err(), "the server answers 500");
}
