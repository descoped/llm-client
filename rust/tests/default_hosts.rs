//! Without a `base_url` every provider kind calls its own vendor's host (spec §7). A loopback proxy records the host
//! each call asks for and refuses the tunnel, so nothing leaves the machine. Its own test binary: the proxy variables
//! are set before any thread starts.

use descoped_llm_client::adapters::openai_chat::OPENROUTER_DEFAULT_BASE_URL;
use descoped_llm_client::{
    CancellationToken, LlmRequest, Message, anthropic, gemini, gemini_vertex, openai, openrouter,
    system_one,
};
use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::thread;

/// Sends the request line of every connection on `seen` and answers `502`.
fn refuse_every_tunnel(listener: TcpListener, seen: mpsc::Sender<String>) {
    thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                head.push(byte[0]);
            }
            let head = String::from_utf8_lossy(&head).into_owned();
            // Report before answering, so the line is on `seen` by the time the call returns.
            let _ = seen.send(head.lines().next().unwrap_or_default().to_owned());
            let _ = stream.write_all(b"HTTP/1.1 502 Bad Gateway\r\ncontent-length: 0\r\n\r\n");
        }
    });
}

#[test]
fn a_provider_without_base_url_calls_its_vendors_host() {
    let proxy = TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy_url = format!("http://{}", proxy.local_addr().unwrap());
    // SAFETY: the only test in this binary, and no other thread exists yet.
    unsafe {
        for name in ["HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"] {
            std::env::set_var(name, &proxy_url);
        }
        for name in ["NO_PROXY", "no_proxy"] {
            std::env::remove_var(name);
        }
    }
    let (sender, seen) = mpsc::channel();
    refuse_every_tunnel(proxy, sender);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let none = CancellationToken::new();
    for (host, provider) in [
        ("api.openai.com", openai("sk-canary")),
        ("generativelanguage.googleapis.com", gemini("canary")),
        ("api.anthropic.com", anthropic("sk-ant-canary")),
        ("openrouter.ai", openrouter("sk-or-canary")),
        ("api.typesafe.ai", system_one("ts-canary")),
        (
            "europe-west4-aiplatform.googleapis.com",
            gemini_vertex("p", "europe-west4", "ya29.canary"),
        ),
        (
            "aiplatform.googleapis.com",
            gemini_vertex("p", "global", "ya29.canary"),
        ),
    ] {
        let provider = provider.unwrap();
        let vertex = host.ends_with("aiplatform.googleapis.com");
        if let Some(chat) = provider.chat() {
            let request = LlmRequest::new("m", vec![Message::user("hi")], 16);
            assert!(runtime.block_on(chat.dispatch(request, &none)).is_err());
        }
        if !vertex {
            assert!(runtime.block_on(provider.list_models(&none)).is_err());
        }
        let lines: BTreeSet<String> = seen.try_iter().collect();
        let want = format!("CONNECT {host}:443 HTTP/1.1");
        assert_eq!(lines, BTreeSet::from([want]));
    }
    assert_eq!(OPENROUTER_DEFAULT_BASE_URL, "https://openrouter.ai/api/v1");
}
