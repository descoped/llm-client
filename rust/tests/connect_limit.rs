//! `connect_timeout` is one limit for opening a connection, a proxy's tunnel and TLS included (spec §6.1). Its own
//! test binary: the proxy variables are set before any thread starts.

use descoped_llm_client::{
    CancellationToken, ClientOptions, LlmRequest, Message, openai_compatible_with,
};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::{Duration, Instant};

/// Opens the tunnel to `slow.example` after 700 ms and never one to another host. Nothing answers the TLS handshake.
fn stall(mut stream: TcpStream) {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
        head.push(byte[0]);
    }
    if head.starts_with(b"CONNECT slow.example:443 ") {
        thread::sleep(Duration::from_millis(700));
        let _ = stream.write_all(b"HTTP/1.1 200 Connection established\r\n\r\n");
    }
    while stream.read(&mut byte).unwrap_or(0) == 1 {}
}

#[test]
fn connect_timeout_is_one_limit_for_the_tunnel_and_tls() {
    let proxy = TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy_url = format!("http://{}", proxy.local_addr().unwrap());
    // SAFETY: the only test in this binary, and no other thread exists yet.
    unsafe {
        for name in ["HTTPS_PROXY", "https_proxy"] {
            std::env::set_var(name, &proxy_url);
        }
        for name in ["NO_PROXY", "no_proxy"] {
            std::env::remove_var(name);
        }
    }
    thread::spawn(move || {
        for stream in proxy.incoming() {
            thread::spawn(move || stall(stream.unwrap()));
        }
    });
    let call = async |host: &str| {
        let provider = openai_compatible_with(
            format!("https://{host}"),
            Some("k".into()),
            ClientOptions {
                connect_timeout: Duration::from_secs(1),
                unary_deadline: Duration::from_secs(5),
                ..ClientOptions::default()
            },
        )
        .unwrap();
        let request = LlmRequest::new("m", vec![Message::user("hi")], 16);
        let started = Instant::now();
        let error = provider
            .chat()
            .unwrap()
            .dispatch(request, &CancellationToken::new())
            .await
            .unwrap_err();
        assert_eq!(
            serde_json::to_value(&error).unwrap(),
            serde_json::json!({"kind": "upstream_timeout", "phase": "request_deadline"})
        );
        let took = started.elapsed();
        assert!(took < Duration::from_millis(1600), "{host}: {took:?}");
    };
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async { tokio::join!(call("slow.example"), call("silent.example")) });
}
