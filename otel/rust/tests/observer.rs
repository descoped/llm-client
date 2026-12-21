//! The observer on a real provider with the OpenTelemetry SDK: what the events alone do not show.

use descoped_llm_client::{
    CancellationToken, ClientOptions, LlmObserver, LlmRequest, Message, collect_stream,
    openai_compatible_with,
};
use descoped_llm_client_otel::OpenTelemetryObserver;
use opentelemetry::Context;
use opentelemetry::trace::{FutureExt, TraceContextExt, Tracer, TracerProvider};
use opentelemetry_sdk::metrics::data::{AggregatedMetrics, MetricData};
use opentelemetry_sdk::metrics::{InMemoryMetricExporter, SdkMeterProvider};
use opentelemetry_sdk::trace::{InMemorySpanExporter, SdkTracerProvider};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

const RATE_LIMITED: &str = "HTTP/1.1 429 Too Many Requests\r\nretry-after-ms: 20\r\n\
    content-length: 0\r\nconnection: close\r\n\r\n";
const STREAMED: &str = concat!(
    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n",
    r#"data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}],"#,
    r#""usage":{"prompt_tokens":7,"completion_tokens":3}}"#,
    "\n\ndata: [DONE]\n\n"
);

async fn stream_after_a_429(observer: Arc<dyn LlmObserver>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        for answer in [RATE_LIMITED, STREAMED] {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            // The body is one JSON object, so it has arrived when its last brace has.
            while !(request.ends_with(b"}") && request.windows(4).any(|w| w == b"\r\n\r\n")) {
                assert_ne!(socket.read_buf(&mut request).await.unwrap(), 0);
            }
            socket.write_all(answer.as_bytes()).await.unwrap();
            socket.shutdown().await.unwrap();
        }
    });
    let options = ClientOptions {
        observer: Some(observer),
        ..ClientOptions::default()
    };
    let provider = openai_compatible_with(base_url, None, options).unwrap();
    let request = LlmRequest::new("m", vec![Message::user("a secret prompt")], 16);
    let stream = provider
        .chat()
        .unwrap()
        .dispatch_stream(request, &CancellationToken::new())
        .await
        .unwrap();
    let reply = collect_stream(stream, |_| {}).await.unwrap();
    server.await.unwrap();
    reply.text()
}

#[tokio::test]
async fn the_span_is_a_child_of_the_callers_and_covers_the_retry() {
    let spans = InMemorySpanExporter::default();
    let tracers = SdkTracerProvider::builder()
        .with_simple_exporter(spans.clone())
        .build();
    let metrics = InMemoryMetricExporter::default();
    let meters = SdkMeterProvider::builder()
        .with_periodic_exporter(metrics.clone())
        .build();
    let observer = Arc::new(OpenTelemetryObserver::with_providers(&tracers, &meters));

    let parent = Context::new().with_span(tracers.tracer("app").start("handle request"));
    let text = stream_after_a_429(observer)
        .with_context(parent.clone())
        .await;
    assert_eq!(text, "hi");

    let finished = spans.get_finished_spans().unwrap();
    let [call] = finished.as_slice() else {
        panic!("{} spans", finished.len())
    };
    assert_eq!(call.parent_span_id, parent.span().span_context().span_id());
    let duration = call.end_time.duration_since(call.start_time).unwrap();
    assert!(duration >= Duration::from_millis(20), "{duration:?}");
    assert_eq!(
        call.instrumentation_scope.name(),
        "descoped-llm-client-otel"
    );
    assert!(!format!("{call:?}").contains("secret"));

    meters.force_flush().unwrap();
    let mut last_bucket = BTreeMap::new();
    let mut statuses = Vec::new();
    for resource in metrics.get_finished_metrics().unwrap() {
        for metric in resource.scope_metrics().flat_map(|s| s.metrics()) {
            let AggregatedMetrics::F64(MetricData::Histogram(histogram)) = metric.data() else {
                continue;
            };
            for point in histogram.data_points() {
                last_bucket.insert(metric.name().to_owned(), point.bounds().last());
                statuses.extend(
                    point
                        .attributes()
                        .filter(|a| a.key.as_str() == "http.response.status_code")
                        .map(|a| a.value.to_string()),
                );
            }
        }
    }
    statuses.sort();
    assert_eq!(statuses, ["200", "429"]);
    assert_eq!(
        last_bucket["io.descoped.llm_client.attempt.duration"],
        Some(600.0)
    );
    assert_eq!(last_bucket["gen_ai.client.inference.duration"], Some(60.0));
}

#[tokio::test]
async fn without_an_sdk_the_call_is_untouched() {
    let observer = Arc::new(OpenTelemetryObserver::new());
    assert_eq!(stream_after_a_429(observer).await, "hi");
}
