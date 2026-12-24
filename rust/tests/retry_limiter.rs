//! The retry policy and limiter paths the TCK does not reach (`spec/v0.3.md` §6.2): containment of a
//! panicking policy or limiter, an invalid delay, transport-error retries, and `AimdLimiter`'s
//! queue under the runtime's timers.

use descoped_llm_client::{
    AimdCore, AimdLimiter, AimdParams, AttemptEndEvent, AttemptOutcome, CallEndEvent, CallInfo,
    CancellationToken, ChunkStream, ClientOptions, Limiter, LlmObserver, LlmProviderError,
    LlmRequest, Message, Operation, Permit, Provider, ProviderKind, ProviderProfile,
    ProviderProfileParams, RateLimitReason, RateLimitRetry, ResilientRetry, RetryBudgetParams,
    RetryContext, RetryDecision, RetryParams, RetryPolicy, RetrySource, TraceContext,
    TraceContextSource, collect_stream, create_provider, parse_delay_hint,
};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, UNIX_EPOCH};
use tokio_stream::StreamExt;

#[derive(Debug, Default)]
struct Attempts(Mutex<Vec<AttemptEndEvent>>);

impl LlmObserver for Attempts {
    fn on_attempt_end(&self, event: &AttemptEndEvent) {
        self.0.lock().unwrap().push(event.clone());
    }
    fn on_call_end(&self, _event: &CallEndEvent) {}
}

/// A provider whose every attempt fails as a transport error: nothing listens on port 1.
fn unreachable_provider(options: ClientOptions) -> Arc<dyn Provider> {
    let profile = ProviderProfile::new(
        ProviderProfileParams::new("loopback", ProviderKind::OpenaiCompatible)
            .with_base_url("http://127.0.0.1:1"),
    )
    .unwrap();
    create_provider(profile, None, options).unwrap()
}

fn request() -> LlmRequest {
    LlmRequest::new("m", vec![Message::user("ping")], 16)
}

async fn dispatch_observed(
    options: ClientOptions,
) -> (Result<(), LlmProviderError>, Vec<AttemptEndEvent>) {
    let observer = Arc::new(Attempts::default());
    let provider = unreachable_provider(ClientOptions {
        observer: Some(observer.clone()),
        ..options
    });
    let result = provider
        .chat()
        .expect("a chat provider")
        .dispatch(request(), &CancellationToken::new())
        .await
        .map(|_| ());
    let attempts = observer.0.lock().unwrap().clone();
    (result, attempts)
}

#[derive(Debug)]
struct Panicking;

impl RetryPolicy for Panicking {
    fn decide(&self, _context: &RetryContext) -> RetryDecision {
        panic!("policy panics");
    }
}

#[tokio::test]
async fn a_panicking_policy_stops_with_the_attempts_error() {
    let (result, attempts) = dispatch_observed(ClientOptions {
        retry_policy: Arc::new(Panicking),
        ..ClientOptions::default()
    })
    .await;
    assert!(
        matches!(result, Err(LlmProviderError::Http { .. })),
        "{result:?}"
    );
    assert_eq!(attempts.len(), 1);
    assert_eq!(attempts[0].retry, None);
}

#[derive(Debug)]
struct PanickingOnSuccess;

impl RetryPolicy for PanickingOnSuccess {
    fn decide(&self, _context: &RetryContext) -> RetryDecision {
        RetryDecision::Stop
    }
    fn on_success(&self, _info: &CallInfo) {
        panic!("on_success panics");
    }
}

/// Answers one request on loopback with `200` and `body`; returns the base URL and the server.
fn answer_once(
    content_type: &'static str,
    body: &'static str,
) -> (String, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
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
        // In one write: the client may close the connection as soon as it has read the head.
        let answer = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: {content_type}\r\nconnection: close\r\ncontent-length: {}\r\n\r\n{body}",
            body.len()
        );
        conn.write_all(answer.as_bytes()).unwrap();
    });
    (base_url, server)
}

const PONG: &str = r#"{"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"pong"},"finish_reason":"stop"}]}"#;

/// A panic inside `on_success` is contained and ignored: the call succeeds (spec §6.2.2).
#[tokio::test]
async fn a_panicking_on_success_is_ignored() {
    let (base_url, server) = answer_once("application/json", PONG);
    let profile = ProviderProfile::new(
        ProviderProfileParams::new("loopback", ProviderKind::OpenaiCompatible)
            .with_base_url(base_url),
    )
    .unwrap();
    let options = ClientOptions {
        retry_policy: Arc::new(PanickingOnSuccess),
        ..ClientOptions::default()
    };
    let response = create_provider(profile, None, options)
        .unwrap()
        .chat()
        .expect("a chat provider")
        .dispatch(request(), &CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(response.text(), "pong");
    server.join().unwrap();
}

#[derive(Debug)]
struct FractionalDelay;

impl RetryPolicy for FractionalDelay {
    fn decide(&self, _context: &RetryContext) -> RetryDecision {
        RetryDecision::Retry {
            delay: Duration::from_micros(1500),
            source: RetrySource::Backoff,
        }
    }
}

#[tokio::test]
async fn a_delay_that_is_not_whole_milliseconds_ends_as_internal() {
    let (result, attempts) = dispatch_observed(ClientOptions {
        retry_policy: Arc::new(FractionalDelay),
        ..ClientOptions::default()
    })
    .await;
    assert!(
        matches!(result, Err(LlmProviderError::Internal { .. })),
        "{result:?}"
    );
    assert_eq!(attempts.len(), 1);
}

#[test]
fn the_retry_budget_is_shared_and_never_overdrawn_across_threads() {
    // 64 threads decide a `transient` retry at once on clones of one policy: the budget of 50
    // pays for exactly 10 retries at a cost of 5 (spec §6.2.3, "Taking tokens is atomic").
    let policy = ResilientRetry::new(
        RetryParams {
            random: Arc::new(|| 0.0),
            ..RetryParams::default()
        },
        Duration::from_secs(120),
        RetryBudgetParams {
            capacity: 50,
            retry_cost: 5,
            success_credit: 1,
        },
    )
    .unwrap();
    let context = RetryContext {
        operation: Operation::Dispatch,
        provider: "p".to_string(),
        provider_kind: ProviderKind::Openai,
        model: Some("m".to_string()),
        attempt: 1,
        elapsed: Duration::ZERO,
        error: LlmProviderError::Transient {
            status: Some(503),
            detail: String::new(),
        },
        retry_after: None,
    };
    let barrier = std::sync::Barrier::new(64);
    let granted = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..64)
            .map(|_| {
                let policy = policy.clone();
                let (barrier, context) = (&barrier, &context);
                scope.spawn(move || {
                    barrier.wait();
                    matches!(policy.decide(context), RetryDecision::Retry { .. })
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .filter(|&retried| retried)
            .count()
    });
    assert_eq!(granted, 10);
    assert_eq!(policy.budget_tokens(), 0);
    let copy = policy.clone();
    for _ in 0..5 {
        copy.on_success(&call("m"));
    }
    assert_eq!(policy.budget_tokens(), 5, "a clone shares the budget");
}

#[tokio::test]
async fn resilient_retry_retries_a_transport_error_before_any_head() {
    let policy = ResilientRetry::new(
        RetryParams {
            max_retries: 2,
            backoff_base: Duration::ZERO,
            backoff_ceiling: Duration::ZERO,
            ..RetryParams::default()
        },
        Duration::from_secs(120),
        RetryBudgetParams::default(),
    )
    .unwrap();
    let (result, attempts) = dispatch_observed(ClientOptions {
        retry_policy: Arc::new(policy),
        ..ClientOptions::default()
    })
    .await;
    assert!(
        matches!(result, Err(LlmProviderError::Http { .. })),
        "{result:?}"
    );
    assert_eq!(attempts.len(), 3);
    assert!(attempts[..2].iter().all(|a| a.retry.is_some()));
    assert_eq!(attempts[2].retry, None);
}

#[derive(Debug)]
struct Refusing;

#[async_trait::async_trait]
impl Limiter for Refusing {
    async fn acquire(
        &self,
        _info: &CallInfo,
        _cancel: &CancellationToken,
    ) -> Result<Box<dyn Permit>, LlmProviderError> {
        Err(LlmProviderError::RateLimited {
            reason: RateLimitReason::Limiter,
            retry_after_seconds: Some(2),
            message: None,
        })
    }
}

#[derive(Debug)]
struct PanickingLimiter;

#[async_trait::async_trait]
impl Limiter for PanickingLimiter {
    async fn acquire(
        &self,
        _info: &CallInfo,
        _cancel: &CancellationToken,
    ) -> Result<Box<dyn Permit>, LlmProviderError> {
        panic!("limiter panics");
    }
}

/// Makes a call of its own before it admits, as one that asks another service does.
struct CallingLimiter(Arc<dyn Provider>);

impl std::fmt::Debug for CallingLimiter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CallingLimiter")
    }
}

#[derive(Debug)]
struct FreePermit;

impl Permit for FreePermit {
    fn release(self: Box<Self>, _outcome: AttemptOutcome) {}
}

#[async_trait::async_trait]
impl Limiter for CallingLimiter {
    async fn acquire(
        &self,
        _info: &CallInfo,
        cancel: &CancellationToken,
    ) -> Result<Box<dyn Permit>, LlmProviderError> {
        let chat = self.0.chat().expect("a chat provider");
        let _ = chat.dispatch(request(), cancel).await;
        Ok(Box::new(FreePermit))
    }
}

#[tokio::test]
async fn a_call_of_a_limiter_is_no_attempt_of_the_call_it_admits() {
    let inner = unreachable_provider(ClientOptions::default());
    let (_, attempts) = dispatch_observed(ClientOptions {
        limiter: Some(Arc::new(CallingLimiter(inner))),
        ..ClientOptions::default()
    })
    .await;
    assert_eq!(attempts.len(), 1);
}

/// Makes a call of its own, once, when an attempt ends.
struct CallingObserver {
    inner: Arc<dyn Provider>,
    attempts: AtomicUsize,
}

impl std::fmt::Debug for CallingObserver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CallingObserver")
    }
}

impl LlmObserver for CallingObserver {
    fn on_attempt_end(&self, _event: &AttemptEndEvent) {
        if self.attempts.fetch_add(1, Ordering::Relaxed) == 0 {
            let chat = self.inner.chat().expect("a chat provider");
            tokio::task::block_in_place(|| {
                let _ = tokio::runtime::Handle::current()
                    .block_on(chat.dispatch(request(), &CancellationToken::new()));
            });
        }
    }
    fn on_call_end(&self, _event: &CallEndEvent) {}
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_call_of_an_observer_is_no_attempt_of_the_call_it_reports() {
    let observer = Arc::new(CallingObserver {
        inner: unreachable_provider(ClientOptions::default()),
        attempts: AtomicUsize::new(0),
    });
    let provider = unreachable_provider(ClientOptions {
        observer: Some(observer.clone()),
        ..ClientOptions::default()
    });
    let chat = provider.chat().expect("a chat provider");
    let result = chat.dispatch(request(), &CancellationToken::new()).await;
    assert!(result.is_err());
    assert_eq!(observer.attempts.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn a_limiter_refusal_ends_the_call_without_an_attempt() {
    let (result, attempts) = dispatch_observed(ClientOptions {
        limiter: Some(Arc::new(Refusing)),
        ..ClientOptions::default()
    })
    .await;
    assert_eq!(
        result,
        Err(LlmProviderError::RateLimited {
            reason: RateLimitReason::Limiter,
            retry_after_seconds: Some(2),
            message: None,
        })
    );
    assert!(attempts.is_empty());
}

#[tokio::test]
async fn a_panicking_limiter_ends_the_call_as_internal() {
    let (result, attempts) = dispatch_observed(ClientOptions {
        limiter: Some(Arc::new(PanickingLimiter)),
        ..ClientOptions::default()
    })
    .await;
    assert!(
        matches!(result, Err(LlmProviderError::Internal { .. })),
        "{result:?}"
    );
    assert!(attempts.is_empty());
}

#[tokio::test]
async fn an_admitted_attempt_reports_its_queue_time_and_releases_its_place() {
    let limiter = Arc::new(AimdLimiter::default());
    let (result, attempts) = dispatch_observed(ClientOptions {
        limiter: Some(limiter.clone()),
        ..ClientOptions::default()
    })
    .await;
    assert!(
        matches!(result, Err(LlmProviderError::Http { .. })),
        "{result:?}"
    );
    assert_eq!(attempts.len(), 1);
    assert!(attempts[0].queued_ms.is_some());
    let snapshot = limiter.snapshot(&call("m"));
    assert_eq!(snapshot.in_flight, 0);
}

/// A caller that reports or logs its settings reads them from the policy and the limiter it built.
#[test]
fn the_parameters_of_a_policy_and_a_limiter_are_read_back() {
    let params = || RetryParams {
        max_retries: 2,
        backoff_base: Duration::from_millis(100),
        backoff_ceiling: Duration::from_secs(1),
        max_retry_after: Duration::from_secs(30),
        random: Arc::new(|| 0.25),
    };
    let read = |params: &RetryParams| {
        (
            params.max_retries,
            params.backoff_base,
            params.backoff_ceiling,
            params.max_retry_after,
            (params.random)(),
        )
    };
    let policy = RateLimitRetry::new(params()).unwrap();
    assert_eq!(read(policy.params()), read(&params()));
    let budget = RetryBudgetParams {
        capacity: 50,
        retry_cost: 10,
        success_credit: 2,
    };
    let policy = ResilientRetry::new(params(), Duration::from_secs(20), budget).unwrap();
    assert_eq!(read(policy.params()), read(&params()));
    assert_eq!(policy.max_elapsed(), Duration::from_secs(20));
    assert_eq!(policy.budget_params(), budget);
    let params = AimdParams {
        initial_limit: 3,
        ..AimdParams::default()
    };
    let core = AimdCore::new(params.clone()).unwrap();
    assert_eq!(core.params(), &params);
    assert_eq!(AimdLimiter::new(params.clone()).unwrap().params(), params);
}

fn call(model: &str) -> CallInfo {
    CallInfo {
        operation: Operation::Dispatch,
        provider: "p".into(),
        provider_kind: ProviderKind::Openai,
        model: Some(model.into()),
    }
}

fn one_place(max_queue_wait: Duration) -> AimdLimiter {
    AimdLimiter::new(AimdParams {
        initial_limit: 1,
        min_limit: 1,
        max_queue_wait,
        ..AimdParams::default()
    })
    .unwrap()
}

#[tokio::test]
async fn a_waiting_attempt_is_admitted_when_a_place_is_released() {
    let limiter = one_place(Duration::from_secs(5));
    let cancel = CancellationToken::new();
    let first = limiter.acquire(&call("m"), &cancel).await.unwrap();
    let waiter = {
        let limiter = limiter.clone();
        let cancel = cancel.clone();
        tokio::spawn(async move { limiter.acquire(&call("m"), &cancel).await.map(|_| ()) })
    };
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(limiter.snapshot(&call("m")).waiting, 1);
    first.release(AttemptOutcome {
        http_status: Some(200),
        ..AttemptOutcome::default()
    });
    assert_eq!(waiter.await.unwrap(), Ok(()));
}

#[tokio::test]
async fn a_waiting_attempt_is_refused_after_max_queue_wait() {
    let limiter = one_place(Duration::from_millis(50));
    let cancel = CancellationToken::new();
    let _held = limiter.acquire(&call("m"), &cancel).await.unwrap();
    let refused = limiter.acquire(&call("m"), &cancel).await.map(|_| ());
    assert_eq!(
        refused,
        Err(LlmProviderError::RateLimited {
            reason: RateLimitReason::Limiter,
            retry_after_seconds: None,
            message: None,
        })
    );
    assert_eq!(limiter.snapshot(&call("m")).waiting, 0);
}

#[tokio::test]
async fn a_cancelled_or_dropped_waiter_leaves_the_queue() {
    let limiter = one_place(Duration::from_secs(5));
    let cancel = CancellationToken::new();
    let held = limiter.acquire(&call("m"), &cancel).await.unwrap();

    let waiting_cancel = CancellationToken::new();
    let cancelled = {
        let limiter = limiter.clone();
        let waiting_cancel = waiting_cancel.clone();
        tokio::spawn(async move {
            limiter
                .acquire(&call("m"), &waiting_cancel)
                .await
                .map(|_| ())
        })
    };
    tokio::time::sleep(Duration::from_millis(20)).await;
    waiting_cancel.cancel();
    assert_eq!(cancelled.await.unwrap(), Err(LlmProviderError::Cancelled));
    assert_eq!(limiter.snapshot(&call("m")).waiting, 0);

    // Dropping the acquire future (Rust's native cancellation) withdraws it too.
    let dropped = tokio::time::timeout(
        Duration::from_millis(20),
        limiter.acquire(&call("m"), &cancel),
    )
    .await;
    assert!(dropped.is_err());
    assert_eq!(limiter.snapshot(&call("m")).waiting, 0);

    held.release(AttemptOutcome {
        http_status: Some(200),
        ..AttemptOutcome::default()
    });
    let snapshot = limiter.snapshot(&call("m"));
    assert_eq!((snapshot.in_flight, snapshot.waiting), (0, 0));
}

#[tokio::test]
async fn the_default_limiter_and_core_use_the_default_parameters() {
    assert_eq!(AimdCore::default().params(), &AimdParams::default());
    let core = AimdCore::new(AimdParams::default()).unwrap();
    assert_eq!(
        AimdCore::default().snapshot(&call("m")),
        core.snapshot(&call("m"))
    );
    let limiter = AimdLimiter::default();
    assert_eq!(limiter.snapshot(&call("m")).limit, 64.0);
}

/// A pause set while an attempt waits admits it when the pause ends, not at `max_queue_wait`
/// (spec §6.2.6).
#[tokio::test]
async fn a_waiting_attempt_is_admitted_when_a_later_pause_ends() {
    let limiter = AimdLimiter::new(AimdParams {
        initial_limit: 1,
        min_limit: 1,
        max_queue_wait: Duration::from_secs(3),
        ..AimdParams::default()
    })
    .unwrap();
    let info = CallInfo {
        operation: Operation::Dispatch,
        provider: "p".into(),
        provider_kind: ProviderKind::Openai,
        model: Some("m".into()),
    };
    let cancel = CancellationToken::new();
    let held = limiter.acquire(&info, &cancel).await.unwrap();
    let waiter = tokio::spawn({
        let (limiter, info, cancel) = (limiter.clone(), info.clone(), cancel.clone());
        async move { limiter.acquire(&info, &cancel).await.map(drop) }
    });
    while limiter.snapshot(&info).waiting == 0 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    // Let the waiter reach its timer before the pause is set.
    tokio::time::sleep(Duration::from_millis(20)).await;
    let started = std::time::Instant::now();
    held.release(AttemptOutcome {
        http_status: Some(429),
        error: Some(LlmProviderError::RateLimited {
            reason: RateLimitReason::Rate,
            retry_after_seconds: Some(1),
            message: None,
        }),
        retry_after: Some(Duration::from_millis(200)),
        ..AttemptOutcome::default()
    });
    waiter.await.unwrap().unwrap();
    let waited = started.elapsed();
    assert!(
        waited >= Duration::from_millis(190) && waited < Duration::from_millis(1500),
        "{waited:?}"
    );
}

/// `Duration::MAX` turns a timeout off; it does not overflow the clock, unary or streaming.
#[tokio::test]
async fn the_largest_durations_do_not_panic() {
    let limiter = AimdLimiter::new(AimdParams {
        max_queue_wait: Duration::MAX,
        max_pause: Duration::MAX,
        ..AimdParams::default()
    })
    .unwrap();
    let provider = |base_url: String| {
        let profile = ProviderProfile::new(
            ProviderProfileParams::new("loopback", ProviderKind::OpenaiCompatible)
                .with_base_url(base_url),
        )
        .unwrap();
        let options = ClientOptions {
            connect_timeout: Duration::MAX,
            unary_deadline: Duration::MAX,
            awaiting_response: Duration::MAX,
            stream_idle: Duration::MAX,
            limiter: Some(Arc::new(limiter.clone())),
            ..ClientOptions::default()
        };
        create_provider(profile, None, options).unwrap()
    };
    let cancel = CancellationToken::new();

    let (base_url, server) = answer_once("application/json", PONG);
    let unary = provider(base_url)
        .chat()
        .expect("a chat provider")
        .dispatch(request(), &cancel)
        .await
        .unwrap();
    assert_eq!(unary.text(), "pong");
    server.join().unwrap();

    let (base_url, server) = answer_once(
        "text/event-stream",
        "data: {\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"pong\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
    );
    let stream = provider(base_url)
        .chat()
        .expect("a chat provider")
        .dispatch_stream(request(), &cancel)
        .await
        .unwrap();
    let streamed = collect_stream(stream, |_| {}).await.unwrap();
    assert_eq!(streamed.text(), "pong");
    server.join().unwrap();
}

thread_local! {
    static REQUEST_ID: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// Sets `REQUEST_ID` while the inner future is polled, as a tracing library does with its active span.
struct WithRequestId<F>(std::pin::Pin<Box<F>>);

impl<F: Future> Future for WithRequestId<F> {
    type Output = F::Output;
    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<F::Output> {
        REQUEST_ID.set(Some("req-7"));
        let polled = self.0.as_mut().poll(cx);
        REQUEST_ID.set(None);
        polled
    }
}

#[derive(Debug, Default)]
struct SeenContext(Mutex<Vec<Option<&'static str>>>);

impl LlmObserver for SeenContext {
    fn on_attempt_end(&self, _event: &AttemptEndEvent) {
        self.0.lock().unwrap().push(REQUEST_ID.get());
    }
    fn on_call_end(&self, _event: &CallEndEvent) {
        self.0.lock().unwrap().push(REQUEST_ID.get());
    }
}

/// A server that answers a rate limit first, then a stream. Gives its base URL.
fn limited_then_streaming() -> (String, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        for answer in [
            "HTTP/1.1 429 Too Many Requests\r\nretry-after-ms: 1\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\ndata: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        ] {
            let (mut socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(socket.try_clone().unwrap());
            let mut length = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse().unwrap();
                }
                if line == "\r\n" {
                    break;
                }
            }
            reader.read_exact(&mut vec![0; length]).unwrap();
            socket.write_all(answer.as_bytes()).unwrap();
        }
    });
    (base_url, server)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_observer_sees_the_callers_context() {
    let (base_url, server) = limited_then_streaming();
    let observer = Arc::new(SeenContext::default());
    let profile = ProviderProfile::new(
        ProviderProfileParams::new("loopback", ProviderKind::OpenaiCompatible)
            .with_base_url(base_url),
    )
    .unwrap();
    let options = ClientOptions {
        observer: Some(observer.clone()),
        ..ClientOptions::default()
    };
    let provider = create_provider(profile, None, options).unwrap();
    WithRequestId(Box::pin(async {
        let stream = provider
            .chat()
            .expect("a chat provider")
            .dispatch_stream(request(), &CancellationToken::new())
            .await
            .unwrap();
        collect_stream(stream, |_| {}).await.unwrap();
    }))
    .await;
    server.join().unwrap();
    assert_eq!(*observer.0.lock().unwrap(), [Some("req-7"); 3]);
}

impl TraceContextSource for SeenContext {
    fn trace_context(&self) -> Option<TraceContext> {
        self.0.lock().unwrap().push(REQUEST_ID.get());
        None
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_trace_context_callback_sees_the_callers_context() {
    let (base_url, server) = limited_then_streaming();
    let source = Arc::new(SeenContext::default());
    let profile = ProviderProfile::new(
        ProviderProfileParams::new("loopback", ProviderKind::OpenaiCompatible)
            .with_base_url(base_url),
    )
    .unwrap();
    let options = ClientOptions {
        trace_context: Some(source.clone()),
        ..ClientOptions::default()
    };
    let provider = create_provider(profile, None, options).unwrap();
    WithRequestId(Box::pin(async {
        let stream = provider
            .chat()
            .expect("a chat provider")
            .dispatch_stream(request(), &CancellationToken::new())
            .await
            .unwrap();
        collect_stream(stream, |_| {}).await.unwrap();
    }))
    .await;
    server.join().unwrap();
    assert_eq!(*source.0.lock().unwrap(), [Some("req-7"); 2]);
}

/// What the shared cases leave out of the HTTP-date rule (spec §6.2.4), the same rows in every language.
#[test]
fn an_http_date_is_read_by_its_date_and_strictly() {
    let hint = |date: &str| {
        let headers = [(reqwest::header::RETRY_AFTER, date.parse().unwrap())]
            .into_iter()
            .collect();
        parse_delay_hint(&headers, UNIX_EPOCH + Duration::from_secs(784_111_770))
    };
    for date in [
        "Mon, 06 Nov 1994 08:49:37 GMT",
        "Sunday, 06-Nov-94 08:49:37 GMT",
        "Sun Nov  6 08:49:37 1994",
    ] {
        assert_eq!(hint(date), Some(Duration::from_secs(7)), "{date}");
    }
    for date in [
        "Thu, 31 Nov 1994 08:49:37 GMT",
        "Mon, 29 Feb 2100 08:49:37 GMT",
        "Sun, 00 Nov 1994 08:49:37 GMT",
        "Sun, 06 Nov 1994 24:00:00 GMT",
        "Sun, 06 Nov 1994 08:60:37 GMT",
        "Sun, 06 Nov 1994 08:49:61 GMT",
        "Mon, 06 Nov 1899 08:49:37 GMT",
        "sun, 06 Nov 1994 08:49:37 GMT",
        "Sun, 06 nov 1994 08:49:37 GMT",
        "Sun, 06 Nov 1994 08:49:37 gmt",
        "Sun, 06 Nov 1994 08:49:37.5 GMT",
        "Sunday, 06 Nov 1994 08:49:37 GMT",
        "Sun, 06-Nov-94 08:49:37 GMT",
        "Sun Nov 6 08:49:37 1994",
    ] {
        assert_eq!(hint(date), None, "{date}");
    }
}

/// `call_id` counts the calls of one provider from 1; a second provider on the same observer starts at 1 again
/// (spec §6.5).
#[tokio::test]
async fn call_ids_count_from_one_for_each_provider() {
    let observer = Arc::new(Attempts::default());
    for _ in 0..2 {
        let provider = unreachable_provider(ClientOptions {
            observer: Some(observer.clone()),
            ..ClientOptions::default()
        });
        let chat = provider.chat().unwrap();
        for _ in 0..2 {
            assert!(
                chat.dispatch(request(), &CancellationToken::new())
                    .await
                    .is_err()
            );
        }
    }
    let ids: Vec<u64> = observer
        .0
        .lock()
        .unwrap()
        .iter()
        .map(|e| e.call_id)
        .collect();
    assert_eq!(ids, [1, 2, 1, 2]);
}

/// The tokens of a retry that never runs, here because the call was cancelled in its wait, stay taken (spec §6.2.3).
#[tokio::test]
async fn a_cancelled_retry_keeps_the_tokens_it_took() {
    let hour = Duration::from_secs(3600);
    let params = RetryParams {
        backoff_base: hour,
        backoff_ceiling: hour,
        ..RetryParams::default()
    };
    let budget = RetryBudgetParams {
        capacity: 10,
        retry_cost: 4,
        ..RetryBudgetParams::default()
    };
    let policy = Arc::new(ResilientRetry::new(params, hour * 10, budget).unwrap());
    let provider = unreachable_provider(ClientOptions {
        retry_policy: policy.clone(),
        unary_deadline: hour * 10,
        ..ClientOptions::default()
    });
    let cancel = CancellationToken::new();
    let chat = provider.chat().unwrap();
    let (result, ()) = tokio::join!(chat.dispatch(request(), &cancel), async {
        while policy.budget_tokens() == 10 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        cancel.cancel();
    });
    assert!(
        matches!(result, Err(LlmProviderError::Cancelled)),
        "{result:?}"
    );
    assert_eq!(policy.budget_tokens(), 6);
}

/// Notes, in order, when a call's permit is released and when the call is reported.
#[derive(Debug, Clone, Default)]
struct Order(Arc<Mutex<Vec<&'static str>>>);

impl Permit for Order {
    fn release(self: Box<Self>, _outcome: AttemptOutcome) {
        self.0.lock().unwrap().push("released");
    }
}

#[async_trait::async_trait]
impl Limiter for Order {
    async fn acquire(
        &self,
        _info: &CallInfo,
        _cancel: &CancellationToken,
    ) -> Result<Box<dyn Permit>, LlmProviderError> {
        Ok(Box::new(self.clone()))
    }
}

impl LlmObserver for Order {
    fn on_attempt_end(&self, _event: &AttemptEndEvent) {}
    fn on_call_end(&self, _event: &CallEndEvent) {
        self.0.lock().unwrap().push("reported");
    }
}

const STREAM_CHUNK: &str = r#"data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}"#;

/// Opens a stream of `events` on a provider with `options`, reads it by `end`, and drops it.
async fn end_stream(
    events: &'static str,
    options: ClientOptions,
    end: impl AsyncFnOnce(&mut ChunkStream, &CancellationToken),
) {
    let (base_url, server) = answer_once("text/event-stream", events);
    let profile = ProviderProfile::new(
        ProviderProfileParams::new("loopback", ProviderKind::OpenaiCompatible)
            .with_base_url(base_url),
    )
    .unwrap();
    let provider = create_provider(profile, None, options).unwrap();
    let cancel = CancellationToken::new();
    let mut stream = provider
        .chat()
        .expect("a chat provider")
        .dispatch_stream(request(), &cancel)
        .await
        .unwrap();
    end(&mut stream, &cancel).await;
    drop(stream);
    server.join().unwrap();
}

async fn drain(stream: &mut ChunkStream) {
    while let Some(Ok(_)) = stream.next().await {}
}

#[tokio::test]
async fn a_stream_is_torn_down_before_its_call_is_reported() {
    let done: &'static str = format!("{STREAM_CHUNK}\n\ndata: [DONE]\n\n").leak();
    let broken: &'static str = format!("{STREAM_CHUNK}\n\ndata: {{\n\n").leak();
    let order = Order::default();
    let options = || ClientOptions {
        observer: Some(Arc::new(order.clone())),
        limiter: Some(Arc::new(order.clone())),
        ..ClientOptions::default()
    };
    let ended = || std::mem::take(&mut *order.0.lock().unwrap());
    end_stream(done, options(), async |stream, _| drain(stream).await).await;
    assert_eq!(ended(), ["released", "reported"], "read to its end");
    end_stream(broken, options(), async |stream, _| drain(stream).await).await;
    assert_eq!(ended(), ["released", "reported"], "failed");
    end_stream(done, options(), async |stream, cancel| {
        cancel.cancel();
        drain(stream).await;
    })
    .await;
    assert_eq!(ended(), ["released", "reported"], "cancelled");
    end_stream(done, options(), async |_, _| {}).await;
    assert_eq!(ended(), ["released", "reported"], "dropped");
}

/// The error of each call.
#[derive(Debug, Clone, Default)]
struct Errors(Arc<Mutex<Vec<Option<&'static str>>>>);

impl LlmObserver for Errors {
    fn on_attempt_end(&self, _event: &AttemptEndEvent) {}
    fn on_call_end(&self, event: &CallEndEvent) {
        self.0.lock().unwrap().push(event.error_kind);
    }
}

/// The runtime a stream was opened on reads it: without it, what arrived so far is not the whole answer.
#[test]
fn a_stream_whose_runtime_has_shut_down_fails() {
    let errors = Errors::default();
    let options = ClientOptions {
        observer: Some(Arc::new(errors.clone())),
        ..ClientOptions::default()
    };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut conn, _) = listener.accept().unwrap();
        let mut request = [0; 8192];
        let _ = conn.read(&mut request).unwrap();
        // In one write: the client closes the connection as soon as it has read the head.
        let answer =
            format!("HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n{STREAM_CHUNK}\n\n");
        conn.write_all(answer.as_bytes()).unwrap();
        // Until the client closes the connection, with its runtime.
        while conn.read(&mut request).is_ok_and(|read| read > 0) {}
    });
    let profile = ProviderProfile::new(
        ProviderProfileParams::new("loopback", ProviderKind::OpenaiCompatible)
            .with_base_url(base_url),
    )
    .unwrap();
    let provider = create_provider(profile, None, options).unwrap();
    let first = tokio::runtime::Runtime::new().unwrap();
    let mut stream = first.block_on(async {
        provider
            .chat()
            .expect("a chat provider")
            .dispatch_stream(request(), &CancellationToken::new())
            .await
            .unwrap()
    });
    drop(first);
    server.join().unwrap();
    let last = tokio::runtime::Runtime::new().unwrap().block_on(async {
        let mut last = None;
        while let Some(item) = stream.next().await {
            last = Some(item);
        }
        last
    });
    assert!(
        matches!(last, Some(Err(LlmProviderError::Http { .. }))),
        "{last:?}"
    );
    assert_eq!(errors.0.lock().unwrap().len(), 1);
    assert!(errors.0.lock().unwrap()[0].is_some());
}
