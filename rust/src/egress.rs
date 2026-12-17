use crate::error::{LlmProviderError, UpstreamTimeoutPhase};
use crate::observer::{self, RetrySource, RetryWait};
use crate::provider::ClientOptions;
use crate::sse::{SseEvent, SseParser};
use crate::types::StreamingChunk;
use futures_core::{Future, Stream};
use reqwest::header::{HeaderMap, HeaderValue};
use reqwest::{Client, Response};
use std::collections::BTreeMap;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::{Duration, SystemTime};
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tokio_util::sync::{CancellationToken, WaitForCancellationFutureOwned};
use zeroize::Zeroizing;

pub const MAX_ERROR_BODY_BYTES: usize = 1_048_576;

/// Largest unary response body that is buffered (spec §6.1); a larger one fails closed as `parse`.
pub const MAX_RESPONSE_BODY_BYTES: usize = 33_554_432;

/// Builds a `HeaderValue` marked sensitive (`set_sensitive(true)`) from a `Zeroizing<String>`
/// so temporary bearer/key strings are wiped on drop and redacted by HTTP debug logs.
pub fn sensitive_header_value(raw: Zeroizing<String>) -> Result<HeaderValue, LlmProviderError> {
    let mut hv = HeaderValue::from_str(&raw).map_err(|_| {
        LlmProviderError::configuration("credential contains invalid HTTP header bytes")
    })?;
    hv.set_sensitive(true);
    Ok(hv)
}

/// Biased cancellation race: `Cancelled` always wins same-poll ties (`spec/v0.1.md` §1.7).
pub async fn cancel_or<T, F>(cancel: &CancellationToken, fut: F) -> Result<T, LlmProviderError>
where
    F: Future<Output = Result<T, LlmProviderError>>,
{
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(LlmProviderError::Cancelled),
        res = fut => res,
    }
}

/// An HTTP attempt awaiting its response head. If the call's future is dropped first (Rust's native
/// task cancellation), dropping the guard reports the attempt without a status (`spec/v0.1.md` §6.5).
struct InFlightAttempt(Option<std::time::Instant>);

impl InFlightAttempt {
    /// The attempt ended normally and is reported by its caller.
    fn disarm(mut self) {
        self.0 = None;
    }
}

impl Drop for InFlightAttempt {
    fn drop(&mut self) {
        if let Some(sent_at) = self.0 {
            observer::attempt_end(None, None, sent_at, None);
        }
    }
}

/// Deterministic exponential backoff curve: `min(base * 2^attempt, ceiling)` (`spec/v0.1.md` §6.2).
pub fn exponential_backoff(attempt: usize, base: Duration, ceiling: Duration) -> Duration {
    let shift = attempt.min(62) as u32;
    let factor = 1u128 << shift;
    let base_ns = base.as_nanos();
    let scaled_ns = base_ns.saturating_mul(factor);
    let ceil_ns = ceiling.as_nanos();
    let capped_ns = scaled_ns.min(ceil_ns);
    Duration::from_nanos(capped_ns.min(u64::MAX as u128) as u64)
}

/// Parses `Retry-After` as trimmed unsigned integer delta-seconds or RFC 9110 HTTP-date,
/// capping at `max_retry_after`. Past HTTP-dates return `Some(Duration::ZERO)`.
pub fn parse_retry_after(
    header_value: &str,
    now: SystemTime,
    max_retry_after: Duration,
) -> Option<Duration> {
    // Only ASCII space and tab are trimmed (RFC 9110 OWS), never Unicode whitespace.
    let trimmed = header_value.trim_matches(|c| c == ' ' || c == '\t');
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.bytes().all(|b| b.is_ascii_digit()) {
        // All digits, so the only parse failure is overflow: a huge delta-seconds is capped like any other.
        let secs: u64 = trimmed.parse().unwrap_or(u64::MAX);
        return Some(Duration::from_secs(secs).min(max_retry_after));
    }
    if let Ok(target) = httpdate::parse_http_date(trimmed) {
        let delta = target.duration_since(now).unwrap_or(Duration::ZERO);
        return Some(delta.min(max_retry_after));
    }
    None
}

/// Extracts only the 6-item safe diagnostic header allowlist (`spec/v0.1.md` §6.3).
pub fn capture_safe_headers(headers: &HeaderMap) -> BTreeMap<String, String> {
    let mut safe = BTreeMap::new();
    for name in headers.keys() {
        let lower = name.as_str().to_ascii_lowercase();
        let allowed = matches!(
            lower.as_str(),
            "retry-after" | "request-id" | "anthropic-request-id" | "x-request-id"
        ) || lower.starts_with("x-ratelimit")
            || lower.starts_with("anthropic-ratelimit");
        if !allowed {
            continue;
        }
        // `to_str` accepts visible ASCII and HTAB only: the spec's rule (§6.3).
        let values: Result<Vec<&str>, _> = headers
            .get_all(name)
            .iter()
            .map(HeaderValue::to_str)
            .collect();
        let rendered = values.map_or_else(|_| "<non-ascii>".to_string(), |v| v.join(", "));
        safe.insert(lower, rendered);
    }
    safe
}

struct CancelBiasedStream {
    rx: mpsc::Receiver<Result<StreamingChunk, LlmProviderError>>,
    cancel: CancellationToken,
    cancelled_fut: Pin<Box<WaitForCancellationFutureOwned>>,
    done: bool,
}

impl CancelBiasedStream {
    fn new(
        rx: mpsc::Receiver<Result<StreamingChunk, LlmProviderError>>,
        cancel: CancellationToken,
    ) -> Self {
        let cancelled_fut = Box::pin(cancel.clone().cancelled_owned());
        Self {
            rx,
            cancel,
            cancelled_fut,
            done: false,
        }
    }
}

impl Stream for CancelBiasedStream {
    type Item = Result<StreamingChunk, LlmProviderError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.done {
            return Poll::Ready(None);
        }
        if self.cancel.is_cancelled() || self.cancelled_fut.as_mut().poll(cx).is_ready() {
            self.done = true;
            return Poll::Ready(Some(Err(LlmProviderError::Cancelled)));
        }
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(item)) => {
                if item.is_err() {
                    self.done = true;
                }
                Poll::Ready(Some(item))
            }
            Poll::Ready(None) => {
                self.done = true;
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

async fn send_chunk(
    tx: &mpsc::Sender<Result<StreamingChunk, LlmProviderError>>,
    cancel: &CancellationToken,
    item: Result<StreamingChunk, LlmProviderError>,
) -> bool {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => {
            let _ = tx.try_send(Err(LlmProviderError::Cancelled));
            false
        }
        res = tx.send(item) => res.is_ok(),
    }
}

#[derive(Clone)]
pub struct HttpEgress {
    client: Client,
    options: ClientOptions,
}

impl HttpEgress {
    pub fn new(options: ClientOptions) -> Result<Self, LlmProviderError> {
        Self::for_base_url(options, None)
    }

    /// An egress for a provider's `base_url`. A plain `http://` base URL (loopback only, §2.3)
    /// is sent direct: environment proxy variables are ignored for it (spec §6.1).
    pub(crate) fn for_base_url(
        options: ClientOptions,
        base_url: Option<&str>,
    ) -> Result<Self, LlmProviderError> {
        options.validate()?;
        if options.observer.is_some() {
            return Err(LlmProviderError::configuration(
                "an observer is attached by create_provider or a direct vendor factory, not by a concrete adapter",
            ));
        }
        let mut builder = Client::builder()
            .connect_timeout(options.connect_timeout)
            .redirect(reqwest::redirect::Policy::none());
        if base_url
            .and_then(|url| url.get(..7))
            .is_some_and(|scheme| scheme.eq_ignore_ascii_case("http://"))
        {
            builder = builder.no_proxy();
        }
        let client = builder.build().map_err(|e| {
            LlmProviderError::configuration(format!("build HTTP client failed: {e}"))
        })?;
        Ok(Self { client, options })
    }

    pub fn options(&self) -> &ClientOptions {
        &self.options
    }

    /// Executes a unary request closure with `429`-only `RateLimitRetry`, total `unary_deadline`,
    /// and biased cancellation.
    pub async fn send_unary_with_retry<F>(
        &self,
        cancel: &CancellationToken,
        mut build_req: F,
    ) -> Result<(u16, HeaderMap, Vec<u8>), LlmProviderError>
    where
        F: FnMut(&Client) -> Result<reqwest::RequestBuilder, LlmProviderError>,
    {
        let deadline = tokio::time::Instant::now() + self.options.unary_deadline;
        let resp = self
            .retry_429(
                cancel,
                Some(deadline),
                UpstreamTimeoutPhase::RequestDeadline,
                || build_req(&self.client),
            )
            .await?;

        let status = resp.status().as_u16();
        let headers = resp.headers().clone();
        if cancel.is_cancelled() {
            return Err(LlmProviderError::Cancelled);
        }
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            return Err(LlmProviderError::UpstreamTimeout {
                phase: UpstreamTimeoutPhase::RequestDeadline,
            });
        }
        let mut resp = resp;
        let success = resp.status().is_success();
        let body = cancel_or(cancel, async {
            let read = async {
                let mut buf: Vec<u8> = Vec::new();
                while let Some(chunk) = resp.chunk().await? {
                    if success {
                        if buf.len() + chunk.len() > MAX_RESPONSE_BODY_BYTES {
                            return Ok(None);
                        }
                        buf.extend_from_slice(&chunk);
                    } else {
                        // An upstream error body is only read up to 1 MiB, then truncated.
                        let take = chunk.len().min(MAX_ERROR_BODY_BYTES - buf.len());
                        buf.extend_from_slice(&chunk[..take]);
                        if buf.len() >= MAX_ERROR_BODY_BYTES {
                            break;
                        }
                    }
                }
                Ok::<_, reqwest::Error>(Some(buf))
            };
            match tokio::time::timeout(remaining, read).await {
                Ok(Ok(Some(buf))) => Ok(buf),
                Ok(Ok(None)) => Err(LlmProviderError::parse(format!(
                    "response body exceeds {MAX_RESPONSE_BODY_BYTES} bytes"
                ))),
                Ok(Err(e)) => {
                    if e.is_timeout() {
                        Err(LlmProviderError::UpstreamTimeout {
                            phase: UpstreamTimeoutPhase::RequestDeadline,
                        })
                    } else {
                        Err(LlmProviderError::http(e.without_url().to_string()))
                    }
                }
                Err(_) => Err(LlmProviderError::UpstreamTimeout {
                    phase: UpstreamTimeoutPhase::RequestDeadline,
                }),
            }
        })
        .await?;
        Ok((status, headers, body))
    }

    /// Executes a streaming request closure with `429`-only `RateLimitRetry`, `awaiting_response`
    /// header timeout, and biased cancellation.
    pub async fn send_stream_with_retry<F>(
        &self,
        cancel: &CancellationToken,
        mut build_req: F,
    ) -> Result<Response, LlmProviderError>
    where
        F: FnMut(&Client) -> Result<reqwest::RequestBuilder, LlmProviderError>,
    {
        // Stream idle is measured on raw wire bytes, so the body must not be content-encoded.
        let resp = self
            .retry_429(cancel, None, UpstreamTimeoutPhase::AwaitingResponse, || {
                build_req(&self.client)
                    .map(|req| req.header(reqwest::header::ACCEPT_ENCODING, "identity"))
            })
            .await?;
        // A server that ignores `identity` would feed compressed bytes to the SSE parser: refuse.
        if resp.status().is_success() {
            let encoded = resp
                .headers()
                .get_all(reqwest::header::CONTENT_ENCODING)
                .iter()
                .filter_map(|v| v.to_str().ok())
                .flat_map(|v| v.split(','))
                .map(str::trim)
                .any(|v| !v.is_empty() && !v.eq_ignore_ascii_case("identity"));
            if encoded {
                return Err(LlmProviderError::parse(
                    "streaming response is content-encoded although identity was requested",
                ));
            }
        }
        Ok(resp)
    }

    async fn retry_429<F>(
        &self,
        cancel: &CancellationToken,
        overall_deadline: Option<tokio::time::Instant>,
        timeout_phase: UpstreamTimeoutPhase,
        mut build_req: F,
    ) -> Result<Response, LlmProviderError>
    where
        F: FnMut() -> Result<reqwest::RequestBuilder, LlmProviderError>,
    {
        let mut attempt = 0usize;
        loop {
            if cancel.is_cancelled() {
                return Err(LlmProviderError::Cancelled);
            }
            let step_timeout = match overall_deadline {
                Some(dl) => {
                    let rem = dl.saturating_duration_since(tokio::time::Instant::now());
                    if rem.is_zero() {
                        return Err(LlmProviderError::UpstreamTimeout {
                            phase: timeout_phase,
                        });
                    }
                    rem
                }
                None => self.options.awaiting_response,
            };

            let req = build_req()?;
            let sent_at = std::time::Instant::now();
            let in_flight = InFlightAttempt(Some(sent_at));
            let sent = cancel_or(cancel, async {
                match tokio::time::timeout(step_timeout, req.send()).await {
                    Ok(Ok(r)) => Ok(r),
                    Ok(Err(e)) => {
                        if e.is_timeout() {
                            Err(LlmProviderError::UpstreamTimeout {
                                phase: timeout_phase,
                            })
                        } else {
                            Err(LlmProviderError::http(e.without_url().to_string()))
                        }
                    }
                    Err(_) => Err(LlmProviderError::UpstreamTimeout {
                        phase: timeout_phase,
                    }),
                }
            })
            .await;
            in_flight.disarm();
            let resp = match sent {
                Ok(resp) => resp,
                Err(e) => {
                    observer::attempt_end(None, None, sent_at, None);
                    return Err(e);
                }
            };

            let status = resp.status().as_u16();
            if status != 429 || attempt >= self.options.max_rate_limit_retries {
                observer::attempt_end(Some(status), Some(resp.headers()), sent_at, None);
                return Ok(resp);
            }

            let (delay, source) = match resp
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| parse_retry_after(s, SystemTime::now(), self.options.max_retry_after))
            {
                Some(d) => (d, RetrySource::RetryAfter),
                None => (
                    exponential_backoff(
                        attempt,
                        self.options.retry_backoff_base,
                        self.options.retry_backoff_ceiling,
                    ),
                    RetrySource::Backoff,
                ),
            };
            observer::attempt_end(
                Some(status),
                Some(resp.headers()),
                sent_at,
                Some(RetryWait {
                    delay_ms: u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
                    source,
                }),
            );
            // Release the 429 HTTP response/connection immediately before sleeping.
            drop(resp);
            attempt += 1;

            if !delay.is_zero() {
                if let Some(dl) = overall_deadline {
                    if cancel.is_cancelled() {
                        return Err(LlmProviderError::Cancelled);
                    }
                    let rem = dl.saturating_duration_since(tokio::time::Instant::now());
                    if rem.is_zero() {
                        return Err(LlmProviderError::UpstreamTimeout {
                            phase: timeout_phase,
                        });
                    }
                    if delay >= rem {
                        cancel_or(cancel, async {
                            tokio::time::sleep(rem).await;
                            Err::<(), LlmProviderError>(LlmProviderError::UpstreamTimeout {
                                phase: timeout_phase,
                            })
                        })
                        .await?;
                    }
                }
                cancel_or(cancel, async {
                    tokio::time::sleep(delay).await;
                    Ok(())
                })
                .await?;
            }
        }
    }

    /// Reads a non-2xx streaming error body bounded by `cancel_or`, `awaiting_response` timeout,
    /// and `MAX_ERROR_BODY_BYTES` so stalled or oversized vendor error bodies never hang.
    pub async fn read_error_body(
        &self,
        resp: Response,
        cancel: &CancellationToken,
    ) -> Result<Vec<u8>, LlmProviderError> {
        let timeout = self.options.awaiting_response;
        cancel_or(cancel, async {
            match tokio::time::timeout(timeout, async {
                let mut stream = resp.bytes_stream();
                let mut buf = Vec::new();
                while let Some(chunk) = stream.next().await {
                    let bytes = chunk.map_err(|e| {
                        if e.is_timeout() {
                            LlmProviderError::UpstreamTimeout {
                                phase: UpstreamTimeoutPhase::AwaitingResponse,
                            }
                        } else {
                            LlmProviderError::http(e.without_url().to_string())
                        }
                    })?;
                    let remaining = MAX_ERROR_BODY_BYTES.saturating_sub(buf.len());
                    if remaining == 0 {
                        break;
                    }
                    let take = bytes.len().min(remaining);
                    buf.extend_from_slice(&bytes[..take]);
                    if buf.len() >= MAX_ERROR_BODY_BYTES {
                        break;
                    }
                }
                Ok::<Vec<u8>, LlmProviderError>(buf)
            })
            .await
            {
                Ok(res) => res,
                Err(_) => Err(LlmProviderError::UpstreamTimeout {
                    phase: UpstreamTimeoutPhase::AwaitingResponse,
                }),
            }
        })
        .await
    }

    /// Drives an HTTP SSE response stream with raw-byte `stream_idle` liveness, biased cancel,
    /// and prompt teardown when the consumer drops the stream.
    pub fn spawn_sse_stream<T>(
        &self,
        response: Response,
        initial_chunks: Vec<StreamingChunk>,
        cancel: CancellationToken,
        translate: T,
    ) -> crate::provider::ChunkStream
    where
        T: FnMut(SseEvent) -> Result<Vec<StreamingChunk>, LlmProviderError> + Send + 'static,
    {
        let byte_stream = response.bytes_stream().map(|item| {
            item.map_err(|e| {
                if e.is_timeout() {
                    LlmProviderError::UpstreamTimeout {
                        phase: UpstreamTimeoutPhase::StreamIdle,
                    }
                } else {
                    LlmProviderError::http(e.without_url().to_string())
                }
            })
        });
        spawn_sse_byte_stream(
            self.options.stream_idle,
            byte_stream,
            initial_chunks,
            cancel,
            translate,
        )
    }
}

pub(crate) fn spawn_sse_byte_stream<S, B, T>(
    idle: Duration,
    byte_stream: S,
    initial_chunks: Vec<StreamingChunk>,
    cancel: CancellationToken,
    mut translate: T,
) -> crate::provider::ChunkStream
where
    S: Stream<Item = Result<B, LlmProviderError>> + Send + 'static,
    B: AsRef<[u8]> + Send + 'static,
    T: FnMut(SseEvent) -> Result<Vec<StreamingChunk>, LlmProviderError> + Send + 'static,
{
    let (tx, rx) = mpsc::channel::<Result<StreamingChunk, LlmProviderError>>(32);
    let stream_cancel = cancel.clone();
    tokio::spawn(async move {
        if cancel.is_cancelled() {
            let _ = tx.try_send(Err(LlmProviderError::Cancelled));
            return;
        }
        for chunk in initial_chunks {
            if !send_chunk(&tx, &cancel, Ok(chunk)).await {
                return;
            }
        }
        tokio::pin!(byte_stream);
        let mut parser = SseParser::new();
        let mut idle_deadline = tokio::time::Instant::now() + idle;

        loop {
            let next_item = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    let _ = tx.try_send(Err(LlmProviderError::Cancelled));
                    return;
                }
                _ = tx.closed() => {
                    return;
                }
                item = tokio::time::timeout_at(idle_deadline, byte_stream.next()) => item,
            };

            match next_item {
                Err(_) => {
                    let _ = send_chunk(
                        &tx,
                        &cancel,
                        Err(LlmProviderError::UpstreamTimeout {
                            phase: UpstreamTimeoutPhase::StreamIdle,
                        }),
                    )
                    .await;
                    return;
                }
                Ok(None) => {
                    match parser.finish() {
                        Ok(events) => {
                            for ev in events {
                                match translate(ev) {
                                    Ok(chunks) => {
                                        for c in chunks {
                                            if !send_chunk(&tx, &cancel, Ok(c)).await {
                                                return;
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        let _ = send_chunk(&tx, &cancel, Err(e)).await;
                                        return;
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            let _ = send_chunk(&tx, &cancel, Err(e.into())).await;
                        }
                    }
                    return;
                }
                Ok(Some(Err(err))) => {
                    let _ = send_chunk(&tx, &cancel, Err(err)).await;
                    return;
                }
                Ok(Some(Ok(chunk_bytes))) => {
                    let slice = chunk_bytes.as_ref();
                    if slice.is_empty() {
                        continue;
                    }
                    idle_deadline = tokio::time::Instant::now() + idle;
                    let events = match parser.push_bytes(slice) {
                        Ok(evs) => evs,
                        Err(e) => {
                            let _ = send_chunk(&tx, &cancel, Err(e.into())).await;
                            return;
                        }
                    };
                    for ev in events {
                        match translate(ev) {
                            Ok(chunks) => {
                                for c in chunks {
                                    if !send_chunk(&tx, &cancel, Ok(c)).await {
                                        return;
                                    }
                                }
                            }
                            Err(e) => {
                                let _ = send_chunk(&tx, &cancel, Err(e)).await;
                                return;
                            }
                        }
                    }
                }
            }
        }
    });
    Box::pin(CancelBiasedStream::new(rx, stream_cancel))
}

/// Generic non-2xx HTTP status classification after provider-specific checks.
pub fn classify_generic_status(
    status: u16,
    headers: &HeaderMap,
    message: String,
    max_retry_after: Duration,
) -> LlmProviderError {
    if status == 429 {
        let retry_after_seconds = headers
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| parse_retry_after(s, SystemTime::now(), max_retry_after))
            .map(|d| d.as_secs());
        return LlmProviderError::RateLimited {
            retry_after_seconds,
        };
    }
    if (500..=599).contains(&status) {
        return LlmProviderError::Transient {
            status,
            detail: format!("{status}: {message}"),
        };
    }
    LlmProviderError::Status { status, message }
}

#[cfg(test)]
mod tests {
    use super::{CancelBiasedStream, spawn_sse_byte_stream};
    use crate::error::{LlmProviderError, UpstreamTimeoutPhase};
    use crate::types::StreamingChunk;
    use futures_core::Stream;
    use std::pin::Pin;
    use std::task::{Context, Poll};
    use std::time::Duration;
    use tokio::sync::mpsc;
    use tokio_stream::StreamExt;
    use tokio_util::sync::CancellationToken;

    struct ReceiverByteStream(mpsc::Receiver<Result<Vec<u8>, LlmProviderError>>);

    impl Stream for ReceiverByteStream {
        type Item = Result<Vec<u8>, LlmProviderError>;

        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            self.0.poll_recv(cx)
        }
    }

    #[tokio::test]
    async fn empty_byte_chunks_do_not_reset_stream_idle_timer() {
        let (tx, rx) = mpsc::channel(8);
        tokio::spawn(async move {
            for _ in 0..10 {
                tokio::time::sleep(Duration::from_millis(15)).await;
                if tx.send(Ok(Vec::new())).await.is_err() {
                    break;
                }
            }
        });

        let cancel = CancellationToken::new();
        let mut stream = spawn_sse_byte_stream(
            Duration::from_millis(60),
            ReceiverByteStream(rx),
            Vec::new(),
            cancel,
            |_ev| Ok(Vec::new()),
        );

        let err = stream
            .next()
            .await
            .expect("stream should yield timeout error")
            .expect_err("expected idle timeout error");
        assert_eq!(
            err,
            LlmProviderError::UpstreamTimeout {
                phase: UpstreamTimeoutPhase::StreamIdle,
            }
        );
    }

    #[tokio::test]
    async fn cancel_biased_stream_does_not_drain_stale_buffered_chunks() {
        let (tx, rx) = mpsc::channel(4);
        tx.send(Ok(StreamingChunk::TextDelta {
            text: "stale".into(),
        }))
        .await
        .unwrap();
        let cancel = CancellationToken::new();
        cancel.cancel();

        let mut stream = CancelBiasedStream::new(rx, cancel);
        let first = stream.next().await.expect("expected error item");
        assert_eq!(first, Err(LlmProviderError::Cancelled));
        assert!(stream.next().await.is_none());
    }
}
