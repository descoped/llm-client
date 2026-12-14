use crate::error::{LlmProviderError, UpstreamTimeoutPhase};
use crate::provider::ClientOptions;
use crate::sse::{SseEvent, SseParser};
use crate::types::StreamingChunk;
use futures_core::Future;
use reqwest::header::{HeaderMap, HeaderValue};
use reqwest::{Client, Response};
use std::collections::BTreeMap;
use std::time::{Duration, SystemTime};
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::ReceiverStream;
use tokio_util::sync::CancellationToken;
use zeroize::Zeroizing;

pub const MAX_ERROR_BODY_BYTES: usize = 1_048_576;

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
    let trimmed = header_value.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.bytes().all(|b| b.is_ascii_digit()) {
        let secs: u64 = trimmed.parse().ok()?;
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
    for (name, val) in headers {
        let lower = name.as_str().to_ascii_lowercase();
        let allowed = matches!(
            lower.as_str(),
            "retry-after" | "request-id" | "anthropic-request-id" | "x-request-id"
        ) || lower.starts_with("x-ratelimit")
            || lower.starts_with("anthropic-ratelimit");
        if allowed {
            let rendered = val
                .to_str()
                .map(ToOwned::to_owned)
                .unwrap_or_else(|_| "<non-ascii>".to_string());
            safe.insert(lower, rendered);
        }
    }
    safe
}

#[derive(Clone)]
pub struct HttpEgress {
    unary: Client,
    stream: Client,
    options: ClientOptions,
}

impl HttpEgress {
    pub fn new(options: ClientOptions) -> Result<Self, LlmProviderError> {
        let unary = Client::builder()
            .connect_timeout(options.connect_timeout)
            .build()
            .map_err(|e| {
                LlmProviderError::configuration(format!("build HTTP client failed: {e}"))
            })?;
        let stream = Client::builder()
            .connect_timeout(options.connect_timeout)
            .build()
            .map_err(|e| {
                LlmProviderError::configuration(format!("build streaming HTTP client failed: {e}"))
            })?;
        Ok(Self {
            unary,
            stream,
            options,
        })
    }

    pub fn unary_client(&self) -> &Client {
        &self.unary
    }

    pub fn stream_client(&self) -> &Client {
        &self.stream
    }

    pub fn options(&self) -> &ClientOptions {
        &self.options
    }

    /// Executes a unary request closure with `429`-only `RateLimitRetry`, total `unary_deadline`,
    /// and biased cancellation.
    pub async fn send_unary_with_retry<F, Fut>(
        &self,
        cancel: &CancellationToken,
        mut send_once: F,
    ) -> Result<(u16, HeaderMap, Vec<u8>), LlmProviderError>
    where
        F: FnMut(&Client) -> Fut,
        Fut: Future<Output = Result<Response, reqwest::Error>>,
    {
        let deadline = tokio::time::Instant::now() + self.options.unary_deadline;
        let resp = self
            .retry_429(
                cancel,
                Some(deadline),
                UpstreamTimeoutPhase::RequestDeadline,
                || send_once(&self.unary),
            )
            .await?;

        let status = resp.status().as_u16();
        let headers = resp.headers().clone();
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            return Err(LlmProviderError::UpstreamTimeout {
                phase: UpstreamTimeoutPhase::RequestDeadline,
            });
        }
        let body = cancel_or(cancel, async {
            match tokio::time::timeout(remaining, resp.bytes()).await {
                Ok(Ok(bytes)) => Ok(bytes.to_vec()),
                Ok(Err(e)) => {
                    if e.is_timeout() {
                        Err(LlmProviderError::UpstreamTimeout {
                            phase: UpstreamTimeoutPhase::RequestDeadline,
                        })
                    } else {
                        Err(LlmProviderError::http(e.to_string()))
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
    pub async fn send_stream_with_retry<F, Fut>(
        &self,
        cancel: &CancellationToken,
        mut send_once: F,
    ) -> Result<Response, LlmProviderError>
    where
        F: FnMut(&Client) -> Fut,
        Fut: Future<Output = Result<Response, reqwest::Error>>,
    {
        self.retry_429(cancel, None, UpstreamTimeoutPhase::AwaitingResponse, || {
            send_once(&self.stream)
        })
        .await
    }

    async fn retry_429<F, Fut>(
        &self,
        cancel: &CancellationToken,
        overall_deadline: Option<tokio::time::Instant>,
        timeout_phase: UpstreamTimeoutPhase,
        mut send_once: F,
    ) -> Result<Response, LlmProviderError>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<Response, reqwest::Error>>,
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

            let resp = cancel_or(cancel, async {
                match tokio::time::timeout(step_timeout, send_once()).await {
                    Ok(Ok(r)) => Ok(r),
                    Ok(Err(e)) => {
                        if e.is_timeout() {
                            Err(LlmProviderError::UpstreamTimeout {
                                phase: timeout_phase,
                            })
                        } else {
                            Err(LlmProviderError::http(e.to_string()))
                        }
                    }
                    Err(_) => Err(LlmProviderError::UpstreamTimeout {
                        phase: timeout_phase,
                    }),
                }
            })
            .await?;

            if resp.status().as_u16() != 429 || attempt >= self.options.max_rate_limit_retries {
                return Ok(resp);
            }

            let delay = resp
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| parse_retry_after(s, SystemTime::now(), self.options.max_retry_after))
                .unwrap_or_else(|| {
                    exponential_backoff(
                        attempt,
                        self.options.retry_backoff_base,
                        self.options.retry_backoff_ceiling,
                    )
                });
            attempt += 1;

            if !delay.is_zero() {
                if let Some(dl) = overall_deadline {
                    let rem = dl.saturating_duration_since(tokio::time::Instant::now());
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
                            LlmProviderError::http(e.to_string())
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
        mut translate: T,
    ) -> crate::provider::ChunkStream
    where
        T: FnMut(SseEvent) -> Result<Vec<StreamingChunk>, LlmProviderError> + Send + 'static,
    {
        let idle = self.options.stream_idle;
        let (tx, rx) = mpsc::channel::<Result<StreamingChunk, LlmProviderError>>(32);
        tokio::spawn(async move {
            for chunk in initial_chunks {
                if tx.send(Ok(chunk)).await.is_err() {
                    return;
                }
            }
            let mut byte_stream = response.bytes_stream();
            let mut parser = SseParser::new();

            loop {
                let next_item = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => {
                        let _ = tx.send(Err(LlmProviderError::Cancelled)).await;
                        return;
                    }
                    _ = tx.closed() => {
                        return;
                    }
                    item = tokio::time::timeout(idle, byte_stream.next()) => item,
                };

                match next_item {
                    Err(_) => {
                        let _ = tx
                            .send(Err(LlmProviderError::UpstreamTimeout {
                                phase: UpstreamTimeoutPhase::StreamIdle,
                            }))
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
                                                if tx.send(Ok(c)).await.is_err() {
                                                    return;
                                                }
                                            }
                                        }
                                        Err(e) => {
                                            let _ = tx.send(Err(e)).await;
                                            return;
                                        }
                                    }
                                }
                            }
                            Err(e) => {
                                let _ = tx.send(Err(e.into())).await;
                            }
                        }
                        return;
                    }
                    Ok(Some(Err(e))) => {
                        let err = if e.is_timeout() {
                            LlmProviderError::UpstreamTimeout {
                                phase: UpstreamTimeoutPhase::StreamIdle,
                            }
                        } else {
                            LlmProviderError::http(e.to_string())
                        };
                        let _ = tx.send(Err(err)).await;
                        return;
                    }
                    Ok(Some(Ok(bytes))) => {
                        let events = match parser.push_bytes(&bytes) {
                            Ok(evs) => evs,
                            Err(e) => {
                                let _ = tx.send(Err(e.into())).await;
                                return;
                            }
                        };
                        for ev in events {
                            match translate(ev) {
                                Ok(chunks) => {
                                    for c in chunks {
                                        if tx.send(Ok(c)).await.is_err() {
                                            return;
                                        }
                                    }
                                }
                                Err(e) => {
                                    let _ = tx.send(Err(e)).await;
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        });
        Box::pin(ReceiverStream::new(rx))
    }
}

/// Generic non-2xx HTTP status classification after provider-specific checks.
pub fn classify_generic_status(
    status: u16,
    headers: &HeaderMap,
    message: String,
    max_retry_after: Duration,
) -> LlmProviderError {
    let safe = capture_safe_headers(headers);
    tracing::warn!(status, headers = ?safe, "upstream provider returned error status");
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
