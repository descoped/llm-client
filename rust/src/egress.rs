use crate::adapters::{body_delay_hint, rate_limit_reason};
use crate::credential::ProviderCredential;
use crate::error::{LlmProviderError, RateLimitReason, UpstreamTimeoutPhase};
use crate::limiter::{AttemptOutcome, CallInfo, Permit};
use crate::observer::{self, CallState, Operation, RetryWait};
use crate::profile::{ProviderKind, ProviderProfile};
use crate::provider::ClientOptions;
use crate::redact::Secrets;
use crate::retry::{RetryContext, RetryDecision};
use crate::sse::{SseEvent, SseParser};
use crate::types::{LlmRequest, ProviderTool, SpeechChunk, StreamingChunk, TokenUsage};
use crate::{tls, trace_context};
use futures_core::{Future, Stream};
use reqwest::header::{ACCEPT_ENCODING, CONTENT_ENCODING, HeaderMap, HeaderValue};
use reqwest::{Client, Response};
use serde_json::Value;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tokio_util::sync::{CancellationToken, WaitForCancellationFutureOwned};
use zeroize::Zeroizing;

pub const MAX_ERROR_BODY_BYTES: usize = 1_048_576;

/// Largest unary response body that is buffered (spec §6.1); a larger one fails closed as `parse`.
pub const MAX_RESPONSE_BODY_BYTES: usize = 33_554_432;
/// The limit of an answer whose content is data, that of `embed`, `generate_image`, `generate_speech`
/// and `generate_speech_stream`: the vectors of one full OpenAI call are 118 MiB as JSON numbers.
pub const MAX_DATA_RESPONSE_BODY_BYTES: usize = 268_435_456;

/// Builds a `HeaderValue` marked sensitive (`set_sensitive(true)`) from a `Zeroizing<String>`
/// so temporary bearer/key strings are wiped on drop and redacted by HTTP debug logs.
pub fn sensitive_header_value(raw: Zeroizing<String>) -> Result<HeaderValue, LlmProviderError> {
    let mut hv = HeaderValue::from_str(&raw).map_err(|_| {
        LlmProviderError::configuration("credential contains invalid HTTP header bytes")
    })?;
    hv.set_sensitive(true);
    Ok(hv)
}

/// Biased cancellation race: `Cancelled` always wins same-poll ties (`spec/v0.3.md` §1.7).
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

/// Trims ASCII space and horizontal tab only, never Unicode whitespace (RFC 9110 OWS).
fn trim_ows(value: &str) -> &str {
    value.trim_matches(|c| c == ' ' || c == '\t')
}

/// An unsigned decimal integer, trimmed of OWS; one beyond 64 bits saturates.
pub(crate) fn parse_unsigned(value: &str) -> Option<u64> {
    let trimmed = trim_ows(value);
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    // All digits, so the only parse failure is overflow.
    Some(trimmed.parse().unwrap_or(u64::MAX))
}

const DAY_NAMES: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];
const MONTH_NAMES: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

/// A number of exactly `len` ASCII digits.
fn parse_digits(text: &str, len: usize) -> Option<u64> {
    (text.len() == len && text.bytes().all(|b| b.is_ascii_digit()))
        .then(|| text.parse().ok())
        .flatten()
}

fn is_leap_year(year: u64) -> bool {
    year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400))
}

/// The days from the first day of year 1 to the first day of `year`.
fn days_before_year(year: u64) -> u64 {
    let past = year - 1;
    past * 365 + past / 4 - past / 100 + past / 400
}

/// An RFC 9110 HTTP-date (section 5.6.7: IMF-fixdate, RFC 850 or asctime) in seconds since the Unix epoch, `0` for one
/// before it. The day name is not compared with the date (`spec/v0.3.md` §6.2.4).
fn parse_http_date(value: &str, now_epoch_s: u64) -> Option<u64> {
    let short_day =
        |name: &str| name.len() == 3 && DAY_NAMES.iter().any(|day| day.starts_with(name));
    let epoch_day = days_before_year(1970);
    let parts: Vec<&str> = value.split(' ').collect();
    let (year, month, day, time) = match parts[..] {
        [name, day, month, year, time, "GMT"] if name.strip_suffix(',').is_some_and(short_day) => {
            (parse_digits(year, 4)?, month, parse_digits(day, 2)?, time)
        }
        [name, date, time, "GMT"]
            if name
                .strip_suffix(',')
                .is_some_and(|day| DAY_NAMES.contains(&day)) =>
        {
            let [day, month, year] = date.split('-').collect::<Vec<_>>()[..] else {
                return None;
            };
            let today = epoch_day + now_epoch_s / 86_400;
            let this_year = (1970..).find(|year| days_before_year(year + 1) > today)?;
            let latest = this_year + 50;
            let year = latest - (latest - parse_digits(year, 2)?) % 100;
            (year, month, parse_digits(day, 2)?, time)
        }
        [name, month, day, time, year] if short_day(name) => {
            (parse_digits(year, 4)?, month, parse_digits(day, 2)?, time)
        }
        [name, month, "", day, time, year] if short_day(name) => {
            (parse_digits(year, 4)?, month, parse_digits(day, 1)?, time)
        }
        _ => return None,
    };
    let [hour, minute, second] = time.split(':').collect::<Vec<_>>()[..] else {
        return None;
    };
    let (hour, minute, second) = (
        parse_digits(hour, 2)?,
        parse_digits(minute, 2)?,
        parse_digits(second, 2)?,
    );
    let month = MONTH_NAMES.iter().position(|name| *name == month)?;
    let february = if is_leap_year(year) { 29 } else { 28 };
    let month_days = [31, february, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    if year < 1900 || day == 0 || day > month_days[month] || hour > 23 || minute > 59 || second > 60
    {
        return None;
    }
    let days = days_before_year(year) + month_days[..month].iter().sum::<u64>() + day - 1;
    let seconds = hour * 3600 + minute * 60 + second;
    Some(
        days.checked_sub(epoch_day)
            .map_or(0, |days| days * 86_400 + seconds),
    )
}

/// The delay hint of a non-`2xx` response (`spec/v0.3.md` §6.2.4), uncapped and in whole
/// milliseconds: a valid `retry-after-ms` wins over `Retry-After` (delta-seconds or HTTP-date; a
/// past date is a `0 ms` hint). Anything else is no hint.
pub fn parse_delay_hint(headers: &HeaderMap, now: SystemTime) -> Option<Duration> {
    let first = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
    if let Some(ms) = first("retry-after-ms").and_then(parse_unsigned) {
        return Some(Duration::from_millis(ms));
    }
    let value = first("retry-after")?;
    if let Some(secs) = parse_unsigned(value) {
        return Some(Duration::from_secs(secs));
    }
    let since_epoch = now.duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO);
    let target = parse_http_date(trim_ows(value), since_epoch.as_secs())?;
    let delta = Duration::from_secs(target).saturating_sub(since_epoch);
    Some(Duration::from_millis(
        u64::try_from(delta.as_millis()).unwrap_or(u64::MAX),
    ))
}

/// A delay hint rounded up to whole seconds, as `rate_limited.retry_after_seconds` carries it.
pub(crate) fn ceil_seconds(hint: Duration) -> u64 {
    u64::try_from(hint.as_millis().div_ceil(1000)).unwrap_or(u64::MAX)
}

/// Extracts only the safe diagnostic header allowlist (`spec/v0.3.md` §6.3).
pub fn capture_safe_headers(headers: &HeaderMap) -> BTreeMap<String, String> {
    let mut safe = BTreeMap::new();
    for name in headers.keys() {
        let lower = name.as_str().to_ascii_lowercase();
        let allowed = matches!(
            lower.as_str(),
            "retry-after"
                | "retry-after-ms"
                | "request-id"
                | "anthropic-request-id"
                | "x-request-id"
                | "x-typesafe-request-id"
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

/// Whether a response names a content coding other than `identity`. The body of such a response is never read:
/// `identity` was requested, and a small compressed body can hold any amount of data (spec §6.1).
fn is_content_encoded(headers: &HeaderMap) -> bool {
    headers.get_all(CONTENT_ENCODING).iter().any(|value| {
        value
            .as_bytes()
            .split(|b| *b == b',')
            .map(<[u8]>::trim_ascii)
            .any(|coding| !coding.is_empty() && !coding.eq_ignore_ascii_case(b"identity"))
    })
}

/// Reads the usage in the JSON of a `2xx` answer, as an event and a limiter get it.
pub(crate) type ReadUsage = fn(&Value) -> Option<TokenUsage>;

/// The call an egress request belongs to: what the retry policy and the limiter are told.
#[derive(Debug, Clone)]
pub(crate) struct CallSpec {
    operation: Operation,
    model: Option<String>,
    started: Instant,
    /// Reads the usage of a unary answer that failed (spec §6.5).
    read_usage: ReadUsage,
    /// The secrets the call sends beside the provider's own.
    secrets: Secrets,
}

impl CallSpec {
    /// The call with the tokens `request` holds for its MCP servers.
    pub(crate) fn with_mcp_tokens(mut self, request: &LlmRequest) -> Self {
        self.secrets = Secrets::of(request.provider_tools.iter().flat_map(|tool| {
            let servers = match tool {
                ProviderTool::Mcp(mcp) => mcp.servers.as_slice(),
                ProviderTool::WebSearch(_)
                | ProviderTool::WebFetch(_)
                | ProviderTool::CodeExecution(_)
                | ProviderTool::FileSearch(_)
                | ProviderTool::ToolSearch(_) => &[],
            };
            servers.iter().filter_map(|s| s.authorization.as_ref())
        }));
        self
    }

    pub(crate) fn dispatch(model: &str, read_usage: ReadUsage) -> Self {
        Self::unary(Operation::Dispatch, model, read_usage)
    }

    pub(crate) fn dispatch_stream(model: &str) -> Self {
        Self::new(Operation::DispatchStream, Some(model))
    }

    /// One `list_models` call; every page request of it shares the call's clock.
    pub(crate) fn list_models() -> Self {
        Self::new(Operation::ListModels, None)
    }

    pub(crate) fn embed(model: &str, read_usage: ReadUsage) -> Self {
        Self::unary(Operation::Embed, model, read_usage)
    }

    pub(crate) fn transcribe(model: &str, read_usage: ReadUsage) -> Self {
        Self::unary(Operation::Transcribe, model, read_usage)
    }

    pub(crate) fn generate_image(model: &str, read_usage: ReadUsage) -> Self {
        Self::unary(Operation::GenerateImage, model, read_usage)
    }

    pub(crate) fn generate_speech(model: &str, read_usage: ReadUsage) -> Self {
        Self::unary(Operation::GenerateSpeech, model, read_usage)
    }

    pub(crate) fn generate_speech_stream(model: &str) -> Self {
        Self::new(Operation::GenerateSpeechStream, Some(model))
    }

    pub(crate) fn decide(model: &str, read_usage: ReadUsage) -> Self {
        Self::unary(Operation::Decide, model, read_usage)
    }

    /// The most bytes a `2xx` body of this call may have (spec §6.1).
    fn body_limit(&self) -> usize {
        match self.operation {
            Operation::Dispatch
            | Operation::DispatchStream
            | Operation::ListModels
            | Operation::Transcribe
            | Operation::Decide => MAX_RESPONSE_BODY_BYTES,
            Operation::Embed
            | Operation::GenerateImage
            | Operation::GenerateSpeech
            | Operation::GenerateSpeechStream => MAX_DATA_RESPONSE_BODY_BYTES,
        }
    }

    fn unary(operation: Operation, model: &str, read_usage: ReadUsage) -> Self {
        Self {
            read_usage,
            ..Self::new(operation, Some(model))
        }
    }

    fn new(operation: Operation, model: Option<&str>) -> Self {
        Self {
            operation,
            model: model.map(ToOwned::to_owned),
            started: Instant::now(),
            read_usage: |_| None,
            secrets: Secrets::default(),
        }
    }
}

/// A non-`2xx` response as an adapter's classifier sees it: the adapter owns the vendor's error
/// format and the `429` reason; the egress has already read the delay hint.
pub(crate) struct ErrorResponse<'a> {
    pub status: u16,
    pub body: &'a [u8],
    pub retry_after: Option<Duration>,
    pub kind: ProviderKind,
    /// Whether it is an error object after a `2xx` head, read as an answer with the status it gives.
    pub after_head: bool,
}

/// `rate_limited` with the delay hint of the answer and the provider's error text, which is the text a
/// `status` error of it has.
pub(crate) fn rate_limited(
    resp: &ErrorResponse<'_>,
    reason: RateLimitReason,
    message: String,
) -> LlmProviderError {
    LlmProviderError::RateLimited {
        reason,
        retry_after_seconds: resp.retry_after.map(ceil_seconds),
        message: Some(message).filter(|message| !message.is_empty()),
    }
}

/// Generic non-2xx HTTP status classification after provider-specific checks.
pub(crate) fn classify_generic_status(
    resp: &ErrorResponse<'_>,
    message: String,
) -> LlmProviderError {
    let status = resp.status;
    match status {
        402 => rate_limited(resp, RateLimitReason::Quota, message),
        429 => rate_limited(resp, rate_limit_reason(resp.kind, resp.body), message),
        408 | 500..=599 => LlmProviderError::Transient {
            status: Some(status),
            detail: message,
        },
        _ => LlmProviderError::Status {
            status: Some(status),
            message,
        },
    }
}

/// An HTTP attempt not yet reported to the observer. If the call's future is dropped first (Rust's
/// native task cancellation), dropping the guard reports the attempt without a status
/// (`spec/v0.3.md` §6.5).
struct InFlightAttempt {
    sent_at: Instant,
    queued: Option<Duration>,
    armed: bool,
}

impl InFlightAttempt {
    fn new(queued: Option<Duration>) -> Self {
        Self {
            sent_at: Instant::now(),
            queued,
            armed: true,
        }
    }

    /// Reports the attempt, ended after `duration`.
    fn report(
        mut self,
        status: Option<u16>,
        headers: Option<&HeaderMap>,
        duration: Duration,
        retry: Option<RetryWait>,
    ) {
        self.armed = false;
        observer::attempt_end(status, headers, duration, retry, self.queued);
    }
}

impl Drop for InFlightAttempt {
    fn drop(&mut self) {
        if self.armed {
            observer::attempt_end(None, None, self.sent_at.elapsed(), None, self.queued);
        }
    }
}

/// An admitted attempt's permit (spec §6.2.5). It is released exactly once: explicitly with the
/// attempt's outcome, or, when dropped first, with `cancelled`. A panicking `release` is contained.
/// The usage the attempt's answer states goes to the permit and to the observed call alike.
pub(crate) struct PermitGuard {
    permit: Option<Box<dyn Permit>>,
    call: Option<Arc<CallState>>,
    usage: Option<TokenUsage>,
    http_status: Option<u16>,
    safe_headers: BTreeMap<String, String>,
}

impl PermitGuard {
    fn new(permit: Option<Box<dyn Permit>>) -> Self {
        Self {
            permit,
            call: observer::current(),
            usage: None,
            http_status: None,
            safe_headers: BTreeMap::new(),
        }
    }

    /// The attempt's response head arrived.
    fn head(&mut self, status: u16, headers: &HeaderMap) {
        if self.permit.is_some() {
            self.http_status = Some(status);
            self.safe_headers = capture_safe_headers(headers);
        }
    }

    /// Notes the usage the answer has stated so far; `None` when it has stated none.
    fn stated(&mut self, usage: Option<TokenUsage>) {
        if let Some(usage) = usage {
            if let Some(call) = &self.call {
                call.stated(usage.clone());
            }
            self.usage = Some(usage);
        }
    }

    fn release(&mut self, error: Option<LlmProviderError>, retry_after: Option<Duration>) {
        if let Some(permit) = self.permit.take() {
            let outcome = AttemptOutcome {
                http_status: self.http_status,
                error,
                retry_after,
                safe_headers: std::mem::take(&mut self.safe_headers),
                usage: self.usage.take(),
            };
            let _ = catch_unwind(AssertUnwindSafe(|| permit.release(outcome)));
        }
    }
}

impl Drop for PermitGuard {
    fn drop(&mut self) {
        self.release(Some(LlmProviderError::Cancelled), None);
    }
}

/// Polls a future inside `catch_unwind`: a panicking `Limiter::acquire` ends the call as `internal`.
struct CatchUnwind<F>(F);

impl<F: Future + Unpin> Future for CatchUnwind<F> {
    type Output = Option<F::Output>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match catch_unwind(AssertUnwindSafe(|| Pin::new(&mut self.0).poll(cx))) {
            Ok(Poll::Ready(value)) => Poll::Ready(Some(value)),
            Ok(Poll::Pending) => Poll::Pending,
            Err(_) => Poll::Ready(None),
        }
    }
}

/// How one kind of request bounds its attempts: unary calls by one deadline over the whole call,
/// waits included; streams by `awaiting_response` per attempt.
#[derive(Debug, Clone, Copy)]
struct Bounds {
    deadline: Option<tokio::time::Instant>,
    phase: UpstreamTimeoutPhase,
}

impl Bounds {
    fn timeout(self) -> LlmProviderError {
        LlmProviderError::UpstreamTimeout { phase: self.phase }
    }
}

/// Whether the vendor says that the request must not be sent again (spec §6.2.1).
fn is_retry_refused(headers: Option<&HeaderMap>) -> bool {
    headers
        .and_then(|headers| headers.get("x-should-retry"))
        .is_some_and(|value| value == "false")
}

/// An attempt that failed before any `2xx` response head arrived.
struct Failure {
    error: LlmProviderError,
    status: Option<u16>,
    headers: Option<HeaderMap>,
    retry_after: Option<Duration>,
    duration: Duration,
}

/// A streaming response whose `2xx` head arrived, with the permit its stream releases.
pub(crate) struct StreamHead {
    response: Response,
    permit: PermitGuard,
    secrets: Secrets,
}

impl StreamHead {
    /// The `Content-Type` of the answer; `None` when there is none or it is not text.
    pub(crate) fn content_type(&self) -> Option<String> {
        self.response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(ToOwned::to_owned)
    }
}

/// The `http` error of a transport failure, without the request URL. `reqwest`'s own message is only
/// "error sending request"; what went wrong (an unknown host, a refused connection, an untrusted
/// certificate) is in its sources, so each of them is added.
/// A certificate error may name the host, which tells the caller which server failed; the spec bars the URL.
fn transport_error(error: reqwest::Error) -> LlmProviderError {
    let error = error.without_url();
    let mut detail = error.to_string();
    let mut source = std::error::Error::source(&error);
    while let Some(cause) = source {
        let text = cause.to_string();
        if !detail.contains(&text) {
            detail.push_str(": ");
            detail.push_str(&text);
        }
        source = cause.source();
    }
    LlmProviderError::http(detail)
}

/// Reads a `2xx` body whole, up to `limit` bytes, within `timeout`.
async fn read_body(
    mut resp: Response,
    cancel: &CancellationToken,
    limit: usize,
    timeout: Duration,
    phase: UpstreamTimeoutPhase,
) -> Result<Vec<u8>, LlmProviderError> {
    cancel_or(cancel, async {
        let read = async {
            let mut buf: Vec<u8> = Vec::new();
            while let Some(chunk) = resp.chunk().await? {
                if buf.len() + chunk.len() > limit {
                    return Ok(None);
                }
                buf.extend_from_slice(&chunk);
            }
            Ok::<_, reqwest::Error>(Some(buf))
        };
        match tokio::time::timeout(timeout, read).await {
            Ok(Ok(Some(buf))) => Ok(buf),
            Ok(Ok(None)) => Err(LlmProviderError::parse(format!(
                "response body exceeds {limit} bytes"
            ))),
            Ok(Err(e)) if e.is_timeout() => Err(LlmProviderError::UpstreamTimeout { phase }),
            Ok(Err(e)) => Err(transport_error(e)),
            Err(_) => Err(LlmProviderError::UpstreamTimeout { phase }),
        }
    })
    .await
}

/// Reads a non-`2xx` body, up to `MAX_ERROR_BODY_BYTES`. The status has already decided the error, so a body that
/// breaks off or is not there within `timeout` is what arrived of it; only a cancellation fails (spec §6.1). Bytes
/// that are not UTF-8 are replaced, so that the rest stays readable (spec §7, "Encoding of vendor JSON"). A body with
/// a content coding is not read, as if there were none.
async fn read_error_body(
    mut resp: Response,
    cancel: &CancellationToken,
    timeout: Duration,
) -> Result<Vec<u8>, LlmProviderError> {
    if is_content_encoded(resp.headers()) {
        return Ok(Vec::new());
    }
    cancel_or(cancel, async {
        let mut buf: Vec<u8> = Vec::new();
        let read = async {
            while let Ok(Some(chunk)) = resp.chunk().await {
                let take = chunk.len().min(MAX_ERROR_BODY_BYTES - buf.len());
                buf.extend_from_slice(&chunk[..take]);
                if buf.len() >= MAX_ERROR_BODY_BYTES {
                    break;
                }
            }
        };
        // A timeout keeps what was read before it.
        let _ = tokio::time::timeout(timeout, read).await;
        Ok(match String::from_utf8_lossy(&buf) {
            Cow::Owned(text) => text.into_bytes(),
            Cow::Borrowed(_) => buf,
        })
    })
    .await
}

/// Reads the whole body of a stream's head, up to `limit` bytes, with `idle` bounding each wait for
/// the next bytes, as `stream_idle` bounds the time between bytes of a stream (spec §6.1).
async fn read_stream_body(
    mut resp: Response,
    cancel: &CancellationToken,
    limit: usize,
    idle: Duration,
) -> Result<Vec<u8>, LlmProviderError> {
    cancel_or(cancel, async {
        let mut buf: Vec<u8> = Vec::new();
        loop {
            match tokio::time::timeout(idle, resp.chunk()).await {
                Err(_) => {
                    return Err(LlmProviderError::UpstreamTimeout {
                        phase: UpstreamTimeoutPhase::StreamIdle,
                    });
                }
                Ok(Err(e)) => return Err(transport_error(e)),
                Ok(Ok(None)) => return Ok(buf),
                Ok(Ok(Some(chunk))) => {
                    if buf.len() + chunk.len() > limit {
                        return Err(LlmProviderError::parse(format!(
                            "response body exceeds {limit} bytes"
                        )));
                    }
                    buf.extend_from_slice(&chunk);
                }
            }
        }
    })
    .await
}

/// The consumer's side of a stream. It owns the attempt's permit, so the release follows what
/// the consumer saw: the end it read, the error it read, or, when it closes or drops the stream first,
/// `cancelled`, however far the reading task had got, each with the usage stated in what it read.
struct CancelBiasedStream<C> {
    rx: mpsc::Receiver<Stated<Result<C, LlmProviderError>>>,
    cancel: CancellationToken,
    cancelled_fut: Pin<Box<WaitForCancellationFutureOwned>>,
    done: bool,
    permit: PermitGuard,
    /// Set by the reading task when the response ended cleanly, before it closes the channel:
    /// the stream's usage, if it has one.
    ended: Ended,
}

/// An item of a stream, with the usage the answer had stated by then (spec §6.5).
pub(crate) struct Stated<T> {
    pub(crate) item: T,
    pub(crate) usage: Option<TokenUsage>,
}

/// The slot in which the reading task leaves a clean end and the stream's usage.
type Ended = Arc<Mutex<Option<Option<TokenUsage>>>>;

/// What the observer reads of a chunk, whatever the stream carries.
pub(crate) trait StreamItem: Send + 'static {
    /// Whether the chunk is output, for the time to the first one.
    fn is_output(&self) -> bool;
}

impl<C> CancelBiasedStream<C> {
    fn new(
        rx: mpsc::Receiver<Stated<Result<C, LlmProviderError>>>,
        cancel: CancellationToken,
        permit: PermitGuard,
        ended: Ended,
    ) -> Self {
        let cancelled_fut = Box::pin(cancel.clone().cancelled_owned());
        Self {
            rx,
            cancel,
            cancelled_fut,
            done: false,
            permit,
            ended,
        }
    }

    /// The consumer read the stream's last item, an error.
    fn fail(&mut self, error: LlmProviderError) -> Poll<Option<Result<C, LlmProviderError>>> {
        self.done = true;
        self.permit.release(Some(error.clone()), None);
        Poll::Ready(Some(Err(error)))
    }
}

impl<C> Stream for CancelBiasedStream<C> {
    type Item = Result<C, LlmProviderError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.done {
            return Poll::Ready(None);
        }
        if self.cancel.is_cancelled() || self.cancelled_fut.as_mut().poll(cx).is_ready() {
            return self.fail(LlmProviderError::Cancelled);
        }
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(Stated { item, usage })) => {
                self.permit.stated(usage);
                match item {
                    Ok(chunk) => Poll::Ready(Some(Ok(chunk))),
                    Err(error) => self.fail(error),
                }
            }
            Poll::Ready(None) => {
                let ended = self.ended.lock().ok().and_then(|mut slot| slot.take());
                // Without an end the reading task is gone, with the runtime it ran on.
                let Some(usage) = ended else {
                    return self.fail(LlmProviderError::http(
                        "the runtime that read the stream has shut down",
                    ));
                };
                self.done = true;
                self.permit.stated(usage);
                self.permit.release(None, None);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Ends a cancelled stream; its usage is that of what the consumer has read.
fn cancelled<C>(tx: &mpsc::Sender<Stated<Result<C, LlmProviderError>>>) {
    let _ = tx.try_send(Stated {
        item: Err(LlmProviderError::Cancelled),
        usage: None,
    });
}

async fn send_chunk<C>(
    tx: &mpsc::Sender<Stated<Result<C, LlmProviderError>>>,
    cancel: &CancellationToken,
    item: Result<C, LlmProviderError>,
    usage: Option<TokenUsage>,
) -> bool {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => {
            cancelled(tx);
            false
        }
        res = tx.send(Stated { item, usage }) => res.is_ok(),
    }
}

/// `d` from now, or a far future when the clock cannot hold it (`Duration::MAX`), as tokio's own
/// timers do.
fn instant_after(d: Duration) -> tokio::time::Instant {
    const FAR_FUTURE: Duration = Duration::from_secs(86_400 * 365 * 30);
    let now = tokio::time::Instant::now();
    now.checked_add(d).unwrap_or_else(|| now + FAR_FUTURE)
}

#[derive(Clone)]
pub struct HttpEgress {
    client: Client,
    options: ClientOptions,
    provider: String,
    kind: ProviderKind,
    secrets: Secrets,
}

impl HttpEgress {
    /// An egress for a provider's profile. A plain `http://` base URL (loopback only, §2.3)
    /// is sent direct: environment proxy variables are ignored for it (spec §6.1).
    pub(crate) fn new(
        mut options: ClientOptions,
        profile: &ProviderProfile,
        credential: Option<&ProviderCredential>,
    ) -> Result<Self, LlmProviderError> {
        options.validate()?;
        if options.observer.is_some() {
            return Err(LlmProviderError::configuration(
                "an observer is attached by create_provider or a direct vendor factory, not by a concrete adapter",
            ));
        }
        // Read once, here: the options the provider keeps hold neither (spec §6.6).
        let trust_anchors_pem = options.trust_anchors_pem.take();
        let client_identity = options.client_identity.take();
        // Every request asks for a body as it is (spec §6.1). No cookie store: none is kept or sent.
        let identity =
            HeaderMap::from_iter([(ACCEPT_ENCODING, HeaderValue::from_static("identity"))]);
        let mut builder = Client::builder()
            .default_headers(identity)
            .connect_timeout(options.connect_timeout)
            .redirect(reqwest::redirect::Policy::none())
            // One send per attempt (spec §6.1), also when the application turns on reqwest's HTTP/2.
            .retry(reqwest::retry::never());
        if profile
            .base_url()
            .and_then(|url| url.get(..7))
            .is_some_and(|scheme| scheme.eq_ignore_ascii_case("http://"))
        {
            // No certificate is needed, so none of the machine's is read: it may have none.
            builder = builder.no_proxy().tls_certs_only([]);
            if trust_anchors_pem.is_some() || client_identity.is_some() {
                return Err(LlmProviderError::configuration(
                    "ClientOptions.trust_anchors_pem and client_identity have no effect on an http:// base URL",
                ));
            }
        }
        builder = tls::configure(
            builder,
            trust_anchors_pem.as_deref(),
            client_identity.as_ref(),
        )?;
        let client = builder.build().map_err(|e| {
            // reqwest's own text is "builder error"; the cause says what is wrong.
            let mut cause: &dyn std::error::Error = &e;
            while let Some(next) = cause.source() {
                cause = next;
            }
            LlmProviderError::configuration(format!("build HTTP client failed: {cause}"))
        })?;
        Ok(Self {
            client,
            options,
            provider: profile.id().to_owned(),
            kind: profile.kind(),
            secrets: Secrets::of(credential),
        })
    }

    pub fn options(&self) -> &ClientOptions {
        &self.options
    }

    /// Runs a unary request through the attempt loop (spec §6.2.1) within one `unary_deadline`,
    /// then reads and parses the `2xx` body. `classify` turns a non-`2xx` response into the call's
    /// error; `parse` turns the `2xx` body into the result, whose `usage` is reported to the limiter and
    /// the observer. When it fails, `call` reads the usage that is in the body.
    pub(crate) async fn unary<T, B, C, P, U>(
        &self,
        cancel: &CancellationToken,
        call: &CallSpec,
        build_req: B,
        classify: C,
        parse: P,
        usage: U,
    ) -> Result<T, LlmProviderError>
    where
        B: FnMut(&Client) -> Result<reqwest::RequestBuilder, LlmProviderError>,
        C: Fn(&ErrorResponse<'_>) -> LlmProviderError + Sync,
        P: FnOnce(&[u8]) -> Result<T, LlmProviderError>,
        U: FnOnce(&T) -> Option<TokenUsage>,
    {
        self.unary_typed(
            cancel,
            call,
            build_req,
            classify,
            |_, body| parse(body),
            usage,
        )
        .await
    }

    /// As [`Self::unary`], for an answer whose `Content-Type` says what its body is: `parse` gets the header,
    /// `None` when there is none or it is not text.
    pub(crate) async fn unary_typed<T, B, C, P, U>(
        &self,
        cancel: &CancellationToken,
        call: &CallSpec,
        mut build_req: B,
        classify: C,
        parse: P,
        usage: U,
    ) -> Result<T, LlmProviderError>
    where
        B: FnMut(&Client) -> Result<reqwest::RequestBuilder, LlmProviderError>,
        C: Fn(&ErrorResponse<'_>) -> LlmProviderError + Sync,
        P: FnOnce(Option<&str>, &[u8]) -> Result<T, LlmProviderError>,
        U: FnOnce(&T) -> Option<TokenUsage>,
    {
        let bounds = Bounds {
            deadline: Some(instant_after(self.options.unary_deadline)),
            phase: UpstreamTimeoutPhase::RequestDeadline,
        };
        let (resp, mut permit) = self
            .attempts(cancel, call, bounds, || build_req(&self.client), &classify)
            .await?;
        let mut answer = None;
        let result = async {
            if cancel.is_cancelled() {
                return Err(LlmProviderError::Cancelled);
            }
            let remaining = self.remaining(bounds)?;
            let content_type = resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .map(ToOwned::to_owned);
            let body = read_body(resp, cancel, call.body_limit(), remaining, bounds.phase).await?;
            parse(content_type.as_deref(), answer.insert(body))
        }
        .await
        .map_err(|e| self.clean(call, e));
        match &result {
            Ok(value) => {
                permit.stated(usage(value));
                permit.release(None, None);
            }
            Err(e) => {
                let json = answer.and_then(|body| serde_json::from_slice::<Value>(&body).ok());
                permit.stated(json.as_ref().and_then(call.read_usage));
                permit.release(Some(e.clone()), None);
            }
        }
        result
    }

    /// Runs a streaming request through the attempt loop (spec §6.2.1), each attempt bounded by
    /// `awaiting_response`, until a `2xx` head arrives.
    pub(crate) async fn stream<B, C>(
        &self,
        cancel: &CancellationToken,
        call: &CallSpec,
        mut build_req: B,
        classify: C,
    ) -> Result<StreamHead, LlmProviderError>
    where
        B: FnMut(&Client) -> Result<reqwest::RequestBuilder, LlmProviderError>,
        C: Fn(&ErrorResponse<'_>) -> LlmProviderError + Sync,
    {
        let bounds = Bounds {
            deadline: None,
            phase: UpstreamTimeoutPhase::AwaitingResponse,
        };
        let (response, permit) = self
            .attempts(cancel, call, bounds, || build_req(&self.client), &classify)
            .await?;
        Ok(StreamHead {
            response,
            permit,
            secrets: self.secrets.with(&call.secrets),
        })
    }

    /// `error` without the secrets the call sent (spec §2.6).
    fn clean(&self, call: &CallSpec, error: LlmProviderError) -> LlmProviderError {
        self.secrets.with(&call.secrets).clean(error)
    }

    /// The time left before a unary call's deadline, or the per-attempt `awaiting_response`.
    fn remaining(&self, bounds: Bounds) -> Result<Duration, LlmProviderError> {
        match bounds.deadline {
            Some(deadline) => {
                let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                if rem.is_zero() {
                    Err(bounds.timeout())
                } else {
                    Ok(rem)
                }
            }
            None => Ok(self.options.awaiting_response),
        }
    }

    fn traced(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        trace_context::add_headers(self.options.trace_context.as_deref(), request)
    }

    /// The attempt loop (spec §6.2.1): admit, send, classify, release, decide. Returns the first
    /// response with a `2xx` head and its still-held permit, or the call's error. A `2xx` answer with a content
    /// coding ends the call as `parse`.
    async fn attempts<B>(
        &self,
        cancel: &CancellationToken,
        call: &CallSpec,
        bounds: Bounds,
        mut build_req: B,
        classify: &(dyn Fn(&ErrorResponse<'_>) -> LlmProviderError + Sync),
    ) -> Result<(Response, PermitGuard), LlmProviderError>
    where
        B: FnMut() -> Result<reqwest::RequestBuilder, LlmProviderError>,
    {
        let mut attempt = 0u32;
        loop {
            attempt = attempt.saturating_add(1);
            if cancel.is_cancelled() {
                return Err(LlmProviderError::Cancelled);
            }
            let (mut permit, queued) = self.admit(cancel, call, bounds).await?;
            // Built only once admitted, so no request holding the key waits in the limiter.
            let ready = self
                .remaining(bounds)
                .and_then(|t| Ok((t, self.traced(build_req()?))));
            let (step_timeout, req) = match ready {
                Ok(ready) => ready,
                Err(e) => {
                    permit.release(Some(e.clone()), None);
                    return Err(e);
                }
            };
            let in_flight = InFlightAttempt::new(queued);
            let sent = cancel_or(cancel, async {
                match tokio::time::timeout(step_timeout, req.send()).await {
                    Ok(Ok(r)) => Ok(r),
                    Ok(Err(e)) if e.is_timeout() => Err(bounds.timeout()),
                    Ok(Err(e)) => Err(transport_error(e)),
                    Err(_) => Err(bounds.timeout()),
                }
            })
            .await;
            let mut failure = match sent {
                Err(error) => Failure {
                    error,
                    status: None,
                    headers: None,
                    retry_after: None,
                    duration: in_flight.sent_at.elapsed(),
                },
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    let duration = in_flight.sent_at.elapsed();
                    permit.head(status, resp.headers());
                    if (200..300).contains(&status) {
                        in_flight.report(Some(status), Some(resp.headers()), duration, None);
                        self.on_success(call);
                        if is_content_encoded(resp.headers()) {
                            let error = LlmProviderError::parse(
                                "response is content-encoded although identity was requested",
                            );
                            permit.release(Some(error.clone()), None);
                            return Err(error);
                        }
                        return Ok((resp, permit));
                    }
                    let headers = resp.headers().clone();
                    let header_hint = parse_delay_hint(&headers, SystemTime::now());
                    // What the wait for the head left of the attempt's bound.
                    let body_timeout = match bounds.deadline {
                        Some(deadline) => {
                            deadline.saturating_duration_since(tokio::time::Instant::now())
                        }
                        None => step_timeout.saturating_sub(in_flight.sent_at.elapsed()),
                    };
                    let (error, retry_after) = match read_error_body(resp, cancel, body_timeout)
                        .await
                    {
                        Ok(body) => {
                            // A header hint wins; a 429's body may give one (spec §6.2.4).
                            let retry_after = header_hint.or_else(|| {
                                (status == 429)
                                    .then(|| body_delay_hint(self.kind, &body, SystemTime::now()))
                                    .flatten()
                            });
                            let error = classify(&ErrorResponse {
                                status,
                                body: &body,
                                retry_after,
                                kind: self.kind,
                                after_head: false,
                            });
                            (error, retry_after)
                        }
                        Err(e) => (e, header_hint),
                    };
                    Failure {
                        error,
                        status: Some(status),
                        headers: Some(headers),
                        retry_after,
                        duration,
                    }
                }
            };
            failure.error = self.clean(call, failure.error);
            permit.release(Some(failure.error.clone()), failure.retry_after);

            // Retryable in kind: a non-2xx, non-3xx status, a transport error or a timeout, all
            // before any 2xx head. Never a cancellation, a refused redirect, or an answer whose
            // vendor says not to retry.
            let redirect = failure.status.is_some_and(|s| (300..400).contains(&s));
            let cancelled = failure.error == LlmProviderError::Cancelled;
            let decision = if redirect || cancelled || is_retry_refused(failure.headers.as_ref()) {
                RetryDecision::Stop
            } else {
                self.decide(call, attempt, &failure)
            };
            let (delay, source) = match decision {
                RetryDecision::Stop => {
                    in_flight.report(
                        failure.status,
                        failure.headers.as_ref(),
                        failure.duration,
                        None,
                    );
                    return Err(failure.error);
                }
                RetryDecision::Retry { delay, source } => (delay, source),
            };
            if delay.subsec_nanos() % 1_000_000 != 0 {
                in_flight.report(
                    failure.status,
                    failure.headers.as_ref(),
                    failure.duration,
                    None,
                );
                return Err(LlmProviderError::internal(
                    "retry policy returned a delay that is not a whole number of milliseconds",
                ));
            }
            in_flight.report(
                failure.status,
                failure.headers.as_ref(),
                failure.duration,
                Some(RetryWait {
                    delay_ms: u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
                    source,
                }),
            );
            drop(failure);
            self.wait(cancel, bounds, delay).await?;
        }
    }

    /// Asks the limiter, when one is set, to admit the attempt; returns its permit and the time
    /// spent waiting. A unary call's deadline bounds the wait.
    async fn admit(
        &self,
        cancel: &CancellationToken,
        call: &CallSpec,
        bounds: Bounds,
    ) -> Result<(PermitGuard, Option<Duration>), LlmProviderError> {
        let Some(limiter) = &self.options.limiter else {
            return Ok((PermitGuard::new(None), None));
        };
        let info = self.call_info(call);
        let started = Instant::now();
        let panicked = || LlmProviderError::internal("limiter acquire panicked");
        let acquire = catch_unwind(AssertUnwindSafe(|| limiter.acquire(&info, cancel)))
            .map_err(|_| panicked())?;
        let acquire = async {
            match observer::outside_call(CatchUnwind(acquire)).await {
                Some(result) => result,
                None => Err(panicked()),
            }
        };
        let permit = cancel_or(cancel, async {
            match bounds.deadline {
                Some(deadline) => tokio::time::timeout_at(deadline, acquire)
                    .await
                    .unwrap_or_else(|_| Err(bounds.timeout())),
                None => acquire.await,
            }
        })
        .await?;
        Ok((PermitGuard::new(Some(permit)), Some(started.elapsed())))
    }

    fn call_info(&self, call: &CallSpec) -> CallInfo {
        CallInfo {
            operation: call.operation,
            provider: self.provider.clone(),
            provider_kind: self.kind,
            model: call.model.clone(),
        }
    }

    /// Tells the retry policy an attempt got a `2xx` head; a panic inside it is contained and
    /// ignored (spec §6.2.2).
    fn on_success(&self, call: &CallSpec) {
        let info = self.call_info(call);
        let _ = catch_unwind(AssertUnwindSafe(|| {
            self.options.retry_policy.on_success(&info);
        }));
    }

    /// Calls the retry policy; a panic inside it counts as `Stop` (spec §6.2.2).
    fn decide(&self, call: &CallSpec, attempt: u32, failure: &Failure) -> RetryDecision {
        let context = RetryContext {
            operation: call.operation,
            provider: self.provider.clone(),
            provider_kind: self.kind,
            model: call.model.clone(),
            attempt,
            elapsed: call.started.elapsed(),
            error: failure.error.clone(),
            retry_after: failure.retry_after,
        };
        catch_unwind(AssertUnwindSafe(|| {
            self.options.retry_policy.decide(&context)
        }))
        .unwrap_or(RetryDecision::Stop)
    }

    /// Sleeps a retry's delay, cancellably. A wait that would outlast a unary call's deadline
    /// ends at the deadline as `upstream_timeout`.
    async fn wait(
        &self,
        cancel: &CancellationToken,
        bounds: Bounds,
        delay: Duration,
    ) -> Result<(), LlmProviderError> {
        if delay.is_zero() {
            return Ok(());
        }
        if bounds.deadline.is_some() {
            if cancel.is_cancelled() {
                return Err(LlmProviderError::Cancelled);
            }
            let rem = self.remaining(bounds)?;
            if delay >= rem {
                return cancel_or(cancel, async {
                    tokio::time::sleep(rem).await;
                    Err(bounds.timeout())
                })
                .await;
            }
        }
        cancel_or(cancel, async {
            tokio::time::sleep(delay).await;
            Ok(())
        })
        .await
    }

    /// Reads the whole body of a stream's `2xx` head that the call refuses, within the call's body
    /// limit and `stream_idle`, and ends the call with the error `refuse` makes of it.
    pub(crate) async fn refuse_stream<R>(
        &self,
        cancel: &CancellationToken,
        call: &CallSpec,
        head: StreamHead,
        refuse: R,
    ) -> LlmProviderError
    where
        R: FnOnce(&[u8]) -> LlmProviderError,
    {
        let StreamHead {
            response,
            mut permit,
            secrets,
        } = head;
        let error = match read_stream_body(
            response,
            cancel,
            call.body_limit(),
            self.options.stream_idle,
        )
        .await
        {
            Ok(body) => refuse(&body),
            Err(e) => e,
        };
        let error = secrets.clean(error);
        permit.release(Some(error.clone()), None);
        error
    }

    /// Drives an HTTP SSE response stream with raw-byte `stream_idle` liveness, biased cancel,
    /// and prompt teardown when the consumer drops the stream. The permit is released when the
    /// stream ends, fails, or is dropped.
    pub(crate) fn spawn_sse_stream<C, T>(
        &self,
        head: StreamHead,
        initial_chunks: Vec<C>,
        cancel: CancellationToken,
        translator: T,
    ) -> Pin<Box<dyn Stream<Item = Result<C, LlmProviderError>> + Send>>
    where
        C: StreamItem,
        T: Translator<C>,
    {
        self.spawn_stream(head, initial_chunks, cancel, SseDecoder::new(translator))
    }

    /// Drives a response stream whose body `decoder` reads, as [`Self::spawn_sse_stream`] does.
    pub(crate) fn spawn_stream<C, D>(
        &self,
        head: StreamHead,
        initial_chunks: Vec<C>,
        cancel: CancellationToken,
        decoder: D,
    ) -> Pin<Box<dyn Stream<Item = Result<C, LlmProviderError>> + Send>>
    where
        C: StreamItem,
        D: Decoder<C>,
    {
        let byte_stream = head.response.bytes_stream().map(|item| {
            item.map_err(|e| {
                if e.is_timeout() {
                    LlmProviderError::UpstreamTimeout {
                        phase: UpstreamTimeoutPhase::StreamIdle,
                    }
                } else {
                    transport_error(e)
                }
            })
        });
        spawn_byte_stream(
            self.options.stream_idle,
            byte_stream,
            head.permit,
            head.secrets,
            initial_chunks,
            cancel,
            decoder,
        )
    }
}

impl StreamItem for StreamingChunk {
    fn is_output(&self) -> bool {
        match self {
            Self::TextDelta { .. }
            | Self::ThinkingDelta { .. }
            | Self::ToolUseStart { .. }
            | Self::RedactedThinking { .. }
            | Self::ProviderTool { .. } => true,
            Self::TextSignature { .. }
            | Self::TextStop
            | Self::Citation { .. }
            | Self::ThinkingSignature { .. }
            | Self::ThinkingEncrypted { .. }
            | Self::ThinkingStop
            | Self::ToolUseDelta { .. }
            | Self::ToolUseSignature { .. }
            | Self::ToolUseStop
            | Self::MessageDelta { .. }
            | Self::ModelId { .. }
            | Self::UpstreamRoute { .. } => false,
        }
    }
}

impl StreamItem for SpeechChunk {
    fn is_output(&self) -> bool {
        match self {
            Self::Audio { .. } => true,
            Self::End { .. } => false,
        }
    }
}

/// Turns the bytes of a response body into chunks. Each method adds the chunks it reads to `out`
/// as it reads them, so that the chunks before an error reach the caller before the error.
pub(crate) trait Decoder<C>: Send + 'static {
    /// The chunks the next bytes of the body complete.
    fn push(&mut self, bytes: &[u8], out: &mut Vec<Stated<C>>) -> Result<(), LlmProviderError>;
    /// The last chunks, once the body ended.
    fn finish(&mut self, out: &mut Vec<Stated<C>>) -> Result<(), LlmProviderError>;
    /// The usage the body has stated so far, also in a piece that failed.
    fn usage(&self) -> Option<TokenUsage>;
}

/// Turns the events of one stream into chunks.
pub(crate) trait Translator<C>: Send + 'static {
    fn translate(&mut self, event: SseEvent) -> Result<Vec<C>, LlmProviderError>;
    /// The usage the events have stated so far, the one that failed included.
    fn usage(&self) -> Option<TokenUsage>;
}

/// Reads `text/event-stream`, each event through its translator.
pub(crate) struct SseDecoder<T> {
    parser: SseParser,
    translator: T,
}

impl<T> SseDecoder<T> {
    pub(crate) fn new(translator: T) -> Self {
        Self {
            parser: SseParser::new(),
            translator,
        }
    }

    fn translate_all<C>(
        &mut self,
        events: Vec<SseEvent>,
        out: &mut Vec<Stated<C>>,
    ) -> Result<(), LlmProviderError>
    where
        T: Translator<C>,
    {
        for event in events {
            let chunks = self.translator.translate(event)?;
            let usage = self.translator.usage();
            out.extend(chunks.into_iter().map(|item| Stated {
                item,
                usage: usage.clone(),
            }));
        }
        Ok(())
    }
}

impl<C, T: Translator<C>> Decoder<C> for SseDecoder<T> {
    fn push(&mut self, bytes: &[u8], out: &mut Vec<Stated<C>>) -> Result<(), LlmProviderError> {
        let events = self.parser.push_bytes(bytes)?;
        self.translate_all(events, out)
    }

    fn finish(&mut self, out: &mut Vec<Stated<C>>) -> Result<(), LlmProviderError> {
        let events = self.parser.finish()?;
        self.translate_all(events, out)
    }

    fn usage(&self) -> Option<TokenUsage> {
        self.translator.usage()
    }
}

/// Sends chunks in order; `false` once the consumer is gone.
async fn send_chunks<C>(
    tx: &mpsc::Sender<Stated<Result<C, LlmProviderError>>>,
    cancel: &CancellationToken,
    chunks: Vec<Stated<C>>,
) -> bool {
    for Stated { item, usage } in chunks {
        if !send_chunk(tx, cancel, Ok(item), usage).await {
            return false;
        }
    }
    true
}

pub(crate) fn spawn_byte_stream<S, B, C, D>(
    idle: Duration,
    byte_stream: S,
    permit: PermitGuard,
    secrets: Secrets,
    initial_chunks: Vec<C>,
    cancel: CancellationToken,
    decoder: D,
) -> Pin<Box<dyn Stream<Item = Result<C, LlmProviderError>> + Send>>
where
    S: Stream<Item = Result<B, LlmProviderError>> + Send + 'static,
    B: AsRef<[u8]> + Send + 'static,
    C: StreamItem,
    D: Decoder<C>,
{
    let (tx, rx) = mpsc::channel::<Stated<Result<C, LlmProviderError>>>(32);
    let stream_cancel = cancel.clone();
    let ended: Ended = Arc::new(Mutex::new(None));
    let reader_ended = Arc::clone(&ended);
    tokio::spawn(async move {
        if cancel.is_cancelled() {
            cancelled(&tx);
            return;
        }
        let initial = initial_chunks
            .into_iter()
            .map(|item| Stated { item, usage: None })
            .collect();
        if !send_chunks(&tx, &cancel, initial).await {
            return;
        }
        tokio::pin!(byte_stream);
        let mut decoder = decoder;
        let mut idle_deadline = instant_after(idle);

        loop {
            let next_item = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    cancelled(&tx);
                    return;
                }
                _ = tx.closed() => {
                    return;
                }
                item = tokio::time::timeout_at(idle_deadline, byte_stream.next()) => item,
            };

            let mut chunks = Vec::new();
            let (decoded, ended) = match next_item {
                Err(_) => (
                    Err(LlmProviderError::UpstreamTimeout {
                        phase: UpstreamTimeoutPhase::StreamIdle,
                    }),
                    false,
                ),
                Ok(None) => (decoder.finish(&mut chunks), true),
                Ok(Some(Err(err))) => (Err(err), false),
                Ok(Some(Ok(chunk_bytes))) => {
                    let slice = chunk_bytes.as_ref();
                    if slice.is_empty() {
                        continue;
                    }
                    idle_deadline = instant_after(idle);
                    (decoder.push(slice, &mut chunks), false)
                }
            };
            if !send_chunks(&tx, &cancel, chunks).await {
                return;
            }
            match decoded {
                Err(e) => {
                    let error = Err(secrets.clean(e));
                    let _ = send_chunk(&tx, &cancel, error, decoder.usage()).await;
                    return;
                }
                Ok(()) if ended => {
                    if let Ok(mut slot) = reader_ended.lock() {
                        *slot = Some(decoder.usage());
                    }
                    return;
                }
                Ok(()) => {}
            }
        }
    });
    Box::pin(CancelBiasedStream::new(rx, stream_cancel, permit, ended))
}

#[cfg(test)]
mod tests {
    use super::{
        CancelBiasedStream, HttpEgress, PermitGuard, Secrets, SseDecoder, Stated, Translator,
        spawn_byte_stream,
    };
    use crate::error::{LlmProviderError, UpstreamTimeoutPhase};
    use crate::profile::{ProviderKind, ProviderProfile, ProviderProfileParams};
    use crate::provider::ClientOptions;
    use crate::sse::SseEvent;
    use crate::tls::ClientIdentity;
    use crate::types::{StreamingChunk, TokenUsage};
    use futures_core::Stream;
    use std::pin::Pin;
    use std::sync::{Arc, Mutex};
    use std::task::{Context, Poll};
    use std::time::Duration;
    use tokio::sync::mpsc;
    use tokio_stream::StreamExt;
    use tokio_util::sync::CancellationToken;

    /// `client-ec` of `tck/tls`, public test data, as text: the published crate does not hold that folder.
    const CERTIFICATE: &str = "\
-----BEGIN CERTIFICATE-----
MIIB0DCCAXagAwIBAgIIYpUMBZ3BHRwwCgYIKoZIzj0EAwIwIzEhMB8GA1UEAwwY
bGxtLWNsaWVudCBUQ0sgYXV0aG9yaXR5MCAXDTI2MTIyMzAyMjcwM1oYDzIxMjYx
MTI5MDIyNzAzWjAjMSEwHwYDVQQDDBhsbG0tY2xpZW50IFRDSyBjbGllbnQtZWMw
WTATBgcqhkjOPQIBBggqhkjOPQMBBwNCAATU7ANf8lyrDziRyyNxXr8CO/MQxsuz
NUIPTKLVZfQ6VGpLcGto2ULHVLOS43n0KhkXlKMUAlo3k5PQou11k09Lo4GRMIGO
MAwGA1UdEwEB/wQCMAAwDgYDVR0PAQH/BAQDAgeAMBMGA1UdJQQMMAoGCCsGAQUF
BwMCMBkGA1UdEQQSMBCCDmNsaWVudC5leGFtcGxlMB0GA1UdDgQWBBT2auiSLPNA
9/5vzuw7uE65tyffOzAfBgNVHSMEGDAWgBT+4U4zSaUxe/3h+khzXeIFq6O3aDAK
BggqhkjOPQQDAgNIADBFAiBWvUuotqf1E3l95tS//Aog6aOzPcqoGrNw0LxD/MgF
lwIhAIDa72exUHJgTUaFyxuHcHwpTQVPGGZDrtxVAPxBmYQO
-----END CERTIFICATE-----
";
    const KEY: &str = "\
-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgrZi94koZEQtAdBep
g7Xmi9xD9qb0ZYfQICssDHQwfH6hRANCAATU7ANf8lyrDziRyyNxXr8CO/MQxsuz
NUIPTKLVZfQ6VGpLcGto2ULHVLOS43n0KhkXlKMUAlo3k5PQou11k09L
-----END PRIVATE KEY-----
";

    #[test]
    fn the_options_of_a_provider_hold_no_tls_material() {
        let identity = ClientIdentity::new(CERTIFICATE, KEY).unwrap();
        let options = ClientOptions {
            trust_anchors_pem: Some(CERTIFICATE.to_owned()),
            client_identity: Some(identity),
            ..ClientOptions::default()
        };
        let profile = ProviderProfile::new(
            ProviderProfileParams::new("gateway", ProviderKind::OpenaiCompatible)
                .with_base_url("https://127.0.0.1"),
        )
        .unwrap();
        let egress = HttpEgress::new(options, &profile, None).unwrap();
        assert!(egress.options().trust_anchors_pem.is_none());
        assert!(egress.options().client_identity.is_none());
    }

    struct ReceiverByteStream(mpsc::Receiver<Result<Vec<u8>, LlmProviderError>>);

    impl Stream for ReceiverByteStream {
        type Item = Result<Vec<u8>, LlmProviderError>;

        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            self.0.poll_recv(cx)
        }
    }

    struct NoChunks;

    impl Translator<StreamingChunk> for NoChunks {
        fn translate(&mut self, _: SseEvent) -> Result<Vec<StreamingChunk>, LlmProviderError> {
            Ok(Vec::new())
        }

        fn usage(&self) -> Option<TokenUsage> {
            None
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
        let mut stream = spawn_byte_stream(
            Duration::from_millis(60),
            ReceiverByteStream(rx),
            PermitGuard::new(None),
            Secrets::default(),
            Vec::<StreamingChunk>::new(),
            cancel,
            SseDecoder::new(NoChunks),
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
        tx.send(Stated {
            item: Ok(StreamingChunk::TextDelta {
                text: "stale".into(),
                phase: None,
            }),
            usage: None,
        })
        .await
        .unwrap();
        let cancel = CancellationToken::new();
        cancel.cancel();

        let mut stream = CancelBiasedStream::<StreamingChunk>::new(
            rx,
            cancel,
            PermitGuard::new(None),
            Arc::new(Mutex::new(None)),
        );
        let first = stream.next().await.expect("expected error item");
        assert_eq!(first, Err(LlmProviderError::Cancelled));
        assert!(stream.next().await.is_none());
    }
}
