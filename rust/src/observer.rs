//! The observer (`spec/v0.3.md` §6.5): one optional hook for what only the client sees, every HTTP
//! attempt and how each call ended. Events carry closed, secret-free data and nothing else.

use crate::credential::ProviderAuthMode;
use crate::decision::{DecisionCapabilities, DecisionRequest, DecisionResponse};
use crate::egress::{StreamItem, capture_safe_headers};
use crate::error::LlmProviderError;
use crate::profile::ProviderKind;
use crate::provider::{
    Chat, ChunkStream, Decider, Embedder, ImageGenerator, Provider, SpeechGenerator, SpeechStream,
    Transcriber,
};
use crate::retry::RetrySource;
use crate::types::{
    ChatCapability, EmbeddingRequest, EmbeddingResponse, ImageRequest, ImageResponse, LlmRequest,
    LlmResponse, ModelInfo, SpeechRequest, SpeechResponse, TokenUsage, TranscriptionRequest,
    TranscriptionResponse,
};
use futures_core::Stream;
use reqwest::header::HeaderMap;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

/// Receives attempt and call events. Both methods are synchronous, must not block, and cannot fail:
/// a panic inside one is contained and never changes the call's result.
pub trait LlmObserver: Send + Sync + std::fmt::Debug {
    /// After every HTTP attempt.
    fn on_attempt_end(&self, _event: &AttemptEndEvent) {}
    /// Exactly once per call, after its last attempt event.
    fn on_call_end(&self, _event: &CallEndEvent) {}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    Dispatch,
    DispatchStream,
    ListModels,
    Embed,
    Transcribe,
    GenerateImage,
    GenerateSpeech,
    GenerateSpeechStream,
    Decide,
}

closed_names!(Operation, "operation", {
    Dispatch => "dispatch",
    DispatchStream => "dispatch_stream",
    ListModels => "list_models",
    Embed => "embed",
    Transcribe => "transcribe",
    GenerateImage => "generate_image",
    GenerateSpeech => "generate_speech",
    GenerateSpeechStream => "generate_speech_stream",
    Decide => "decide",
});

/// The wait the retry policy decided on after an attempt (§6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RetryWait {
    pub delay_ms: u64,
    pub source: RetrySource,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AttemptEndEvent {
    pub call_id: u64,
    pub operation: Operation,
    /// The profile `id`.
    pub provider: String,
    pub provider_kind: ProviderKind,
    /// Absent for `list_models`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub attempt: u32,
    /// Absent when no response head arrived (transport error, timeout, cancellation).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub http_status: Option<u16>,
    pub duration_ms: u64,
    pub safe_headers: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry: Option<RetryWait>,
    /// Present only when a `Limiter` is set: what this attempt waited in `acquire` (§6.2.5).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queued_ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CallOutcome {
    Ok,
    Error,
    /// A stream closed or dropped before it ended.
    Abandoned,
}

closed_names!(CallOutcome, "call outcome", {
    Ok => "ok",
    Error => "error",
    Abandoned => "abandoned",
});

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CallEndEvent {
    pub call_id: u64,
    pub operation: Operation,
    /// The profile `id`.
    pub provider: String,
    pub provider_kind: ProviderKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub outcome: CallOutcome,
    pub duration_ms: u64,
    /// HTTP attempts made; 0 when the call was refused before any network call.
    pub attempts: u32,
    /// Streaming only: start of the call to the first output chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<u64>,
    /// The latest usage the provider stated in the call's `2xx` answer, whatever the outcome; for `embed`, its input
    /// tokens. Absent for `list_models`, and when the provider stated none. The counts of a stream that did not end can
    /// be lower than those the provider bills.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
    /// `transcribe` only: the length of the recording, when the provider reports it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_kind: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timeout_phase: Option<&'static str>,
}

pub(crate) struct CallState {
    observer: Arc<dyn LlmObserver>,
    call_id: u64,
    operation: Operation,
    provider: String,
    provider_kind: ProviderKind,
    model: Option<String>,
    attempts: AtomicU32,
    /// What the provider stated in the `2xx` answer so far.
    usage: Mutex<Option<TokenUsage>>,
}

impl CallState {
    pub(crate) fn stated(&self, usage: TokenUsage) {
        *self.usage.lock().unwrap_or_else(PoisonError::into_inner) = Some(usage);
    }
}

tokio::task_local! {
    static CALL: Option<Arc<CallState>>;
}

fn contain(f: impl FnOnce()) {
    // A panicking observer must never change the call: swallow it.
    let _ = catch_unwind(AssertUnwindSafe(f));
}

fn millis(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

/// The observed call in scope, for a stream that outlives the scope.
pub(crate) fn current() -> Option<Arc<CallState>> {
    CALL.try_with(Option::clone).ok().flatten()
}

/// Runs a limiter's `acquire`: a call it makes itself is no part of the call in scope.
pub(crate) async fn outside_call<F: Future>(f: F) -> F::Output {
    CALL.scope(None, f).await
}

/// Reports one finished HTTP attempt of the call in scope; a no-op outside an observed call.
pub(crate) fn attempt_end(
    status: Option<u16>,
    headers: Option<&HeaderMap>,
    duration: Duration,
    retry: Option<RetryWait>,
    queued: Option<Duration>,
) {
    if let Some(call) = current() {
        let attempt = call.attempts.fetch_add(1, Ordering::Relaxed) + 1;
        let event = AttemptEndEvent {
            call_id: call.call_id,
            operation: call.operation,
            provider: call.provider.clone(),
            provider_kind: call.provider_kind,
            model: call.model.clone(),
            attempt,
            http_status: status,
            duration_ms: millis(duration),
            safe_headers: headers.map(capture_safe_headers).unwrap_or_default(),
            retry,
            queued_ms: queued.map(millis),
        };
        contain(|| CALL.sync_scope(None, || call.observer.on_attempt_end(&event)));
    }
}

/// Wraps a provider so that its calls, and those of the call interfaces it gives out, report to
/// `observer`. Installed by `create_provider` only when
/// `ClientOptions.observer` is set, so an unobserved provider pays nothing.
pub(crate) fn observed(
    inner: Arc<dyn Provider>,
    observer: Arc<dyn LlmObserver>,
) -> Arc<dyn Provider> {
    let calls = Arc::new(Calls {
        observer,
        provider: inner.name().to_owned(),
        provider_kind: inner.kind(),
        next_call_id: AtomicU64::new(1),
    });
    Arc::new(ObservedProvider { inner, calls })
}

struct ObservedProvider {
    inner: Arc<dyn Provider>,
    calls: Arc<Calls>,
}

struct ObservedChat {
    inner: Arc<dyn Chat>,
    calls: Arc<Calls>,
}

struct ObservedEmbedder {
    inner: Arc<dyn Embedder>,
    calls: Arc<Calls>,
}

struct ObservedSpeechGenerator {
    inner: Arc<dyn SpeechGenerator>,
    calls: Arc<Calls>,
}

struct ObservedImageGenerator {
    inner: Arc<dyn ImageGenerator>,
    calls: Arc<Calls>,
}

struct ObservedTranscriber {
    inner: Arc<dyn Transcriber>,
    calls: Arc<Calls>,
}

struct ObservedDecider {
    inner: Arc<dyn Decider>,
    calls: Arc<Calls>,
}

/// Starts the calls of one provider and of what it gives out: they report to one observer and share the ids.
struct Calls {
    observer: Arc<dyn LlmObserver>,
    provider: String,
    provider_kind: ProviderKind,
    next_call_id: AtomicU64,
}

/// One call in flight: its state, its clock, and what is needed to report how it ended. A call
/// dropped before it reports (its future dropped, Rust's native task cancellation) reports
/// `error` with kind `cancelled`.
struct Call {
    state: Arc<CallState>,
    started: Instant,
    audio_seconds: Option<f64>,
    finished: bool,
}

impl Call {
    /// Reports the call's end, once; a later call is a no-op.
    fn finish(
        &mut self,
        outcome: CallOutcome,
        error: Option<&LlmProviderError>,
        ttft: Option<Duration>,
    ) {
        if std::mem::replace(&mut self.finished, true) {
            return;
        }
        let usage = self
            .state
            .usage
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let event = CallEndEvent {
            call_id: self.state.call_id,
            operation: self.state.operation,
            provider: self.state.provider.clone(),
            provider_kind: self.state.provider_kind,
            model: self.state.model.clone(),
            outcome,
            duration_ms: millis(self.started.elapsed()),
            attempts: self.state.attempts.load(Ordering::Relaxed),
            ttft_ms: ttft.map(millis),
            usage,
            audio_seconds: self.audio_seconds,
            error_kind: error.map(LlmProviderError::kind_str),
            timeout_phase: match error {
                Some(LlmProviderError::UpstreamTimeout { phase }) => Some(phase.as_str()),
                None
                | Some(
                    LlmProviderError::Cancelled
                    | LlmProviderError::Configuration { .. }
                    | LlmProviderError::CapabilityUnsupported { .. }
                    | LlmProviderError::ContextExceeded { .. }
                    | LlmProviderError::Filtered { .. }
                    | LlmProviderError::RateLimited { .. }
                    | LlmProviderError::Transient { .. }
                    | LlmProviderError::Status { .. }
                    | LlmProviderError::Parse { .. }
                    | LlmProviderError::Http { .. }
                    | LlmProviderError::Internal { .. },
                ) => None,
            },
        };
        contain(|| self.state.observer.on_call_end(&event));
    }

    fn finish_result<T>(&mut self, result: &Result<T, LlmProviderError>) {
        match result {
            Ok(_) => self.finish(CallOutcome::Ok, None, None),
            Err(e) => self.finish(CallOutcome::Error, Some(e), None),
        }
    }
}

impl Calls {
    fn begin(&self, operation: Operation, model: Option<String>) -> Call {
        let state = Arc::new(CallState {
            observer: Arc::clone(&self.observer),
            call_id: self.next_call_id.fetch_add(1, Ordering::Relaxed),
            operation,
            provider: self.provider.clone(),
            provider_kind: self.provider_kind,
            model,
            attempts: AtomicU32::new(0),
            usage: Mutex::new(None),
        });
        Call {
            state,
            started: Instant::now(),
            audio_seconds: None,
            finished: false,
        }
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        self.finish(CallOutcome::Error, Some(&LlmProviderError::Cancelled), None);
    }
}

#[async_trait::async_trait]
impl Provider for ObservedProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn kind(&self) -> ProviderKind {
        self.inner.kind()
    }

    fn auth_mode(&self) -> ProviderAuthMode {
        self.inner.auth_mode()
    }

    async fn list_models(
        &self,
        cancel: &CancellationToken,
    ) -> Result<Vec<ModelInfo>, LlmProviderError> {
        let mut call = self.calls.begin(Operation::ListModels, None);
        let result = CALL
            .scope(
                Some(Arc::clone(&call.state)),
                self.inner.list_models(cancel),
            )
            .await;
        call.finish_result(&result);
        result
    }

    fn chat(&self) -> Option<Arc<dyn Chat>> {
        let inner = self.inner.chat()?;
        Some(Arc::new(ObservedChat {
            inner,
            calls: Arc::clone(&self.calls),
        }))
    }

    fn embedder(&self) -> Option<Arc<dyn Embedder>> {
        let inner = self.inner.embedder()?;
        Some(Arc::new(ObservedEmbedder {
            inner,
            calls: Arc::clone(&self.calls),
        }))
    }

    fn image_generator(&self) -> Option<Arc<dyn ImageGenerator>> {
        let inner = self.inner.image_generator()?;
        Some(Arc::new(ObservedImageGenerator {
            inner,
            calls: Arc::clone(&self.calls),
        }))
    }

    fn transcriber(&self) -> Option<Arc<dyn Transcriber>> {
        let inner = self.inner.transcriber()?;
        Some(Arc::new(ObservedTranscriber {
            inner,
            calls: Arc::clone(&self.calls),
        }))
    }

    fn speech_generator(&self) -> Option<Arc<dyn SpeechGenerator>> {
        let inner = self.inner.speech_generator()?;
        Some(Arc::new(ObservedSpeechGenerator {
            inner,
            calls: Arc::clone(&self.calls),
        }))
    }

    fn decider(&self) -> Option<Arc<dyn Decider>> {
        let inner = self.inner.decider()?;
        Some(Arc::new(ObservedDecider {
            inner,
            calls: Arc::clone(&self.calls),
        }))
    }
}

#[async_trait::async_trait]
impl Chat for ObservedChat {
    fn capabilities(&self) -> BTreeSet<ChatCapability> {
        self.inner.capabilities()
    }

    fn min_output_tokens(&self) -> u32 {
        self.inner.min_output_tokens()
    }

    async fn dispatch(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
    ) -> Result<LlmResponse, LlmProviderError> {
        let mut call = self
            .calls
            .begin(Operation::Dispatch, Some(request.model.clone()));
        let result = CALL
            .scope(
                Some(Arc::clone(&call.state)),
                self.inner.dispatch(request, cancel),
            )
            .await;
        call.finish_result(&result);
        result
    }

    async fn dispatch_stream(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
    ) -> Result<ChunkStream, LlmProviderError> {
        let mut call = self
            .calls
            .begin(Operation::DispatchStream, Some(request.model.clone()));
        let result = CALL
            .scope(
                Some(Arc::clone(&call.state)),
                self.inner.dispatch_stream(request, cancel),
            )
            .await;
        match result {
            Ok(inner) => Ok(Box::pin(ObservedStream::new(inner, call))),
            Err(e) => {
                call.finish(CallOutcome::Error, Some(&e), None);
                Err(e)
            }
        }
    }
}

#[async_trait::async_trait]
impl SpeechGenerator for ObservedSpeechGenerator {
    async fn generate_speech(
        &self,
        request: SpeechRequest,
        cancel: &CancellationToken,
    ) -> Result<SpeechResponse, LlmProviderError> {
        let mut call = self
            .calls
            .begin(Operation::GenerateSpeech, Some(request.model.clone()));
        let result = CALL
            .scope(
                Some(Arc::clone(&call.state)),
                self.inner.generate_speech(request, cancel),
            )
            .await;
        call.finish_result(&result);
        result
    }

    async fn generate_speech_stream(
        &self,
        request: SpeechRequest,
        cancel: &CancellationToken,
    ) -> Result<SpeechStream, LlmProviderError> {
        let mut call = self
            .calls
            .begin(Operation::GenerateSpeechStream, Some(request.model.clone()));
        let result = CALL
            .scope(
                Some(Arc::clone(&call.state)),
                self.inner.generate_speech_stream(request, cancel),
            )
            .await;
        match result {
            Ok(inner) => Ok(Box::pin(ObservedStream::new(inner, call))),
            Err(e) => {
                call.finish(CallOutcome::Error, Some(&e), None);
                Err(e)
            }
        }
    }
}

#[async_trait::async_trait]
impl ImageGenerator for ObservedImageGenerator {
    async fn generate_image(
        &self,
        request: ImageRequest,
        cancel: &CancellationToken,
    ) -> Result<ImageResponse, LlmProviderError> {
        let mut call = self
            .calls
            .begin(Operation::GenerateImage, Some(request.model.clone()));
        let result = CALL
            .scope(
                Some(Arc::clone(&call.state)),
                self.inner.generate_image(request, cancel),
            )
            .await;
        call.finish_result(&result);
        result
    }
}

#[async_trait::async_trait]
impl Transcriber for ObservedTranscriber {
    async fn transcribe(
        &self,
        request: TranscriptionRequest,
        cancel: &CancellationToken,
    ) -> Result<TranscriptionResponse, LlmProviderError> {
        let mut call = self
            .calls
            .begin(Operation::Transcribe, Some(request.model.clone()));
        let result = CALL
            .scope(
                Some(Arc::clone(&call.state)),
                self.inner.transcribe(request, cancel),
            )
            .await;
        let usage = result.as_ref().ok().and_then(|response| response.usage);
        call.audio_seconds = usage.and_then(|usage| usage.audio_seconds);
        call.finish_result(&result);
        result
    }
}

#[async_trait::async_trait]
impl Embedder for ObservedEmbedder {
    async fn embed(
        &self,
        request: EmbeddingRequest,
        cancel: &CancellationToken,
    ) -> Result<EmbeddingResponse, LlmProviderError> {
        let mut call = self
            .calls
            .begin(Operation::Embed, Some(request.model.clone()));
        let result = CALL
            .scope(
                Some(Arc::clone(&call.state)),
                self.inner.embed(request, cancel),
            )
            .await;
        call.finish_result(&result);
        result
    }
}

#[async_trait::async_trait]
impl Decider for ObservedDecider {
    fn capabilities(&self) -> DecisionCapabilities {
        self.inner.capabilities()
    }

    async fn decide(
        &self,
        request: DecisionRequest,
        cancel: &CancellationToken,
    ) -> Result<DecisionResponse, LlmProviderError> {
        let mut call = self
            .calls
            .begin(Operation::Decide, Some(request.model.clone()));
        let result = CALL
            .scope(
                Some(Arc::clone(&call.state)),
                self.inner.decide(request, cancel),
            )
            .await;
        call.finish_result(&result);
        result
    }
}

/// Passes chunks through, notes the first output chunk, and reports the call exactly once: when the
/// stream ends, fails, or is dropped early.
struct ObservedStream<C: 'static> {
    inner: Pin<Box<dyn Stream<Item = Result<C, LlmProviderError>> + Send>>,
    call: Call,
    first_output: Option<Duration>,
}

impl<C: StreamItem> ObservedStream<C> {
    fn new(
        inner: Pin<Box<dyn Stream<Item = Result<C, LlmProviderError>> + Send>>,
        call: Call,
    ) -> Self {
        Self {
            inner,
            call,
            first_output: None,
        }
    }
}

impl<C: StreamItem> Stream for ObservedStream<C> {
    type Item = Result<C, LlmProviderError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let polled = self.inner.as_mut().poll_next(cx);
        match &polled {
            Poll::Ready(Some(Ok(chunk))) => {
                if self.first_output.is_none() && chunk.is_output() {
                    self.first_output = Some(self.call.started.elapsed());
                }
            }
            Poll::Ready(Some(Err(e))) => {
                let ttft = self.first_output;
                self.call.finish(CallOutcome::Error, Some(e), ttft);
            }
            Poll::Ready(None) => {
                let ttft = self.first_output;
                self.call.finish(CallOutcome::Ok, None, ttft);
            }
            _ => {}
        }
        polled
    }
}

impl<C: 'static> Drop for ObservedStream<C> {
    fn drop(&mut self) {
        // The stream is torn down before its call is reported (spec §6.5).
        self.inner = Box::pin(tokio_stream::empty());
        let ttft = self.first_output;
        self.call.finish(CallOutcome::Abandoned, None, ttft);
    }
}
