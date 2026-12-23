//! The limiter (`spec/v0.3.md` §6.2.5, §6.2.6): an optional, caller-replaceable part of the attempt
//! loop that admits each attempt and is told its outcome. `AimdCore` is the shipped limiter's pure
//! state machine on a caller-given clock; `AimdLimiter` drives it with the runtime's timers.

use crate::error::{LlmProviderError, RateLimitReason};
use crate::observer::Operation;
use crate::profile::ProviderKind;
use crate::types::TokenUsage;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

pub const DEFAULT_INITIAL_LIMIT: u32 = DEFAULT_MAX_LIMIT;
pub const DEFAULT_MIN_LIMIT: u32 = 2;
pub const DEFAULT_MAX_LIMIT: u32 = 64;
pub const DEFAULT_DECREASE_FACTOR: f64 = 0.7;
pub const DEFAULT_HINTED_DECREASE_FACTOR: f64 = 0.5;
pub const DEFAULT_MAX_PAUSE: Duration = Duration::from_secs(60);
pub const DEFAULT_MAX_QUEUE_WAIT: Duration = Duration::from_secs(60);

/// Admits each attempt. `acquire` may wait; it must end with `Cancelled` at once when `cancel`
/// fires, and may refuse with `RateLimited { reason: Limiter, .. }`. One limiter may be shared by
/// several providers, so implementations are safe for concurrent use.
#[async_trait::async_trait]
pub trait Limiter: Send + Sync + fmt::Debug {
    async fn acquire(
        &self,
        info: &CallInfo,
        cancel: &CancellationToken,
    ) -> Result<Box<dyn Permit>, LlmProviderError>;
}

/// An admitted attempt's place. The egress releases it exactly once, on every path.
pub trait Permit: Send {
    fn release(self: Box<Self>, outcome: AttemptOutcome);
}

/// The call an attempt belongs to.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CallInfo {
    pub operation: Operation,
    /// The profile id.
    pub provider: String,
    pub provider_kind: ProviderKind,
    /// Absent for `list_models`.
    pub model: Option<String>,
}

/// How an admitted attempt ended.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AttemptOutcome {
    /// Absent when no response head arrived.
    pub http_status: Option<u16>,
    /// Absent when the attempt succeeded.
    pub error: Option<LlmProviderError>,
    /// The delay hint (§6.2.4), in whole milliseconds.
    pub retry_after: Option<Duration>,
    /// Response headers filtered through §6.3.
    pub safe_headers: BTreeMap<String, String>,
    /// Stated in the attempt's `2xx` answer, with or without an error; read as `CallEndEvent::usage` is.
    pub usage: Option<TokenUsage>,
}

/// What `AimdCore` keys its limits on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AimdKey {
    /// The profile id and the model; `list_models` uses the profile id alone.
    #[default]
    ProviderModel,
    /// The profile id.
    Provider,
}

closed_names!(AimdKey, "limiter key", {
    ProviderModel => "provider_model",
    Provider => "provider",
});

/// The parameters of `AimdCore` and `AimdLimiter` (§6.2.6).
#[derive(Debug, Clone, PartialEq)]
pub struct AimdParams {
    pub key: AimdKey,
    pub initial_limit: u32,
    pub min_limit: u32,
    pub max_limit: u32,
    /// Applied to a busy answer without a delay hint; in `(0, 1)`.
    pub decrease_factor: f64,
    /// Applied to a busy answer with a delay hint; in `(0, 1)`.
    pub hinted_decrease_factor: f64,
    /// Caps the pause a delay hint sets.
    pub max_pause: Duration,
    /// The longest an attempt waits for admission.
    pub max_queue_wait: Duration,
}

impl Default for AimdParams {
    fn default() -> Self {
        Self {
            key: AimdKey::ProviderModel,
            initial_limit: DEFAULT_INITIAL_LIMIT,
            min_limit: DEFAULT_MIN_LIMIT,
            max_limit: DEFAULT_MAX_LIMIT,
            decrease_factor: DEFAULT_DECREASE_FACTOR,
            hinted_decrease_factor: DEFAULT_HINTED_DECREASE_FACTOR,
            max_pause: DEFAULT_MAX_PAUSE,
            max_queue_wait: DEFAULT_MAX_QUEUE_WAIT,
        }
    }
}

impl AimdParams {
    fn validate(&self) -> Result<(), LlmProviderError> {
        let refuse = |rule: &str| {
            Err(LlmProviderError::configuration(format!(
                "AimdParams: {rule}"
            )))
        };
        if self.min_limit < 1 {
            return refuse("min_limit must be at least 1");
        }
        if self.max_limit < self.min_limit {
            return refuse("max_limit must not be below min_limit");
        }
        if self.initial_limit < self.min_limit || self.initial_limit > self.max_limit {
            return refuse(
                "initial_limit must lie between min_limit and max_limit; the default does not follow a lower max_limit",
            );
        }
        for (name, factor) in [
            ("decrease_factor", self.decrease_factor),
            ("hinted_decrease_factor", self.hinted_decrease_factor),
        ] {
            if !(factor > 0.0 && factor < 1.0) {
                return refuse(&format!("{name} must lie in (0, 1)"));
            }
        }
        Ok(())
    }
}

/// The answer of `AimdCore::try_acquire`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    Admitted,
    Queued,
    Refused { retry_after_seconds: Option<u64> },
}

/// A waiting attempt that was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Refusal {
    pub id: u64,
    pub retry_after_seconds: Option<u64>,
}

/// What a `release` or `advance` decided for waiting attempts, in the order it happened.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Step {
    pub admitted: Vec<u64>,
    pub refused: Vec<Refusal>,
}

/// One key's state as `AimdCore::snapshot` reports it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AimdSnapshot {
    pub limit: f64,
    pub in_flight: u32,
    pub waiting: u32,
    pub paused_until_ms: Option<u64>,
}

type KeyId = (String, Option<String>);

#[derive(Debug, Clone)]
struct KeyState {
    limit: f64,
    in_flight: u32,
    good: u32,
    paused_until_ms: Option<u64>,
    epoch: u64,
    /// `(id, queued_at_ms)` in arrival order.
    waiting: VecDeque<(u64, u64)>,
}

impl KeyState {
    fn new(limit: u32) -> Self {
        Self {
            limit: f64::from(limit),
            in_flight: 0,
            good: 0,
            paused_until_ms: None,
            epoch: 0,
            waiting: VecDeque::new(),
        }
    }

    fn paused_at(&self, now_ms: u64) -> Option<u64> {
        self.paused_until_ms.filter(|until| *until > now_ms)
    }

    fn places(&self) -> u32 {
        // limit is at least min_limit >= 1 and at most max_limit, so it fits.
        self.limit.floor() as u32
    }

    fn has_room(&self, now_ms: u64) -> bool {
        self.paused_at(now_ms).is_none() && self.in_flight < self.places()
    }
}

/// The additive-increase, multiplicative-decrease concurrency limit per key, as a pure state
/// machine on a caller-given clock in integer milliseconds (§6.2.6).
#[derive(Debug, Clone)]
pub struct AimdCore {
    params: AimdParams,
    max_pause_ms: u64,
    max_queue_wait_ms: u64,
    keys: BTreeMap<KeyId, KeyState>,
    /// Admitted ids with their key and the epoch they were admitted in.
    admitted: HashMap<u64, (KeyId, u64)>,
}

fn millis(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

fn ceil_seconds(ms: u64) -> u64 {
    ms.div_ceil(1000)
}

impl Default for AimdCore {
    /// The core with `AimdParams::default()`, which is always valid.
    fn default() -> Self {
        Self::with_valid(AimdParams::default())
    }
}

impl AimdCore {
    pub fn new(params: AimdParams) -> Result<Self, LlmProviderError> {
        params.validate()?;
        Ok(Self::with_valid(params))
    }

    fn with_valid(params: AimdParams) -> Self {
        Self {
            max_pause_ms: millis(params.max_pause),
            max_queue_wait_ms: millis(params.max_queue_wait),
            params,
            keys: BTreeMap::new(),
            admitted: HashMap::new(),
        }
    }

    pub fn params(&self) -> &AimdParams {
        &self.params
    }

    fn key_of(&self, info: &CallInfo) -> KeyId {
        let model = match self.params.key {
            AimdKey::ProviderModel => match info.operation {
                Operation::Dispatch
                | Operation::DispatchStream
                | Operation::Embed
                | Operation::Transcribe
                | Operation::GenerateImage
                | Operation::GenerateSpeech
                | Operation::GenerateSpeechStream
                | Operation::Decide => info.model.clone(),
                Operation::ListModels => None,
            },
            AimdKey::Provider => None,
        };
        (info.provider.clone(), model)
    }

    /// Admits `id` at once, queues it, or refuses it when the key's pause ends more than
    /// `max_queue_wait` after `now_ms`.
    pub fn try_acquire(&mut self, info: &CallInfo, id: u64, now_ms: u64) -> Admission {
        let key = self.key_of(info);
        let initial = self.params.initial_limit;
        let max_queue_wait_ms = self.max_queue_wait_ms;
        let state = self
            .keys
            .entry(key.clone())
            .or_insert_with(|| KeyState::new(initial));
        if let Some(until) = state.paused_at(now_ms) {
            let remaining = until - now_ms;
            if remaining > max_queue_wait_ms {
                return Admission::Refused {
                    retry_after_seconds: Some(ceil_seconds(remaining)),
                };
            }
        }
        if state.waiting.is_empty() && state.has_room(now_ms) {
            state.in_flight += 1;
            let epoch = state.epoch;
            self.admitted.insert(id, (key, epoch));
            return Admission::Admitted;
        }
        state.waiting.push_back((id, now_ms));
        Admission::Queued
    }

    /// Frees `id`'s place and applies its outcome, then `advance(now_ms)`. An id that is not
    /// admitted is ignored.
    pub fn release(&mut self, id: u64, outcome: &AttemptOutcome, now_ms: u64) -> Step {
        if let Some((key, admitted_epoch)) = self.admitted.remove(&id)
            && let Some(state) = self.keys.get_mut(&key)
        {
            state.in_flight = state.in_flight.saturating_sub(1);
            match classify(outcome) {
                Answer::Good => {
                    state.good += 1;
                    if state.good >= state.places() {
                        state.limit = (state.limit + 1.0).min(f64::from(self.params.max_limit));
                        state.good = 0;
                    }
                }
                Answer::Busy => {
                    let hint = outcome.retry_after.map(millis);
                    if admitted_epoch == state.epoch {
                        let factor = match hint {
                            Some(_) => self.params.hinted_decrease_factor,
                            None => self.params.decrease_factor,
                        };
                        state.limit = (state.limit * factor).max(f64::from(self.params.min_limit));
                        state.good = 0;
                        state.epoch += 1;
                    }
                    if let Some(hint) = hint {
                        let until = now_ms.saturating_add(hint.min(self.max_pause_ms));
                        state.paused_until_ms =
                            Some(state.paused_until_ms.map_or(until, |p| p.max(until)));
                    }
                }
                Answer::Neutral => {}
            }
        }
        self.advance(now_ms)
    }

    /// Ends pauses that have ended, admits waiting attempts of each key in arrival order while
    /// there is room, then refuses each attempt that has waited `max_queue_wait` or longer. Each
    /// phase takes the keys in ascending (profile id, model) order by code point.
    pub fn advance(&mut self, now_ms: u64) -> Step {
        let mut step = Step::default();
        for state in self.keys.values_mut() {
            if state.paused_until_ms.is_some_and(|until| until <= now_ms) {
                state.paused_until_ms = None;
            }
        }
        for (key, state) in &mut self.keys {
            while state.has_room(now_ms) {
                let Some((id, _)) = state.waiting.pop_front() else {
                    break;
                };
                state.in_flight += 1;
                self.admitted.insert(id, (key.clone(), state.epoch));
                step.admitted.push(id);
            }
        }
        let max_queue_wait_ms = self.max_queue_wait_ms;
        for state in self.keys.values_mut() {
            let retry_after_seconds = state
                .paused_at(now_ms)
                .map(|until| ceil_seconds(until - now_ms));
            state.waiting.retain(|(id, queued_at)| {
                if now_ms.saturating_sub(*queued_at) >= max_queue_wait_ms {
                    step.refused.push(Refusal {
                        id: *id,
                        retry_after_seconds,
                    });
                    false
                } else {
                    true
                }
            });
        }
        step
    }

    /// Removes a waiting `id` whose caller gave up (cancelled), then `advance(now_ms)`. An id that
    /// is not waiting is ignored.
    pub fn withdraw(&mut self, id: u64, now_ms: u64) -> Step {
        for state in self.keys.values_mut() {
            state.waiting.retain(|(waiting, _)| *waiting != id);
        }
        self.advance(now_ms)
    }

    /// The key's state; a key not seen yet reports its starting state.
    pub fn snapshot(&self, info: &CallInfo) -> AimdSnapshot {
        match self.keys.get(&self.key_of(info)) {
            Some(state) => AimdSnapshot {
                limit: state.limit,
                in_flight: state.in_flight,
                waiting: u32::try_from(state.waiting.len()).unwrap_or(u32::MAX),
                paused_until_ms: state.paused_until_ms,
            },
            None => AimdSnapshot {
                limit: f64::from(self.params.initial_limit),
                in_flight: 0,
                waiting: 0,
                paused_until_ms: None,
            },
        }
    }
}

enum Answer {
    Good,
    Busy,
    Neutral,
}

/// A good answer is a `2xx` head and no error; a busy answer is `rate_limited` with reason
/// `rate`; anything else, `transient` included, only frees the place (spec §6.2.6): a `5xx` or
/// overload answer reports the vendor's shared capacity, which this caller's concurrency does
/// not move.
fn classify(outcome: &AttemptOutcome) -> Answer {
    match &outcome.error {
        None => match outcome.http_status {
            Some(status) if (200..300).contains(&status) => Answer::Good,
            Some(_) | None => Answer::Neutral,
        },
        Some(error) => match error {
            LlmProviderError::RateLimited { reason, .. } => match reason {
                RateLimitReason::Rate => Answer::Busy,
                RateLimitReason::Quota | RateLimitReason::Limiter => Answer::Neutral,
            },
            LlmProviderError::Transient { .. }
            | LlmProviderError::Cancelled
            | LlmProviderError::Configuration { .. }
            | LlmProviderError::CapabilityUnsupported { .. }
            | LlmProviderError::ContextExceeded { .. }
            | LlmProviderError::Filtered { .. }
            | LlmProviderError::UpstreamTimeout { .. }
            | LlmProviderError::Status { .. }
            | LlmProviderError::Parse { .. }
            | LlmProviderError::Http { .. }
            | LlmProviderError::Internal { .. } => Answer::Neutral,
        },
    }
}

/// How a waiting attempt was decided.
#[derive(Debug, Clone, Copy)]
enum Delivery {
    Admitted,
    Refused(Option<u64>),
}

#[derive(Debug)]
struct AimdState {
    core: AimdCore,
    /// Decisions for waiting attempts, until their `acquire` picks them up.
    delivered: HashMap<u64, Delivery>,
    wakers: HashMap<u64, Arc<Notify>>,
}

impl AimdState {
    fn deliver(&mut self, step: Step) {
        let decided = step
            .admitted
            .into_iter()
            .map(|id| (id, Delivery::Admitted))
            .chain(
                step.refused
                    .into_iter()
                    .map(|r| (r.id, Delivery::Refused(r.retry_after_seconds))),
            );
        for (id, delivery) in decided {
            if let Some(waker) = self.wakers.get(&id) {
                self.delivered.insert(id, delivery);
                waker.notify_one();
            }
        }
    }
}

#[derive(Debug)]
struct AimdShared {
    state: Mutex<AimdState>,
    started: tokio::time::Instant,
}

impl AimdShared {
    fn lock(&self) -> MutexGuard<'_, AimdState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn now_ms(&self) -> u64 {
        millis(self.started.elapsed())
    }

    fn release(&self, id: u64, outcome: &AttemptOutcome) {
        let now = self.now_ms();
        let mut state = self.lock();
        let step = state.core.release(id, outcome, now);
        state.deliver(step);
        // A hint may have set or extended a pause: waiting attempts re-read when to wake.
        if outcome.retry_after.is_some() {
            for waker in state.wakers.values() {
                waker.notify_one();
            }
        }
    }
}

/// `AimdCore` driven by tokio's timers on a monotonic clock that starts at construction.
#[derive(Debug, Clone)]
pub struct AimdLimiter {
    shared: Arc<AimdShared>,
    next_id: Arc<AtomicU64>,
}

impl Default for AimdLimiter {
    /// The limiter with `AimdParams::default()`, which is always valid.
    fn default() -> Self {
        Self::with_core(AimdCore::default())
    }
}

impl AimdLimiter {
    pub fn new(params: AimdParams) -> Result<Self, LlmProviderError> {
        Ok(Self::with_core(AimdCore::new(params)?))
    }

    fn with_core(core: AimdCore) -> Self {
        Self {
            shared: Arc::new(AimdShared {
                state: Mutex::new(AimdState {
                    core,
                    delivered: HashMap::new(),
                    wakers: HashMap::new(),
                }),
                started: tokio::time::Instant::now(),
            }),
            next_id: Arc::new(AtomicU64::new(1)),
        }
    }

    /// The parameters it was built with.
    pub fn params(&self) -> AimdParams {
        self.shared.lock().core.params().clone()
    }

    /// The key's current state.
    pub fn snapshot(&self, info: &CallInfo) -> AimdSnapshot {
        self.shared.lock().core.snapshot(info)
    }

    fn permit(&self, id: u64) -> Box<dyn Permit> {
        Box::new(AimdPermit {
            shared: Arc::clone(&self.shared),
            id,
        })
    }
}

fn refused(retry_after_seconds: Option<u64>) -> LlmProviderError {
    LlmProviderError::RateLimited {
        reason: RateLimitReason::Limiter,
        retry_after_seconds,
        message: None,
    }
}

#[async_trait::async_trait]
impl Limiter for AimdLimiter {
    async fn acquire(
        &self,
        info: &CallInfo,
        cancel: &CancellationToken,
    ) -> Result<Box<dyn Permit>, LlmProviderError> {
        if cancel.is_cancelled() {
            return Err(LlmProviderError::Cancelled);
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let waker = Arc::new(Notify::new());
        let queued_at = self.shared.now_ms();
        {
            let mut state = self.shared.lock();
            match state.core.try_acquire(info, id, queued_at) {
                Admission::Admitted => return Ok(self.permit(id)),
                Admission::Refused {
                    retry_after_seconds,
                } => return Err(refused(retry_after_seconds)),
                Admission::Queued => {
                    state.wakers.insert(id, Arc::clone(&waker));
                }
            }
        }
        // Withdraws the attempt, or gives back a place it was given, if this future is dropped
        // or cancelled before it returns.
        let mut waiting = Waiting {
            shared: &self.shared,
            id,
            done: false,
        };
        let queue_end = queued_at.saturating_add(self.shared.lock().core.max_queue_wait_ms);
        loop {
            let wake_ms = {
                let mut state = self.shared.lock();
                match state.delivered.remove(&id) {
                    Some(delivery) => {
                        state.wakers.remove(&id);
                        waiting.done = true;
                        return match delivery {
                            Delivery::Admitted => Ok(self.permit(id)),
                            Delivery::Refused(retry_after_seconds) => {
                                Err(refused(retry_after_seconds))
                            }
                        };
                    }
                    None => {
                        let paused = state.core.snapshot(info).paused_until_ms;
                        paused.map_or(queue_end, |until| until.min(queue_end))
                    }
                }
            };
            let wake_at = self.shared.started + Duration::from_millis(wake_ms);
            tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(LlmProviderError::Cancelled),
                _ = waker.notified() => {}
                _ = tokio::time::sleep_until(wake_at) => {
                    let now = self.shared.now_ms();
                    let mut state = self.shared.lock();
                    let step = state.core.advance(now);
                    state.deliver(step);
                }
            }
        }
    }
}

struct Waiting<'a> {
    shared: &'a AimdShared,
    id: u64,
    done: bool,
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let now = self.shared.now_ms();
        let mut state = self.shared.lock();
        state.wakers.remove(&self.id);
        let step = match state.delivered.remove(&self.id) {
            Some(Delivery::Admitted) => state.core.release(
                self.id,
                &AttemptOutcome {
                    error: Some(LlmProviderError::Cancelled),
                    ..AttemptOutcome::default()
                },
                now,
            ),
            Some(Delivery::Refused(_)) => return,
            None => state.core.withdraw(self.id, now),
        };
        state.deliver(step);
    }
}

struct AimdPermit {
    shared: Arc<AimdShared>,
    id: u64,
}

impl Permit for AimdPermit {
    fn release(self: Box<Self>, outcome: AttemptOutcome) {
        self.shared.release(self.id, &outcome);
    }
}
