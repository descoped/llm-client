//! The retry policy (`spec/v0.3.md` §6.2.2, §6.2.3): a caller-replaceable part of the attempt loop
//! that decides whether a failed attempt is tried again and after how long. It sees only typed,
//! vendor-neutral data: the adapter has already read the vendor's error and delay hint.

use crate::error::{LlmProviderError, RateLimitReason};
use crate::limiter::CallInfo;
use crate::observer::Operation;
use crate::profile::ProviderKind;
use serde::Serialize;
use std::fmt;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const DEFAULT_MAX_RETRIES: u32 = 6;
pub const DEFAULT_BACKOFF_BASE: Duration = Duration::from_millis(500);
pub const DEFAULT_BACKOFF_CEILING: Duration = Duration::from_secs(8);
pub const DEFAULT_MAX_RETRY_AFTER: Duration = Duration::from_secs(60);
pub const DEFAULT_MAX_ELAPSED: Duration = Duration::from_secs(120);
pub const DEFAULT_BUDGET_CAPACITY: u32 = 500;
pub const DEFAULT_BUDGET_RETRY_COST: u32 = 5;
pub const DEFAULT_BUDGET_SUCCESS_CREDIT: u32 = 1;

/// Decides whether a failed attempt is retried. `decide` and `on_success` are synchronous, must
/// not block, and are called concurrently from many calls. A panic inside `decide` is contained
/// and counts as `Stop`; one inside `on_success` is contained and ignored. An answer whose
/// `x-should-retry` header is `false` ends the call without asking the policy (spec §6.2.1).
pub trait RetryPolicy: Send + Sync + fmt::Debug {
    fn decide(&self, context: &RetryContext) -> RetryDecision;

    /// Called once for each attempt that gets a `2xx` response head, whatever follows it, so a
    /// policy can keep state across calls (spec §6.2.2). The default does nothing.
    fn on_success(&self, info: &CallInfo) {
        let _ = info;
    }
}

/// What a policy sees of one failed attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetryContext {
    pub operation: Operation,
    /// The profile id.
    pub provider: String,
    pub provider_kind: ProviderKind,
    /// Absent for `list_models`.
    pub model: Option<String>,
    /// 1-based number of the attempt that failed.
    pub attempt: u32,
    /// Since the call started, waits included (spec `elapsed_ms`).
    pub elapsed: Duration,
    /// Exactly what the call returns if the policy stops.
    pub error: LlmProviderError,
    /// The attempt's delay hint (§6.2.4), uncapped, in whole milliseconds.
    pub retry_after: Option<Duration>,
}

/// Where a retry's delay came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RetrySource {
    RetryAfter,
    Backoff,
}

closed_names!(RetrySource, "retry source", {
    RetryAfter => "retry_after",
    Backoff => "backoff",
});

/// A policy's answer. A `Retry` delay that is not a whole number of milliseconds ends the call
/// with `LlmProviderError::Internal` (spec §6.2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetryDecision {
    Stop,
    Retry {
        delay: Duration,
        source: RetrySource,
    },
}

/// Returns a number in `[0, 1)`; a parameter so that tests can fix it.
pub type RandomSource = Arc<dyn Fn() -> f64 + Send + Sync>;

/// The language's ordinary non-cryptographic generator: SplitMix64 over a shared counter seeded
/// from the clock once.
pub fn default_random() -> RandomSource {
    Arc::new(next_random)
}

fn next_random() -> f64 {
    static STATE: OnceLock<AtomicU64> = OnceLock::new();
    let state = STATE.get_or_init(|| {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        AtomicU64::new(nanos)
    });
    let mut z = state
        .fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed)
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// The parameters both shipped retrying policies share (§6.2.3).
#[derive(Clone)]
pub struct RetryParams {
    /// Retries after the first attempt: `6` makes at most 7 attempts, `0` exactly one.
    pub max_retries: u32,
    pub backoff_base: Duration,
    pub backoff_ceiling: Duration,
    /// The longest delay hint the policy waits for; a longer one stops the call at once.
    pub max_retry_after: Duration,
    pub random: RandomSource,
}

impl Default for RetryParams {
    fn default() -> Self {
        Self {
            max_retries: DEFAULT_MAX_RETRIES,
            backoff_base: DEFAULT_BACKOFF_BASE,
            backoff_ceiling: DEFAULT_BACKOFF_CEILING,
            max_retry_after: DEFAULT_MAX_RETRY_AFTER,
            random: default_random(),
        }
    }
}

impl fmt::Debug for RetryParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RetryParams")
            .field("max_retries", &self.max_retries)
            .field("backoff_base", &self.backoff_base)
            .field("backoff_ceiling", &self.backoff_ceiling)
            .field("max_retry_after", &self.max_retry_after)
            .finish_non_exhaustive()
    }
}

impl RetryParams {
    fn validate(&self, policy: &str) -> Result<(), LlmProviderError> {
        if self.backoff_ceiling < self.backoff_base {
            return Err(LlmProviderError::configuration(format!(
                "{policy}.backoff_ceiling must not be below backoff_base"
            )));
        }
        Ok(())
    }

    /// Steps 2 and 3 of §6.2.3: the attempt budget, then the delay.
    fn delay(&self, context: &RetryContext) -> Option<(Duration, RetrySource)> {
        if context.attempt > self.max_retries {
            return None;
        }
        if let Some(hint) = context.retry_after {
            return (hint <= self.max_retry_after).then_some((hint, RetrySource::RetryAfter));
        }
        Some((self.equal_jitter(context.attempt), RetrySource::Backoff))
    }

    /// `cap = min(base * 2^(attempt - 1), ceiling)`, `delay = floor(cap / 2 + r * cap / 2)`.
    fn equal_jitter(&self, attempt: u32) -> Duration {
        let base_ms = self.backoff_base.as_secs_f64() * 1000.0;
        let ceiling_ms = self.backoff_ceiling.as_secs_f64() * 1000.0;
        let exponent = i32::try_from(attempt.saturating_sub(1).min(1023)).unwrap_or(1023);
        let cap = (base_ms * 2f64.powi(exponent)).min(ceiling_ms);
        let r = (self.random)();
        let r = if (0.0..1.0).contains(&r) { r } else { 0.0 };
        let delay_ms = (cap / 2.0 + r * cap / 2.0).floor();
        Duration::from_millis(delay_ms as u64)
    }
}

/// The default policy: retries `rate_limited` with reason `rate` only.
#[derive(Debug, Clone, Default)]
pub struct RateLimitRetry {
    params: RetryParams,
}

impl RateLimitRetry {
    pub fn new(params: RetryParams) -> Result<Self, LlmProviderError> {
        params.validate("RateLimitRetry")?;
        Ok(Self { params })
    }

    pub fn params(&self) -> &RetryParams {
        &self.params
    }
}

impl RetryPolicy for RateLimitRetry {
    fn decide(&self, context: &RetryContext) -> RetryDecision {
        if !retried_by(&context.error, false) {
            return RetryDecision::Stop;
        }
        match self.params.delay(context) {
            Some((delay, source)) => RetryDecision::Retry { delay, source },
            None => RetryDecision::Stop,
        }
    }
}

/// The parameters of `ResilientRetry`'s retry budget (§6.2.3): a count of tokens that each retry
/// of `transient` or `http` spends and each success refills, so an outage fails calls fast.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryBudgetParams {
    /// The tokens the budget starts with and never exceeds.
    pub capacity: u32,
    /// The tokens a retry of `transient` or `http` takes; `0` turns the budget off.
    pub retry_cost: u32,
    /// The tokens each `on_success` adds.
    pub success_credit: u32,
}

impl Default for RetryBudgetParams {
    fn default() -> Self {
        Self {
            capacity: DEFAULT_BUDGET_CAPACITY,
            retry_cost: DEFAULT_BUDGET_RETRY_COST,
            success_credit: DEFAULT_BUDGET_SUCCESS_CREDIT,
        }
    }
}

/// The tokens of a retry budget, shared by every call that uses one policy instance.
#[derive(Debug)]
struct RetryBudget {
    params: RetryBudgetParams,
    tokens: AtomicU32,
}

impl RetryBudget {
    fn new(params: RetryBudgetParams) -> Self {
        Self {
            params,
            tokens: AtomicU32::new(params.capacity),
        }
    }

    /// Takes `retry_cost` tokens if there are that many; atomic, so concurrent decisions never
    /// take more than the budget holds.
    fn try_take(&self) -> bool {
        let cost = self.params.retry_cost;
        cost == 0
            || self
                .tokens
                .try_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                    held.checked_sub(cost)
                })
                .is_ok()
    }

    /// Adds `success_credit` tokens, up to `capacity`; a full budget is read, not written.
    fn credit(&self) {
        let RetryBudgetParams {
            capacity,
            success_credit,
            ..
        } = self.params;
        let _ = self
            .tokens
            .try_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                let next = held.saturating_add(success_credit).min(capacity);
                (next != held).then_some(next)
            });
    }
}

/// Retries `rate_limited` with reason `rate`, `transient` and `http`, within `max_elapsed`; the
/// retries of `transient` and `http` are paid from a retry budget that successes refill. Clones
/// share one budget.
#[derive(Debug, Clone)]
pub struct ResilientRetry {
    params: RetryParams,
    max_elapsed: Duration,
    budget: Arc<RetryBudget>,
}

impl ResilientRetry {
    pub fn new(
        params: RetryParams,
        max_elapsed: Duration,
        budget: RetryBudgetParams,
    ) -> Result<Self, LlmProviderError> {
        params.validate("ResilientRetry")?;
        Ok(Self {
            params,
            max_elapsed,
            budget: Arc::new(RetryBudget::new(budget)),
        })
    }

    pub fn params(&self) -> &RetryParams {
        &self.params
    }

    pub fn max_elapsed(&self) -> Duration {
        self.max_elapsed
    }

    pub fn budget_params(&self) -> RetryBudgetParams {
        self.budget.params
    }

    /// The tokens the retry budget holds now.
    pub fn budget_tokens(&self) -> u32 {
        self.budget.tokens.load(Ordering::Acquire)
    }
}

impl Default for ResilientRetry {
    fn default() -> Self {
        Self {
            params: RetryParams::default(),
            max_elapsed: DEFAULT_MAX_ELAPSED,
            budget: Arc::new(RetryBudget::new(RetryBudgetParams::default())),
        }
    }
}

impl RetryPolicy for ResilientRetry {
    fn decide(&self, context: &RetryContext) -> RetryDecision {
        let retried = retried_by(&context.error, true);
        if !retried {
            return RetryDecision::Stop;
        }
        let Some((delay, source)) = self.params.delay(context) else {
            return RetryDecision::Stop;
        };
        if context.elapsed.as_millis() + delay.as_millis() > self.max_elapsed.as_millis() {
            return RetryDecision::Stop;
        }
        if budgeted(&context.error) && !self.budget.try_take() {
            return RetryDecision::Stop;
        }
        RetryDecision::Retry { delay, source }
    }

    fn on_success(&self, _info: &CallInfo) {
        self.budget.credit();
    }
}

/// Never retries: for a caller that paces its own calls.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoRetry;

impl RetryPolicy for NoRetry {
    fn decide(&self, _context: &RetryContext) -> RetryDecision {
        RetryDecision::Stop
    }
}

/// Whether a `ResilientRetry` retry of this error kind takes from the retry budget: `transient`
/// and `http` do; a `429` rate limit does not.
fn budgeted(error: &LlmProviderError) -> bool {
    match error {
        LlmProviderError::Transient { .. } | LlmProviderError::Http { .. } => true,
        LlmProviderError::RateLimited { .. }
        | LlmProviderError::Cancelled
        | LlmProviderError::Configuration { .. }
        | LlmProviderError::CapabilityUnsupported { .. }
        | LlmProviderError::ContextExceeded { .. }
        | LlmProviderError::Filtered { .. }
        | LlmProviderError::UpstreamTimeout { .. }
        | LlmProviderError::Status { .. }
        | LlmProviderError::Parse { .. }
        | LlmProviderError::Internal { .. } => false,
    }
}

/// Whether a shipped retrying policy retries this error kind: `rate_limited` with reason `rate`
/// always; `transient` and `http` only when `resilient`.
fn retried_by(error: &LlmProviderError, resilient: bool) -> bool {
    match error {
        LlmProviderError::RateLimited { reason, .. } => match reason {
            RateLimitReason::Rate => true,
            RateLimitReason::Quota | RateLimitReason::Limiter => false,
        },
        LlmProviderError::Transient { .. } | LlmProviderError::Http { .. } => resilient,
        LlmProviderError::Cancelled
        | LlmProviderError::Configuration { .. }
        | LlmProviderError::CapabilityUnsupported { .. }
        | LlmProviderError::ContextExceeded { .. }
        | LlmProviderError::Filtered { .. }
        | LlmProviderError::UpstreamTimeout { .. }
        | LlmProviderError::Status { .. }
        | LlmProviderError::Parse { .. }
        | LlmProviderError::Internal { .. } => false,
    }
}
