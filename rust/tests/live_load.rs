//! Opt-in live load probe: many callers share one provider, as an application's workers would, and
//! each makes a few small calls. It measures what a vendor does to a burst and what `ResilientRetry`
//! and `AimdLimiter` do about it; it checks no contract (the TCK does). Local only, never in CI; run
//! it through `tck/live_load.py`, which reads the key the way the live smoke tests do.
//!
//! Environment: `LLM_CLIENT_LIVE_LOAD=1`; `LOAD_VENDOR` (`gemini`, `openai` or `anthropic`) with that
//! vendor's key and optional `SMOKE_<VENDOR>_MODEL` and `SMOKE_<VENDOR>_BASE_URL`; `LOAD_CALLERS`
//! (comma-separated pool sizes, default `10,20,50`); `LOAD_CALLS` (calls per caller, default `3`);
//! `LOAD_LIMITER` (`none`, `aimd` or `both`, default `both`); `LOAD_REPEATS` (rounds of each pool
//! size and limiter, default `1`; with `both` the two alternate, and the first of each pair swaps
//! from one repeat to the next, so both see the vendor in the same state); `LOAD_STREAM` (`1`
//! streams each call, which the stream idle timeout bounds instead of the unary deadline);
//! `LOAD_PAUSE_S` (seconds between rounds, default `20`); `LOAD_MAX_TOKENS` (default `1024`, room
//! for a thinking model's thoughts).

use descoped_llm_client::{
    AimdLimiter, AttemptEndEvent, CallEndEvent, CallInfo, CallOutcome, CancellationToken,
    ClientOptions, LlmObserver, LlmRequest, Message, Operation, ProviderCredential, ProviderKind,
    ProviderProfile, ProviderProfileParams, ResilientRetry, collect_stream, create_provider,
};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Default)]
struct Round {
    calls: Vec<u64>,
    ok: u32,
    errors: BTreeMap<String, u32>,
    statuses: BTreeMap<String, u32>,
    attempt_ms: Vec<u64>,
    queued_ms: Vec<u64>,
    ttft_ms: Vec<u64>,
    retries: u32,
    retry_wait_ms: u64,
}

/// Collects every attempt and call of one round; shared by all callers of the round.
#[derive(Debug, Default)]
struct Collector(Mutex<Round>);

impl LlmObserver for Collector {
    fn on_attempt_end(&self, event: &AttemptEndEvent) {
        let mut round = self.0.lock().expect("collector lock");
        let status = event
            .http_status
            .map_or_else(|| "none".to_string(), |s| s.to_string());
        *round.statuses.entry(status).or_default() += 1;
        round.attempt_ms.push(event.duration_ms);
        if let Some(queued) = event.queued_ms {
            round.queued_ms.push(queued);
        }
        if let Some(retry) = &event.retry {
            round.retries += 1;
            round.retry_wait_ms += retry.delay_ms;
        }
    }

    fn on_call_end(&self, event: &CallEndEvent) {
        let mut round = self.0.lock().expect("collector lock");
        round.calls.push(event.duration_ms);
        if let Some(ttft) = event.ttft_ms {
            round.ttft_ms.push(ttft);
        }
        match event.outcome {
            CallOutcome::Ok => round.ok += 1,
            CallOutcome::Error | CallOutcome::Abandoned => {
                let kind = match (event.error_kind, event.timeout_phase) {
                    (Some(kind), Some(phase)) => format!("{kind}:{phase}"),
                    (Some(kind), None) => kind.to_string(),
                    (None, _) => "abandoned".to_string(),
                };
                *round.errors.entry(kind).or_default() += 1;
            }
        }
    }
}

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| default.to_string())
}

fn percentile(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    // Nearest rank: the smallest value with at least p of the values at or below it.
    let rank = (p * sorted.len() as f64).ceil().max(1.0) as usize;
    sorted[rank.min(sorted.len()) - 1]
}

fn summary(values: &[u64]) -> String {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    format!(
        "p50={} p90={} max={}",
        percentile(&sorted, 0.5),
        percentile(&sorted, 0.9),
        sorted.last().copied().unwrap_or(0)
    )
}

fn counts(map: &BTreeMap<String, u32>) -> String {
    if map.is_empty() {
        return "-".to_string();
    }
    map.iter()
        .map(|(k, v)| format!("{k}:{v}"))
        .collect::<Vec<_>>()
        .join(",")
}

struct Target {
    vendor: String,
    kind: ProviderKind,
    model: String,
    key: String,
    base_url: Option<String>,
}

fn target() -> Target {
    let vendor = env_or("LOAD_VENDOR", "gemini");
    let (kind, key_var, default_model) = match vendor.as_str() {
        "gemini" => (
            ProviderKind::Gemini,
            "GEMINI_API_KEY",
            "gemini-3.5-flash-lite",
        ),
        "openai" => (ProviderKind::Openai, "OPENAI_API_KEY", "gpt-6-luna"),
        "anthropic" => (
            ProviderKind::Anthropic,
            "ANTHROPIC_API_KEY",
            "claude-haiku-5-5",
        ),
        other => panic!("LOAD_VENDOR {other:?}: expected gemini, openai or anthropic"),
    };
    let upper = vendor.to_uppercase();
    let key = env_or(key_var, "");
    assert!(!key.is_empty(), "{key_var} is not set");
    let base_url = Some(env_or(&format!("SMOKE_{upper}_BASE_URL"), "")).filter(|u| !u.is_empty());
    Target {
        model: env_or(&format!("SMOKE_{upper}_MODEL"), default_model),
        vendor,
        kind,
        key,
        base_url,
    }
}

#[derive(Debug, Clone, Copy)]
struct RoundSpec {
    callers: usize,
    calls: usize,
    max_tokens: u32,
    limiter: bool,
    stream: bool,
    repeat: usize,
}

async fn run_round(target: &Target, spec: RoundSpec) {
    let RoundSpec {
        callers,
        calls,
        max_tokens,
        limiter,
        stream,
        repeat,
    } = spec;
    let collector = Arc::new(Collector::default());
    let aimd = limiter.then(|| Arc::new(AimdLimiter::default()));
    let mut params = ProviderProfileParams::new(format!("load-{}", target.vendor), target.kind);
    if let Some(url) = &target.base_url {
        params = params.with_base_url(url.clone());
    }
    let profile = ProviderProfile::new(params).expect("profile");
    let credential = ProviderCredential::api_key(target.key.clone()).expect("credential");
    let options = ClientOptions {
        retry_policy: Arc::new(ResilientRetry::default()),
        observer: Some(collector.clone()),
        limiter: aimd.clone().map(|l| l as _),
        ..ClientOptions::default()
    };
    let chat = create_provider(profile, Some(credential), options)
        .expect("provider")
        .chat()
        .expect("a chat provider");

    let started = Instant::now();
    let mut tasks = Vec::with_capacity(callers);
    for caller in 0..callers {
        let chat = chat.clone();
        let model = target.model.clone();
        tasks.push(tokio::spawn(async move {
            let cancel = CancellationToken::new();
            for call in 0..calls {
                let request = LlmRequest::new(
                    &model,
                    vec![Message::user(format!(
                        "Caller {caller}, call {call}: reply with exactly the single word PONG."
                    ))],
                    max_tokens,
                );
                // The collector records the outcome; the error itself is not needed here.
                if stream {
                    if let Ok(chunks) = chat.dispatch_stream(request, &cancel).await {
                        let _ = collect_stream(chunks, |_| {}).await;
                    }
                } else {
                    let _ = chat.dispatch(request, &cancel).await;
                }
            }
        }));
    }
    for task in tasks {
        task.await.expect("caller task");
    }
    let wall = started.elapsed();

    let round = collector.0.lock().expect("collector lock");
    let limit = aimd.map_or_else(
        || "-".to_string(),
        |l| {
            let snap = l.snapshot(&CallInfo {
                operation: Operation::Dispatch,
                provider: format!("load-{}", target.vendor),
                provider_kind: target.kind,
                model: Some(target.model.clone()),
            });
            format!("{:.1}", snap.limit)
        },
    );
    println!(
        "[load] vendor={} model={} mode={} repeat={repeat} callers={callers} limiter={} \
         calls={}/{} ok={} errors={} \
         statuses={} retries={} retry_wait_ms={} call_ms[{}] attempt_ms[{}] queued_ms[{}]{} \
         limit_end={limit} wall_ms={}",
        target.vendor,
        target.model,
        if stream { "stream" } else { "unary" },
        if limiter { "aimd" } else { "none" },
        round.calls.len(),
        callers * calls,
        round.ok,
        counts(&round.errors),
        counts(&round.statuses),
        round.retries,
        round.retry_wait_ms,
        summary(&round.calls),
        summary(&round.attempt_ms),
        summary(&round.queued_ms),
        // A stream's time to its first output chunk: how long the vendor held the request.
        if stream {
            format!(" ttft_ms[{}]", summary(&round.ttft_ms))
        } else {
            String::new()
        },
        wall.as_millis(),
    );
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "opt-in live load probe (run via `python3 tck/live_load.py`)"]
async fn live_load_probe() {
    if std::env::var("LLM_CLIENT_LIVE_LOAD").as_deref() != Ok("1") {
        println!("Skipping live_load_probe: set LLM_CLIENT_LIVE_LOAD=1 (or run tck/live_load.py).");
        return;
    }
    let target = target();
    let pools: Vec<usize> = env_or("LOAD_CALLERS", "10,20,50")
        .split(',')
        .map(|n| {
            n.trim()
                .parse()
                .expect("LOAD_CALLERS: comma-separated numbers")
        })
        .collect();
    let calls: usize = env_or("LOAD_CALLS", "3")
        .parse()
        .expect("LOAD_CALLS: a number");
    let max_tokens: u32 = env_or("LOAD_MAX_TOKENS", "1024")
        .parse()
        .expect("LOAD_MAX_TOKENS: a number");
    let repeats: usize = env_or("LOAD_REPEATS", "1")
        .parse()
        .expect("LOAD_REPEATS: a number");
    assert!(repeats >= 1, "LOAD_REPEATS must be at least 1");
    let stream = env_or("LOAD_STREAM", "0") == "1";
    let modes: &[bool] = match env_or("LOAD_LIMITER", "both").as_str() {
        "none" => &[false],
        "aimd" => &[true],
        "both" => &[false, true],
        other => panic!("LOAD_LIMITER {other:?}: expected none, aimd or both"),
    };
    let pause = Duration::from_secs(env_or("LOAD_PAUSE_S", "20").parse().expect("LOAD_PAUSE_S"));

    let mut first = true;
    for &callers in &pools {
        for repeat in 1..=repeats {
            // Swap which mode goes first on every repeat, so a drift in the vendor's state between
            // two rounds does not always favour the same mode.
            let order: Vec<bool> = if repeat % 2 == 0 {
                modes.iter().rev().copied().collect()
            } else {
                modes.to_vec()
            };
            for limiter in order {
                if !first {
                    tokio::time::sleep(pause).await;
                }
                first = false;
                let spec = RoundSpec {
                    callers,
                    calls,
                    max_tokens,
                    limiter,
                    stream,
                    repeat,
                };
                run_round(&target, spec).await;
            }
        }
    }
}
