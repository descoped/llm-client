//! OpenTelemetry traces and metrics for [`descoped_llm_client`]. The names and rules are in
//! [`otel/README.md`](https://github.com/descoped/llm-client/blob/main/otel/README.md).
//!
//! ```no_run
//! use descoped_llm_client::ClientOptions;
//! use descoped_llm_client_otel::OpenTelemetryObserver;
//! use std::sync::Arc;
//!
//! // After the application has set its global tracer and meter provider.
//! let observer = OpenTelemetryObserver::new().with_provider_name("openai-compatible", "ollama");
//! let options = ClientOptions {
//!     observer: Some(Arc::new(observer)),
//!     ..ClientOptions::default()
//! };
//! # let _ = options;
//! ```

use descoped_llm_client::{
    AttemptEndEvent, CallEndEvent, CallOutcome, LlmObserver, Operation, ProviderKind, RetrySource,
};
use opentelemetry::global::{self, BoxedTracer, ObjectSafeTracerProvider};
use opentelemetry::metrics::{Counter, Histogram, Meter, MeterProvider};
use opentelemetry::trace::{Span, SpanBuilder, SpanKind, Status, Tracer};
use opentelemetry::{InstrumentationScope, KeyValue};
use std::collections::HashMap;
use std::time::{Duration, SystemTime};

const SCHEMA_URL: &str = "https://opentelemetry.io/schemas/semconv-genai-dev/0.1.0-dev";
// The buckets of the GenAI conventions stop at a minute; ours go on to the client's ten.
const GEN_AI_BUCKETS: [f64; 12] = [
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
];
const OWN_BUCKETS: [f64; 15] = [
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0,
];

// The buckets the conventions give the two metrics of embeddings.
const EMBEDDINGS_BUCKETS: [f64; 14] = [
    0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92,
];
const TOKEN_BUCKETS: [f64; 14] = [
    1.0,
    4.0,
    16.0,
    64.0,
    256.0,
    1024.0,
    4096.0,
    16_384.0,
    65_536.0,
    262_144.0,
    1_048_576.0,
    4_194_304.0,
    16_777_216.0,
    67_108_864.0,
];

/// An observer that reports every call as a span and as metrics. One instance serves any number of
/// providers and concurrent calls.
#[derive(Debug)]
pub struct OpenTelemetryObserver {
    provider_names: HashMap<String, String>,
    tracer: BoxedTracer,
    duration: Histogram<f64>,
    first_chunk: Histogram<f64>,
    input_tokens: Counter<u64>,
    output_tokens: Counter<u64>,
    cached_tokens: Counter<u64>,
    cache_write_tokens: Counter<u64>,
    web_searches: Counter<u64>,
    audio: Counter<f64>,
    embeddings_duration: Histogram<f64>,
    embeddings_tokens: Histogram<u64>,
    attempt_duration: Histogram<f64>,
    retry_delay: Histogram<f64>,
    limiter_wait: Histogram<f64>,
}

impl Default for OpenTelemetryObserver {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenTelemetryObserver {
    /// Reports to the application's global tracer and meter provider. Set them first: the observer
    /// keeps the ones it finds.
    #[must_use]
    pub fn new() -> Self {
        Self::with_providers(&global::tracer_provider(), &*global::meter_provider())
    }

    /// Reports to the given tracer and meter provider.
    #[must_use]
    pub fn with_providers(
        tracers: &dyn ObjectSafeTracerProvider,
        meters: &dyn MeterProvider,
    ) -> Self {
        let scope = InstrumentationScope::builder(env!("CARGO_PKG_NAME"))
            .with_version(env!("CARGO_PKG_VERSION"))
            .with_schema_url(SCHEMA_URL)
            .build();
        let meter = meters.meter_with_scope(scope.clone());
        Self {
            provider_names: HashMap::new(),
            tracer: BoxedTracer::new(tracers.boxed_tracer(scope)),
            duration: seconds_histogram(
                &meter,
                "gen_ai.client.inference.duration",
                &GEN_AI_BUCKETS,
                "Duration of a call, retries and the whole stream included.",
            ),
            first_chunk: seconds_histogram(
                &meter,
                "gen_ai.client.inference.time_to_first_chunk",
                &GEN_AI_BUCKETS,
                "Time from the start of a streaming call to its first output.",
            ),
            input_tokens: counter(
                &meter,
                "gen_ai.client.inference.usage.input_tokens",
                "{token}",
                "Input tokens used, cached tokens included.",
            ),
            output_tokens: counter(
                &meter,
                "gen_ai.client.inference.usage.output_tokens",
                "{token}",
                "Output tokens used, reasoning tokens included.",
            ),
            cached_tokens: counter(
                &meter,
                "gen_ai.client.inference.usage.cache_read.input_tokens",
                "{token}",
                "Input tokens served from the provider's cache.",
            ),
            cache_write_tokens: counter(
                &meter,
                "gen_ai.client.inference.usage.cache_creation.input_tokens",
                "{token}",
                "Input tokens written to the provider's cache.",
            ),
            web_searches: counter(
                &meter,
                "io.descoped.llm_client.web_searches",
                "{search}",
                "Web searches the provider ran.",
            ),
            audio: meter
                .f64_counter("io.descoped.llm_client.transcription.audio")
                .with_unit("s")
                .with_description("Length of the recordings transcribed.")
                .build(),
            embeddings_duration: seconds_histogram(
                &meter,
                "gen_ai.client.embeddings.duration",
                &EMBEDDINGS_BUCKETS,
                "Duration of an embeddings call, retries included.",
            ),
            embeddings_tokens: meter
                .u64_histogram("gen_ai.client.embeddings.operation.input_tokens")
                .with_unit("{token}")
                .with_description("Input tokens of an embeddings call.")
                .with_boundaries(TOKEN_BUCKETS.to_vec())
                .build(),
            attempt_duration: seconds_histogram(
                &meter,
                "io.descoped.llm_client.attempt.duration",
                &OWN_BUCKETS,
                "Duration of one HTTP attempt, until the response head or the failure.",
            ),
            retry_delay: seconds_histogram(
                &meter,
                "io.descoped.llm_client.retry.delay",
                &OWN_BUCKETS,
                "Wait before the next attempt, when an attempt is retried.",
            ),
            limiter_wait: seconds_histogram(
                &meter,
                "io.descoped.llm_client.limiter.wait",
                &OWN_BUCKETS,
                "Time an attempt waited for the limiter.",
            ),
        }
    }

    /// Gives the `gen_ai.provider.name` of a profile by its `id`, for an endpoint the kind alone does
    /// not name, such as a local server.
    #[must_use]
    pub fn with_provider_name(
        mut self,
        profile: impl Into<String>,
        name: impl Into<String>,
    ) -> Self {
        self.provider_names.insert(profile.into(), name.into());
        self
    }

    fn common(
        &self,
        operation: Operation,
        profile: &str,
        kind: ProviderKind,
        model: Option<&str>,
    ) -> Vec<KeyValue> {
        let provider = match self.provider_names.get(profile) {
            Some(name) => name.clone(),
            None => provider_name(profile, kind).to_owned(),
        };
        let mut attributes = vec![
            KeyValue::new("gen_ai.operation.name", operation_name(operation, kind)),
            KeyValue::new("gen_ai.provider.name", provider),
            KeyValue::new("io.descoped.llm_client.profile", profile.to_owned()),
        ];
        if let Some(model) = model {
            attributes.push(KeyValue::new("gen_ai.request.model", model.to_owned()));
        }
        attributes
    }

    fn span(&self, event: &CallEndEvent, mut attributes: Vec<KeyValue>, end: SystemTime) {
        let outcome = match event.outcome {
            CallOutcome::Ok => "ok",
            CallOutcome::Error => "error",
            CallOutcome::Abandoned => "abandoned",
        };
        attributes.push(KeyValue::new("io.descoped.llm_client.outcome", outcome));
        attributes.push(KeyValue::new(
            "io.descoped.llm_client.attempts",
            i64::from(event.attempts),
        ));
        if event.operation == Operation::DispatchStream {
            attributes.push(KeyValue::new("gen_ai.request.stream", true));
        }
        if let Some(ttft_ms) = event.ttft_ms {
            attributes.push(KeyValue::new(
                "gen_ai.response.time_to_first_chunk",
                seconds(ttft_ms),
            ));
        }
        if let Some(usage) = &event.usage {
            for (name, count) in [
                ("gen_ai.usage.input_tokens", usage.input_tokens),
                ("gen_ai.usage.output_tokens", usage.output_tokens),
                // The conventions want these two only above 0.
                (
                    "gen_ai.usage.cache_read.input_tokens",
                    usage.cached_tokens.filter(|&n| n > 0),
                ),
                (
                    "gen_ai.usage.cache_creation.input_tokens",
                    usage.cache_write_tokens.filter(|&n| n > 0),
                ),
            ] {
                if let Some(count) = count {
                    attributes.push(KeyValue::new(
                        name,
                        i64::try_from(count).unwrap_or(i64::MAX),
                    ));
                }
            }
        }
        if let Some(seconds) = event.audio_seconds {
            attributes.push(KeyValue::new(
                "io.descoped.llm_client.audio_seconds",
                seconds,
            ));
        }
        if let Some(kind) = event.error_kind {
            attributes.push(KeyValue::new("error.type", kind));
        }
        if let Some(phase) = event.timeout_phase {
            attributes.push(KeyValue::new("io.descoped.llm_client.timeout_phase", phase));
        }
        let operation = operation_name(event.operation, event.provider_kind);
        let name = match &event.model {
            Some(model) => format!("{operation} {model}"),
            None => operation.to_owned(),
        };
        let start = end
            .checked_sub(Duration::from_millis(event.duration_ms))
            .unwrap_or(end);
        let mut span = self.tracer.build(
            SpanBuilder::from_name(name)
                .with_kind(SpanKind::Client)
                .with_start_time(start)
                .with_attributes(attributes),
        );
        if event.outcome == CallOutcome::Error {
            span.set_status(Status::error(""));
        }
        span.end_with_timestamp(end);
    }

    fn measure_embeddings(&self, event: &CallEndEvent, attributes: &[KeyValue]) {
        let mut attributes = attributes.to_vec();
        if let Some(kind) = event.error_kind {
            attributes.push(KeyValue::new("error.type", kind));
        }
        self.embeddings_duration
            .record(seconds(event.duration_ms), &attributes);
        let tokens = event
            .usage
            .as_ref()
            .and_then(|usage| usage.input_tokens)
            .unwrap_or(0);
        self.embeddings_tokens.record(tokens, &attributes);
    }

    fn measure(&self, event: &CallEndEvent, attributes: &[KeyValue]) {
        match event.error_kind {
            Some(kind) => self.duration.record(
                seconds(event.duration_ms),
                &with(attributes, KeyValue::new("error.type", kind)),
            ),
            None => self.duration.record(seconds(event.duration_ms), attributes),
        }
        if let Some(ttft_ms) = event.ttft_ms {
            self.first_chunk.record(seconds(ttft_ms), attributes);
        }
        if let Some(seconds) = event.audio_seconds.filter(|&s| s > 0.0) {
            self.audio.add(seconds, attributes);
        }
        let Some(usage) = &event.usage else {
            return;
        };
        // A provider's count may hold image or audio tokens, and the events do not split them.
        let tokens = with(
            attributes,
            KeyValue::new("gen_ai.token.modality", "unknown"),
        );
        for (counter, count) in [
            (&self.input_tokens, usage.input_tokens),
            (&self.output_tokens, usage.output_tokens),
            (&self.cached_tokens, usage.cached_tokens),
            (&self.cache_write_tokens, usage.cache_write_tokens),
        ] {
            if let Some(count) = count.filter(|&n| n > 0) {
                counter.add(count, &tokens);
            }
        }
        if let Some(searches) = usage.web_search_requests.filter(|&n| n > 0) {
            self.web_searches.add(searches, attributes);
        }
    }
}

impl LlmObserver for OpenTelemetryObserver {
    fn on_attempt_end(&self, event: &AttemptEndEvent) {
        let attributes = self.common(
            event.operation,
            &event.provider,
            event.provider_kind,
            event.model.as_deref(),
        );
        let duration = seconds(event.duration_ms);
        match event.http_status {
            Some(status) => self.attempt_duration.record(
                duration,
                &with(
                    &attributes,
                    KeyValue::new("http.response.status_code", i64::from(status)),
                ),
            ),
            None => self.attempt_duration.record(duration, &attributes),
        }
        if let Some(retry) = event.retry {
            let source = match retry.source {
                RetrySource::RetryAfter => "retry_after",
                RetrySource::Backoff => "backoff",
            };
            self.retry_delay.record(
                seconds(retry.delay_ms),
                &with(
                    &attributes,
                    KeyValue::new("io.descoped.llm_client.retry.source", source),
                ),
            );
        }
        if let Some(queued_ms) = event.queued_ms {
            self.limiter_wait.record(seconds(queued_ms), &attributes);
        }
    }

    fn on_call_end(&self, event: &CallEndEvent) {
        let end = SystemTime::now();
        let attributes = self.common(
            event.operation,
            &event.provider,
            event.provider_kind,
            event.model.as_deref(),
        );
        self.span(event, attributes.clone(), end);
        match event.operation {
            Operation::Dispatch
            | Operation::DispatchStream
            | Operation::Transcribe
            | Operation::GenerateImage
            | Operation::GenerateSpeech
            | Operation::GenerateSpeechStream
            | Operation::Decide => {
                self.measure(event, &attributes);
            }
            Operation::Embed => self.measure_embeddings(event, &attributes),
            Operation::ListModels => {}
        }
    }
}

fn operation_name(operation: Operation, kind: ProviderKind) -> &'static str {
    match operation {
        Operation::Dispatch | Operation::DispatchStream => {
            if kind == ProviderKind::Gemini {
                "generate_content"
            } else {
                "chat"
            }
        }
        Operation::Embed => "embeddings",
        Operation::Transcribe => {
            if kind == ProviderKind::Gemini {
                "generate_content"
            } else {
                "transcription"
            }
        }
        Operation::GenerateImage => {
            if kind == ProviderKind::Gemini {
                "generate_content"
            } else {
                "image_generation"
            }
        }
        Operation::GenerateSpeech | Operation::GenerateSpeechStream => {
            if kind == ProviderKind::Gemini {
                "generate_content"
            } else {
                "speech_generation"
            }
        }
        Operation::Decide => "decision",
        Operation::ListModels => "list_models",
    }
}

fn provider_name(profile: &str, kind: ProviderKind) -> &'static str {
    match kind {
        ProviderKind::Openai => "openai",
        ProviderKind::OpenaiCompatible if profile == "azure-openai" => "azure.ai.openai",
        ProviderKind::OpenaiCompatible => "openai_compatible",
        ProviderKind::Gemini if profile == "gemini-vertex" => "gcp.vertex_ai",
        ProviderKind::Gemini => "gcp.gemini",
        ProviderKind::Anthropic => "anthropic",
        ProviderKind::Openrouter => "openrouter",
        ProviderKind::SystemOne => "system_one",
    }
}

#[allow(clippy::cast_precision_loss)] // whole milliseconds, exact for 285,000 years
fn seconds(ms: u64) -> f64 {
    ms as f64 / 1000.0
}

fn with(attributes: &[KeyValue], more: KeyValue) -> Vec<KeyValue> {
    let mut all = Vec::with_capacity(attributes.len() + 1);
    all.extend_from_slice(attributes);
    all.push(more);
    all
}

fn seconds_histogram(
    meter: &Meter,
    name: &'static str,
    buckets: &[f64],
    description: &'static str,
) -> Histogram<f64> {
    meter
        .f64_histogram(name)
        .with_unit("s")
        .with_description(description)
        .with_boundaries(buckets.to_vec())
        .build()
}

fn counter(
    meter: &Meter,
    name: &'static str,
    unit: &'static str,
    description: &'static str,
) -> Counter<u64> {
    meter
        .u64_counter(name)
        .with_unit(unit)
        .with_description(description)
        .build()
}
