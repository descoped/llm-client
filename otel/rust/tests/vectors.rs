//! Runs `otel/vectors.json`: observer events in, spans and measurements out.

use descoped_llm_client::{
    AttemptEndEvent, CallEndEvent, CallOutcome, LlmObserver, Operation, RetrySource, RetryWait,
};
use descoped_llm_client_otel::OpenTelemetryObserver;
use opentelemetry::metrics::{
    Counter, Histogram, HistogramBuilder, InstrumentBuilder, InstrumentProvider, Meter,
    MeterProvider, SyncInstrument,
};
use opentelemetry::trace::{SpanKind, Status};
use opentelemetry::{InstrumentationScope, KeyValue, Value as OtelValue};
use opentelemetry_sdk::trace::{InMemorySpanExporter, SdkTracerProvider};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

type Log = Arc<Mutex<Vec<Value>>>;

/// Keeps every single measurement, in order, where the SDK would add them up.
#[derive(Clone, Default)]
struct Recorder(Log);

struct Instrument {
    log: Log,
    kind: &'static str,
    name: String,
    unit: String,
}

impl<T: serde::Serialize + Send> SyncInstrument<T> for Instrument {
    fn measure(&self, value: T, attributes: &[KeyValue]) {
        self.log.lock().unwrap().push(json!({
            "name": self.name,
            "instrument": self.kind,
            "unit": self.unit,
            "value": value,
            "attributes": object(attributes),
        }));
    }
}

impl InstrumentProvider for Recorder {
    fn u64_counter(&self, b: InstrumentBuilder<'_, Counter<u64>>) -> Counter<u64> {
        Counter::new(Arc::new(Instrument {
            log: self.0.clone(),
            kind: "counter",
            name: b.name.into_owned(),
            unit: b.unit.unwrap_or_default().into_owned(),
        }))
    }

    fn f64_counter(&self, b: InstrumentBuilder<'_, Counter<f64>>) -> Counter<f64> {
        Counter::new(Arc::new(Instrument {
            log: self.0.clone(),
            kind: "counter",
            name: b.name.into_owned(),
            unit: b.unit.unwrap_or_default().into_owned(),
        }))
    }

    fn f64_histogram(&self, b: HistogramBuilder<'_, Histogram<f64>>) -> Histogram<f64> {
        Histogram::new(Arc::new(Instrument {
            log: self.0.clone(),
            kind: "histogram",
            name: b.name.into_owned(),
            unit: b.unit.unwrap_or_default().into_owned(),
        }))
    }

    fn u64_histogram(&self, b: HistogramBuilder<'_, Histogram<u64>>) -> Histogram<u64> {
        Histogram::new(Arc::new(Instrument {
            log: self.0.clone(),
            kind: "histogram",
            name: b.name.into_owned(),
            unit: b.unit.unwrap_or_default().into_owned(),
        }))
    }
}

impl MeterProvider for Recorder {
    fn meter_with_scope(&self, _: InstrumentationScope) -> Meter {
        Meter::new(Arc::new(self.clone()))
    }
}

fn object(attributes: &[KeyValue]) -> Value {
    let fields: Map<String, Value> = attributes
        .iter()
        .map(|a| {
            let value = match &a.value {
                OtelValue::Bool(v) => json!(v),
                OtelValue::I64(v) => json!(v),
                OtelValue::F64(v) => json!(v),
                other => json!(other.as_str()),
            };
            (a.key.to_string(), value)
        })
        .collect();
    assert_eq!(fields.len(), attributes.len(), "an attribute given twice");
    Value::Object(fields)
}

fn text(e: &Value, key: &str) -> Option<String> {
    e.get(key).map(|v| v.as_str().unwrap().to_owned())
}

fn leaked(e: &Value, key: &str) -> Option<&'static str> {
    text(e, key).map(|s| &*Box::leak(s.into_boxed_str()))
}

fn number(e: &Value, key: &str) -> Option<u64> {
    e.get(key).map(|v| v.as_u64().unwrap())
}

fn operation(e: &Value) -> Operation {
    match e["operation"].as_str().unwrap() {
        "dispatch" => Operation::Dispatch,
        "dispatch_stream" => Operation::DispatchStream,
        "transcribe" => Operation::Transcribe,
        "generate_image" => Operation::GenerateImage,
        "generate_speech" => Operation::GenerateSpeech,
        "generate_speech_stream" => Operation::GenerateSpeechStream,
        "list_models" => Operation::ListModels,
        "embed" => Operation::Embed,
        "decide" => Operation::Decide,
        other => panic!("operation {other}"),
    }
}

fn attempt_end(e: &Value) -> AttemptEndEvent {
    AttemptEndEvent {
        call_id: number(e, "call_id").unwrap(),
        operation: operation(e),
        provider: text(e, "provider").unwrap(),
        provider_kind: serde_json::from_value(e["provider_kind"].clone()).unwrap(),
        model: text(e, "model"),
        attempt: u32::try_from(number(e, "attempt").unwrap()).unwrap(),
        http_status: number(e, "http_status").map(|n| u16::try_from(n).unwrap()),
        duration_ms: number(e, "duration_ms").unwrap(),
        safe_headers: BTreeMap::new(),
        retry: e.get("retry").map(|r| RetryWait {
            delay_ms: number(r, "delay_ms").unwrap(),
            source: match r["source"].as_str().unwrap() {
                "retry_after" => RetrySource::RetryAfter,
                "backoff" => RetrySource::Backoff,
                other => panic!("source {other}"),
            },
        }),
        queued_ms: number(e, "queued_ms"),
    }
}

fn call_end(e: &Value) -> CallEndEvent {
    CallEndEvent {
        call_id: number(e, "call_id").unwrap(),
        operation: operation(e),
        provider: text(e, "provider").unwrap(),
        provider_kind: serde_json::from_value(e["provider_kind"].clone()).unwrap(),
        model: text(e, "model"),
        outcome: match e["outcome"].as_str().unwrap() {
            "ok" => CallOutcome::Ok,
            "error" => CallOutcome::Error,
            "abandoned" => CallOutcome::Abandoned,
            other => panic!("outcome {other}"),
        },
        duration_ms: number(e, "duration_ms").unwrap(),
        attempts: u32::try_from(number(e, "attempts").unwrap()).unwrap(),
        ttft_ms: number(e, "ttft_ms"),
        usage: e
            .get("usage")
            .map(|u| serde_json::from_value(u.clone()).unwrap()),
        audio_seconds: e.get("audio_seconds").and_then(Value::as_f64),
        error_kind: leaked(e, "error_kind"),
        timeout_phase: leaked(e, "timeout_phase"),
    }
}

#[test]
fn vectors() {
    let vectors: Value = serde_json::from_str(include_str!("../../vectors.json")).unwrap();
    let cases = vectors["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let exporter = InMemorySpanExporter::default();
        let tracers = SdkTracerProvider::builder()
            .with_simple_exporter(exporter.clone())
            .build();
        let meters = Recorder::default();
        let mut observer = OpenTelemetryObserver::with_providers(&tracers, &meters);
        if let Some(names) = case.get("provider_names") {
            for (profile, name) in names.as_object().unwrap() {
                observer = observer.with_provider_name(profile, name.as_str().unwrap());
            }
        }
        for event in case["events"].as_array().unwrap() {
            if let Some(e) = event.get("attempt_end") {
                observer.on_attempt_end(&attempt_end(e));
            } else {
                observer.on_call_end(&call_end(&event["call_end"]));
            }
        }
        let spans: Vec<Value> = exporter
            .get_finished_spans()
            .unwrap()
            .iter()
            .map(|span| {
                let duration = span.end_time.duration_since(span.start_time).unwrap();
                json!({
                    "name": span.name,
                    "kind": if span.span_kind == SpanKind::Client { "client" } else { "other" },
                    "status": match span.status {
                        Status::Unset => "unset",
                        Status::Error { .. } => "error",
                        Status::Ok => "ok",
                    },
                    "duration_seconds": duration.as_secs_f64(),
                    "attributes": object(&span.attributes),
                })
            })
            .collect();
        assert_eq!(json!(spans), case["expected"]["spans"], "{id}: spans");
        assert_eq!(
            json!(*meters.0.lock().unwrap()),
            case["expected"]["measurements"],
            "{id}: measurements"
        );
    }
}
