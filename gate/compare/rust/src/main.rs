//! The comparison's client in Rust. README.md says what every client does.

use std::{
    fs::File,
    io::{BufRead as _, BufReader},
    sync::{Arc, Mutex},
};

use descoped_llm_client::{
    AttemptEndEvent, CallEndEvent, CancellationToken, ClientOptions, LlmObserver, LlmProviderError,
    NoRetry, ProviderCredential, ProviderProfile, ProviderProfileParams, collect_stream,
    create_provider,
};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tokio_stream::StreamExt as _;

/// What one case reports besides its result.
#[derive(Debug, Default)]
struct Seen {
    chunks: Mutex<Vec<Value>>,
    events: Mutex<Vec<Value>>,
}

impl LlmObserver for Seen {
    fn on_attempt_end(&self, event: &AttemptEndEvent) {
        self.events.lock().unwrap().push(json!(event));
    }

    fn on_call_end(&self, event: &CallEndEvent) {
        self.events.lock().unwrap().push(json!(event));
    }
}

fn decoded<T: DeserializeOwned>(request: &Value) -> Result<T, LlmProviderError> {
    serde_json::from_value(request.clone())
        .map_err(|error| LlmProviderError::configuration(error.to_string()))
}

async fn call(case: &Value, url: &str, seen: Arc<Seen>) -> Result<Value, LlmProviderError> {
    let profile = &case["profile"];
    let text = |key: &str| profile[key].as_str().map(str::to_owned);
    let id = case["id"].as_str().expect("an id");
    let suffix = text("base_url_suffix").unwrap_or_default();
    let mut params = ProviderProfileParams::new(
        text("id").expect("a profile id"),
        serde_json::from_value(profile["kind"].clone()).expect("a kind"),
    )
    .with_base_url(format!("{url}/{id}{suffix}"));
    params.api_version = text("api_version");
    params.deployment = text("deployment");
    params.reasoning_field = serde_json::from_value(profile["reasoning_field"].clone()).unwrap();
    let credential = case["key"].as_str().map(ProviderCredential::api_key).transpose()?;
    let options = ClientOptions {
        observer: Some(seen.clone()),
        retry_policy: Arc::new(NoRetry),
        ..ClientOptions::default()
    };
    let profile = ProviderProfile::new(params).expect("a valid profile");
    let provider = create_provider(profile, credential, options)?;
    let none = CancellationToken::new();
    let request = &case["request"];
    let keep = |chunk: Value| seen.chunks.lock().unwrap().push(chunk);
    Ok(match case["operation"].as_str().expect("an operation") {
        "unary" => {
            let request = decoded(request)?;
            json!(provider.chat().unwrap().dispatch(request, &none).await?)
        }
        "stream" => {
            let request = decoded(request)?;
            let stream = provider.chat().unwrap().dispatch_stream(request, &none).await?;
            json!(collect_stream(stream, |chunk| keep(json!(chunk))).await?)
        }
        "embed" => {
            let request = decoded(request)?;
            json!(provider.embedder().unwrap().embed(request, &none).await?)
        }
        "decide" => {
            let request = decoded(request)?;
            json!(provider.decider().unwrap().decide(request, &none).await?)
        }
        "transcribe" => {
            let request = decoded(request)?;
            json!(provider.transcriber().unwrap().transcribe(request, &none).await?)
        }
        "generate_image" => {
            let request = decoded(request)?;
            json!(provider.image_generator().unwrap().generate_image(request, &none).await?)
        }
        "generate_speech" => {
            let request = decoded(request)?;
            json!(provider.speech_generator().unwrap().generate_speech(request, &none).await?)
        }
        "generate_speech_stream" => {
            let request = decoded(request)?;
            let speech = provider.speech_generator().unwrap();
            let mut stream = speech.generate_speech_stream(request, &none).await?;
            while let Some(chunk) = stream.next().await {
                keep(json!(chunk?));
            }
            Value::Null
        }
        "list_models" => json!(provider.list_models(&none).await?),
        other => panic!("unknown operation {other}"),
    })
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cases = BufReader::new(File::open(&args[2]).expect("the cases are readable"));
    for line in cases.lines() {
        let case: Value = serde_json::from_str(&line.unwrap()).expect("a case");
        let seen = Arc::new(Seen::default());
        let task = {
            let (case, url, seen) = (case.clone(), args[1].clone(), seen.clone());
            tokio::spawn(async move { call(&case, &url, seen).await })
        };
        let mut report = match task.await {
            Ok(Ok(result)) => json!({"result": result}),
            Ok(Err(error)) => json!({"error": error}),
            Err(panic) => json!({"crash": panic.to_string()}),
        };
        report["id"] = case["id"].clone();
        report["chunks"] = json!(*seen.chunks.lock().unwrap());
        report["events"] = json!(*seen.events.lock().unwrap());
        println!("{report}");
    }
}
