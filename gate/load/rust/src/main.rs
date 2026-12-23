//! The load check's client in Rust. README.md says what every client does.

use std::{collections::BTreeMap, io::Read as _, sync::Arc};

use descoped_llm_client::{
    CancellationToken, ClientOptions, LlmProviderError, LlmRequest, Message, NoRetry, Provider,
    StreamingChunk, collect_stream, openai_compatible_with,
};
use tokio_stream::StreamExt as _;

async fn call(provider: &dyn Provider, scenario: &str) -> Result<&'static str, LlmProviderError> {
    let cancel = CancellationToken::new();
    let chat = provider.chat().expect("the provider has a chat");
    let request = LlmRequest::new("m", vec![Message::user("a")], 16);
    if ["unary", "sequential", "refused"].contains(&scenario) {
        chat.dispatch(request, &cancel).await?;
        return Ok("ok");
    }
    let mut stream = chat.dispatch_stream(request, &cancel).await?;
    if scenario == "stream" {
        collect_stream(stream, |_| {}).await?;
        return Ok("ok");
    }
    while let Some(chunk) = stream.next().await {
        if let StreamingChunk::TextDelta { .. } = chunk? {
            match scenario {
                "close" => return Ok("closed"), // returning drops the stream
                "cancel" => cancel.cancel(),
                _ => {}
            }
        }
    }
    Ok("ok")
}

async fn outcome(provider: Arc<dyn Provider>, scenario: String) -> String {
    match call(provider.as_ref(), &scenario).await {
        Ok(result) => result.to_owned(),
        Err(error) => error.kind_str().to_owned(),
    }
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let authority = std::fs::read_to_string(&args[2]).expect("the authority is readable");
    let mut providers = Vec::new();
    for item in &args[3..] {
        let (scenario, calls) = item.split_once(':').expect("scenario:calls");
        let calls: usize = calls.parse().expect("a number of calls");
        let options = ClientOptions {
            trust_anchors_pem: Some(authority.clone()),
            retry_policy: Arc::new(NoRetry),
            ..ClientOptions::default()
        };
        let url = format!("{}/rust/{scenario}", args[1]);
        let provider = openai_compatible_with(url, None, options).expect("a provider");
        providers.push(provider.clone());

        let mut outcomes = BTreeMap::<String, usize>::new();
        let mut running = Vec::new();
        for i in 0..calls {
            let one = tokio::spawn(outcome(provider.clone(), scenario.to_owned()));
            if i == 0 || scenario == "sequential" {
                *outcomes.entry(one.await.expect("no panic")).or_default() += 1;
            } else {
                running.push(one);
            }
        }
        for one in running {
            *outcomes.entry(one.await.expect("no panic")).or_default() += 1;
        }
        println!(
            "{}",
            serde_json::json!({ "scenario": scenario, "outcomes": outcomes })
        );
    }
    println!("done");
    std::io::stdin()
        .read_to_end(&mut Vec::new())
        .expect("stdin ends");
}
