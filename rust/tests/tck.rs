use descoped_llm_client::CancellationToken;
use descoped_llm_client::adapters::{
    anthropic, azure_openai, create_provider, gemini, gemini_vertex, openai, openai_compatible,
    openrouter,
};
use descoped_llm_client::aggregator::StreamAggregator;
use descoped_llm_client::cassette::{
    CassetteEntry, LlmCassette, RecordingProvider, ReplayProvider, jcs_canonicalize, request_digest,
};
use descoped_llm_client::credential::{ProviderAuthMode, ProviderCredential};
use descoped_llm_client::decision::{
    Answer, DecisionCapabilities, DecisionRequest, DecisionResponse, DecisionState, Question,
    QuestionType, StatePart, check_decision_request, parse_decision,
};
use descoped_llm_client::error::{
    AggregatorError, CoercionError, LlmProviderError, ModelRouteError, ProfileError,
    UpstreamTimeoutPhase,
};
use descoped_llm_client::profile::{ProviderKind, ProviderProfile, ProviderProfileParams};
use descoped_llm_client::provider::{ChunkStream, ClientOptions, Provider, collect_stream};
use descoped_llm_client::routing::{
    reconcile_catalog, refuse_ambiguous_routes, resolve_model_route,
};
use descoped_llm_client::schema::{
    coerce_via_tool_use, extract_coerced_response, is_strict_conformant, validate_dialect,
};
use descoped_llm_client::sse::{SseEvent, SseParseError, SseParser};
use descoped_llm_client::types::{
    ChatCapability, ContentBlock, EmbeddingRequest, EmbeddingResponse, FinishReason, ImageRequest,
    ImageResponse, LlmRequest, LlmResponse, MediaSource, Message, ModelInfo, ModelSpec,
    ProviderTool, ReasoningEffort, ResponseFormat, SafetyCategory, SpeechChunk, SpeechRequest,
    SpeechResponse, StreamingChunk, ToolChoice, TranscriptionRequest, TranscriptionResponse,
};
use descoped_llm_client::{
    Admission, AimdCore, AimdKey, AimdLimiter, AimdParams, AttemptEndEvent, AttemptOutcome,
    CallEndEvent, CallInfo, Limiter, LlmObserver, NoRetry, Operation, Permit, RateLimitReason,
    RateLimitRetry, ResilientRetry, RetryBudgetParams, RetryContext, RetryDecision, RetryParams,
    RetryPolicy, RetrySource, TokenUsage,
};
use descoped_llm_client::{ClientIdentity, TraceContext, TraceContextSource};
use descoped_llm_client::{
    body_delay_hint, capture_safe_headers, parse_delay_hint, rate_limit_reason,
};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fmt::Debug;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::{Duration, UNIX_EPOCH};
use tokio_stream::StreamExt;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("rust/ parent is repo root")
        .to_path_buf()
}

fn load_json(path: &Path) -> Value {
    let raw =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

struct TckServerGuard {
    child: Child,
    base_url: String,
}

impl TckServerGuard {
    fn start(root: &Path) -> Self {
        let manifest = root.join("tck/server/Cargo.toml");
        // Once for all tests: a second build may replace the binary while another test starts it.
        static BUILD: Once = Once::new();
        BUILD.call_once(|| {
            let build = Command::new("cargo")
                .args(["build", "--locked", "--quiet", "--manifest-path"])
                .arg(&manifest)
                .status()
                .expect("invoke cargo build for tck/server");
            assert!(build.success(), "tck/server build failed");
        });

        let bin = root.join("tck/server/target/debug/llm-client-tck-server");
        // Fall back to `cargo run --locked --quiet` if a shared CARGO_TARGET_DIR moved the binary.
        let mut child = if bin.is_file() {
            Command::new(&bin)
                .args(["--wire-dir"])
                .arg(root.join("tck/wire"))
                .args(["--port", "0"])
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .expect("spawn tck-server binary")
        } else {
            Command::new("cargo")
                .args(["run", "--locked", "--quiet", "--manifest-path"])
                .arg(&manifest)
                .args(["--", "--wire-dir"])
                .arg(root.join("tck/wire"))
                .args(["--port", "0"])
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .expect("spawn tck-server via cargo run")
        };

        let stdout = child.stdout.take().expect("tck-server stdout");
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        reader.read_line(&mut line).expect("read TCK_SERVER_URL");
        let url = line
            .trim()
            .strip_prefix("TCK_SERVER_URL=")
            .unwrap_or_else(|| panic!("unexpected tck-server startup line: {line:?}"))
            .to_string();

        Self {
            child,
            base_url: url,
        }
    }
}

impl Drop for TckServerGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Gives the request's MCP servers the credentials the scenario names (`mcp_authorization`),
/// which the JSON form of a request cannot hold.
fn set_mcp_authorization(request: &mut LlmRequest, auth: Option<&Value>) -> Result<(), String> {
    let Some(auth) = auth.and_then(Value::as_object) else {
        return Ok(());
    };
    for (name, value) in auth {
        let server = request
            .provider_tools
            .iter_mut()
            .find_map(|tool| match tool {
                ProviderTool::Mcp(mcp) => mcp.servers.iter_mut().find(|s| &s.name == name),
                _ => None,
            })
            .ok_or_else(|| format!("mcp_authorization names no server '{name}'"))?;
        server.authorization =
            Some(parse_credential(value).map_err(|e| format!("mcp_authorization: {e}"))?);
    }
    Ok(())
}

fn parse_credential(val: &Value) -> Result<ProviderCredential, LlmProviderError> {
    match val.get("kind").and_then(Value::as_str) {
        Some("api_key") => ProviderCredential::api_key(val["key"].as_str().unwrap_or("")),
        Some("oauth_bearer") => {
            ProviderCredential::oauth_bearer(val["token"].as_str().unwrap_or(""))
        }
        Some("gcp_adc") => ProviderCredential::gcp_adc(
            val["project"].as_str().unwrap_or(""),
            val["location"].as_str().unwrap_or(""),
            val.get("access_token")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
        ),
        other => Err(LlmProviderError::configuration(format!(
            "unknown credential kind: {other:?}"
        ))),
    }
}

fn run_profile_vectors(root: &Path, passed: &mut Vec<String>, failed: &mut Vec<String>) {
    let doc = load_json(&root.join("tck/vectors/profile-validation.json"));
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        let res = ProviderProfile::from_json_value(&case["input"]);
        let exp = &case["expected"];
        let ok = if exp["ok"].as_bool().unwrap() {
            match res {
                Ok(p) => serde_json::to_value(&p).unwrap() == exp["normalized"],
                Err(e) => {
                    eprintln!("{id}: expected ok, got {e:?}");
                    false
                }
            }
        } else {
            match res {
                Ok(p) => {
                    eprintln!("{id}: expected error, got ok {p:?}");
                    false
                }
                Err(e) => {
                    let kind_ok = e.kind_str() == exp["error_kind"].as_str().unwrap();
                    let field_ok = match exp.get("field").and_then(Value::as_str) {
                        Some(f) => match &e {
                            ProfileError::UnknownField { field }
                            | ProfileError::FieldNotHonoured { field, .. } => field == f,
                            ProfileError::InvalidId { .. }
                            | ProfileError::MissingBaseUrl { .. }
                            | ProfileError::InvalidBaseUrl { .. }
                            | ProfileError::InsecureBaseUrl { .. }
                            | ProfileError::InvalidAzureConfig { .. } => false,
                        },
                        None => true,
                    };
                    if !kind_ok || !field_ok {
                        eprintln!("{id}: error mismatch: got {e:?}, expected {exp}");
                    }
                    kind_ok && field_ok
                }
            }
        };
        if ok {
            passed.push(id);
        } else {
            failed.push(id);
        }
    }
}

fn run_credential_vectors(root: &Path, passed: &mut Vec<String>, failed: &mut Vec<String>) {
    let doc = load_json(&root.join("tck/vectors/credential-redaction.json"));
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        let exp = &case["expected"];
        let ok = if let Some(pk_val) = case.get("provider_kind") {
            let kind: ProviderKind = serde_json::from_value(pk_val.clone()).unwrap();
            let cred = if case["credential"].is_null() {
                None
            } else {
                Some(parse_credential(&case["credential"]).unwrap())
            };
            let profile = ProviderProfile::new(ProviderProfileParams {
                id: "tck-cred-check".into(),
                kind,
                base_url: match case.get("base_url").and_then(Value::as_str) {
                    Some(url) => Some(url.into()),
                    None if kind == ProviderKind::OpenaiCompatible => {
                        Some("https://example.com".into())
                    }
                    None => None,
                },
                api_version: case
                    .get("api_version")
                    .and_then(Value::as_str)
                    .map(String::from),
                deployment: case
                    .get("deployment")
                    .and_then(Value::as_str)
                    .map(String::from),
                serves: vec![],
                reasoning_field: None,
            })
            .unwrap();
            let mut options = ClientOptions::default();
            if let Some(co) = case.get("client_options") {
                options.openrouter_referer = co["openrouter_referer"].as_str().map(String::from);
                options.openrouter_title = co["openrouter_title"].as_str().map(String::from);
            }
            match create_provider(profile, cred, options) {
                Err(e) => {
                    !exp["ok"].as_bool().unwrap()
                        && e.kind_str() == exp["error_kind"].as_str().unwrap()
                        && refusal_hides_secret(&e, exp)
                }
                Ok(_) => exp["ok"].as_bool().unwrap(),
            }
        } else if exp["ok"].as_bool().unwrap() {
            match parse_credential(&case["credential"]) {
                Ok(cred) => {
                    let dbg = format!("{cred:?}");
                    let disp = format!("{cred}");
                    let secret = exp["must_not_contain"].as_str().unwrap();
                    let expected_redacted = exp["redacted_string"].as_str().unwrap();
                    cred.auth_mode().as_str() == exp["auth_mode"].as_str().unwrap()
                        && dbg == expected_redacted
                        && disp == expected_redacted
                        && !dbg.contains(secret)
                        && !disp.contains(secret)
                }
                Err(_) => false,
            }
        } else {
            match parse_credential(&case["credential"]) {
                Err(e) => {
                    e.kind_str() == exp["error_kind"].as_str().unwrap()
                        && refusal_hides_secret(&e, exp)
                }
                Ok(_) => false,
            }
        };
        if ok {
            passed.push(id);
        } else {
            eprintln!("FAIL {id}");
            failed.push(id);
        }
    }
}

/// Trust anchors and client identity (spec §6.6): what a provider is built from, and what is refused.
fn run_client_tls_vectors(root: &Path, passed: &mut Vec<String>, failed: &mut Vec<String>) {
    let doc = load_json(&root.join("tck/vectors/client-tls.json"));
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        match check_client_tls_case(case) {
            Ok(()) => passed.push(id),
            Err(message) => {
                eprintln!("FAIL {id}: {message}");
                failed.push(id);
            }
        }
    }
}

fn check_client_tls_case(case: &Value) -> Result<(), String> {
    let exp = &case["expected"];
    let mut printed = String::new();
    let built = (|| {
        let mut options = ClientOptions {
            trust_anchors_pem: case["trust_anchors_pem"].as_str().map(ToOwned::to_owned),
            ..ClientOptions::default()
        };
        if let Some(pem) = case.get("client_identity") {
            let identity = ClientIdentity::new(
                pem["certificate_chain_pem"].as_str().unwrap(),
                pem["private_key_pem"].as_str().unwrap(),
            )?;
            if let Some(redacted) = exp["redacted_string"].as_str() {
                assert_eq!(identity.to_string(), redacted);
            }
            printed = format!("{identity} {identity:?}");
            options.client_identity = Some(identity);
        }
        printed.push_str(&format!("{options:?}"));
        let profile = ProviderProfile::new(
            ProviderProfileParams::new("gateway", ProviderKind::OpenaiCompatible)
                .with_base_url(case["base_url"].as_str().unwrap()),
        )
        .map_err(|e| LlmProviderError::internal(e.to_string()))?;
        create_provider(profile, Some(ProviderCredential::api_key("key")?), options).map(|_| ())
    })();
    match built {
        Ok(()) if exp["ok"] != true => return Err("expected an error".into()),
        Ok(()) => {}
        Err(e) => {
            if exp["ok"] == true || e.kind_str() != exp["error_kind"].as_str().unwrap() {
                return Err(format!("{e:?}"));
            }
            printed = format!("{e} {e:?}");
        }
    }
    match exp["must_not_contain"].as_str() {
        Some(secret) if printed.contains(secret) => Err("the secret shows".into()),
        _ => Ok(()),
    }
}

/// A refused credential's error must not echo the secret in its display or debug text.
fn refusal_hides_secret(e: &LlmProviderError, exp: &Value) -> bool {
    match exp.get("must_not_contain").and_then(Value::as_str) {
        Some(secret) => !format!("{e}").contains(secret) && !format!("{e:?}").contains(secret),
        None => true,
    }
}

fn run_reconcile_vectors(root: &Path, passed: &mut Vec<String>, failed: &mut Vec<String>) {
    let doc = load_json(&root.join("tck/vectors/catalog-reconciliation.json"));
    let catalog: Vec<ModelSpec> = serde_json::from_value(doc["catalog"].clone()).unwrap();
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        let kind: ProviderKind = serde_json::from_value(case["kind"].clone()).unwrap();
        let listed: Vec<ModelInfo> = case["listed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| ModelInfo {
                id: i.as_str().unwrap().to_string(),
                ..ModelInfo::default()
            })
            .collect();
        let got = reconcile_catalog(kind, &catalog, &listed);
        let exp = &case["expected"];
        let uncataloged: Vec<String> = serde_json::from_value(exp["uncataloged"].clone()).unwrap();
        let unlisted: Vec<String> = serde_json::from_value(exp["unlisted"].clone()).unwrap();
        if got.uncataloged == uncataloged && got.unlisted == unlisted {
            passed.push(id);
        } else {
            eprintln!("FAIL {id}");
            failed.push(id);
        }
    }
}

fn run_routing_vectors(root: &Path, passed: &mut Vec<String>, failed: &mut Vec<String>) {
    let doc = load_json(&root.join("tck/vectors/model-routing.json"));
    let catalog: Vec<ModelSpec> = serde_json::from_value(doc["catalog"].clone()).unwrap();
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        let profiles: Vec<ProviderProfile> = case["profiles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| ProviderProfile::from_json_value(p).unwrap())
            .collect();
        let res = match case["operation"].as_str().unwrap_or("resolve_model_route") {
            "resolve_model_route" => {
                resolve_model_route(case["model"].as_str().unwrap(), &catalog, &profiles).map(Some)
            }
            "refuse_ambiguous_routes" => {
                refuse_ambiguous_routes(&catalog, &profiles).map(|()| None)
            }
            other => panic!("unknown model-routing operation '{other}' in {id}"),
        };
        let exp = &case["expected"];
        let ok = if exp["ok"].as_bool().unwrap() {
            match res {
                Ok(Some(r)) => {
                    r.profile_id == exp["profile_id"].as_str().unwrap()
                        && r.canonical_model == exp["canonical_model"].as_str().unwrap()
                }
                Ok(None) => exp.get("profile_id").is_none(),
                Err(_) => false,
            }
        } else {
            match res {
                Err(e) => {
                    let kind_ok = e.kind_str() == exp["error_kind"].as_str().unwrap();
                    let detail_ok = match &e {
                        ModelRouteError::NotInCatalog { model } => {
                            model == exp["model"].as_str().unwrap()
                        }
                        ModelRouteError::NoConfiguredProvider { model, providers } => {
                            let exp_p: Vec<String> =
                                serde_json::from_value(exp["providers"].clone()).unwrap();
                            model == exp["model"].as_str().unwrap() && providers == &exp_p
                        }
                        ModelRouteError::AmbiguousProvider { model, profiles } => {
                            let exp_p: Vec<String> =
                                serde_json::from_value(exp["profiles"].clone()).unwrap();
                            model == exp["model"].as_str().unwrap() && profiles == &exp_p
                        }
                    };
                    kind_ok && detail_ok
                }
                Ok(_) => false,
            }
        };
        if ok {
            passed.push(id);
        } else {
            eprintln!("FAIL {id}");
            failed.push(id);
        }
    }
}

fn run_sse_vectors(root: &Path, passed: &mut Vec<String>, failed: &mut Vec<String>) {
    let doc = load_json(&root.join("tck/vectors/sse-parser.json"));
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        let exp = &case["expected"];
        let expect_ok = exp["ok"].as_bool().unwrap();
        let mut parser = SseParser::new();
        // A generated case is fed in fixed pushes; an expected error must come from a push, so
        // `finish` runs only when the case expects success (spec §8.1).
        let pushes = sse_pushes(case);
        let mut outcome: Result<Vec<SseEvent>, SseParseError> = Ok(Vec::new());
        for bytes in &pushes {
            match parser.push_bytes(bytes) {
                Ok(mut evs) => {
                    if let Ok(all) = outcome.as_mut() {
                        all.append(&mut evs);
                    }
                }
                Err(e) => {
                    outcome = Err(e);
                    break;
                }
            }
        }
        if outcome.is_ok() && (expect_ok || case.get("generated").is_none()) {
            outcome = parser.finish().and_then(|mut rem| {
                outcome.map(|mut all| {
                    all.append(&mut rem);
                    all
                })
            });
        }

        let ok = match (expect_ok, outcome) {
            (true, Ok(evs)) => match exp.get("event_data_bytes") {
                Some(lengths) => {
                    let want: Vec<u64> = lengths
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|n| n.as_u64().unwrap())
                        .collect();
                    let got: Vec<u64> = evs.iter().map(|ev| ev.data.len() as u64).collect();
                    got == want
                }
                None => {
                    let expected_evs: Vec<SseEvent> = exp["events"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|e| SseEvent {
                            event: e["event"].as_str().map(ToOwned::to_owned),
                            data: e["data"].as_str().unwrap().to_string(),
                        })
                        .collect();
                    evs == expected_evs
                }
            },
            (false, Err(e)) => {
                LlmProviderError::from(e).kind_str() == exp["error_kind"].as_str().unwrap()
            }
            (true, Err(_)) | (false, Ok(_)) => false,
        };
        if ok {
            passed.push(id);
        } else {
            eprintln!("FAIL {id}");
            failed.push(id);
        }
    }
}

/// The input of an SSE case in the pushes it is fed in: a generated case in fixed pushes, otherwise
/// its chunks, joined and cut again when it names `push_bytes` (spec §8.1).
fn sse_pushes(case: &Value) -> Vec<Vec<u8>> {
    if let Some(generated) = case.get("generated") {
        return generated_sse_input(generated)
            .chunks(SSE_GENERATED_PUSH_BYTES)
            .map(<[u8]>::to_vec)
            .collect();
    }
    let chunks: Vec<Vec<u8>> = case["chunks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|ch| ch.as_str().unwrap().as_bytes().to_vec())
        .collect();
    match case.get("push_bytes") {
        Some(size) => chunks
            .concat()
            .chunks(size.as_u64().unwrap() as usize)
            .map(<[u8]>::to_vec)
            .collect(),
        None => chunks,
    }
}

/// Push size for a generated SSE case (spec §8.1).
const SSE_GENERATED_PUSH_BYTES: usize = 65_536;

/// Builds a generated SSE case: `lines` lines of `data: ` padded with `a` to `line_bytes` bytes,
/// each followed by `\n` except the last when `terminated` is false.
fn generated_sse_input(generated: &Value) -> Vec<u8> {
    let line_bytes = generated["line_bytes"].as_u64().unwrap() as usize;
    let lines = generated["lines"].as_u64().unwrap() as usize;
    let terminated = generated["terminated"].as_bool().unwrap();
    let mut line = b"data: ".to_vec();
    line.resize(line_bytes, b'a');
    let mut input = Vec::with_capacity((line_bytes + 1) * lines);
    for i in 0..lines {
        input.extend_from_slice(&line);
        if terminated || i + 1 < lines {
            input.push(b'\n');
        }
    }
    input
}

fn run_aggregator_vectors(root: &Path, passed: &mut Vec<String>, failed: &mut Vec<String>) {
    let doc = load_json(&root.join("tck/vectors/stream-aggregator.json"));
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        let exp = &case["expected"];
        let chunks: Vec<StreamingChunk> = serde_json::from_value(case["chunks"].clone()).unwrap();
        let mut agg = StreamAggregator::new();
        let mut res: Result<LlmResponse, AggregatorError> = Ok(LlmResponse {
            content: vec![],
            finish_reason: FinishReason::EndTurn,
            usage: Default::default(),
            model_id: String::new(),
            service_tier: None,
            upstream_route: None,
        });
        let mut failed_push = false;
        for c in chunks {
            if let Err(e) = agg.push(c) {
                res = Err(e);
                failed_push = true;
                break;
            }
        }
        if !failed_push {
            res = agg.finalize();
        }

        let ok = if exp["ok"].as_bool().unwrap() {
            match res {
                Ok(resp) => {
                    let exp_resp: LlmResponse =
                        serde_json::from_value(exp["response"].clone()).unwrap();
                    if resp != exp_resp {
                        eprintln!("{id}: response mismatch\ngot: {resp:?}\nexp: {exp_resp:?}");
                    }
                    resp == exp_resp
                }
                Err(e) => {
                    eprintln!("{id}: expected ok, got {e:?}");
                    false
                }
            }
        } else {
            match res {
                Err(e) => e.kind_str() == exp["error_kind"].as_str().unwrap(),
                Ok(r) => {
                    eprintln!("{id}: expected err, got {r:?}");
                    false
                }
            }
        };
        if ok {
            passed.push(id);
        } else {
            failed.push(id);
        }
    }
}

fn run_schema_vectors(root: &Path, passed: &mut Vec<String>, failed: &mut Vec<String>) {
    let doc = load_json(&root.join("tck/vectors/schema-dialect.json"));
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        let exp = &case["expected"];
        let ok = match case["operation"].as_str().unwrap() {
            "validate_dialect" => {
                let res = validate_dialect(&case["schema"]);
                if exp["ok"].as_bool().unwrap() {
                    res.is_ok()
                } else {
                    match res {
                        Err(v) => match exp.get("path").and_then(Value::as_str) {
                            Some(p) => v.path == p,
                            None => true,
                        },
                        Ok(()) => false,
                    }
                }
            }
            "is_strict_conformant" => {
                is_strict_conformant(&case["schema"]) == exp["strict"].as_bool().unwrap()
            }
            "coerce_roundtrip" => {
                let tool_name = case["tool_name"].as_str().unwrap();
                let (def, choice) =
                    coerce_via_tool_use(tool_name, "coerce", case["schema"].clone());
                let resp: LlmResponse = serde_json::from_value(case["response"].clone()).unwrap();
                let extracted = extract_coerced_response(&resp, tool_name);
                def.name == tool_name
                    && choice
                        == ToolChoice::Tool {
                            name: tool_name.into(),
                        }
                    && match extracted {
                        Ok(map) => exp.get("extracted") == Some(&Value::Object(map.clone())),
                        Err(CoercionError::NoToolUseBlock) => {
                            exp.get("error") == Some(&json!({"kind": "no_tool_use_block"}))
                        }
                        Err(CoercionError::ToolNameMismatch { expected, found }) => {
                            exp.get("error")
                                == Some(&json!({
                                    "kind": "tool_name_mismatch",
                                    "expected": expected,
                                    "found": found,
                                }))
                        }
                        Err(CoercionError::MalformedOutput) => {
                            exp.get("error") == Some(&json!({"kind": "malformed_output"}))
                        }
                    }
            }
            other => panic!("unknown schema op {other}"),
        };
        if ok {
            passed.push(id);
        } else {
            eprintln!("FAIL {id}");
            failed.push(id);
        }
    }
}

fn run_retry_vectors(
    root: &Path,
    passed: &mut Vec<String>,
    failed: &mut Vec<String>,
    not_applicable: &mut Vec<String>,
) {
    let doc = load_json(&root.join("tck/vectors/retry-policy.json"));
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        let ok = match case["operation"].as_str().unwrap() {
            "parse_delay_hint" => {
                let mut headers = reqwest::header::HeaderMap::new();
                for (name, value) in case["headers"].as_object().unwrap() {
                    let name = reqwest::header::HeaderName::from_bytes(name.as_bytes()).unwrap();
                    let value = reqwest::header::HeaderValue::from_bytes(
                        value.as_str().unwrap().as_bytes(),
                    )
                    .unwrap_or_else(|_| panic!("{id}: header value refused by HeaderValue"));
                    headers.append(name, value);
                }
                let now = UNIX_EPOCH + Duration::from_secs(case["now_epoch_s"].as_u64().unwrap());
                let cap = case["cap_ms"].as_u64().unwrap();
                let got = parse_delay_hint(&headers, now)
                    .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX).min(cap));
                got == case["expected_ms"].as_u64()
            }
            "body_delay_hint" => {
                let kind: ProviderKind =
                    serde_json::from_value(case["provider_kind"].clone()).unwrap();
                let now =
                    UNIX_EPOCH + Duration::from_secs(case["now_epoch_s"].as_u64().unwrap_or(0));
                let got = body_delay_hint(kind, case["body"].as_str().unwrap().as_bytes(), now)
                    .map(|d| u64::try_from(d.as_millis()).unwrap());
                got == case["expected_ms"].as_u64()
            }
            "rate_limit_reason" => {
                let kind: ProviderKind =
                    serde_json::from_value(case["provider_kind"].clone()).unwrap();
                let expected: RateLimitReason =
                    serde_json::from_value(case["expected"].clone()).unwrap();
                rate_limit_reason(kind, case["body"].as_str().unwrap().as_bytes()) == expected
            }
            "decide" => {
                let policy = build_shipped_policy(&case["policy"]).expect("valid policy");
                let context = retry_context_from(&case["context"]);
                decision_matches(policy.decide(&context), &case["expected"])
            }
            "decide_sequence" => decide_sequence_matches(&id, case),
            "construct_policy" => {
                if has_negative(&case["policy"]) {
                    not_applicable.push(id);
                    continue;
                }
                let got = match build_shipped_policy(&case["policy"]) {
                    Ok(_) => "ok",
                    Err(LlmProviderError::Configuration { .. }) => "configuration",
                    Err(_) => "other",
                };
                got == case["expected"].as_str().unwrap()
            }
            other => panic!("unknown retry op {other}"),
        };
        if ok {
            passed.push(id);
        } else {
            eprintln!("FAIL {id}");
            failed.push(id);
        }
    }
}

/// A `decide_sequence` case: one policy through its steps, each a success it is told of or a
/// decision that must match, repeated `repeat` times.
fn decide_sequence_matches(id: &str, case: &Value) -> bool {
    let policy = build_shipped_policy(&case["policy"]).expect("valid policy");
    let mut ok = true;
    for (n, step) in case["steps"].as_array().unwrap().iter().enumerate() {
        let repeat = step.get("repeat").and_then(Value::as_u64).unwrap_or(1);
        for _ in 0..repeat {
            if let Some(info) = step.get("success") {
                policy.on_success(&call_info_from(info));
            } else {
                let context = retry_context_from(&step["decide"]);
                if !decision_matches(policy.decide(&context), &step["expected"]) {
                    eprintln!("{id}: step {n} decided otherwise");
                    ok = false;
                }
            }
        }
    }
    ok
}

/// Whether a parameter is a negative integer. Counts are `u32` and times are `Duration`: it cannot be written.
fn has_negative(params: &Value) -> bool {
    params
        .as_object()
        .unwrap()
        .values()
        .any(|v| v.as_i64().is_some_and(|n| n < 0))
}

fn duration_ms(params: &Value, name: &str) -> Option<Duration> {
    params
        .get(name)
        .and_then(Value::as_u64)
        .map(Duration::from_millis)
}

/// A shipped policy from its TCK form: `kind`, durations in `_ms`, and `random` fixing `r`.
fn build_shipped_policy(params: &Value) -> Result<Arc<dyn RetryPolicy>, LlmProviderError> {
    let mut retry = RetryParams::default();
    if let Some(v) = params.get("max_retries").and_then(Value::as_u64) {
        retry.max_retries = u32::try_from(v).unwrap();
    }
    if let Some(v) = duration_ms(params, "backoff_base_ms") {
        retry.backoff_base = v;
    }
    if let Some(v) = duration_ms(params, "backoff_ceiling_ms") {
        retry.backoff_ceiling = v;
    }
    if let Some(v) = duration_ms(params, "max_retry_after_ms") {
        retry.max_retry_after = v;
    }
    if let Some(r) = params.get("random").and_then(Value::as_f64) {
        retry.random = Arc::new(move || r);
    }
    match params["kind"].as_str().unwrap() {
        "rate_limit" => Ok(Arc::new(RateLimitRetry::new(retry)?)),
        "resilient" => {
            let max_elapsed =
                duration_ms(params, "max_elapsed_ms").unwrap_or(Duration::from_secs(120));
            let defaults = RetryBudgetParams::default();
            let budget = RetryBudgetParams {
                capacity: budget_param(params, "budget_capacity", defaults.capacity),
                retry_cost: budget_param(params, "budget_retry_cost", defaults.retry_cost),
                success_credit: budget_param(
                    params,
                    "budget_success_credit",
                    defaults.success_credit,
                ),
            };
            Ok(Arc::new(ResilientRetry::new(retry, max_elapsed, budget)?))
        }
        "none" => Ok(Arc::new(NoRetry)),
        other => panic!("unknown policy kind {other}"),
    }
}

/// A budget parameter from its TCK form.
fn budget_param(params: &Value, name: &str, default: u32) -> u32 {
    params.get(name).map_or(default, |v| {
        u32::try_from(
            v.as_u64()
                .expect("a budget parameter is an unsigned integer"),
        )
        .unwrap()
    })
}

/// An `LlmProviderError` from its TCK form `{kind, reason?, retry_after_seconds?, status?, phase?}`.
fn error_from(v: &Value) -> LlmProviderError {
    let status = || v["status"].as_u64().map(|s| u16::try_from(s).unwrap());
    match v["kind"].as_str().unwrap() {
        "rate_limited" => LlmProviderError::RateLimited {
            reason: serde_json::from_value(v["reason"].clone()).unwrap(),
            retry_after_seconds: v.get("retry_after_seconds").and_then(Value::as_u64),
            message: None,
        },
        "transient" => LlmProviderError::Transient {
            status: status(),
            detail: String::new(),
        },
        "status" => LlmProviderError::Status {
            status: status(),
            message: String::new(),
        },
        "upstream_timeout" => LlmProviderError::UpstreamTimeout {
            phase: serde_json::from_value(v["phase"].clone()).unwrap(),
        },
        "http" => LlmProviderError::http(""),
        "cancelled" => LlmProviderError::Cancelled,
        other => panic!("unsupported TCK error kind {other}"),
    }
}

/// The TCK projection of an error: its kind and the fields a case may state.
fn error_projection(e: &LlmProviderError) -> Value {
    let mut out = json!({ "kind": e.kind_str() });
    match e {
        LlmProviderError::RateLimited {
            reason,
            retry_after_seconds,
            message: _,
        } => {
            out["reason"] = json!(reason);
            if let Some(s) = retry_after_seconds {
                out["retry_after_seconds"] = json!(s);
            }
        }
        LlmProviderError::Transient { status, .. } | LlmProviderError::Status { status, .. } => {
            if let Some(s) = status {
                out["status"] = json!(s);
            }
        }
        LlmProviderError::UpstreamTimeout { phase } => out["phase"] = json!(phase),
        LlmProviderError::Cancelled
        | LlmProviderError::Configuration { .. }
        | LlmProviderError::CapabilityUnsupported { .. }
        | LlmProviderError::ContextExceeded { .. }
        | LlmProviderError::Filtered { .. }
        | LlmProviderError::Parse { .. }
        | LlmProviderError::Http { .. }
        | LlmProviderError::Internal { .. } => {}
    }
    out
}

fn operation_from(v: &Value) -> Operation {
    match v.as_str().unwrap() {
        "dispatch" => Operation::Dispatch,
        "dispatch_stream" => Operation::DispatchStream,
        "list_models" => Operation::ListModels,
        "embed" => Operation::Embed,
        "transcribe" => Operation::Transcribe,
        "generate_image" => Operation::GenerateImage,
        "generate_speech" => Operation::GenerateSpeech,
        "generate_speech_stream" => Operation::GenerateSpeechStream,
        "decide" => Operation::Decide,
        other => panic!("unknown operation {other}"),
    }
}

fn call_info_from(v: &Value) -> CallInfo {
    CallInfo {
        operation: operation_from(&v["operation"]),
        provider: v["provider"].as_str().unwrap().to_string(),
        provider_kind: serde_json::from_value(v["provider_kind"].clone()).unwrap(),
        model: v
            .get("model")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
    }
}

fn retry_context_from(v: &Value) -> RetryContext {
    let info = call_info_from(v);
    RetryContext {
        operation: info.operation,
        provider: info.provider,
        provider_kind: info.provider_kind,
        model: info.model,
        attempt: u32::try_from(v["attempt"].as_u64().unwrap()).unwrap(),
        elapsed: Duration::from_millis(v["elapsed_ms"].as_u64().unwrap()),
        error: error_from(&v["error"]),
        retry_after: duration_ms(v, "retry_after_ms"),
    }
}

/// A scripted decision (spec §8.2): `"stop"`, `{ retry: { delay_ms, source } }`, or `"invalid"`,
/// which in Rust is a retry whose delay is not a whole number of milliseconds (1.5 ms).
fn decision_from(v: &Value) -> RetryDecision {
    match v.as_str() {
        Some("stop") => return RetryDecision::Stop,
        Some("invalid") => {
            return RetryDecision::Retry {
                delay: Duration::from_micros(1500),
                source: RetrySource::Backoff,
            };
        }
        _ => {}
    }
    let retry = &v["retry"];
    RetryDecision::Retry {
        delay: Duration::from_millis(retry["delay_ms"].as_u64().unwrap()),
        source: source_from(&retry["source"]),
    }
}

fn source_from(v: &Value) -> RetrySource {
    match v.as_str().unwrap() {
        "retry_after" => RetrySource::RetryAfter,
        "backoff" => RetrySource::Backoff,
        other => panic!("unknown retry source {other}"),
    }
}

fn decision_matches(got: RetryDecision, expected: &Value) -> bool {
    match got {
        RetryDecision::Stop => expected.as_str() == Some("stop"),
        RetryDecision::Retry { delay, source } => {
            expected.get("delay_ms").and_then(Value::as_u64)
                == u64::try_from(delay.as_millis()).ok()
                && source_from(&expected["source"]) == source
        }
    }
}

fn aimd_params_from(v: &Value) -> AimdParams {
    let mut params = AimdParams::default();
    let limit = |name: &str| {
        v.get(name)
            .and_then(Value::as_u64)
            .map(|n| u32::try_from(n).unwrap())
    };
    if let Some(key) = v.get("key") {
        params.key = serde_json::from_value::<AimdKey>(key.clone()).unwrap();
    }
    if let Some(n) = limit("initial_limit") {
        params.initial_limit = n;
    }
    if let Some(n) = limit("min_limit") {
        params.min_limit = n;
    }
    if let Some(n) = limit("max_limit") {
        params.max_limit = n;
    }
    if let Some(f) = v.get("decrease_factor").and_then(Value::as_f64) {
        params.decrease_factor = f;
    }
    if let Some(f) = v.get("hinted_decrease_factor").and_then(Value::as_f64) {
        params.hinted_decrease_factor = f;
    }
    if let Some(d) = duration_ms(v, "max_pause_ms") {
        params.max_pause = d;
    }
    if let Some(d) = duration_ms(v, "max_queue_wait_ms") {
        params.max_queue_wait = d;
    }
    params
}

fn outcome_from(v: &Value) -> AttemptOutcome {
    AttemptOutcome {
        http_status: v
            .get("http_status")
            .and_then(Value::as_u64)
            .map(|s| u16::try_from(s).unwrap()),
        error: v.get("error").map(error_from),
        retry_after: duration_ms(v, "retry_after_ms"),
        safe_headers: Default::default(),
        usage: (v.get("usage").and_then(Value::as_bool) == Some(true)).then(TokenUsage::default),
    }
}

fn run_limiter_vectors(
    root: &Path,
    passed: &mut Vec<String>,
    failed: &mut Vec<String>,
    not_applicable: &mut Vec<String>,
) {
    let doc = load_json(&root.join("tck/vectors/limiter-aimd.json"));
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        let result = match case["operation"].as_str().unwrap() {
            "construct_aimd" => {
                if has_negative(&case["limiter"]) {
                    not_applicable.push(id);
                    continue;
                }
                let got = match AimdCore::new(aimd_params_from(&case["limiter"])) {
                    Ok(_) => "ok",
                    Err(LlmProviderError::Configuration { .. }) => "configuration",
                    Err(_) => "other",
                };
                if got == case["expected"].as_str().unwrap() {
                    Ok(())
                } else {
                    Err(format!("construct: got {got}"))
                }
            }
            "aimd_sequence" => run_aimd_sequence(case),
            other => panic!("unknown limiter op {other}"),
        };
        match result {
            Ok(()) => passed.push(id),
            Err(msg) => {
                eprintln!("FAIL {id}: {msg}");
                failed.push(id);
            }
        }
    }
}

fn run_aimd_sequence(case: &Value) -> Result<(), String> {
    let mut core =
        AimdCore::new(aimd_params_from(&case["limiter"])).map_err(|e| format!("construct: {e}"))?;
    let mut ids: HashMap<String, u64> = HashMap::new();
    let mut names: HashMap<u64, String> = HashMap::new();
    let mut id_of = |name: &str, names: &mut HashMap<u64, String>| -> u64 {
        let next = ids.len() as u64 + 1;
        let id = *ids.entry(name.to_string()).or_insert(next);
        names.insert(id, name.to_string());
        id
    };
    for (i, step) in case["steps"].as_array().unwrap().iter().enumerate() {
        let now = step["at_ms"].as_u64().unwrap();
        let mut got_step = None;
        if let Some(name) = step.get("acquire").and_then(Value::as_str) {
            let info = call_info_from(&step["call"]);
            let got = match core.try_acquire(&info, id_of(name, &mut names), now) {
                Admission::Admitted => json!("admitted"),
                Admission::Queued => json!("queued"),
                Admission::Refused {
                    retry_after_seconds,
                } => json!({ "refused": { "retry_after_seconds": retry_after_seconds } }),
            };
            if got != step["expect"] {
                return Err(format!("step {i}: got {got}, exp {}", step["expect"]));
            }
        }
        if let Some(name) = step.get("release").and_then(Value::as_str) {
            got_step = Some(core.release(
                id_of(name, &mut names),
                &outcome_from(&step["outcome"]),
                now,
            ));
        }
        if let Some(name) = step.get("withdraw").and_then(Value::as_str) {
            got_step = Some(core.withdraw(id_of(name, &mut names), now));
        }
        if step.get("advance").and_then(Value::as_bool) == Some(true) {
            got_step = Some(core.advance(now));
        }
        if let Some(expected) = step.get("expect_step") {
            let got = got_step.ok_or_else(|| format!("step {i}: no step to compare"))?;
            let got = json!({
                "admitted": got.admitted.iter().map(|id| names[id].clone()).collect::<Vec<_>>(),
                "refused": got.refused.iter().map(|r| json!({
                    "id": names[&r.id].clone(),
                    "retry_after_seconds": r.retry_after_seconds,
                })).collect::<Vec<_>>(),
            });
            if &got != expected {
                return Err(format!("step {i}: got {got}, exp {expected}"));
            }
        }
        if let Some(expected) = step.get("expect_snapshot") {
            let snap = core.snapshot(&call_info_from(&step["snapshot"]));
            let limit_ok = (snap.limit - expected["limit"].as_f64().unwrap()).abs() < 1e-9;
            let rest_ok = Some(u64::from(snap.in_flight)) == expected["in_flight"].as_u64()
                && Some(u64::from(snap.waiting)) == expected["waiting"].as_u64()
                && snap.paused_until_ms == expected["paused_until_ms"].as_u64();
            if !(limit_ok && rest_ok) {
                return Err(format!("step {i}: snapshot {snap:?}, exp {expected}"));
            }
        }
    }
    Ok(())
}

fn run_safe_header_vectors(
    root: &Path,
    passed: &mut Vec<String>,
    failed: &mut Vec<String>,
    not_applicable: &mut Vec<String>,
) {
    let doc = load_json(&root.join("tck/vectors/safe-headers.json"));
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        let mut headers = reqwest::header::HeaderMap::new();
        // `HeaderValue` refuses CR, LF, NUL, DEL and other controls, so such a value never reaches
        // the function in this language.
        let mut refused = false;
        for pair in case["headers"].as_array().unwrap() {
            let name = pair[0].as_str().unwrap();
            match reqwest::header::HeaderValue::from_bytes(pair[1].as_str().unwrap().as_bytes()) {
                Ok(v) => {
                    headers.append(
                        reqwest::header::HeaderName::from_bytes(name.as_bytes()).unwrap(),
                        v,
                    );
                }
                Err(_) => refused = true,
            }
        }
        if refused {
            not_applicable.push(id);
            continue;
        }
        let expected: std::collections::BTreeMap<String, String> =
            serde_json::from_value(case["expected"].clone()).unwrap();
        if capture_safe_headers(&headers) == expected {
            passed.push(id);
        } else {
            eprintln!("FAIL {id}");
            failed.push(id);
        }
    }
}

fn run_cassette_vectors(root: &Path, passed: &mut Vec<String>, failed: &mut Vec<String>) {
    let doc = load_json(&root.join("tck/vectors/cassette-digest.json"));
    for case in doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c.get("cassette").is_none())
    {
        let id = case["id"].as_str().unwrap().to_string();
        let mut req: LlmRequest = serde_json::from_value(case["request"].clone()).unwrap();
        set_mcp_authorization(&mut req, case.get("mcp_authorization")).unwrap();
        let json = serde_json::to_string(&req).unwrap();
        let raw_val = serde_json::to_value(&req).unwrap();
        let canon = jcs_canonicalize(&raw_val).unwrap();
        let sha = request_digest(&req).unwrap();
        let mut ok = canon == case["expected_canonical_json"].as_str().unwrap()
            && sha == case["expected_sha256_hex"].as_str().unwrap();
        // An MCP server's token is never in the JSON form, so neither in the digest, and formatting
        // the request shows it redacted (spec §1.6).
        if let Some(secrets) = case.get("must_not_contain").and_then(Value::as_array) {
            let debug = format!("{req:?}");
            // A failure names the form and the secret's place in must_not_contain, never its text.
            for (i, secret) in secrets.iter().map(|s| s.as_str().unwrap()).enumerate() {
                for (form, text) in [
                    ("JSON", &json),
                    ("canonical JSON", &canon),
                    ("Debug", &debug),
                ] {
                    if text.contains(secret) {
                        eprintln!("FAIL {id}: the {form} form holds must_not_contain[{i}]");
                        ok = false;
                    }
                }
            }
            if !debug.contains("<redacted:oauth_bearer>") {
                eprintln!("FAIL {id}: Debug shows no <redacted:oauth_bearer>");
                ok = false;
            }
        }
        if !ok {
            eprintln!(
                "FAIL {id}\ncanon got: {canon}\ncanon exp: {}\nsha got: {sha}",
                case["expected_canonical_json"]
            );
            failed.push(id);
        } else {
            passed.push(id);
        }
    }
}

/// `decisions.json` (spec §7.6, §8.1): the rules of a decision request and the reading of an answer.
fn run_decision_vectors(root: &Path, passed: &mut Vec<String>, failed: &mut Vec<String>) {
    let doc = load_json(&root.join("tck/vectors/decisions.json"));
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        match run_decision_case(case) {
            Ok(()) => passed.push(id),
            Err(msg) => {
                eprintln!("FAIL {id}: {msg}");
                failed.push(id);
            }
        }
    }
}

fn run_decision_case(case: &Value) -> Result<(), String> {
    let request: DecisionRequest = serde_json::from_value(case["request"].clone())
        .map_err(|e| format!("parse request: {e}"))?;
    let exp = &case["expected"];
    let expect_ok = exp["ok"].as_bool().unwrap();
    match case["operation"].as_str().unwrap() {
        "check_decision_request" => {
            let capabilities: DecisionCapabilities =
                serde_json::from_value(case["capabilities"].clone())
                    .map_err(|e| format!("parse capabilities: {e}"))?;
            match (check_decision_request(&request, &capabilities), expect_ok) {
                (Ok(()), true) => Ok(()),
                (Err(e), false) => verify_expected_error(&e, &exp["error"]),
                (result, _) => Err(format!("got {result:?}, expected {exp}")),
            }
        }
        "parse_decision" => {
            let kind: ProviderKind = serde_json::from_value(case["provider_kind"].clone())
                .map_err(|e| format!("parse provider_kind: {e}"))?;
            let body = match case.get("body_text").and_then(Value::as_str) {
                Some(text) => text.as_bytes().to_vec(),
                None => serde_json::to_vec(&case["body_json"]).unwrap(),
            };
            match (parse_decision(kind, &request, &body), expect_ok) {
                (Ok(response), true) => check_response(&response, exp, "response"),
                (Err(e), false) => verify_expected_error(&e, &exp["error"]),
                (result, _) => Err(format!("got {result:?}, expected {exp}")),
            }
        }
        other => Err(format!("unknown operation {other}")),
    }
}

fn run_request_decoding_vectors(root: &Path, passed: &mut Vec<String>, failed: &mut Vec<String>) {
    let doc = load_json(&root.join("tck/vectors/request-decoding.json"));
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        let request = case["request"].clone();
        let res = match case.get("type").and_then(Value::as_str) {
            None => serde_json::from_value::<LlmRequest>(request).map(|_| ()),
            Some("embedding_request") => {
                serde_json::from_value::<EmbeddingRequest>(request).map(|_| ())
            }
            Some("image_request") => serde_json::from_value::<ImageRequest>(request).map(|_| ()),
            Some("speech_request") => serde_json::from_value::<SpeechRequest>(request).map(|_| ()),
            Some("transcription_request") => {
                serde_json::from_value::<TranscriptionRequest>(request).map(|_| ())
            }
            Some("decision_request") => {
                serde_json::from_value::<DecisionRequest>(request).map(|_| ())
            }
            Some(other) => panic!("{id}: unknown type {other}"),
        };
        // A refusal is serde's error for a value that does not fit the type, Rust's strict decode
        // error (spec §8.1).
        let as_expected = match &res {
            Ok(()) => case["expected"]["ok"] == true,
            Err(e) => case["expected"]["ok"] == false && e.is_data(),
        };
        if as_expected {
            passed.push(id);
        } else {
            eprintln!("FAIL {id}: decoded as {res:?}");
            failed.push(id);
        }
    }
}

/// `json-forms.json` (spec §1.5, §8.1): what is read is written back as stated, and reads back as an equal value.
fn run_json_forms_vectors(root: &Path, passed: &mut Vec<String>, failed: &mut Vec<String>) {
    let doc = load_json(&root.join("tck/vectors/json-forms.json"));
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        match run_json_form_case(case) {
            Ok(()) => passed.push(id),
            Err(msg) => {
                eprintln!("FAIL {id}: {msg}");
                failed.push(id);
            }
        }
    }
}

fn run_json_form_case(case: &Value) -> Result<(), String> {
    let written = match case["type"].as_str().unwrap() {
        "llm_request" => rewrite::<LlmRequest>(case),
        "embedding_request" => rewrite::<EmbeddingRequest>(case),
        "transcription_request" => rewrite::<TranscriptionRequest>(case),
        "image_request" => rewrite::<ImageRequest>(case),
        "speech_request" => rewrite::<SpeechRequest>(case),
        "decision_request" => rewrite::<DecisionRequest>(case),
        "llm_response" => rewrite::<LlmResponse>(case),
        "embedding_response" => rewrite::<EmbeddingResponse>(case),
        "transcription_response" => rewrite::<TranscriptionResponse>(case),
        "image_response" => rewrite::<ImageResponse>(case),
        "speech_response" => rewrite::<SpeechResponse>(case),
        "decision_response" => rewrite::<DecisionResponse>(case),
        "streaming_chunk" => rewrite::<StreamingChunk>(case),
        "speech_chunk" => rewrite::<SpeechChunk>(case),
        "model_spec" => rewrite::<ModelSpec>(case),
        "model_info" => rewrite::<ModelInfo>(case),
        "llm_provider_error" => Ok(serde_json::to_string(&provider_error(&case["json"])).unwrap()),
        other => panic!("{}: unknown type {other}", case["id"]),
    };
    let expect_ok = case["expected"]["ok"].as_bool().unwrap();
    match written {
        Ok(written) if expect_ok => {
            let got: Value = serde_json::from_str(&written).unwrap();
            let want = case.get("written").unwrap_or(&case["json"]);
            if same_json(&got, want) {
                Ok(())
            } else {
                Err(format!("wrote {written}, expected {want}"))
            }
        }
        Ok(written) => Err(format!("read, and wrote {written}")),
        Err(refusal) if expect_ok => Err(refusal),
        Err(_) => Ok(()),
    }
}

/// Reads the case's JSON as a `T` and writes that; what was written must read back as an equal `T`.
fn rewrite<T>(case: &Value) -> Result<String, String>
where
    T: Serialize + DeserializeOwned + PartialEq + Debug,
{
    let read = |json: &str| serde_json::from_str::<T>(json).map_err(|e| e.to_string());
    let value = read(&case["json"].to_string())?;
    let written = serde_json::to_string(&value).unwrap();
    let again = read(&written)?;
    if again != value {
        return Err(format!("{value:?} reads back as {again:?}"));
    }
    Ok(written)
}

/// Equal as JSON values: `1` and `1.0` are the same number, and two integers are compared exactly.
fn same_json(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) if a.is_f64() || b.is_f64() => {
            a.as_f64() == b.as_f64()
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_json(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, a)| b.get(key).is_some_and(|b| same_json(a, b)))
        }
        _ => a == b,
    }
}

/// The error that `json` describes: an error has no reader (spec §1.5).
fn provider_error(json: &Value) -> LlmProviderError {
    let text = |key: &str| json[key].as_str().unwrap().to_owned();
    let status = json["status"].as_u64().map(|s| u16::try_from(s).unwrap());
    match json["kind"].as_str().unwrap() {
        "cancelled" => LlmProviderError::Cancelled,
        "configuration" => LlmProviderError::configuration(text("message")),
        "capability_unsupported" => LlmProviderError::CapabilityUnsupported {
            capability: text("capability").parse().unwrap(),
        },
        "context_exceeded" => LlmProviderError::ContextExceeded {
            model: text("model"),
        },
        "filtered" => LlmProviderError::Filtered {
            reason: serde_json::from_value(json["reason"].clone()).unwrap(),
        },
        "rate_limited" => LlmProviderError::RateLimited {
            reason: text("reason").parse().unwrap(),
            retry_after_seconds: json["retry_after_seconds"].as_u64(),
            message: json["message"].as_str().map(str::to_owned),
        },
        "transient" => LlmProviderError::Transient {
            status,
            detail: text("detail"),
        },
        "upstream_timeout" => LlmProviderError::UpstreamTimeout {
            phase: text("phase").parse().unwrap(),
        },
        "status" => LlmProviderError::Status {
            status,
            message: text("message"),
        },
        "parse" => LlmProviderError::parse(text("detail")),
        "http" => LlmProviderError::http(text("detail")),
        "internal" => LlmProviderError::internal(text("detail")),
        other => panic!("unknown error kind {other}"),
    }
}

/// Cassette replay cases (spec §6.4): the cassette is loaded through its strict JSON form, then
/// each step runs against a `ReplayProvider`.
async fn run_cassette_replay_vectors(
    root: &Path,
    passed: &mut Vec<String>,
    failed: &mut Vec<String>,
    not_applicable: &mut Vec<String>,
) {
    let doc = load_json(&root.join("tck/vectors/cassette-digest.json"));
    for case in doc["cases"].as_array().unwrap() {
        if case.get("cassette").is_none() {
            continue;
        }
        let id = case["id"].as_str().unwrap().to_string();
        // Rust has no close (spec §2.5): the provider is dropped, and ownership makes a later call
        // a compile error.
        if case["steps"]
            .as_array()
            .is_some_and(|steps| steps.iter().any(|step| step["op"] == "close"))
        {
            not_applicable.push(id);
            continue;
        }
        match run_cassette_replay_case(case).await {
            Ok(()) => passed.push(id),
            Err(msg) => {
                eprintln!("FAIL {id}: {msg}");
                failed.push(id);
            }
        }
    }
}

async fn run_cassette_replay_case(case: &Value) -> Result<(), String> {
    let loaded = serde_json::from_value::<LlmCassette>(case["cassette"].clone());
    if case.get("expected_refused").and_then(Value::as_bool) == Some(true) {
        // Rust refuses with serde's decode error, not an LlmProviderError (spec §6.4).
        return match loaded {
            Err(e) if e.is_data() => Ok(()),
            Err(e) => Err(format!("refused as {e}, expected a decode error")),
            Ok(_) => Err("cassette loaded, expected a refusal".into()),
        };
    }
    let cassette = loaded.map_err(|e| format!("cassette refused: {e}"))?;
    let kind: ProviderKind = serde_json::from_value(case["provider_kind"].clone()).unwrap();
    let replayer = ReplayProvider::from_cassette(kind, &cassette);
    let chat = replayer
        .chat()
        .ok_or_else(|| "a replay provider has a chat".to_string())?;
    for (i, step) in case["steps"].as_array().unwrap().iter().enumerate() {
        let cancel = CancellationToken::new();
        if step.get("cancelled").and_then(Value::as_bool) == Some(true) {
            cancel.cancel();
        }
        let request = || serde_json::from_value::<LlmRequest>(step["request"].clone()).unwrap();
        let result: Result<Option<LlmResponse>, LlmProviderError> =
            match step["op"].as_str().unwrap() {
                "dispatch" => chat.dispatch(request(), &cancel).await.map(Some),
                "dispatch_stream" => chat.dispatch_stream(request(), &cancel).await.map(|_| None),
                "list_models" => replayer.list_models(&cancel).await.map(|_| None),
                "embedder" => {
                    if replayer.embedder().is_some() == (step["expected_absent"] == true) {
                        return Err(format!("step {i}: expected {step}"));
                    }
                    continue;
                }
                "decider" => {
                    if replayer.decider().is_some() == (step["expected_absent"] == true) {
                        return Err(format!("step {i}: expected {step}"));
                    }
                    continue;
                }
                other => return Err(format!("step {i}: unknown op {other}")),
            };
        match (
            result,
            step.get("expected_response"),
            step.get("expected_error"),
        ) {
            (Ok(Some(resp)), Some(exp), None) => {
                let got = serde_json::to_value(&resp).unwrap();
                if &got != exp {
                    return Err(format!("step {i}: response\ngot: {got}\nexp: {exp}"));
                }
            }
            (Err(e), None, Some(exp)) => {
                verify_expected_error(&e, exp).map_err(|m| format!("step {i}: {m}"))?;
            }
            (Ok(_), _, _) => return Err(format!("step {i}: succeeded, expected {step}")),
            (Err(e), _, _) => return Err(format!("step {i}: failed with {e:?}, expected {step}")),
        }
    }
    Ok(())
}

/// How many of the scenarios that state a wait run side by side.
const WAITING_SCENARIOS_AT_ONCE: usize = 8;

/// Whether a scenario states a wait: a delay of the server, a cancellation, a close, a limit that passes.
fn states_a_wait(node: &Value) -> bool {
    match node {
        Value::Object(map) => map.iter().any(|(key, value)| {
            key.ends_with("_ms") && value.as_u64().is_some_and(|ms| ms > 0) || states_a_wait(value)
        }),
        Value::Array(items) => items.iter().any(states_a_wait),
        _ => false,
    }
}

async fn run_wire_suites(
    root: &Path,
    server_url: &str,
    passed: &mut Vec<String>,
    failed: &mut Vec<String>,
    not_applicable: &mut Vec<String>,
) {
    let http = reqwest::Client::new();
    let mut wire_files: Vec<PathBuf> = std::fs::read_dir(root.join("tck/wire"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().and_then(std::ffi::OsStr::to_str) == Some("json"))
        .collect();
    wire_files.sort();

    let mut results = Vec::new();
    let mut waiting = Vec::new();
    for wf in wire_files {
        let doc = load_json(&wf);
        for sc in doc["scenarios"].as_array().unwrap() {
            let id = sc["id"].as_str().unwrap().to_string();
            // Rust has no close (spec §1.7): the runner drops the provider instead, which refuses
            // nothing. The request owns an MCP server's credential, so a closed one cannot be set,
            // nor one closed while the call runs.
            let closes_mcp_authorization =
                sc["mcp_authorization"].as_object().is_some_and(|auth| {
                    auth.values()
                        .any(|cred| cred["closed"] == true || !cred["close_after_ms"].is_null())
                });
            let refused_by_the_close = !sc["client_options"]["close_after_ms"].is_null()
                && sc["expected"]["error"]["message"] == "provider has been closed";
            if refused_by_the_close || closes_mcp_authorization {
                not_applicable.push(id);
                continue;
            }
            if states_a_wait(sc) {
                waiting.push((id, sc.clone()));
            } else {
                let result = execute_wire_scenario(&http, server_url, sc).await;
                results.push((id, result));
            }
        }
    }
    // The ones that wait run last, beside each other alone: a large body next to them would hold up
    // their timers.
    let places = Arc::new(tokio::sync::Semaphore::new(WAITING_SCENARIOS_AT_ONCE));
    let mut runs = Vec::new();
    for (id, sc) in waiting {
        let (places, http) = (Arc::clone(&places), http.clone());
        let server_url = server_url.to_string();
        let run = tokio::spawn(async move {
            let _place = places.acquire_owned().await.unwrap();
            execute_wire_scenario(&http, &server_url, &sc).await
        });
        runs.push((id, run));
    }
    for (id, run) in runs {
        results.push((id, run.await.unwrap_or_else(|e| Err(e.to_string()))));
    }
    for (id, result) in results {
        match result {
            Ok(()) => passed.push(id),
            Err(msg) => {
                eprintln!("FAIL {id}: {msg}");
                failed.push(id);
            }
        }
    }
}

/// Records every event for the `expected.observer` assertions (spec §6.5).
#[derive(Debug, Default)]
struct Recorder {
    attempts: Mutex<Vec<AttemptEndEvent>>,
    calls: Mutex<Vec<CallEndEvent>>,
}

impl LlmObserver for Recorder {
    fn on_attempt_end(&self, event: &AttemptEndEvent) {
        self.attempts.lock().unwrap().push(event.clone());
    }
    fn on_call_end(&self, event: &CallEndEvent) {
        self.calls.lock().unwrap().push(event.clone());
    }
}

/// Panics from every callback: the call must be unaffected.
#[derive(Debug)]
struct FaultyObserver;

impl LlmObserver for FaultyObserver {
    fn on_attempt_end(&self, _: &AttemptEndEvent) {
        panic!("faulty observer");
    }
    fn on_call_end(&self, _: &CallEndEvent) {
        panic!("faulty observer");
    }
}

/// A caller's own policy (spec §8.2): returns the scripted decisions in order, then `Stop`, and
/// records every context it receives.
#[derive(Debug, Default)]
struct ScriptedPolicy {
    decisions: Mutex<VecDeque<RetryDecision>>,
    contexts: Mutex<Vec<Value>>,
    successes: Mutex<Vec<Value>>,
}

impl RetryPolicy for ScriptedPolicy {
    fn decide(&self, context: &RetryContext) -> RetryDecision {
        let mut recorded = json!({
            "operation": context.operation,
            "provider": context.provider,
            "provider_kind": context.provider_kind,
            "attempt": context.attempt,
            "error": error_projection(&context.error),
        });
        if let Some(model) = &context.model {
            recorded["model"] = json!(model);
        }
        if let Some(hint) = context.retry_after {
            recorded["retry_after_ms"] = json!(hint.as_millis() as u64);
        }
        self.contexts.lock().unwrap().push(recorded);
        self.decisions
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(RetryDecision::Stop)
    }

    fn on_success(&self, info: &CallInfo) {
        let mut recorded = json!({
            "operation": info.operation,
            "provider": info.provider,
            "provider_kind": info.provider_kind,
        });
        if let Some(model) = &info.model {
            recorded["model"] = json!(model);
        }
        self.successes.lock().unwrap().push(recorded);
    }
}

/// A limiter that admits every attempt, after `wait`, and records each acquire and release (spec §8.2).
#[derive(Debug, Default)]
struct RecordingLimiter {
    wait: Duration,
    events: Arc<Mutex<Vec<Value>>>,
}

struct RecordingPermit {
    events: Arc<Mutex<Vec<Value>>>,
}

#[async_trait::async_trait]
impl Limiter for RecordingLimiter {
    async fn acquire(
        &self,
        info: &CallInfo,
        cancel: &CancellationToken,
    ) -> Result<Box<dyn Permit>, LlmProviderError> {
        let mut call = json!({
            "operation": info.operation,
            "provider": info.provider,
            "provider_kind": info.provider_kind,
        });
        if let Some(model) = &info.model {
            call["model"] = json!(model);
        }
        self.events.lock().unwrap().push(json!({ "acquire": call }));
        if !self.wait.is_zero() {
            tokio::select! {
                () = cancel.cancelled() => return Err(LlmProviderError::Cancelled),
                () = tokio::time::sleep(self.wait) => {}
            }
        }
        Ok(Box::new(RecordingPermit {
            events: Arc::clone(&self.events),
        }))
    }
}

impl Permit for RecordingPermit {
    fn release(self: Box<Self>, outcome: AttemptOutcome) {
        let mut release = json!({});
        if let Some(usage) = &outcome.usage {
            release["usage"] = json!(usage);
        }
        if let Some(status) = outcome.http_status {
            release["http_status"] = json!(status);
        }
        if let Some(error) = &outcome.error {
            let mut projected = error_projection(error);
            if let Some(obj) = projected.as_object_mut() {
                obj.remove("retry_after_seconds");
                obj.remove("phase");
            }
            release["error"] = projected;
        }
        if let Some(hint) = outcome.retry_after {
            release["retry_after_ms"] = json!(hint.as_millis() as u64);
        }
        self.events
            .lock()
            .unwrap()
            .push(json!({ "release": release }));
    }
}

/// `expected` is satisfied by `actual` when every expected object key is present and satisfied;
/// anything else must be equal.
fn is_subset(expected: &Value, actual: &Value) -> bool {
    match (expected, actual) {
        (Value::Object(e), Value::Object(a)) => e
            .iter()
            .all(|(k, v)| a.get(k).is_some_and(|av| is_subset(v, av))),
        // The audio seconds of an event are a float, also when the case writes them as `4`.
        (Value::Number(_), Value::Number(a)) if a.is_f64() => expected.as_f64() == actual.as_f64(),
        _ => expected == actual,
    }
}

/// The first of `fields` that an event has and its case does not state: an unexpected one fails the case.
fn unstated<'a>(expected: &Value, actual: &Value, fields: &[&'a str]) -> Option<&'a str> {
    fields
        .iter()
        .copied()
        .find(|f| expected.get(f).is_none() && actual.get(f).is_some_and(|v| !v.is_null()))
}

/// Whether the event has exactly the `usage` that the case states, and none when it states neither that nor
/// `has_usage`.
fn has_usage_of(expected: &Value, call: &Value) -> bool {
    match expected.get("usage") {
        Some(usage) => call.get("usage") == Some(usage),
        None => expected.get("has_usage").is_some() || call["has_usage"] == false,
    }
}

fn check_observer(
    recorder: &Recorder,
    expected: &Value,
    secret: Option<&str>,
) -> Result<(), String> {
    let Some(obs) = expected.get("observer") else {
        return Ok(());
    };
    let attempts = recorder.attempts.lock().unwrap().clone();
    let calls = recorder.calls.lock().unwrap().clone();
    let exp_attempts = obs
        .get("attempts")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    if attempts.len() != exp_attempts.len() {
        return Err(format!(
            "observer: expected {} attempt events, got {}: {attempts:?}",
            exp_attempts.len(),
            attempts.len()
        ));
    }
    for (i, (exp, got)) in exp_attempts.iter().zip(&attempts).enumerate() {
        let has_queued_ms = got.queued_ms.is_some();
        let mut got = serde_json::to_value(got).unwrap();
        got["has_queued_ms"] = Value::Bool(has_queued_ms);
        // safe_headers is compared exactly: a header outside the allowlist must be absent (§6.3).
        let headers_differ = exp
            .get("safe_headers")
            .is_some_and(|h| got.get("safe_headers") != Some(h));
        let unstated = unstated(exp, &got, &["http_status", "retry"]);
        if headers_differ || unstated.is_some() || !is_subset(exp, &got) {
            return Err(format!(
                "observer: attempt[{i}] mismatch\ngot: {got}\nexp: {exp}"
            ));
        }
    }
    if calls.len() != 1 {
        return Err(format!(
            "observer: expected exactly one call event, got {}",
            calls.len()
        ));
    }
    if let Some(bad) = attempts.iter().find(|a| a.call_id != calls[0].call_id) {
        return Err(format!(
            "observer: attempt call_id {} differs from the call event's {}",
            bad.call_id, calls[0].call_id
        ));
    }
    let mut call = serde_json::to_value(&calls[0]).unwrap();
    call["has_ttft"] = Value::Bool(calls[0].ttft_ms.is_some());
    call["has_usage"] = Value::Bool(calls[0].usage.is_some());
    if let Some(exp) = obs.get("call_end")
        && (unstated(exp, &call, &["error_kind", "timeout_phase"]).is_some()
            || !has_usage_of(exp, &call)
            || !is_subset(exp, &call))
    {
        return Err(format!(
            "observer: call_end mismatch\ngot: {call}\nexp: {exp}"
        ));
    }
    if let Some(secret) = secret {
        let all = serde_json::to_string(&(&attempts, &calls)).unwrap();
        if all.contains(secret) {
            return Err("observer: an event carries the credential".to_string());
        }
    }
    Ok(())
}

/// The text of a file of `tck/tls`.
fn tls_file(name: &Value) -> String {
    let path = repo_root().join("tck/tls").join(name.as_str().unwrap());
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// `SSL_CERT_FILE` names the default roots on Linux; macOS and Windows verify with the system's own store. A process
/// of its own has the variable from its start.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn trust_anchors_replace_the_default_roots() {
    let name = "trust_anchors_replace_the_default_roots";
    let authority = repo_root().join("tck/tls/authority.pem");
    if std::env::var_os("SSL_CERT_FILE").as_deref() != Some(authority.as_os_str()) {
        let status = tokio::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .env("SSL_CERT_FILE", &authority)
            .status()
            .await
            .unwrap();
        assert!(status.success());
        return;
    }
    let server = TckServerGuard::start(&repo_root());
    let http = reqwest::Client::new();
    let (_, base_url) = begin_session(&http, &server.base_url, "wire/transport/trust-anchor")
        .await
        .unwrap();
    for anchors in [None, Some("other-authority.pem")] {
        let options = ClientOptions {
            trust_anchors_pem: anchors.map(|file| tls_file(&json!(file))),
            ..ClientOptions::default()
        };
        let provider = descoped_llm_client::adapters::openai_compatible_with(
            &base_url,
            Some("key".into()),
            options,
        )
        .unwrap();
        let request = LlmRequest::new("m", vec![Message::user("hi")], 16);
        let answer = provider
            .chat()
            .unwrap()
            .dispatch(request, &CancellationToken::new())
            .await;
        if anchors.is_none() {
            answer.unwrap();
        } else {
            let error = answer.unwrap_err();
            assert!(matches!(error, LlmProviderError::Http { .. }), "{error:?}");
        }
    }
}

/// Answers the `trace_context` callback from the scenario, one item for each attempt (spec §6.7).
#[derive(Debug)]
struct ScriptedTraceContext {
    answers: Mutex<VecDeque<Value>>,
    extra_calls: AtomicUsize,
}

impl ScriptedTraceContext {
    /// The callback is asked once for each attempt, no more and no less.
    fn check(&self) -> Result<(), String> {
        let (left, extra) = (
            self.answers.lock().unwrap().len(),
            self.extra_calls.load(Ordering::SeqCst),
        );
        if left + extra == 0 {
            return Ok(());
        }
        Err(format!(
            "trace_context: {left} answers left, {extra} calls too many"
        ))
    }
}

impl TraceContextSource for ScriptedTraceContext {
    fn trace_context(&self) -> Option<TraceContext> {
        let Some(answer) = self.answers.lock().unwrap().pop_front() else {
            self.extra_calls.fetch_add(1, Ordering::SeqCst);
            return None;
        };
        assert!(answer != "fail", "the scenario makes the callback fail");
        Some(TraceContext {
            traceparent: answer.get("traceparent")?.as_str()?.to_owned(),
            tracestate: answer
                .get("tracestate")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
        })
    }
}

/// What a scenario's `chat_capabilities_override` and `client_options` set up: the options, and the
/// parts the runner drives or checks afterwards.
#[derive(Default)]
struct ScenarioClient {
    options: ClientOptions,
    cancel_after_ms: Option<u64>,
    scripted_policy: Option<Arc<ScriptedPolicy>>,
    limiter_events: Option<Arc<Mutex<Vec<Value>>>>,
    trace_contexts: Option<Arc<ScriptedTraceContext>>,
}

impl ScenarioClient {
    fn from_scenario(sc: &Value) -> Result<Self, String> {
        let mut client = Self::default();
        if let Some(caps) = sc["profile"].get("chat_capabilities_override") {
            let set: BTreeSet<ChatCapability> =
                serde_json::from_value(caps.clone()).map_err(|e| format!("caps: {e}"))?;
            client.options.chat_capabilities_override = Some(set);
        }
        let Some(co) = sc.get("client_options").and_then(Value::as_object) else {
            return Ok(client);
        };
        let opts = &mut client.options;
        for (key, duration) in [
            ("connect_timeout_ms", &mut opts.connect_timeout),
            ("unary_deadline_ms", &mut opts.unary_deadline),
            ("awaiting_response_ms", &mut opts.awaiting_response),
            ("stream_idle_ms", &mut opts.stream_idle),
        ] {
            if let Some(ms) = co.get(key).and_then(Value::as_u64) {
                *duration = Duration::from_millis(ms);
            }
        }
        let text = |key: &str| co.get(key).and_then(Value::as_str).map(str::to_owned);
        opts.openrouter_referer = text("openrouter_referer");
        opts.openrouter_title = text("openrouter_title");
        opts.openrouter_provider_preferences = co.get("openrouter_provider_preferences").cloned();
        if let Some(policy) = co.get("retry_policy") {
            client.set_retry_policy(policy)?;
        }
        if let Some(limiter) = co.get("limiter") {
            client.set_limiter(limiter)?;
        }
        client.cancel_after_ms = co.get("cancel_after_ms").and_then(Value::as_u64);
        if let Some(files) = co.get("trust_anchors").and_then(Value::as_array) {
            client.options.trust_anchors_pem = Some(files.iter().map(tls_file).collect());
        }
        if let Some(files) = co.get("client_identity") {
            let identity = ClientIdentity::new(
                tls_file(&files["certificate_chain"]),
                tls_file(&files["private_key"]),
            );
            client.options.client_identity =
                Some(identity.map_err(|e| format!("client_identity: {e}"))?);
        }
        if let Some(answers) = co.get("trace_context").and_then(Value::as_array) {
            let scripted = Arc::new(ScriptedTraceContext {
                answers: Mutex::new(answers.iter().cloned().collect()),
                extra_calls: AtomicUsize::new(0),
            });
            client.options.trace_context = Some(scripted.clone());
            client.trace_contexts = Some(scripted);
        }
        Ok(client)
    }

    /// Sets the scenario's `retry_policy`, and keeps a scripted one: the runner checks what it saw.
    fn set_retry_policy(&mut self, policy: &Value) -> Result<(), String> {
        if policy["kind"].as_str().unwrap() != "scripted" {
            self.options.retry_policy =
                build_shipped_policy(policy).map_err(|e| format!("retry_policy: {e}"))?;
            return Ok(());
        }
        let scripted = Arc::new(ScriptedPolicy {
            decisions: Mutex::new(
                policy["decisions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(decision_from)
                    .collect(),
            ),
            contexts: Mutex::new(Vec::new()),
            successes: Mutex::new(Vec::new()),
        });
        self.options.retry_policy = scripted.clone();
        self.scripted_policy = Some(scripted);
        Ok(())
    }

    /// Sets the scenario's `limiter`, and keeps a recording one's events: the runner checks them.
    fn set_limiter(&mut self, limiter: &Value) -> Result<(), String> {
        let limiter: Arc<dyn Limiter> = match limiter["kind"].as_str().unwrap() {
            "recording" => {
                let recording = Arc::new(RecordingLimiter {
                    wait: Duration::from_millis(limiter["wait_ms"].as_u64().unwrap_or(0)),
                    ..Default::default()
                });
                self.limiter_events = Some(Arc::clone(&recording.events));
                recording
            }
            "aimd" => Arc::new(
                AimdLimiter::new(aimd_params_from(limiter)).map_err(|e| format!("limiter: {e}"))?,
            ),
            other => return Err(format!("unknown limiter kind {other}")),
        };
        self.options.limiter = Some(limiter);
        Ok(())
    }
}

/// The scenario's profile, served at the session's `base_url` and the profile's `base_url_suffix`.
fn scenario_profile(prof_v: &Value, mut base_url: String) -> Result<ProviderProfile, String> {
    if let Some(suffix) = prof_v.get("base_url_suffix").and_then(Value::as_str) {
        base_url.push_str(suffix);
    }
    let kind: ProviderKind = serde_json::from_value(prof_v["kind"].clone())
        .map_err(|e| format!("invalid profile.kind: {e}"))?;
    ProviderProfile::new(ProviderProfileParams {
        id: prof_v["id"].as_str().unwrap().to_string(),
        kind,
        base_url: Some(base_url),
        api_version: prof_v
            .get("api_version")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        deployment: prof_v
            .get("deployment")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        reasoning_field: prof_v
            .get("reasoning_field")
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()
            .map_err(|e| format!("invalid profile.reasoning_field: {e}"))?,
        serves: vec![],
    })
    .map_err(|e| format!("ProviderProfile::new failed: {e}"))
}

/// Opens the server's session for a scenario: its id and its base URL.
async fn begin_session(
    http: &reqwest::Client,
    server_url: &str,
    id: &str,
) -> Result<(String, String), String> {
    let begin: Value = http
        .post(format!("{server_url}/__tck/session"))
        .json(&json!({ "scenario_id": id }))
        .send()
        .await
        .map_err(|e| format!("begin session HTTP error: {e}"))?
        .json()
        .await
        .map_err(|e| format!("begin session JSON error: {e}"))?;
    let sid = begin["session_id"]
        .as_str()
        .ok_or_else(|| format!("missing session_id in {begin}"))?;
    let base_url = begin["base_url"]
        .as_str()
        .ok_or_else(|| format!("missing base_url in {begin}"))?;
    Ok((sid.to_string(), base_url.to_string()))
}

/// The server's check of what the session received: headers, query, body and exchange count.
async fn verify_session(http: &reqwest::Client, server_url: &str, sid: &str) -> Result<(), String> {
    let verify: Value = http
        .post(format!("{server_url}/__tck/session/{sid}/verify"))
        .send()
        .await
        .map_err(|e| format!("verify HTTP error: {e}"))?
        .json()
        .await
        .map_err(|e| format!("verify JSON error: {e}"))?;
    if verify["ok"].as_bool() != Some(true) {
        return Err(format!("tck/server wire verification failed: {verify}"));
    }
    Ok(())
}

/// The call's token: cancelled at once for `cancel_after_ms: 0`, after that many milliseconds
/// otherwise.
fn scenario_cancel(cancel_after_ms: Option<u64>) -> CancellationToken {
    let cancel = CancellationToken::new();
    match cancel_after_ms {
        Some(0) => cancel.cancel(),
        Some(ms) => {
            let tok = cancel.clone();
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(ms)).await;
                tok.cancel();
            });
        }
        None => {}
    }
    cancel
}

/// The scenario's `request` as `T`; `what` names the type in the error.
fn scenario_request<T: serde::de::DeserializeOwned>(sc: &Value, what: &str) -> Result<T, String> {
    serde_json::from_value(sc["request"].clone()).map_err(|e| format!("parse {what}: {e}"))
}

/// The part of a provider a case calls, or `None` when the case expects it absent and it is.
fn expected_part<T>(found: Option<T>, exp: &Value, what: &str) -> Result<Option<T>, String> {
    match (found, exp["outcome"] == "absent") {
        (Some(part), false) => Ok(Some(part)),
        (None, true) => Ok(None),
        (found, _) => Err(format!("{what} there: {}, expected {exp}", found.is_some())),
    }
}

/// Checks a call's outcome against the case's: `ok` with `check` on the value, `error` with the
/// error the case gives.
fn check_outcome<T>(
    outcome: Result<T, LlmProviderError>,
    exp: &Value,
    check: impl FnOnce(T) -> Result<(), String>,
) -> Result<(), String> {
    match exp["outcome"].as_str().unwrap() {
        "ok" => check(outcome.map_err(|e| format!("expected ok, got error: {e:?}"))?),
        "error" => {
            let err = outcome
                .err()
                .ok_or_else(|| "expected error, got ok".to_string())?;
            verify_expected_error(&err, &exp["error"])
        }
        other => Err(format!("unknown expected outcome {other}")),
    }
}

/// Checks that a stream was abandoned exactly when the case expects it, then a stream that was
/// not as `check_outcome` does.
fn check_stream_outcome<T>(
    outcome: Result<T, LlmProviderError>,
    abandoned: bool,
    exp: &Value,
    check: impl FnOnce(T) -> Result<(), String>,
) -> Result<(), String> {
    let expected = exp["outcome"].as_str().unwrap();
    if abandoned != (expected == "abandoned") {
        return Err(format!(
            "expected outcome {expected}, abandoned: {abandoned}"
        ));
    }
    if abandoned {
        return Ok(());
    }
    check_outcome(outcome, exp, check)
}

/// Puts each received id in the place of the `{ "minted": prefix }` that stands for it in `exp`, when it is
/// the prefix and a UUID, and lists those ids in `minted` (spec §8.2).
fn fill_minted(exp: &mut Value, got: &Value, minted: &mut Vec<String>) {
    match exp {
        Value::Object(fields) => {
            for (key, field) in fields {
                let got = &got[key.as_str()];
                match (field.get("minted").and_then(Value::as_str), got.as_str()) {
                    (Some(prefix), Some(id)) if key == "id" => {
                        if id.strip_prefix(prefix).is_some_and(is_uuid_text) {
                            minted.push(id.to_owned());
                            *field = got.clone();
                        }
                    }
                    _ => fill_minted(field, got, minted),
                }
            }
        }
        Value::Array(items) => {
            for (i, item) in items.iter_mut().enumerate() {
                fill_minted(item, &got[i], minted);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
}

/// Whether `text` is a UUID in the text form of RFC 9562 section 4.
fn is_uuid_text(text: &str) -> bool {
    text.len() == 36
        && text.char_indices().all(|(i, c)| match i {
            8 | 13 | 18 | 23 => c == '-',
            _ => c.is_ascii_hexdigit(),
        })
}

/// A chat case's expectation with its minted ids filled in: all different, and the same in the chunks and the
/// response of a stream.
fn with_minted_ids(
    exp: &Value,
    chunks: &[StreamingChunk],
    outcome: &Result<LlmResponse, LlmProviderError>,
) -> Result<Value, String> {
    let mut exp = exp.clone();
    let (mut streamed, mut answered) = (Vec::new(), Vec::new());
    if let Some(want) = exp.get_mut("chunks") {
        fill_minted(want, &json!(chunks), &mut streamed);
    }
    if let (Some(want), Ok(response)) = (exp.get_mut("response"), outcome) {
        fill_minted(want, &json!(response), &mut answered);
        if !chunks.is_empty() && streamed != answered {
            return Err(format!(
                "minted ids of the chunks {streamed:?}, of the response {answered:?}"
            ));
        }
    }
    for ids in [&streamed, &answered] {
        if ids.iter().collect::<BTreeSet<_>>().len() != ids.len() {
            return Err(format!("a minted id twice: {ids:?}"));
        }
    }
    Ok(exp)
}

/// Checks a response against the case's `expected.<field>`.
fn check_response<T>(response: &T, exp: &Value, field: &str) -> Result<(), String>
where
    T: PartialEq + serde::Serialize + serde::de::DeserializeOwned,
{
    let want: T = serde_json::from_value(exp[field].clone())
        .map_err(|e| format!("parse expected {field}: {e}"))?;
    if *response != want {
        return Err(format!(
            "{field} mismatch\ngot: {}\nexp: {}",
            serde_json::to_value(response).unwrap(),
            exp[field]
        ));
    }
    Ok(())
}

/// Checks the chunks a caller received against the case's `expected.<field>`: exactly those,
/// before an error too, and none when the case leaves the field out.
fn check_chunks<T>(received: &[T], exp: &Value, field: &str) -> Result<(), String>
where
    T: PartialEq + serde::Serialize + serde::de::DeserializeOwned,
{
    let want: Vec<T> = match exp.get(field) {
        Some(v) => {
            serde_json::from_value(v.clone()).map_err(|e| format!("parse expected {field}: {e}"))?
        }
        None => Vec::new(),
    };
    if received != want.as_slice() {
        return Err(format!(
            "{field} mismatch\ngot: {}\nexp: {}",
            serde_json::to_string(received).unwrap(),
            serde_json::to_string(&want).unwrap()
        ));
    }
    Ok(())
}

/// Checks a model list against the case's `expected.models`: the same count, and each model's
/// fields as the case gives them, an absent one as not published.
fn check_models(models: &[ModelInfo], exp_models: &Value) -> Result<(), String> {
    let exp_models = exp_models
        .as_array()
        .ok_or_else(|| "expected.models must be an array".to_string())?;
    if models.len() != exp_models.len() {
        return Err(format!(
            "model count mismatch: got {}, exp {}",
            models.len(),
            exp_models.len()
        ));
    }
    for (i, (actual, expected)) in models.iter().zip(exp_models).enumerate() {
        let fields = [
            ("id", json!(actual.id)),
            ("display_name", json!(actual.display_name)),
            ("context_window", json!(actual.context_window)),
            ("max_output", json!(actual.max_output)),
            ("input_modalities", json!(actual.input_modalities)),
            ("output_modalities", json!(actual.output_modalities)),
            ("reasoning_efforts", json!(actual.reasoning_efforts)),
            ("tool_use", json!(actual.tool_use)),
            ("structured_outputs", json!(actual.structured_outputs)),
            ("web_search", json!(actual.web_search)),
            ("code_execution", json!(actual.code_execution)),
        ];
        for (field, got) in fields {
            let exp = expected.get(field).cloned().unwrap_or(Value::Null);
            if got != exp {
                return Err(format!(
                    "models[{i}].{field} mismatch: got {got}, exp {exp}"
                ));
            }
        }
    }
    Ok(())
}

/// The outcome of a call, or `cancelled` when `drop_after` passes first: the call's future is
/// dropped, Rust's native task cancellation, and the runner records the abandoned call as cancelled.
async fn within<T>(
    drop_after: Option<Duration>,
    call: impl std::future::Future<Output = Result<T, LlmProviderError>>,
) -> Result<T, LlmProviderError> {
    match drop_after {
        Some(after) => tokio::time::timeout(after, call)
            .await
            .unwrap_or(Err(LlmProviderError::Cancelled)),
        None => call.await,
    }
}

/// Reads a chat stream as the case says, into `received`: `abandon_after_chunks` drops it after
/// that many chunks, `cancel_after_chunks` cancels the call then, `pause_before_first_chunk_ms` holds it that long before its first read, and
/// `pause_after_first_chunk_ms` stops pulling for that long after the first. Returns the call's
/// outcome and whether the stream was abandoned.
async fn read_chat_stream(
    sc: &Value,
    mut stream: ChunkStream,
    cancel: &CancellationToken,
    received: &mut Vec<StreamingChunk>,
) -> Result<(Result<LlmResponse, LlmProviderError>, bool), String> {
    if let Some(ms) = sc
        .get("pause_before_first_chunk_ms")
        .and_then(Value::as_u64)
    {
        tokio::time::sleep(Duration::from_millis(ms)).await;
    }
    if let Some(n) = sc.get("abandon_after_chunks").and_then(Value::as_u64) {
        for _ in 0..n {
            match stream.next().await {
                Some(Ok(chunk)) => received.push(chunk),
                other => return Err(format!("stream ended before {n} chunks: {other:?}")),
            }
        }
        drop(stream);
        return Ok((Err(LlmProviderError::Cancelled), true));
    }
    let stream: ChunkStream = match sc.get("pause_after_first_chunk_ms").and_then(Value::as_u64) {
        Some(ms) => {
            let mut first = true;
            Box::pin(stream.then(move |item| {
                let pause = std::mem::take(&mut first);
                async move {
                    if pause {
                        tokio::time::sleep(Duration::from_millis(ms)).await;
                    }
                    item
                }
            }))
        }
        None => stream,
    };
    let cancel_after = sc.get("cancel_after_chunks").and_then(Value::as_u64);
    let outcome = collect_stream(stream, |chunk| {
        received.push(chunk.clone());
        if cancel_after == Some(received.len() as u64) {
            cancel.cancel();
        }
    })
    .await;
    Ok((outcome, false))
}

/// `client_options.close_after_ms`: drops the runner's provider that long from now. Without it the
/// provider is handed back, for the caller to hold while the call runs.
fn drop_provider_later(provider: Arc<dyn Provider>, sc: &Value) -> Option<Arc<dyn Provider>> {
    let Some(ms) = sc["client_options"]["close_after_ms"].as_u64() else {
        return Some(provider);
    };
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(ms)).await;
        drop(provider);
    });
    None
}

/// A `unary` or `stream` case: the call, the chunks the caller received, and the outcome, with the
/// response when the case gives one (`expected.response` is optional: a case may pin only the
/// outcome and its events).
async fn run_call(
    provider: Arc<dyn Provider>,
    sc: &Value,
    mode: &str,
    cancel: &CancellationToken,
) -> Result<(), String> {
    let exp = &sc["expected"];
    let Some(chat) = expected_part(provider.chat(), exp, "chat")? else {
        return Ok(());
    };
    let _provider = drop_provider_later(provider, sc);
    let mut request: LlmRequest = scenario_request(sc, "LlmRequest")?;
    set_mcp_authorization(&mut request, sc.get("mcp_authorization"))?;
    let drop_after = sc
        .get("drop_after_ms")
        .and_then(Value::as_u64)
        .map(Duration::from_millis);
    let mut received: Vec<StreamingChunk> = Vec::new();
    let (outcome, abandoned) = match mode {
        "unary" => (
            within(drop_after, chat.dispatch(request, cancel)).await,
            false,
        ),
        "stream" => match within(drop_after, chat.dispatch_stream(request, cancel)).await {
            Err(e) => (Err(e), false),
            Ok(stream) => {
                // A stream needs neither the chat nor the provider it came from.
                drop(chat);
                read_chat_stream(sc, stream, cancel, &mut received).await?
            }
        },
        other => return Err(format!("unknown mode {other}")),
    };
    let exp = &with_minted_ids(exp, &received, &outcome)?;
    check_chunks(&received, exp, "chunks")?;
    check_stream_outcome(outcome, abandoned, exp, |resp| match exp.get("response") {
        Some(_) => check_response(&resp, exp, "response"),
        None => Ok(()),
    })
}

/// Joins neighbouring audio pieces of one media type: the pieces a reader gets from a body depend
/// on the transport (spec §8.2).
fn join_audio(received: Vec<SpeechChunk>) -> Vec<SpeechChunk> {
    let mut joined: Vec<SpeechChunk> = Vec::new();
    for chunk in received {
        if let (
            Some(SpeechChunk::Audio {
                data: last,
                media_type: last_type,
            }),
            SpeechChunk::Audio { data, media_type },
        ) = (joined.last_mut(), &chunk)
            && last_type == media_type
        {
            last.extend_from_slice(data);
            continue;
        }
        joined.push(chunk);
    }
    joined
}

/// A `generate_speech_stream` case: the audio, dropped after `abandon_after_chunks` pieces when
/// the case says so, and the outcome.
async fn run_speech_stream(
    provider: Arc<dyn Provider>,
    sc: &Value,
    cancel: &CancellationToken,
) -> Result<(), String> {
    let generator = provider
        .speech_generator()
        .ok_or_else(|| "no speech generator".to_string())?;
    let _provider = drop_provider_later(provider, sc);
    let request: SpeechRequest = scenario_request(sc, "SpeechRequest")?;
    let abandon_after = sc.get("abandon_after_chunks").and_then(Value::as_u64);
    let mut received: Vec<SpeechChunk> = Vec::new();
    let mut abandoned = false;
    let outcome = match generator.generate_speech_stream(request, cancel).await {
        Err(e) => Err(e),
        Ok(mut stream) => loop {
            if abandon_after.is_some_and(|n| received.len() as u64 >= n) {
                drop(stream);
                abandoned = true;
                break Ok(());
            }
            match stream.next().await {
                Some(Ok(chunk)) => received.push(chunk),
                Some(Err(e)) => break Err(e),
                None => break Ok(()),
            }
        },
    };
    let exp = &sc["expected"];
    check_chunks(&join_audio(received), exp, "speech_chunks")?;
    check_stream_outcome(outcome, abandoned, exp, |()| Ok(()))
}

/// The scenario's call and its outcome. A part of the provider that the case expects absent, and is,
/// makes no call; what the scenario left behind is checked all the same.
async fn run_mode(
    provider: Arc<dyn Provider>,
    sc: &Value,
    cancel: &CancellationToken,
) -> Result<(), String> {
    let exp = &sc["expected"];
    match sc["mode"].as_str().unwrap() {
        "embed" => {
            let Some(embedder) = expected_part(provider.embedder(), exp, "embedder")? else {
                return Ok(());
            };
            let _provider = drop_provider_later(provider, sc);
            let request = scenario_request(sc, "EmbeddingRequest")?;
            let outcome = embedder.embed(request, cancel).await;
            check_outcome(outcome, exp, |r| {
                check_response(&r, exp, "embedding_response")
            })?;
        }
        "transcribe" => {
            let Some(transcriber) = expected_part(provider.transcriber(), exp, "transcriber")?
            else {
                return Ok(());
            };
            let _provider = drop_provider_later(provider, sc);
            let request = scenario_request(sc, "TranscriptionRequest")?;
            let outcome = transcriber.transcribe(request, cancel).await;
            check_outcome(outcome, exp, |r| {
                check_response(&r, exp, "transcription_response")
            })?;
        }
        "generate_image" => {
            let Some(generator) = expected_part(provider.image_generator(), exp, "generator")?
            else {
                return Ok(());
            };
            let _provider = drop_provider_later(provider, sc);
            let request = scenario_request(sc, "ImageRequest")?;
            let outcome = generator.generate_image(request, cancel).await;
            check_outcome(outcome, exp, |r| check_response(&r, exp, "image_response"))?;
        }
        "generate_speech" => {
            let Some(generator) = expected_part(provider.speech_generator(), exp, "generator")?
            else {
                return Ok(());
            };
            let _provider = drop_provider_later(provider, sc);
            let request = scenario_request(sc, "SpeechRequest")?;
            let outcome = generator.generate_speech(request, cancel).await;
            check_outcome(outcome, exp, |r| check_response(&r, exp, "speech_response"))?;
        }
        "generate_speech_stream" => run_speech_stream(provider, sc, cancel).await?,
        "decide" => {
            let Some(decider) = expected_part(provider.decider(), exp, "decider")? else {
                return Ok(());
            };
            let _provider = drop_provider_later(provider, sc);
            let request = scenario_request(sc, "DecisionRequest")?;
            let outcome = decider.decide(request, cancel).await;
            check_outcome(outcome, exp, |r: DecisionResponse| {
                check_response(&r, exp, "decision_response")
            })?;
        }
        "list_models" => {
            let outcome = provider.list_models(cancel).await;
            check_outcome(outcome, exp, |models| check_models(&models, &exp["models"]))?;
        }
        mode => run_call(provider, sc, mode, cancel).await?,
    }
    Ok(())
}

async fn execute_wire_scenario(
    http: &reqwest::Client,
    server_url: &str,
    sc: &Value,
) -> Result<(), String> {
    let (sid, base_url) = begin_session(http, server_url, sc["id"].as_str().unwrap()).await?;
    let profile = scenario_profile(&sc["profile"], base_url)?;
    let credential = match sc.get("credential") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_credential(v).map_err(|e| format!("parse_credential: {e}"))?),
    };
    let mut client = ScenarioClient::from_scenario(sc)?;
    let exp = &sc["expected"];
    let recorder = Arc::new(Recorder::default());
    if sc.get("faulty_observer").and_then(Value::as_bool) == Some(true) {
        client.options.observer = Some(Arc::new(FaultyObserver));
    } else if exp.get("observer").is_some() {
        client.options.observer = Some(recorder.clone());
    }
    let secret = sc
        .get("credential")
        .and_then(|c| {
            ["key", "token", "access_token"]
                .iter()
                .find_map(|f| c.get(f))
        })
        .and_then(Value::as_str);
    let provider = create_provider(profile, credential, client.options)
        .map_err(|e| format!("create_provider failed: {e}"))?;
    let cancel = scenario_cancel(client.cancel_after_ms);

    run_mode(provider, sc, &cancel).await?;
    check_observer(&recorder, exp, secret)?;
    check_retry_parts(
        exp,
        client.scripted_policy.as_deref(),
        client.limiter_events.as_deref(),
    )?;
    if let Some(trace_contexts) = client.trace_contexts {
        trace_contexts.check()?;
    }
    verify_session(http, server_url, &sid).await
}

/// `expected.policy_contexts` and `expected.limiter_events` (spec §8.2), each compared exactly.
fn check_retry_parts(
    expected: &Value,
    policy: Option<&ScriptedPolicy>,
    limiter_events: Option<&Mutex<Vec<Value>>>,
) -> Result<(), String> {
    if let Some(exp) = expected.get("policy_contexts") {
        let got = Value::Array(
            policy
                .ok_or("policy_contexts without a scripted policy")?
                .contexts
                .lock()
                .unwrap()
                .clone(),
        );
        if &got != exp {
            return Err(format!("policy_contexts mismatch\ngot: {got}\nexp: {exp}"));
        }
    }
    if let Some(exp) = expected.get("policy_successes") {
        let got = Value::Array(
            policy
                .ok_or("policy_successes without a scripted policy")?
                .successes
                .lock()
                .unwrap()
                .clone(),
        );
        if &got != exp {
            return Err(format!("policy_successes mismatch\ngot: {got}\nexp: {exp}"));
        }
    }
    if let Some(exp) = expected.get("limiter_events") {
        let got = Value::Array(
            limiter_events
                .ok_or("limiter_events without a recording limiter")?
                .lock()
                .unwrap()
                .clone(),
        );
        if &got != exp {
            return Err(format!("limiter_events mismatch\ngot: {got}\nexp: {exp}"));
        }
    }
    Ok(())
}

fn verify_expected_error(err: &LlmProviderError, exp_err: &Value) -> Result<(), String> {
    let exp_kind = exp_err["kind"].as_str().unwrap();
    if err.kind_str() != exp_kind {
        return Err(format!(
            "error kind mismatch: expected '{exp_kind}', got '{err:?}'"
        ));
    }
    match err {
        LlmProviderError::CapabilityUnsupported { capability } => {
            let exp_cap: ChatCapability =
                serde_json::from_value(exp_err["capability"].clone()).unwrap();
            if capability != &exp_cap {
                return Err(format!(
                    "capability mismatch: got {capability:?}, exp {exp_cap:?}"
                ));
            }
        }
        LlmProviderError::ContextExceeded { model, .. } => {
            if let Some(m) = exp_err.get("model").and_then(Value::as_str)
                && model != m
            {
                return Err(format!("model mismatch: got {model}, exp {m}"));
            }
        }
        LlmProviderError::Transient { status, .. } | LlmProviderError::Status { status, .. } => {
            let expected = exp_err.get("status").and_then(Value::as_u64);
            if status.map(u64::from) != expected {
                return Err(format!("status mismatch: got {status:?}, exp {expected:?}"));
            }
            if let LlmProviderError::Transient { detail, .. } = err
                && let Some(d) = exp_err.get("detail").and_then(Value::as_str)
                && detail != d
            {
                return Err(format!("detail mismatch: got {detail:?}, exp {d:?}"));
            }
            if let LlmProviderError::Status { message, .. } = err
                && let Some(m) = exp_err.get("message").and_then(Value::as_str)
                && message != m
            {
                return Err(format!("message mismatch: got {message:?}, exp {m:?}"));
            }
        }
        LlmProviderError::UpstreamTimeout { phase } => {
            if let Some(p) = exp_err.get("phase").and_then(Value::as_str)
                && phase.as_str() != p
            {
                return Err(format!("phase mismatch: got {}, exp {p}", phase.as_str()));
            }
        }
        LlmProviderError::RateLimited {
            reason,
            retry_after_seconds,
            message,
        } => {
            if let Some(r) = exp_err.get("reason")
                && json!(reason) != *r
            {
                return Err(format!("reason mismatch: got {reason:?}, exp {r}"));
            }
            let expected = exp_err.get("retry_after_seconds").and_then(Value::as_u64);
            if *retry_after_seconds != expected {
                return Err(format!(
                    "retry_after_seconds mismatch: got {retry_after_seconds:?}, exp {expected:?}"
                ));
            }
            // A case with a provider text states it.
            let expected = exp_err.get("message").and_then(Value::as_str);
            if message.as_deref() != expected {
                return Err(format!(
                    "message mismatch: got {message:?}, exp {expected:?}"
                ));
            }
        }
        LlmProviderError::Filtered { reason } => {
            if json!(reason) != exp_err["reason"] {
                return Err(format!(
                    "reason mismatch: got {reason:?}, exp {}",
                    exp_err["reason"]
                ));
            }
        }
        LlmProviderError::Configuration { message, .. } => {
            if let Some(m) = exp_err.get("message").and_then(Value::as_str)
                && message != m
            {
                return Err(format!("message mismatch: got {message:?}, exp {m:?}"));
            }
        }
        LlmProviderError::Cancelled
        | LlmProviderError::Parse { .. }
        | LlmProviderError::Http { .. }
        | LlmProviderError::Internal { .. } => {}
    }
    Ok(())
}

fn run_response_helper_vectors(root: &Path, passed: &mut Vec<String>, failed: &mut Vec<String>) {
    let doc = load_json(&root.join("tck/vectors/response-helpers.json"));
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        let resp: LlmResponse = serde_json::from_value(case["response"].clone()).unwrap();
        let exp = &case["expected"];
        // Each projection the case names must give what it expects.
        let checks = [
            exp.get("text")
                .and_then(Value::as_str)
                .map(|text| resp.text() == text),
            exp.get("thinking")
                .and_then(Value::as_str)
                .map(|thinking| resp.thinking() == thinking),
            exp.get("tool_uses")
                .and_then(Value::as_array)
                .map(|tools| &tool_uses_json(&resp) == tools),
            exp.get("container_id")
                .map(|container_id| resp.container_id() == container_id.as_str()),
            exp.get("assistant_message").map(|message| {
                resp.to_assistant_message() == serde_json::from_value(message.clone()).unwrap()
            }),
            exp.get("parse_json")
                .map(|pj| parse_json_matches(&resp, pj)),
        ];
        let ok = checks.into_iter().flatten().all(|matched| matched);

        if ok {
            passed.push(id);
        } else {
            failed.push(id);
        }
    }
}

/// The tool uses of a response in the vectors' JSON form.
fn tool_uses_json(resp: &LlmResponse) -> Vec<Value> {
    resp.tool_uses()
        .into_iter()
        .map(|t| {
            let mut m = serde_json::Map::new();
            m.insert("kind".into(), json!("tool_use"));
            m.insert("id".into(), json!(t.id));
            m.insert("name".into(), json!(t.name));
            m.insert("input".into(), Value::Object(t.input.clone()));
            if let Some(sig) = t.signature {
                m.insert("signature".into(), json!(sig));
            }
            if let Some(toolset) = t.toolset {
                m.insert("toolset".into(), json!(toolset));
            }
            if let Some(namespace) = t.namespace {
                m.insert("namespace".into(), json!(namespace));
            }
            Value::Object(m)
        })
        .collect()
}

/// Whether `parse_json` gives the value, or fails with the kind, that the case expects.
fn parse_json_matches(resp: &LlmResponse, pj: &Value) -> bool {
    match pj["outcome"].as_str().unwrap() {
        "ok" => resp.parse_json().ok().as_ref() == Some(&pj["value"]),
        "error" => {
            let exp_kind = pj["error_kind"].as_str().unwrap();
            resp.parse_json().is_err_and(|e| e.kind_str() == exp_kind)
        }
        _ => false,
    }
}

fn run_message_helper_vectors(root: &Path, passed: &mut Vec<String>, failed: &mut Vec<String>) {
    let doc = load_json(&root.join("tck/vectors/message-helpers.json"));
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        let op = case["op"].as_str().unwrap();
        let exp = &case["expected"];
        let res: Result<Message, LlmProviderError> = match op {
            "tool_result" => Ok(Message::tool_result(
                case["tool_use_id"].as_str().unwrap(),
                case["output"].as_str().unwrap(),
            )),
            "tool_error" => Ok(Message::tool_error(
                case["tool_use_id"].as_str().unwrap(),
                case["output"].as_str().unwrap(),
            )),
            "tool_results" => {
                let blocks: Vec<ContentBlock> =
                    serde_json::from_value(case["blocks"].clone()).unwrap();
                Message::tool_results(blocks)
            }
            _ => Err(LlmProviderError::internal("unknown message-helper op")),
        };
        let ok = match exp["outcome"].as_str().unwrap() {
            "ok" => {
                let exp_msg: Message = serde_json::from_value(exp["message"].clone()).unwrap();
                res.ok() == Some(exp_msg)
            }
            "error" => match (
                &res,
                exp.get("error")
                    .and_then(|e| e.get("kind"))
                    .and_then(Value::as_str),
            ) {
                (Err(e), Some(exp_kind)) => e.kind_str() == exp_kind,
                (Err(_), None) => true,
                (Ok(_), _) => false,
            },
            _ => false,
        };
        if ok {
            passed.push(id);
        } else {
            failed.push(id);
        }
    }
}

#[tokio::test]
async fn tck_conformance_100_percent() {
    let root = repo_root();
    let server = TckServerGuard::start(&root);

    let mut passed = Vec::new();
    let mut failed = Vec::new();
    let mut not_applicable = Vec::new();

    run_profile_vectors(&root, &mut passed, &mut failed);
    run_credential_vectors(&root, &mut passed, &mut failed);
    run_client_tls_vectors(&root, &mut passed, &mut failed);
    run_routing_vectors(&root, &mut passed, &mut failed);
    run_reconcile_vectors(&root, &mut passed, &mut failed);
    run_sse_vectors(&root, &mut passed, &mut failed);
    run_aggregator_vectors(&root, &mut passed, &mut failed);
    run_schema_vectors(&root, &mut passed, &mut failed);
    run_retry_vectors(&root, &mut passed, &mut failed, &mut not_applicable);
    run_limiter_vectors(&root, &mut passed, &mut failed, &mut not_applicable);
    run_safe_header_vectors(&root, &mut passed, &mut failed, &mut not_applicable);
    run_cassette_vectors(&root, &mut passed, &mut failed);
    run_request_decoding_vectors(&root, &mut passed, &mut failed);
    run_json_forms_vectors(&root, &mut passed, &mut failed);
    run_decision_vectors(&root, &mut passed, &mut failed);
    run_cassette_replay_vectors(&root, &mut passed, &mut failed, &mut not_applicable).await;
    run_response_helper_vectors(&root, &mut passed, &mut failed);
    run_message_helper_vectors(&root, &mut passed, &mut failed);
    run_wire_suites(
        &root,
        &server.base_url,
        &mut passed,
        &mut failed,
        &mut not_applicable,
    )
    .await;

    let report = json!({
        "spec_version": "0.3",
        "language": "rust",
        "passed": passed,
        "failed": failed,
        "not_applicable": not_applicable,
    });
    let report_path = root.join("tck-report-rust.json");
    std::fs::write(
        &report_path,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .expect("write tck-report-rust.json");

    assert!(
        failed.is_empty(),
        "TCK failed {} case(s): {failed:?}",
        failed.len()
    );

    let manifest = load_json(&root.join("tck/manifest.json"));
    let expected_total: usize = manifest["suites"]
        .as_array()
        .expect("manifest suites array")
        .iter()
        .map(|s| s["cases"].as_array().expect("suite cases array").len())
        .sum();
    assert_eq!(
        passed.len() + not_applicable.len(),
        expected_total,
        "passed ({}) and not applicable ({}) must add up to the manifest's {expected_total}",
        passed.len(),
        not_applicable.len()
    );

    // Run the canonical parity verifier against tck/manifest.json.
    let parity = tokio::process::Command::new("python3")
        .arg(root.join("tck/verify_parity.py"))
        .args(["--manifest"])
        .arg(root.join("tck/manifest.json"))
        .args(["--repo-root"])
        .arg(&root)
        .args(["--reports"])
        .arg(&report_path)
        .output()
        .await
        .expect("run tck/verify_parity.py");
    assert!(
        parity.status.success(),
        "parity gate failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&parity.stdout),
        String::from_utf8_lossy(&parity.stderr),
    );
}

/// A recording provider gives out the embedder of the provider inside it, and an embedder works on
/// after the provider it came from is gone.
#[tokio::test]
async fn embedder_through_a_recorder_outlives_the_provider() {
    let server = TckServerGuard::start(&repo_root());
    let begin: Value = reqwest::Client::new()
        .post(format!("{}/__tck/session", server.base_url))
        .json(&json!({ "scenario_id": "wire/embeddings/compat-numbers-without-index" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let params = ProviderProfileParams::new("local", ProviderKind::OpenaiCompatible)
        .with_base_url(begin["base_url"].as_str().unwrap());
    let profile = ProviderProfile::new(params).unwrap();
    let inner = create_provider(profile, None, ClientOptions::default()).unwrap();
    let recorder = RecordingProvider::new(inner);
    let embedder = recorder.embedder().unwrap();
    assert!(recorder.into_cassette("chat only").entries.is_empty());
    let req = EmbeddingRequest::new("qwen3-embedding", ["a", "b"]);
    let resp = embedder.embed(req, &CancellationToken::new()).await;
    assert_eq!(resp.unwrap().embeddings, [[0.5, -0.25], [0.125, 1.0]]);
}

#[tokio::test]
async fn cassette_recording_and_replay_roundtrip() {
    let root = repo_root();
    let server = TckServerGuard::start(&root);
    let http = reqwest::Client::new();

    let begin: Value = http
        .post(format!("{}/__tck/session", server.base_url))
        .json(&json!({ "scenario_id": "wire/openai-chat/loopback-authless-unary" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let base_url = begin["base_url"].as_str().unwrap().to_string();

    let profile = ProviderProfile::new(ProviderProfileParams {
        id: "ollama-local".into(),
        kind: ProviderKind::OpenaiCompatible,
        base_url: Some(base_url),
        api_version: None,
        deployment: None,
        serves: vec![],
        reasoning_field: None,
    })
    .unwrap();
    let inner = create_provider(profile, None, ClientOptions::default()).unwrap();
    let recorder = RecordingProvider::new(inner);

    let req: LlmRequest = serde_json::from_value(json!({
        "model": "qwen3-coder",
        "messages": [{ "role": "user", "content": [{ "kind": "text", "text": "Hello local" }] }],
        "max_tokens": 64,
        "tools": [],
        "response_format": { "kind": "auto" },
        "sampling": { "temperature": 0.2 }
    }))
    .unwrap();
    let cancel = CancellationToken::new();
    let live_resp = recorder
        .chat()
        .unwrap()
        .dispatch(req.clone(), &cancel)
        .await
        .unwrap();

    let cassette = recorder.into_cassette("local-echo");
    let replayer = ReplayProvider::from_cassette(ProviderKind::OpenaiCompatible, &cassette);
    let replay_resp = replayer
        .chat()
        .unwrap()
        .dispatch(req, &cancel)
        .await
        .unwrap();
    assert_eq!(live_resp, replay_resp);
    // Replay itself (FIFO, the miss, the refusals) is pinned by the cassette replay vectors.
}

#[test]
fn direct_vendor_factories_validate_and_fail_closed() {
    assert_eq!(openai("sk-ok").unwrap().kind(), ProviderKind::Openai);
    assert_eq!(gemini("gem-ok").unwrap().kind(), ProviderKind::Gemini);
    assert_eq!(
        gemini_vertex("demo-proj", "europe-west4", "ya29.tok")
            .unwrap()
            .auth_mode(),
        ProviderAuthMode::GcpAdc
    );
    assert_eq!(anthropic("sk-ant").unwrap().kind(), ProviderKind::Anthropic);
    assert_eq!(
        openrouter("sk-or").unwrap().kind(),
        ProviderKind::Openrouter
    );
    assert_eq!(
        openai_compatible("http://127.0.0.1:11434", None)
            .unwrap()
            .auth_mode(),
        ProviderAuthMode::Unspecified
    );
    assert_eq!(
        azure_openai(
            "https://example.openai.azure.com",
            "gpt-6-luna",
            "2024-10-21",
            "az-key"
        )
        .unwrap()
        .kind(),
        ProviderKind::OpenaiCompatible
    );

    // Fail closed checks
    assert_eq!(
        openai("sk-non-ascii-\u{00E9}").err().unwrap().kind_str(),
        "configuration"
    );
    assert_eq!(
        gemini_vertex("demo-proj", "europe-west4", "   ")
            .err()
            .unwrap()
            .kind_str(),
        "configuration"
    );
    assert_eq!(
        openai_compatible("http://remote.example.com", Some("sk-k".into()))
            .err()
            .unwrap()
            .kind_str(),
        "configuration"
    );
    assert_eq!(
        openai_compatible("https://remote.example.com", None)
            .err()
            .unwrap()
            .kind_str(),
        "configuration"
    );
    assert_eq!(
        azure_openai(
            "https://example.openai.azure.com",
            "..",
            "2024-10-21",
            "az-key"
        )
        .err()
        .unwrap()
        .kind_str(),
        "configuration"
    );

    // ToolUseRef converts directly into String for Message::tool_result / tool_error.
    let resp = LlmResponse {
        content: vec![ContentBlock::ToolUse {
            id: "call_ref_1".into(),
            name: "lookup".into(),
            input: serde_json::Map::new(),
            toolset: None,
            signature: None,
            namespace: None,
        }],
        finish_reason: FinishReason::ToolUse,
        usage: Default::default(),
        model_id: "gpt-6-luna".into(),
        service_tier: None,
        upstream_route: None,
    };
    let calls = resp.tool_uses();
    assert_eq!(
        Message::tool_result(calls[0], "ok"),
        Message::tool_result("call_ref_1", "ok")
    );
    assert_eq!(
        Message::tool_error(calls[0], "boom"),
        Message::tool_error("call_ref_1", "boom")
    );
}

#[tokio::test]
async fn collect_stream_pushes_before_callback_and_drops_stream() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    struct DropFlagStream {
        items: std::collections::VecDeque<Result<StreamingChunk, LlmProviderError>>,
        dropped: Arc<AtomicBool>,
    }
    impl Drop for DropFlagStream {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }
    impl futures_core::Stream for DropFlagStream {
        type Item = Result<StreamingChunk, LlmProviderError>;
        fn poll_next(
            mut self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Self::Item>> {
            std::task::Poll::Ready(self.items.pop_front())
        }
    }

    // Invalid chunk fails push() BEFORE on_chunk runs, and stream is dropped.
    let dropped = Arc::new(AtomicBool::new(false));
    let stream: ChunkStream = Box::pin(DropFlagStream {
        items: std::collections::VecDeque::from([
            Ok(StreamingChunk::TextDelta {
                text: "ok".into(),
                phase: None,
            }),
            Ok(StreamingChunk::ToolUseStop), // invalid: no matching start
        ]),
        dropped: Arc::clone(&dropped),
    });
    let mut seen = Vec::new();
    let err = collect_stream(stream, |c| seen.push(c.clone()))
        .await
        .unwrap_err();
    assert_eq!(err.kind_str(), "parse");
    assert_eq!(seen.len(), 1);
    assert!(matches!(seen[0], StreamingChunk::TextDelta { .. }));
    assert!(dropped.load(Ordering::SeqCst));
}

/// Matches every closed type of the decisions.
fn match_decision_vocabulary() {
    for t in QuestionType::ALL {
        match t {
            QuestionType::YesNo | QuestionType::Choice | QuestionType::Score => {}
        }
    }
    for q in [
        Question::yes_no("a", "x"),
        Question::choice("b", "x", ["p", "q"]),
        Question::score("c", "x", ["low", "high"]),
    ] {
        match q {
            Question::YesNo { .. } | Question::Choice { .. } | Question::Score { .. } => {}
        }
    }
    let parts = [
        StatePart::text("x"),
        StatePart::json(json!({})),
        StatePart::image(MediaSource::url("https://example.com/a.png")),
    ];
    for p in &parts {
        match p {
            StatePart::Text { .. } | StatePart::Json { .. } | StatePart::Image { .. } => {}
        }
    }
    for s in [
        DecisionState::text("x"),
        DecisionState::json(json!({})),
        DecisionState::parts(parts),
    ] {
        match s {
            DecisionState::Text { .. }
            | DecisionState::Json { .. }
            | DecisionState::Parts { .. } => {}
        }
    }
    let answers: Vec<Answer> = serde_json::from_value(json!([
        {"kind": "yes_no", "id": "a"},
        {"kind": "choice", "id": "b"},
        {"kind": "score", "id": "c"},
        {"kind": "refused", "id": "d"}
    ]))
    .unwrap();
    for a in answers {
        match a {
            Answer::YesNo { .. }
            | Answer::Choice { .. }
            | Answer::Score { .. }
            | Answer::Refused { .. } => {}
        }
    }
}

#[test]
fn closed_vocabulary_exhaustive_canaries() {
    match_decision_vocabulary();
    for k in ProviderKind::ALL {
        match k {
            ProviderKind::Openai
            | ProviderKind::OpenaiCompatible
            | ProviderKind::Gemini
            | ProviderKind::Anthropic
            | ProviderKind::Openrouter
            | ProviderKind::SystemOne => {}
        }
    }
    for p in UpstreamTimeoutPhase::ALL {
        match p {
            UpstreamTimeoutPhase::RequestDeadline
            | UpstreamTimeoutPhase::AwaitingResponse
            | UpstreamTimeoutPhase::StreamIdle => {}
        }
    }
    let _auth = [
        ProviderAuthMode::Unspecified,
        ProviderAuthMode::ApiKey,
        ProviderAuthMode::OauthBearer,
        ProviderAuthMode::GcpAdc,
    ];
    for a in _auth {
        match a {
            ProviderAuthMode::Unspecified
            | ProviderAuthMode::ApiKey
            | ProviderAuthMode::OauthBearer
            | ProviderAuthMode::GcpAdc => {}
        }
    }
    let _effort = [
        ReasoningEffort::None,
        ReasoningEffort::Minimal,
        ReasoningEffort::Low,
        ReasoningEffort::Medium,
        ReasoningEffort::High,
        ReasoningEffort::Xhigh,
        ReasoningEffort::Max,
    ];
    for e in _effort {
        match e {
            ReasoningEffort::None
            | ReasoningEffort::Minimal
            | ReasoningEffort::Low
            | ReasoningEffort::Medium
            | ReasoningEffort::High
            | ReasoningEffort::Xhigh
            | ReasoningEffort::Max => {}
        }
    }
    let _safety = [
        SafetyCategory::Safety,
        SafetyCategory::Recitation,
        SafetyCategory::Blocklist,
        SafetyCategory::ProhibitedContent,
        SafetyCategory::SensitivePii,
        SafetyCategory::Cyber,
        SafetyCategory::Bio,
        SafetyCategory::FrontierLlm,
        SafetyCategory::GeneralHarms,
        SafetyCategory::Other { reason: "x".into() },
    ];
    for s in _safety {
        match s {
            SafetyCategory::Safety
            | SafetyCategory::Recitation
            | SafetyCategory::Blocklist
            | SafetyCategory::ProhibitedContent
            | SafetyCategory::SensitivePii
            | SafetyCategory::Cyber
            | SafetyCategory::Bio
            | SafetyCategory::FrontierLlm
            | SafetyCategory::GeneralHarms
            | SafetyCategory::Other { .. } => {}
        }
    }
    let _rf = [
        ResponseFormat::Auto,
        ResponseFormat::JsonSchema {
            name: "n".into(),
            schema: json!({}),
        },
    ];
    for r in _rf {
        match r {
            ResponseFormat::Auto | ResponseFormat::JsonSchema { .. } => {}
        }
    }
    let _cb = [
        ContentBlock::text("a"),
        ContentBlock::ToolUse {
            id: "1".into(),
            name: "n".into(),
            input: Default::default(),
            toolset: None,
            signature: None,
            namespace: None,
        },
        ContentBlock::ToolResult {
            tool_use_id: "1".into(),
            output: "ok".into(),
            is_error: false,
            media: Vec::new(),
            data: None,
        },
        ContentBlock::Thinking {
            text: "t".into(),
            signature: None,
            encrypted: None,
            provider: None,
        },
        ContentBlock::RedactedThinking { data: "d".into() },
    ];
    for c in _cb {
        match c {
            ContentBlock::Text { .. }
            | ContentBlock::Image { .. }
            | ContentBlock::Document { .. }
            | ContentBlock::ToolUse { .. }
            | ContentBlock::ToolResult { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::ProviderTool { .. } => {}
        }
    }
}

#[test]
fn review_regressions_fail_closed() {
    // 1. Unknown fields on core request/sampling structs must fail closed.
    let err = serde_json::from_value::<LlmRequest>(json!({
        "model": "gpt-6.2-sol",
        "messages": [{"role": "user", "content": [{"kind": "text", "text": "hi"}]}],
        "max_tokens": 64,
        "sampling": {"temprature": 0.2}
    }))
    .unwrap_err();
    assert!(
        err.to_string().contains("unknown field"),
        "expected unknown field error, got: {err}"
    );

    // 2. Hostile Vertex project/location values must be rejected in ProviderCredential::gcp_adc.
    assert!(
        ProviderCredential::gcp_adc("my-proj", "attacker.example/x", Some("tok".into())).is_err()
    );
    assert!(ProviderCredential::gcp_adc("../evil", "us-central1", Some("tok".into())).is_err());
    assert!(ProviderCredential::gcp_adc("my-proj-1", "us-central1", Some("tok".into())).is_ok());

    // 3. An SSE line of exactly the cap ending with CRLF must succeed; one byte more must fail.
    let mut parser = SseParser::new();
    let mut exact_line = b"data: ".to_vec();
    exact_line.resize(descoped_llm_client::MAX_SSE_LINE_BYTES, b'a');
    exact_line.extend_from_slice(b"\r\n\r\n");
    let events = parser
        .push_bytes(&exact_line)
        .expect("a CRLF line of exactly the cap must succeed");
    assert_eq!(events.len(), 1);
    assert_eq!(
        events[0].data.len(),
        descoped_llm_client::MAX_SSE_LINE_BYTES - 6
    );

    let mut parser2 = SseParser::new();
    let mut over_line = b"data: ".to_vec();
    over_line.resize(descoped_llm_client::MAX_SSE_LINE_BYTES + 1, b'a');
    over_line.extend_from_slice(b"\r\n");
    let err = parser2.push_bytes(&over_line).unwrap_err();
    assert!(matches!(err, SseParseError::LineTooLong));

    // 4. Conflicting canonical_model aliases on the same profile must fail closed as AmbiguousProvider.
    let profile = ProviderProfile::new(ProviderProfileParams {
        id: "dup".into(),
        kind: ProviderKind::Openai,
        base_url: None,
        deployment: None,
        api_version: None,
        serves: vec![],
        reasoning_field: None,
    })
    .unwrap();
    let catalog: Vec<ModelSpec> = serde_json::from_value(json!([
        {
            "id": "m-one",
            "aliases": ["shared"],
            "provider": "openai",
            "display_name": "One",
            "context_window": 128000,
            "max_output": 4096,
            "capabilities": ["streaming"]
        },
        {
            "id": "m-two",
            "aliases": ["shared"],
            "provider": "openai",
            "display_name": "Two",
            "context_window": 128000,
            "max_output": 4096,
            "capabilities": ["streaming"]
        }
    ]))
    .unwrap();
    let err = resolve_model_route("shared", &catalog, &[profile]).unwrap_err();
    assert!(
        matches!(err, ModelRouteError::AmbiguousProvider { .. }),
        "expected AmbiguousProvider, got: {err:?}"
    );

    // 5. Non-ASCII secrets must fail closed as configuration across all credential kinds.
    for res in [
        ProviderCredential::api_key("sk-secret-café"),
        ProviderCredential::oauth_bearer("tok-secret-\u{00A0}"),
        ProviderCredential::gcp_adc("my-proj", "us-central1", Some("tok-é".into())),
    ] {
        let err = res.expect_err("non-ASCII secret must be rejected");
        assert_eq!(err.kind_str(), "configuration");
    }
    let gcp = ProviderCredential::gcp_adc("my-proj", "global", Some("tok-ok".into())).unwrap();
    assert_eq!(gcp.gcp_project(), Some("my-proj"));
    assert_eq!(gcp.gcp_location(), Some("global"));

    // 6. ProviderProfile::new deduplicates serves while preserving order.
    let dedup_profile = ProviderProfile::new(
        ProviderProfileParams::new("dedup-serves", ProviderKind::Openai).with_serves([
            "gpt-6.2-sol",
            "gpt-6-luna",
            "gpt-6.2-sol",
            "gpt-6-luna",
        ]),
    )
    .unwrap();
    assert_eq!(dedup_profile.serves(), &["gpt-6.2-sol", "gpt-6-luna"]);

    // 7. Leading/trailing whitespace in base_url is rejected fail-closed.
    let ws_err = ProviderProfile::new(
        ProviderProfileParams::new("ws-url", ProviderKind::OpenaiCompatible)
            .with_base_url(" https://api.example.com "),
    )
    .unwrap_err();
    assert_eq!(ws_err.kind_str(), "invalid_base_url");

    // 8. deny_unknown_fields applies to ModelInfo, CassetteEntry, and LlmCassette.
    assert!(
        serde_json::from_value::<ModelInfo>(json!({
            "id": "m1",
            "display_name": null,
            "context_window": null,
            "max_output": null,
            "extra": true
        }))
        .is_err()
    );
    assert!(
        serde_json::from_value::<CassetteEntry>(json!({
            "request_digest": "abc",
            "response": {
                "content": [],
                "finish_reason": { "kind": "end_turn" },
                "usage": { "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0 },
                "model_id": "m1"
            },
            "extra": true
        }))
        .is_err()
    );
    assert!(
        serde_json::from_value::<LlmCassette>(json!({
            "scenario": "s",
            "capabilities": [],
            "entries": [],
            "extra": true
        }))
        .is_err()
    );

    // 9. Ergonomic LlmRequest::new fluent builder produces valid requests.
    let req = LlmRequest::new("gpt-6.2-sol", vec![Message::user("hi")], 64)
        .with_reasoning(ReasoningEffort::Low);
    assert_eq!(req.model, "gpt-6.2-sol");
    assert_eq!(req.max_tokens, 64);
    assert_eq!(req.reasoning, Some(ReasoningEffort::Low));
}

#[tokio::test]
async fn http_redirect_302_is_refused_without_following() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut buf = [0u8; 4096];
        let _ = socket.read(&mut buf);
        let resp = "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/steal\r\nContent-Length: 5\r\nConnection: close\r\n\r\nFound";
        let _ = socket.write_all(resp.as_bytes());
    });

    let profile = ProviderProfile::new(
        ProviderProfileParams::new("redirect-test", ProviderKind::Openai)
            .with_base_url(format!("http://{addr}")),
    )
    .unwrap();
    let cred = ProviderCredential::api_key("sk-secret-redirect").unwrap();
    let provider = create_provider(profile, Some(cred), ClientOptions::default()).unwrap();
    let req = LlmRequest::new("gpt-6.2-sol", vec![Message::user("hi")], 32);
    let err = provider
        .chat()
        .unwrap()
        .dispatch(req, &CancellationToken::new())
        .await
        .expect_err("302 redirect must fail closed");
    assert_eq!(err.kind_str(), "status");
    server.join().unwrap();
}

#[test]
fn credential_is_required_except_for_loopback_openai_compatible() {
    let err_kind =
        |profile: ProviderProfile, cred: Option<ProviderCredential>| match create_provider(
            profile,
            cred,
            ClientOptions::default(),
        ) {
            Err(e) => e.kind_str().to_string(),
            Ok(_) => "ok".to_string(),
        };
    let hosted = ProviderProfile::new(ProviderProfileParams::new(
        "hosted",
        ProviderKind::Anthropic,
    ))
    .unwrap();
    assert_eq!(err_kind(hosted, None), "configuration");

    let remote = ProviderProfile::new(
        ProviderProfileParams::new("remote", ProviderKind::OpenaiCompatible)
            .with_base_url("https://llm.example.com"),
    )
    .unwrap();
    assert_eq!(err_kind(remote, None), "configuration");

    let loopback = ProviderProfile::new(
        ProviderProfileParams::new("local", ProviderKind::OpenaiCompatible)
            .with_base_url("http://127.0.0.1:11434"),
    )
    .unwrap();
    assert_eq!(err_kind(loopback, None), "ok");
}

#[test]
fn one_credential_builds_providers_for_several_profiles() {
    let cred = ProviderCredential::api_key("sk-or-shared").unwrap();
    for id in ["or-claude", "or-cheap"] {
        let profile =
            ProviderProfile::new(ProviderProfileParams::new(id, ProviderKind::Openrouter)).unwrap();
        assert!(create_provider(profile, Some(cred.clone()), ClientOptions::default()).is_ok());
    }
}
