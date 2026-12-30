//! TypeSafe's System One decision protocol (`spec/v0.3.md` §7.6), as TypeSafe, the hosts that serve its protocol
//! and local decision servers speak it: `POST {base}/v1/systemone` for decisions and `GET {base}/v1/models` for
//! the model list. A `system_one` provider gives out a [`Decider`] and no other call interface. OpenRouter's
//! decision route speaks the same protocol, so the `openrouter` decider writes its body and reads its answer here,
//! and the `openai` decider reads its body, its usage and its numbers with the readers here.

use crate::adapters::provider_options::with_options;
use crate::adapters::{canonical_json, take_key, token_count, upstream_error};
use crate::credential::{ProviderAuthMode, ProviderCredential};
use crate::decision::{
    Answer, ChoiceProbability, DecisionCapabilities, DecisionRequest, DecisionResponse,
    DecisionState, DecisionUsage, MAX_STATE_DEPTH, Question, QuestionType, check_decision_request,
};
use crate::egress::{
    CallSpec, ErrorResponse, HttpEgress, classify_generic_status, sensitive_header_value,
};
use crate::error::LlmProviderError;
use crate::profile::{ProviderKind, ProviderProfile};
use crate::provider::{ClientOptions, Decider, Provider};
use crate::types::{ModelInfo, TokenUsage};
use serde::de::{DeserializeSeed, Deserializer, Error as _, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;
use zeroize::Zeroizing;

pub(crate) const SYSTEM_ONE_DEFAULT_BASE_URL: &str = "https://api.typesafe.ai";

/// How far the probabilities of one answer may add up away from 1: servers round each of them.
const SUM_TOLERANCE: f64 = 0.02;

/// The phrases of an error that says the state does not fit the model: TypeSafe's code, llama.cpp's `500`,
/// Ollama's `400` and DeepInfra's `400` for a decision model, which reads a prompt in one step. Matched on the
/// lowercased text of the error.
const CONTEXT_EXCEEDED_PHRASES: [&str; 4] = [
    "max_tokens_exceeded",
    "is too large to process",
    "the prompt is longer than the context length",
    "prompt tokens exceed max_num_batched_tokens",
];

/// What every call needs: where the provider is, the credential and the egress. The provider and its decider
/// share one, so there is one copy of the secret, wiped when the last of them is dropped.
struct Connection {
    profile: ProviderProfile,
    credential: Option<ProviderCredential>,
    egress: HttpEgress,
}

pub struct SystemOneProvider {
    connection: Arc<Connection>,
}

impl SystemOneProvider {
    pub fn new(
        profile: ProviderProfile,
        credential: Option<ProviderCredential>,
        options: ClientOptions,
    ) -> Result<Self, LlmProviderError> {
        if profile.kind() != ProviderKind::SystemOne {
            return Err(LlmProviderError::configuration(
                "SystemOneProvider requires ProviderKind::SystemOne",
            ));
        }
        match &credential {
            Some(cred) => {
                auth_header(cred)?;
            }
            None if !profile.allows_authless() => {
                return Err(LlmProviderError::configuration(
                    "system_one requires an api_key or oauth_bearer credential unless its base_url is a loopback address",
                ));
            }
            None => {}
        }
        let egress = HttpEgress::new(options, &profile, credential.as_ref())?;
        Ok(Self {
            connection: Arc::new(Connection {
                profile,
                credential,
                egress,
            }),
        })
    }
}

fn auth_header(
    cred: &ProviderCredential,
) -> Result<reqwest::header::HeaderValue, LlmProviderError> {
    let Some(secret) = cred.expose_api_key().or_else(|| cred.expose_oauth_bearer()) else {
        return Err(LlmProviderError::configuration(format!(
            "system_one requires an api_key or oauth_bearer credential, got {}",
            cred.auth_mode().as_str()
        )));
    };
    sensitive_header_value(Zeroizing::new(format!("Bearer {secret}")))
}

impl Connection {
    fn url(&self, path: &str) -> String {
        let base = self
            .profile
            .base_url()
            .unwrap_or(SYSTEM_ONE_DEFAULT_BASE_URL);
        format!("{base}{path}")
    }

    fn apply_auth(
        &self,
        req: reqwest::RequestBuilder,
    ) -> Result<reqwest::RequestBuilder, LlmProviderError> {
        match &self.credential {
            Some(cred) => Ok(req.header("authorization", auth_header(cred)?)),
            None => Ok(req),
        }
    }

    fn auth_mode(&self) -> ProviderAuthMode {
        self.credential
            .as_ref()
            .map_or(ProviderAuthMode::Unspecified, ProviderCredential::auth_mode)
    }
}

#[async_trait::async_trait]
impl Provider for SystemOneProvider {
    fn name(&self) -> &str {
        self.connection.profile.id()
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::SystemOne
    }

    fn auth_mode(&self) -> ProviderAuthMode {
        self.connection.auth_mode()
    }

    fn decider(&self) -> Option<Arc<dyn Decider>> {
        Some(self.connection.clone())
    }

    async fn list_models(
        &self,
        cancel: &CancellationToken,
    ) -> Result<Vec<ModelInfo>, LlmProviderError> {
        if cancel.is_cancelled() {
            return Err(LlmProviderError::Cancelled);
        }
        let connection = &self.connection;
        let url = connection.url("/v1/models");
        connection
            .egress
            .unary(
                cancel,
                &CallSpec::list_models(),
                |client| connection.apply_auth(client.get(&url)),
                |resp| classify_error(resp, ""),
                parse_models,
                |_| None,
            )
            .await
    }
}

#[async_trait::async_trait]
impl Decider for Connection {
    fn capabilities(&self) -> DecisionCapabilities {
        capabilities()
    }

    async fn decide(
        &self,
        request: DecisionRequest,
        cancel: &CancellationToken,
    ) -> Result<DecisionResponse, LlmProviderError> {
        if cancel.is_cancelled() {
            return Err(LlmProviderError::Cancelled);
        }
        check_decision_request(&request, &self.capabilities())?;
        let body = request_body(&request, None)?;
        let url = self.url("/v1/systemone");
        self.egress
            .unary(
                cancel,
                &CallSpec::decide(&request.model, answer_usage),
                |client| {
                    let req = client
                        .post(&url)
                        .header("content-type", "application/json")
                        .body(body.clone());
                    self.apply_auth(req)
                },
                |resp| classify_error(resp, &request.model),
                |raw| parse_answer(&request, raw),
                |response| response.usage.as_ref().map(Into::into),
            )
            .await
    }
}

/// What the protocol can send: every question type, definitions of yes and no, a JSON state and a refusal, and no state
/// made of parts.
pub(crate) fn capabilities() -> DecisionCapabilities {
    DecisionCapabilities {
        question_types: QuestionType::ALL.into_iter().collect(),
        yes_no_definitions: true,
        state_json: true,
        state_parts: false,
        refusal: true,
    }
}

/// The body of `POST /v1/systemone`, with the members of `questions` and of a choice's `criteria` in the order
/// given, and any that `provider_options` adds after them. `provider` is OpenRouter's preferences object.
pub(crate) fn request_body(
    request: &DecisionRequest,
    provider: Option<&Value>,
) -> Result<String, LlmProviderError> {
    let questions: Map<String, Value> = request
        .questions
        .iter()
        .map(|question| (question.id().to_owned(), wire_question(question)))
        .collect();
    let state = match &request.state {
        DecisionState::Text { text } => Value::String(text.clone()),
        DecisionState::Json { value } => value.clone(),
        DecisionState::Parts { .. } => {
            return Err(LlmProviderError::internal(
                "a state of parts passed the pre-flight of a wire that has no form for it",
            ));
        }
    };
    let mut body = json!({ "model": request.model, "questions": questions, "state": state });
    if let Some(provider) = provider {
        body["provider"] = provider.clone();
    }
    let body = with_options(body, &request.provider_options)?;
    let by_id: HashMap<&str, &Question> = request
        .questions
        .iter()
        .map(|question| (question.id(), question))
        .collect();
    let ids: Vec<&str> = request.questions.iter().map(Question::id).collect();
    let mut out = String::new();
    let Value::Object(top) = &body else {
        return Err(LlmProviderError::internal(
            "the decision body is not a JSON object",
        ));
    };
    write_object(
        &mut out,
        top,
        &[],
        &mut |out, key, value| match (key, value) {
            ("questions", Value::Object(questions)) => {
                write_object(out, questions, &ids, &mut |out, id, value| match (
                    by_id.get(id),
                    value,
                ) {
                    (Some(Question::Choice { options, .. }), Value::Object(fields)) => {
                        let names: Vec<&str> = options.iter().map(|o| o.name.as_str()).collect();
                        write_object(
                            out,
                            fields,
                            &[],
                            &mut |out, key, value| match (key, value) {
                                ("criteria", Value::Object(criteria)) => {
                                    write_object(out, criteria, &names, &mut write_value);
                                }
                                _ => write_value(out, key, value),
                            },
                        );
                    }
                    _ => write_value(out, id, value),
                });
            }
            _ => write_value(out, key, value),
        },
    );
    Ok(out)
}

fn wire_question(question: &Question) -> Value {
    match question {
        Question::YesNo {
            instructions,
            true_means,
            false_means,
            ..
        } => {
            let mut wire = json!({ "instructions": instructions, "type": "noul" });
            let mut criteria = Map::new();
            if let Some(text) = true_means {
                criteria.insert("true".into(), json!(text));
            }
            if let Some(text) = false_means {
                criteria.insert("false".into(), json!(text));
            }
            if !criteria.is_empty() {
                wire["criteria"] = Value::Object(criteria);
            }
            wire
        }
        Question::Choice {
            instructions,
            options,
            ..
        } => {
            let criteria: Map<String, Value> = options
                .iter()
                .map(|option| (option.name.clone(), json!(option.description)))
                .collect();
            json!({ "criteria": criteria, "instructions": instructions, "type": "choice" })
        }
        Question::Score {
            instructions,
            levels,
            ..
        } => json!({ "criteria": levels, "instructions": instructions, "type": "score" }),
    }
}

/// Writes `map` with the keys of `first` that it has first, in that order, then the others; `member` writes
/// each value.
fn write_object(
    out: &mut String,
    map: &Map<String, Value>,
    first: &[&str],
    member: &mut dyn FnMut(&mut String, &str, &Value),
) {
    let rest = map
        .keys()
        .map(String::as_str)
        .filter(|k| !first.contains(k));
    out.push('{');
    let keys = first.iter().copied().filter(|k| map.contains_key(*k));
    for (i, (key, value)) in keys
        .chain(rest)
        .filter_map(|key| Some((key, map.get(key)?)))
        .enumerate()
    {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&Value::String(key.to_owned()).to_string());
        out.push(':');
        member(out, key, value);
    }
    out.push('}');
}

fn write_value(out: &mut String, _key: &str, value: &Value) {
    out.push_str(&value.to_string());
}

/// The answer to `request` in the body of a `2xx` answer (`spec/v0.3.md` §7.6, "Reading the answer").
pub(crate) fn parse_answer(
    request: &DecisionRequest,
    raw: &[u8],
) -> Result<DecisionResponse, LlmProviderError> {
    let body = read_body(raw)?;
    upstream_error(ProviderKind::SystemOne, body.get("error"), |resp| {
        classify_error(resp, &request.model)
    })?;
    read_decision(request, body)
}

/// The body of a `2xx` answer: a JSON object, each key once, nested at most [`MAX_STATE_DEPTH`] levels.
pub(crate) fn read_body(raw: &[u8]) -> Result<Map<String, Value>, LlmProviderError> {
    let body = read_unique_keys(raw)
        .map_err(|e| LlmProviderError::parse(format!("invalid decision JSON: {e}")))?;
    let Value::Object(body) = body else {
        return Err(LlmProviderError::parse(
            "the decision answer is not a JSON object",
        ));
    };
    Ok(body)
}

/// The answer to `request` in a body [`read_body`] read.
pub(crate) fn read_decision(
    request: &DecisionRequest,
    mut body: Map<String, Value>,
) -> Result<DecisionResponse, LlmProviderError> {
    let parse = |detail: String| LlmProviderError::parse(detail);
    if body.get("truncated") == Some(&Value::Bool(true)) {
        return Err(LlmProviderError::ContextExceeded {
            model: request.model.clone(),
        });
    }
    let model = match take_key(&mut body, "model") {
        Some(Value::String(model)) if !model.is_empty() => Some(model),
        _ => None,
    };
    let usage = take_key(&mut body, "usage").and_then(read_usage);
    let Some(Value::Object(mut answers)) = take_key(&mut body, "answers") else {
        return Err(parse("the decision answer has no object of answers".into()));
    };
    if let Some(id) = answers
        .keys()
        .find(|id| !request.questions.iter().any(|q| q.id() == id.as_str()))
    {
        return Err(parse(format!("an answer for {id:?}, which was not asked")));
    }
    let answers = request
        .questions
        .iter()
        .map(|question| {
            let id = question.id();
            match take_key(&mut answers, id) {
                Some(Value::Object(answer)) => read_answer(question, answer, &ANSWERS),
                Some(_) => Err(parse(format!("the answer to {id:?} is not an object"))),
                None => Err(parse(format!("no answer to {id:?}"))),
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(DecisionResponse {
        model,
        answers,
        usage,
        upstream_route: None,
        vendor: body,
    })
}

/// The tokens of a decision answer's `usage`.
pub(crate) fn answer_usage(answer: &Value) -> Option<TokenUsage> {
    let usage = read_usage(answer.get("usage")?.clone())?;
    Some((&usage).into())
}

/// `usage`, read as token counts; absent without `input_tokens`. Its fields that no count names are its
/// `vendor`, `input_tokens_details` among them without `cached_tokens` when anything else is left in it.
pub(crate) fn read_usage(usage: Value) -> Option<DecisionUsage> {
    let Value::Object(mut usage) = usage else {
        return None;
    };
    let input_tokens = take_key(&mut usage, "input_tokens")
        .as_ref()
        .and_then(token_count)?;
    let output_tokens = take_key(&mut usage, "output_tokens")
        .as_ref()
        .and_then(token_count);
    let mut cached_input_tokens = None;
    if let Some(Value::Object(mut details)) = take_key(&mut usage, "input_tokens_details") {
        cached_input_tokens = take_key(&mut details, "cached_tokens")
            .as_ref()
            .and_then(token_count);
        if !details.is_empty() {
            usage.insert("input_tokens_details".to_owned(), Value::Object(details));
        }
    }
    Some(DecisionUsage {
        input_tokens,
        output_tokens,
        cached_input_tokens,
        vendor: usage,
    })
}

/// How a wire writes an answer, where System One's and OpenAI's differ.
pub(crate) struct AnswerForm {
    /// The type of the answer to a `yes_no` question.
    pub(crate) yes_no_type: &'static str,
    /// The field of that answer with its probability.
    pub(crate) yes_no_field: &'static str,
    /// Whether the answer to a `score` question gives the levels again as `legend`.
    pub(crate) legend: bool,
    /// Reads the probabilities of the options with these names, in their order.
    pub(crate) by_name: fn(&Value, &[&str]) -> Result<Vec<f64>, String>,
    /// Reads the probabilities of the levels from 0, as many as given, in their order.
    pub(crate) by_level: fn(&Value, usize) -> Result<Vec<f64>, String>,
}

/// System One's form: the probabilities are an object, keyed by option name or level index.
const ANSWERS: AnswerForm = AnswerForm {
    yes_no_type: "noul",
    yes_no_field: "noul",
    legend: true,
    by_name: keyed,
    by_level: |value, count| {
        let indexes: Vec<String> = (0..count).map(|i| i.to_string()).collect();
        keyed(
            value,
            &indexes.iter().map(String::as_str).collect::<Vec<_>>(),
        )
    },
};

/// One answer, of the question's type or a refusal.
pub(crate) fn read_answer(
    question: &Question,
    mut answer: Map<String, Value>,
    form: &AnswerForm,
) -> Result<Answer, LlmProviderError> {
    let id = question.id().to_owned();
    let wire_type = match question {
        Question::YesNo { .. } => form.yes_no_type,
        Question::Choice { .. } => "choice",
        Question::Score { .. } => "score",
    };
    let parse = |detail: String| LlmProviderError::parse(format!("the answer to {id:?}: {detail}"));
    let found = take_key(&mut answer, "type");
    match found.as_ref().and_then(Value::as_str) {
        Some("refusal") => return Ok(Answer::Refused { id, vendor: answer }),
        Some(t) if t == wire_type => {}
        _ => {
            return Err(parse(format!(
                "its type is {}, not {wire_type} or refusal",
                found.map_or_else(|| "absent".to_owned(), |t| t.to_string())
            )));
        }
    }
    let number = |answer: &mut Map<String, Value>, name: &str, top: f64| {
        take(answer, name)
            .map(|v| {
                number_up_to(&v, top)
                    .ok_or_else(|| parse(format!("{name} is not a number from 0 to {top}")))
            })
            .transpose()
    };
    let confidence = number(&mut answer, "confidence", 1.0)?;
    match question {
        Question::YesNo { .. } => {
            let probability = number(&mut answer, form.yes_no_field, 1.0)?;
            Ok(Answer::YesNo {
                id: id.clone(),
                probability,
                confidence,
                vendor: answer,
            })
        }
        Question::Choice { options, .. } => {
            let choice = match take(&mut answer, "choice") {
                None => None,
                Some(Value::String(name)) if options.iter().any(|o| o.name == name) => Some(name),
                Some(_) => return Err(parse("choice is not the name of an option".into())),
            };
            let probabilities = take(&mut answer, "probabilities")
                .map(|v| {
                    let names: Vec<&str> = options.iter().map(|o| o.name.as_str()).collect();
                    let read = (form.by_name)(&v, &names).map_err(&parse)?;
                    Ok::<_, LlmProviderError>(
                        names
                            .into_iter()
                            .zip(read)
                            .map(|(name, probability)| ChoiceProbability {
                                name: name.to_owned(),
                                probability,
                            })
                            .collect(),
                    )
                })
                .transpose()?;
            Ok(Answer::Choice {
                id: id.clone(),
                choice,
                probabilities,
                confidence,
                vendor: answer,
            })
        }
        Question::Score { levels, .. } => {
            if form.legend {
                // The levels again by index: the caller has them.
                take_key(&mut answer, "legend");
            }
            let score = number(&mut answer, "score", levels.len().saturating_sub(1) as f64)?;
            let probabilities = take(&mut answer, "probabilities")
                .map(|v| (form.by_level)(&v, levels.len()).map_err(&parse))
                .transpose()?;
            Ok(Answer::Score {
                id: id.clone(),
                score,
                probabilities,
                confidence,
                vendor: answer,
            })
        }
    }
}

/// A field of an answer; one whose value is null is absent.
fn take(answer: &mut Map<String, Value>, name: &str) -> Option<Value> {
    take_key(answer, name).filter(|v| !v.is_null())
}

/// The probabilities of an object whose keys are exactly `keys`, in their order, adding up to 1.
fn keyed(value: &Value, keys: &[&str]) -> Result<Vec<f64>, String> {
    let Value::Object(map) = value else {
        return Err("probabilities is not an object".into());
    };
    if map.len() != keys.len() {
        return Err("probabilities does not have one entry per option or level".into());
    }
    let read = keys
        .iter()
        .map(|&key| {
            let p = map
                .get(key)
                .ok_or_else(|| format!("probabilities has no entry for {key:?}"))?;
            probability(p)
                .ok_or_else(|| format!("the probability of {key:?} is not a number from 0 to 1"))
        })
        .collect::<Result<Vec<f64>, String>>()?;
    adds_up_to_one(&read)?;
    Ok(read)
}

/// The probabilities of one answer, which add up to 1 within [`SUM_TOLERANCE`].
pub(crate) fn adds_up_to_one(probabilities: &[f64]) -> Result<(), String> {
    let sum: f64 = probabilities.iter().sum();
    if (sum - 1.0).abs() > SUM_TOLERANCE {
        return Err(format!("the probabilities add up to {sum}, not 1"));
    }
    Ok(())
}

/// A number from 0 to 1.
pub(crate) fn probability(value: &Value) -> Option<f64> {
    number_up_to(value, 1.0)
}

/// A number from 0 to `top`.
fn number_up_to(value: &Value, top: f64) -> Option<f64> {
    value.as_f64().filter(|n| (0.0..=top).contains(n))
}

/// A JSON body read with its depth bounded and every object's keys checked (`spec/v0.3.md` §7.6): a body nested more
/// than [`MAX_STATE_DEPTH`] levels is refused before it is read, and a key given twice is an error, so a wrong answer
/// is not read as a right one. `serde_json` builds the value itself: how it shows a number to a visitor depends on a
/// feature (`arbitrary_precision`) that another crate of the build can turn on.
fn read_unique_keys(raw: &[u8]) -> Result<Value, serde_json::Error> {
    if nested_deeper_than(raw, MAX_STATE_DEPTH) {
        return Err(serde_json::Error::custom(format!(
            "the body is nested more than {MAX_STATE_DEPTH} levels deep"
        )));
    }
    let mut deserializer = serde_json::Deserializer::from_slice(raw);
    UniqueKeys.deserialize(&mut deserializer)?;
    deserializer.end()?;
    serde_json::from_slice(raw)
}

/// Whether the objects and arrays of a JSON text nest more than `max` levels; brackets inside a string do not count.
fn nested_deeper_than(raw: &[u8], max: usize) -> bool {
    let (mut depth, mut in_string, mut escaped) = (0_usize, false, false);
    for byte in raw {
        match byte {
            _ if escaped => escaped = false,
            b'\\' if in_string => escaped = true,
            b'"' => in_string = !in_string,
            _ if in_string => {}
            b'[' | b'{' => {
                depth += 1;
                if depth > max {
                    return true;
                }
            }
            b']' | b'}' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    false
}

/// Reads past one JSON value and refuses an object that gives a key twice, at any depth.
#[derive(Clone, Copy)]
struct UniqueKeys;

impl<'de> DeserializeSeed<'de> for UniqueKeys {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for UniqueKeys {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E>(self, _: &str) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element_seed(self)?.is_some() {}
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<(), A::Error> {
        let mut keys = HashSet::new();
        while let Some(key) = access.next_key::<String>()? {
            access.next_value_seed(self)?;
            if !keys.insert(key) {
                return Err(A::Error::custom("an object holds a key twice"));
            }
        }
        Ok(())
    }
}

/// `GET /v1/models` in TypeSafe's shape: `models[].name`.
fn parse_models(raw: &[u8]) -> Result<Vec<ModelInfo>, LlmProviderError> {
    let body: Value = serde_json::from_slice(raw)
        .map_err(|e| LlmProviderError::parse(format!("invalid models list JSON: {e}")))?;
    upstream_error(ProviderKind::SystemOne, body.get("error"), |resp| {
        classify_error(resp, "")
    })?;
    let models = body
        .get("models")
        .and_then(Value::as_array)
        .ok_or_else(|| LlmProviderError::parse("models list response missing 'models' array"))?;
    models
        .iter()
        .map(|entry| {
            let name = entry
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
                .ok_or_else(|| {
                    LlmProviderError::parse("models list entry missing non-empty 'name'")
                })?;
            Ok(ModelInfo {
                id: name.to_owned(),
                ..ModelInfo::default()
            })
        })
        .collect()
}

/// A non-`2xx` answer (`spec/v0.3.md` §7.6, "Errors"), keyed on the protocol and never on a model name.
fn classify_error(resp: &ErrorResponse<'_>, model: &str) -> LlmProviderError {
    let text = error_text(resp.body);
    context_exceeded(resp.status, &text, model)
        .unwrap_or_else(|| classify_generic_status(resp, text))
}

/// `context_exceeded` when an error of `status`, `400` or above but not `402` or `429`, says in `text` that the state
/// does not fit the model (`spec/v0.3.md` §7.6, System One rule 2), whatever the status says.
pub(crate) fn context_exceeded(status: u16, text: &str, model: &str) -> Option<LlmProviderError> {
    let lower = text.to_lowercase();
    (status >= 400
        && !matches!(status, 402 | 429)
        && CONTEXT_EXCEEDED_PHRASES
            .iter()
            .any(|phrase| lower.contains(phrase)))
    .then(|| LlmProviderError::ContextExceeded {
        model: model.to_owned(),
    })
}

/// The text of an error body, read from the shapes the servers of the protocol send.
fn error_text(body: &[u8]) -> String {
    let raw = || String::from_utf8_lossy(body).into_owned();
    let Ok(Value::Object(fields)) = serde_json::from_slice::<Value>(body) else {
        return raw();
    };
    let detail = fields.get("detail");
    let error = fields.get("error");
    if let Some(Value::String(text)) = detail {
        return text.clone();
    }
    if let Some(Value::Array(entries)) = detail
        && let Some(text) = validation_text(entries)
    {
        return text;
    }
    if let Some(Value::Object(object)) = detail {
        return coded_message(object).unwrap_or_else(|| canonical_json(object.clone()));
    }
    if let Some(Value::Object(object)) = error
        && let Some(text) = coded_message(object)
    {
        return text;
    }
    if let Some(text) = coded_message(&fields) {
        return text;
    }
    if let Some(Value::String(text)) = error {
        return text.clone();
    }
    raw()
}

/// FastAPI's validation entries: each `msg`, after its `loc` joined with `.` and `: `.
fn validation_text(entries: &[Value]) -> Option<String> {
    let texts: Vec<String> = entries
        .iter()
        .filter_map(|entry| {
            let message = entry.get("msg")?.as_str()?;
            let location: Option<Vec<String>> = entry
                .get("loc")
                .and_then(Value::as_array)
                .filter(|loc| !loc.is_empty())
                .and_then(|loc| {
                    loc.iter()
                        .map(|part| match part {
                            Value::String(s) => Some(s.clone()),
                            Value::Number(n) if n.is_i64() || n.is_u64() => Some(n.to_string()),
                            Value::Null
                            | Value::Bool(_)
                            | Value::Number(_)
                            | Value::Array(_)
                            | Value::Object(_) => None,
                        })
                        .collect()
                });
            Some(match location {
                Some(parts) => format!("{}: {message}", parts.join(".")),
                None => message.to_owned(),
            })
        })
        .collect();
    (!texts.is_empty()).then(|| texts.join("; "))
}

/// An object's `message` string, after its `code`, or else its `type`, and `: ` when that is a non-empty string.
fn coded_message(object: &Map<String, Value>) -> Option<String> {
    let message = object.get("message")?.as_str()?;
    let named = |key: &str| {
        object
            .get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
    };
    Some(match named("code").or_else(|| named("type")) {
        Some(prefix) => format!("{prefix}: {message}"),
        None => message.to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decision::{ChoiceOption, DecisionState};

    fn error_response(status: u16, body: &[u8]) -> ErrorResponse<'_> {
        ErrorResponse {
            status,
            body,
            retry_after: None,
            kind: ProviderKind::SystemOne,
            after_head: false,
        }
    }

    #[test]
    fn the_body_keeps_the_order_of_questions_and_options() {
        let request = DecisionRequest::new(
            "m",
            DecisionState::text("s"),
            vec![
                Question::score("z", "x", ["low", "high"]),
                Question::choice(
                    "b",
                    "x",
                    [
                        ChoiceOption::new("zeta"),
                        ChoiceOption::new("alpha").with_description("A"),
                    ],
                ),
                Question::yes_no("a", "x"),
            ],
        );
        let body = request_body(&request, None).unwrap();
        assert_eq!(
            body,
            r#"{"model":"m","questions":{"z":{"criteria":["low","high"],"instructions":"x","type":"score"},"b":{"criteria":{"zeta":null,"alpha":"A"},"instructions":"x","type":"choice"},"a":{"instructions":"x","type":"noul"}},"state":"s"}"#
        );
        let mut options = Map::new();
        options.insert(
            "questions".into(),
            json!({"b": {"criteria": {"beta": "B"}}, "y": {}}),
        );
        let body = request_body(
            &request.with_provider_options(options),
            Some(&json!({"sort": "price"})),
        )
        .unwrap();
        assert!(
            body.contains(r#""criteria":{"zeta":null,"alpha":"A","beta":"B"}"#)
                && body.contains(r#""type":"noul"},"y":{}}"#)
                && body.contains(r#""provider":{"sort":"price"}"#),
            "{body}"
        );
    }

    #[test]
    fn error_text_reads_each_shape() {
        let cases: [(&str, &str); 9] = [
            (r#"{"detail":"bad"}"#, "bad"),
            (
                r#"{"detail":[{"loc":["body",0],"msg":"m1"},{"loc":[],"msg":"m2"},{"msg":7}]}"#,
                "body.0: m1; m2",
            ),
            (r#"{"detail":{"code":"c","message":"m"}}"#, "c: m"),
            (r#"{"detail":{"reason":"r"}}"#, r#"{"reason":"r"}"#),
            (
                r#"{"error":{"code":500,"message":"m","type":"server_error"}}"#,
                "server_error: m",
            ),
            (
                r#"{"object":"error","message":"m","type":"","code":400}"#,
                "m",
            ),
            (r#"{"error":"plain"}"#, "plain"),
            (r#"{"detail":[{"loc":["a"]}],"error":"e"}"#, "e"),
            ("Bad Gateway", "Bad Gateway"),
        ];
        for (body, text) in cases {
            assert_eq!(error_text(body.as_bytes()), text, "{body}");
        }
    }

    #[test]
    fn over_context_is_keyed_on_the_text_not_the_status() {
        for (status, body) in [
            (
                400,
                r#"{"detail":{"code":"max_tokens_exceeded","message":"m"}}"#,
            ),
            (
                500,
                r#"{"error":{"message":"input (9 tokens) is too large to process"}}"#,
            ),
            (
                400,
                r#"{"error":"The prompt is longer than the context length"}"#,
            ),
            (
                400,
                r#"{"error":{"message":"question 'q': 9 prompt tokens exceed max_num_batched_tokens=8","type":"BadRequestError","code":400}}"#,
            ),
        ] {
            assert!(matches!(
                classify_error(&error_response(status, body.as_bytes()), "m"),
                LlmProviderError::ContextExceeded { .. }
            ));
        }
        assert!(matches!(
            classify_error(
                &error_response(429, br#"{"detail":"max_tokens_exceeded"}"#),
                "m"
            ),
            LlmProviderError::RateLimited { .. }
        ));
    }

    #[test]
    fn a_key_given_twice_is_refused_at_any_depth() {
        assert!(read_unique_keys(br#"{"a":[{"b":1,"b":2}]}"#).is_err());
        let value = read_unique_keys(br#"{"a":[{"b":1.5,"c":-2,"d":null,"e":true}]}"#).unwrap();
        assert_eq!(value, json!({"a":[{"b":1.5,"c":-2,"d":null,"e":true}]}));
    }

    #[test]
    fn a_body_deeper_than_the_bound_is_refused_without_descending() {
        let nested = |levels: usize| {
            let mut raw = "[".repeat(levels);
            raw.push_str(&"]".repeat(levels));
            raw
        };
        assert!(read_unique_keys(nested(MAX_STATE_DEPTH).as_bytes()).is_ok());
        let err = read_unique_keys(nested(MAX_STATE_DEPTH + 1).as_bytes()).unwrap_err();
        assert!(
            err.to_string().contains("nested more than 64 levels"),
            "{err}"
        );
        let request = DecisionRequest::new(
            "m",
            DecisionState::text("state"),
            vec![Question::YesNo {
                id: "q".into(),
                instructions: "Q?".into(),
                true_means: None,
                false_means: None,
            }],
        );
        let huge = nested(8 * 1024 * 1024);
        assert!(matches!(
            parse_answer(&request, huge.as_bytes()),
            Err(LlmProviderError::Parse { .. })
        ));
    }

    #[test]
    fn the_factory_gives_a_decider_and_nothing_else() {
        use crate::adapters::system_one_with;
        let remote = system_one_with(None, None, ClientOptions::default());
        assert!(matches!(
            remote,
            Err(LlmProviderError::Configuration { .. })
        ));
        let local = system_one_with(
            None,
            Some("http://127.0.0.1:11434".into()),
            ClientOptions::default(),
        )
        .unwrap();
        assert_eq!(local.kind(), ProviderKind::SystemOne);
        assert_eq!(local.auth_mode(), ProviderAuthMode::Unspecified);
        assert!(local.decider().is_some());
        assert!(local.chat().is_none());
        assert!(local.embedder().is_none());
        assert!(local.transcriber().is_none());
        assert!(local.image_generator().is_none());
        assert!(local.speech_generator().is_none());
        let hosted = crate::adapters::system_one("ts-key").unwrap();
        assert_eq!(hosted.auth_mode(), ProviderAuthMode::ApiKey);
    }

    #[test]
    fn a_bearer_token_is_sent_and_gcp_adc_is_refused() {
        let token = ProviderCredential::oauth_bearer("tok-canary").unwrap();
        assert!(auth_header(&token).unwrap().is_sensitive());
        let adc =
            ProviderCredential::gcp_adc("p", "us-central1", Some("ya29.canary".into())).unwrap();
        let err = auth_header(&adc).unwrap_err();
        assert!(!err.to_string().contains("ya29.canary"));
    }
}
