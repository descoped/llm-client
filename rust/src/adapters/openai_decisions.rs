//! OpenAI's decision route (`spec/v0.3.md` §7.6, OpenAI): `POST {base}/v1/decisions`. The `openai` provider gives
//! out the decider; this module writes its body and reads its answer, with System One's readers for the body, the
//! usage and the numbers.

use crate::adapters::provider_options::with_options;
use crate::adapters::system_one::{adds_up_to_one, probability, read_body, read_usage, take};
use crate::adapters::{media_url, openai_dialect_error, take_key, upstream_error};
use crate::decision::{
    Answer, ChoiceProbability, DecisionCapabilities, DecisionRequest, DecisionResponse,
    DecisionState, Question, QuestionType, StatePart,
};
use crate::egress::ErrorResponse;
use crate::error::LlmProviderError;
use crate::profile::ProviderKind;
use serde_json::{Map, Value, json};
use std::collections::HashMap;

/// OpenAI's message for a state longer than the model reads, lowercased: a `400` with no code.
const OVER_CONTEXT_PHRASE: &str = "decision input exceeds the token limit";

/// What OpenAI's route can send: every question type, a JSON state, a state made of parts and a refusal, and no
/// definitions of yes and no, for which its `predicate` has no field.
pub(crate) fn capabilities() -> DecisionCapabilities {
    DecisionCapabilities {
        question_types: QuestionType::ALL.into_iter().collect(),
        yes_no_definitions: false,
        state_json: true,
        state_parts: true,
        refusal: true,
    }
}

/// Step 5 of the pre-flight: OpenAI takes JSON as an object or an array of objects, so a JSON array that holds
/// anything else is refused, as the whole state or as a part of it.
pub(crate) fn check_state(request: &DecisionRequest) -> Result<(), LlmProviderError> {
    match &request.state {
        DecisionState::Text { .. } => Ok(()),
        DecisionState::Json { value } => check_json(value),
        DecisionState::Parts { parts } => parts.iter().try_for_each(|part| match part {
            StatePart::Json { value } => check_json(value),
            StatePart::Text { .. } | StatePart::Image { .. } => Ok(()),
        }),
    }
}

fn check_json(value: &Value) -> Result<(), LlmProviderError> {
    match value.as_array() {
        Some(items) if !items.iter().all(Value::is_object) => Err(LlmProviderError::configuration(
            "openai takes JSON in a state as an object or an array of objects",
        )),
        Some(_) | None => Ok(()),
    }
}

/// The body of `POST /v1/decisions`: the questions as a list in the order asked, each named by its id.
pub(crate) fn request_body(request: &DecisionRequest) -> Result<Value, LlmProviderError> {
    let input = match &request.state {
        DecisionState::Text { text } => json!(text),
        DecisionState::Json { value } => user_message(vec![json_part(value)]),
        DecisionState::Parts { parts } => user_message(parts.iter().map(wire_part).collect()),
    };
    let questions: Vec<Value> = request.questions.iter().map(wire_question).collect();
    with_options(
        json!({ "model": request.model, "input": input, "questions": questions }),
        &request.provider_options,
    )
}

/// The `input` of one user message with `content` as its parts.
fn user_message(content: Vec<Value>) -> Value {
    json!([{ "role": "user", "content": content }])
}

fn wire_part(part: &StatePart) -> Value {
    match part {
        StatePart::Text { text } => json!({ "type": "input_text", "text": text }),
        StatePart::Json { value } => json_part(value),
        StatePart::Image { source } => {
            json!({ "type": "input_image", "image_url": media_url(source) })
        }
    }
}

fn json_part(value: &Value) -> Value {
    json!({ "type": "input_json", "data": value })
}

fn wire_question(question: &Question) -> Value {
    match question {
        // Definitions of yes and no are refused before the body is written: the predicate has no field for them.
        Question::YesNo {
            id, instructions, ..
        } => json!({ "type": "predicate", "name": id, "instructions": instructions }),
        Question::Choice {
            id,
            instructions,
            options,
        } => {
            let choices: Vec<Value> = options
                .iter()
                .map(|option| {
                    let mut choice = json!({ "value": option.name });
                    if let Some(description) = &option.description {
                        choice["description"] = json!(description);
                    }
                    choice
                })
                .collect();
            json!({ "type": "choice", "name": id, "instructions": instructions, "choices": choices })
        }
        Question::Score {
            id,
            instructions,
            levels,
        } => {
            let levels: Vec<Value> = levels
                .iter()
                .map(|level| json!({ "label": level }))
                .collect();
            json!({ "type": "score", "name": id, "instructions": instructions, "levels": levels })
        }
    }
}

/// The answer to `request` in the body of a `2xx` answer (`spec/v0.3.md` §7.6, OpenAI, "Reading the answer").
pub(crate) fn parse_answer(
    request: &DecisionRequest,
    raw: &[u8],
) -> Result<DecisionResponse, LlmProviderError> {
    let parse = |detail: String| LlmProviderError::parse(detail);
    let mut body = read_body(raw)?;
    upstream_error(ProviderKind::Openai, body.get("error"), |resp| {
        classify_error(resp, &request.model)
    })?;
    let model = match take_key(&mut body, "model") {
        Some(Value::String(model)) if !model.is_empty() => Some(model),
        _ => None,
    };
    let usage = take_key(&mut body, "usage").and_then(read_usage);
    let Some(Value::Array(list)) = take_key(&mut body, "answers") else {
        return Err(parse("the decision answer has no list of answers".into()));
    };
    let mut by_id: HashMap<&str, Map<String, Value>> = HashMap::with_capacity(list.len());
    for item in list {
        let Value::Object(mut answer) = item else {
            return Err(parse("an answer is not an object".into()));
        };
        let name = take_key(&mut answer, "name");
        let Some(question) = name
            .as_ref()
            .and_then(Value::as_str)
            .and_then(|name| request.questions.iter().find(|q| q.id() == name))
        else {
            return Err(parse(format!(
                "an answer named {}, which is not the id of a question",
                name.map_or_else(|| "nothing".to_owned(), |name| name.to_string())
            )));
        };
        if by_id.insert(question.id(), answer).is_some() {
            return Err(parse(format!("two answers to {:?}", question.id())));
        }
    }
    let answers = request
        .questions
        .iter()
        .map(|question| match by_id.remove(question.id()) {
            Some(answer) => read_answer(question, answer),
            None => Err(parse(format!("no answer to {:?}", question.id()))),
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

/// One answer, of the question's type or a refusal.
fn read_answer(
    question: &Question,
    mut answer: Map<String, Value>,
) -> Result<Answer, LlmProviderError> {
    let id = question.id().to_owned();
    let wire_type = match question {
        Question::YesNo { .. } => "predicate",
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
    let read_probability = |answer: &mut Map<String, Value>, name: &str| {
        take(answer, name)
            .map(|v| {
                probability(&v).ok_or_else(|| parse(format!("{name} is not a number from 0 to 1")))
            })
            .transpose()
    };
    let confidence = read_probability(&mut answer, "confidence")?;
    match question {
        Question::YesNo { .. } => {
            let probability = read_probability(&mut answer, "probability")?;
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
                    let read = listed(&v, options.len(), |value| {
                        let name = value.as_str()?;
                        options.iter().position(|option| option.name == name)
                    })
                    .map_err(&parse)?;
                    Ok::<_, LlmProviderError>(
                        options
                            .iter()
                            .zip(read)
                            .map(|(option, probability)| ChoiceProbability {
                                name: option.name.clone(),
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
            let top = levels.len().saturating_sub(1) as f64;
            let score = take(&mut answer, "score")
                .map(|v| {
                    v.as_f64()
                        .filter(|s| (0.0..=top).contains(s))
                        .ok_or_else(|| parse(format!("score is not a number from 0 to {top}")))
                })
                .transpose()?;
            let probabilities = take(&mut answer, "probabilities")
                .map(|v| {
                    listed(&v, levels.len(), |value| {
                        let index = value.as_f64()?;
                        (index.fract() == 0.0 && (0.0..=top).contains(&index))
                            .then_some(index as usize)
                    })
                    .map_err(&parse)
                })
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

/// The probabilities of a list of `{ value, probability }` entries, one for each of `count` options or levels:
/// `index_of` gives the place of an entry's `value`. They are returned in that order and add up to 1.
fn listed(
    value: &Value,
    count: usize,
    index_of: impl Fn(&Value) -> Option<usize>,
) -> Result<Vec<f64>, String> {
    let Value::Array(entries) = value else {
        return Err("probabilities is not a list".into());
    };
    if entries.len() != count {
        return Err("probabilities does not have one entry per option or level".into());
    }
    let mut read: Vec<Option<f64>> = vec![None; count];
    for entry in entries {
        let Value::Object(entry) = entry else {
            return Err("an entry of probabilities is not an object".into());
        };
        let value = entry.get("value").unwrap_or(&Value::Null);
        let index = index_of(value).ok_or_else(|| {
            format!(
                "an entry of probabilities has the value {value}, which is not an option or level"
            )
        })?;
        let p = entry
            .get("probability")
            .and_then(probability)
            .ok_or_else(|| format!("the probability of {value} is not a number from 0 to 1"))?;
        if read[index].replace(p).is_some() {
            return Err(format!("probabilities has the value {value} twice"));
        }
    }
    // One entry for each place and none twice, so every place is filled.
    let read: Vec<f64> = read.into_iter().flatten().collect();
    adds_up_to_one(&read)?;
    Ok(read)
}

/// The error of OpenAI's decision route: the state that is too long, then the errors of the `openai` kind.
pub(crate) fn classify_error(resp: &ErrorResponse<'_>, model: &str) -> LlmProviderError {
    over_context(resp, model).unwrap_or_else(|| openai_dialect_error(resp, model))
}

/// `context_exceeded` for OpenAI's `400` for a state longer than the model reads: no code, the type absent or
/// `invalid_request_error`, and its message (`spec/v0.3.md` §7.6, OpenAI, "Errors").
fn over_context(resp: &ErrorResponse<'_>, model: &str) -> Option<LlmProviderError> {
    if resp.status != 400 {
        return None;
    }
    let body: Value = serde_json::from_slice(resp.body).ok()?;
    let error = body.get("error")?;
    let named = |key: &str| {
        error
            .get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
    };
    let over = named("code").is_none()
        && matches!(named("type"), None | Some("invalid_request_error"))
        && named("message")?
            .to_lowercase()
            .contains(OVER_CONTEXT_PHRASE);
    over.then(|| LlmProviderError::ContextExceeded {
        model: model.to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decision::ChoiceOption;

    fn request(state: DecisionState) -> DecisionRequest {
        DecisionRequest::new(
            "gpt-6-luna",
            state,
            vec![
                Question::yes_no("damaged", "Damaged?"),
                Question::choice(
                    "department",
                    "Which?",
                    [
                        ChoiceOption::new("billing").with_description("Payments"),
                        ChoiceOption::new("shipping"),
                    ],
                ),
                Question::score("urgency", "Urgent?", ["low", "high"]),
            ],
        )
    }

    #[test]
    fn the_body_lists_the_questions_by_name() {
        let body = request_body(&request(DecisionState::json(json!({"order": 1})))).unwrap();
        assert_eq!(
            body,
            json!({
                "model": "gpt-6-luna",
                "input": [{"role": "user", "content": [{"type": "input_json", "data": {"order": 1}}]}],
                "questions": [
                    {"type": "predicate", "name": "damaged", "instructions": "Damaged?"},
                    {"type": "choice", "name": "department", "instructions": "Which?",
                     "choices": [{"value": "billing", "description": "Payments"}, {"value": "shipping"}]},
                    {"type": "score", "name": "urgency", "instructions": "Urgent?",
                     "levels": [{"label": "low"}, {"label": "high"}]}
                ]
            })
        );
    }

    #[test]
    fn a_json_array_must_hold_objects_only() {
        for (value, ok) in [
            (json!([]), true),
            (json!([{"a": 1}, {}]), true),
            (json!({"a": [1]}), true),
            (json!([{"a": 1}, 2]), false),
            (json!([[{"a": 1}]]), false),
        ] {
            assert_eq!(
                check_state(&request(DecisionState::json(value.clone()))).is_ok(),
                ok,
                "{value}"
            );
        }
    }

    #[test]
    fn answers_are_matched_by_name() {
        let body = br#"{"model":"gpt-6-luna","answers":[
            {"type":"score","name":"urgency","score":1.0,"probabilities":[{"value":1,"label":"high","probability":1.0},{"value":0,"label":"low","probability":0.0}],"confidence":1.0},
            {"type":"refusal","name":"damaged"},
            {"type":"choice","name":"department","choice":"shipping","probabilities":[{"value":"shipping","probability":0.75},{"value":"billing","probability":0.25}],"confidence":0.5}
        ]}"#;
        let response = parse_answer(&request(DecisionState::text("s")), body).unwrap();
        assert_eq!(
            response.answers[0],
            Answer::Refused {
                id: "damaged".into(),
                vendor: Map::new()
            }
        );
        let Answer::Choice { probabilities, .. } = &response.answers[1] else {
            panic!("{:?}", response.answers[1]);
        };
        assert_eq!(probabilities.as_ref().unwrap()[0].probability, 0.25);
        let Answer::Score { probabilities, .. } = &response.answers[2] else {
            panic!("{:?}", response.answers[2]);
        };
        assert_eq!(probabilities.as_deref(), Some(&[0.0, 1.0][..]));
        assert!(
            crate::decision::parse_decision(
                ProviderKind::Openai,
                &request(DecisionState::text("s")),
                body
            )
            .is_ok()
        );
    }

    #[test]
    fn a_wrong_answer_is_parse() {
        let request = request(DecisionState::text("s"));
        for body in [
            r#"{"answers":{}}"#,
            r#"{"answers":[{"type":"predicate","name":"damaged","probability":0.5},{"type":"predicate","name":"damaged","probability":0.5}]}"#,
            r#"{"answers":[{"type":"predicate","name":null,"probability":0.5}]}"#,
            r#"{"answers":[{"type":"refusal","name":"damaged"},{"type":"refusal","name":"department"},{"type":"score","name":"urgency","probabilities":[{"value":0,"probability":0.5},{"value":0,"probability":0.5}]}]}"#,
            r#"{"answers":[{"type":"refusal","name":"damaged"},{"type":"refusal","name":"department"},{"type":"score","name":"urgency","probabilities":[{"value":0.5,"probability":0.5},{"value":1,"probability":0.5}]}]}"#,
            r#"{"answers":[{"type":"refusal","name":"damaged"},{"type":"choice","name":"department","choice":true},{"type":"refusal","name":"urgency"}]}"#,
        ] {
            assert!(
                matches!(
                    parse_answer(&request, body.as_bytes()),
                    Err(LlmProviderError::Parse { .. })
                ),
                "{body}"
            );
        }
    }

    #[test]
    fn the_over_context_400_has_no_code() {
        let response = |status: u16, body: &'static str| ErrorResponse {
            status,
            body: body.as_bytes(),
            retry_after: None,
            kind: ProviderKind::Openai,
            after_head: false,
        };
        let over = r#"{"error":{"message":"Decision input exceeds the token limit.","type":"invalid_request_error","param":null,"code":null}}"#;
        assert!(matches!(
            over_context(&response(400, over), "m"),
            Some(LlmProviderError::ContextExceeded { .. })
        ));
        assert!(over_context(&response(500, over), "m").is_none());
        let coded = r#"{"error":{"message":"Decision input exceeds the token limit.","type":"invalid_request_error","code":"other"}}"#;
        assert!(over_context(&response(400, coded), "m").is_none());
    }
}
