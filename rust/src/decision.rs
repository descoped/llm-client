//! Decisions (`spec/v0.1.md` §7.6): typed questions about one state, answered with probabilities. The request
//! and response types, the rules a request must keep, and [`parse_decision`], the answer a provider kind reads.

use crate::error::LlmProviderError;
use crate::profile::ProviderKind;
use crate::types::{TokenUsage, null_as_default};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeSet, HashSet};

/// The most options of a choice question: TypeSafe's bound.
pub const MAX_CHOICE_OPTIONS: usize = 255;
/// The most levels of a score question: TypeSafe's bound.
pub const MAX_SCORE_LEVELS: usize = 10;
/// The deepest a JSON state may be nested: TypeSafe's bound.
pub const MAX_STATE_DEPTH: usize = 64;
/// The longest question id, in ASCII characters.
pub const MAX_QUESTION_ID_LEN: usize = 64;

/// Questions about one state, asked in one call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionRequest {
    /// Always the caller's.
    pub model: String,
    pub state: DecisionState,
    /// In the order asked; each is answered on its own, about the same state.
    pub questions: Vec<Question>,
    /// Settings of the provider the request has no field for (spec §7, "Provider options").
    #[serde(
        default,
        skip_serializing_if = "Map::is_empty",
        deserialize_with = "null_as_default"
    )]
    pub provider_options: Map<String, Value>,
}

impl DecisionRequest {
    pub fn new(model: impl Into<String>, state: DecisionState, questions: Vec<Question>) -> Self {
        Self {
            model: model.into(),
            state,
            questions,
            provider_options: Map::new(),
        }
    }

    /// Adds settings of the provider that the request has no field for.
    #[must_use]
    pub fn with_provider_options(mut self, provider_options: Map<String, Value>) -> Self {
        self.provider_options = provider_options;
        self
    }
}

/// What the questions are about.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecisionState {
    Text {
        text: String,
    },
    /// A JSON object or array.
    Json {
        value: Value,
    },
}

impl DecisionState {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    pub fn json(value: Value) -> Self {
        Self::Json { value }
    }
}

/// One question. Its `id` is the name its answer comes back under; `instructions` is the question, or the
/// statement it asks about.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Question {
    /// The probability that the answer is yes. `true_means` and `false_means` say what a yes and a no mean.
    YesNo {
        id: String,
        instructions: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        true_means: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        false_means: Option<String>,
    },
    /// Which of the options fits. Their order is kept: it can change the answer.
    Choice {
        id: String,
        instructions: String,
        options: Vec<ChoiceOption>,
    },
    /// A level on a scale, lowest first, known by its index.
    Score {
        id: String,
        instructions: String,
        levels: Vec<String>,
    },
}

impl Question {
    pub fn yes_no(id: impl Into<String>, instructions: impl Into<String>) -> Self {
        Self::YesNo {
            id: id.into(),
            instructions: instructions.into(),
            true_means: None,
            false_means: None,
        }
    }

    pub fn choice(
        id: impl Into<String>,
        instructions: impl Into<String>,
        options: impl IntoIterator<Item = impl Into<ChoiceOption>>,
    ) -> Self {
        Self::Choice {
            id: id.into(),
            instructions: instructions.into(),
            options: options.into_iter().map(Into::into).collect(),
        }
    }

    pub fn score(
        id: impl Into<String>,
        instructions: impl Into<String>,
        levels: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self::Score {
            id: id.into(),
            instructions: instructions.into(),
            levels: levels.into_iter().map(Into::into).collect(),
        }
    }

    /// Says what a yes and a no mean. Leaves any other question as it is.
    #[must_use]
    pub fn with_definitions(
        self,
        true_means: Option<impl Into<String>>,
        false_means: Option<impl Into<String>>,
    ) -> Self {
        match self {
            Self::YesNo {
                id, instructions, ..
            } => Self::YesNo {
                id,
                instructions,
                true_means: true_means.map(Into::into),
                false_means: false_means.map(Into::into),
            },
            other @ (Self::Choice { .. } | Self::Score { .. }) => other,
        }
    }

    pub fn id(&self) -> &str {
        match self {
            Self::YesNo { id, .. } | Self::Choice { id, .. } | Self::Score { id, .. } => id,
        }
    }

    pub fn instructions(&self) -> &str {
        match self {
            Self::YesNo { instructions, .. }
            | Self::Choice { instructions, .. }
            | Self::Score { instructions, .. } => instructions,
        }
    }

    pub fn question_type(&self) -> QuestionType {
        match self {
            Self::YesNo { .. } => QuestionType::YesNo,
            Self::Choice { .. } => QuestionType::Choice,
            Self::Score { .. } => QuestionType::Score,
        }
    }
}

/// An option of a choice question.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceOption {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

impl ChoiceOption {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: None,
        }
    }

    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }
}

impl From<&str> for ChoiceOption {
    fn from(name: &str) -> Self {
        Self::new(name)
    }
}

impl From<String> for ChoiceOption {
    fn from(name: String) -> Self {
        Self::new(name)
    }
}

/// The kinds of [`Question`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuestionType {
    YesNo,
    Choice,
    Score,
}

impl QuestionType {
    pub const ALL: [QuestionType; 3] = [Self::YesNo, Self::Choice, Self::Score];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::YesNo => "yes_no",
            Self::Choice => "choice",
            Self::Score => "score",
        }
    }
}

/// What a provider's wire can send. The provider kind decides it, never a model name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionCapabilities {
    /// The kinds of question the wire has a form for.
    pub question_types: BTreeSet<QuestionType>,
    /// Whether a yes/no question can carry `true_means` and `false_means`.
    pub yes_no_definitions: bool,
    /// Whether a JSON state is sent as JSON; `false` means as its JSON text.
    pub state_json: bool,
    /// Whether the wire can answer a question with a refusal.
    pub refusal: bool,
}

/// The answers to a [`DecisionRequest`], one per question in the order asked.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionResponse {
    /// The model the provider names in its answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub answers: Vec<Answer>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<DecisionUsage>,
    /// The fields of the answer's body that no field here names, as received.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub vendor: Map<String, Value>,
}

impl DecisionResponse {
    /// The answer to the question `id`.
    pub fn answer(&self, id: &str) -> Option<&Answer> {
        self.answers.iter().find(|answer| answer.id() == id)
    }
}

/// What the provider counted. A count it does not report is absent, never zero in its place.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionUsage {
    pub input_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_input_tokens: Option<u64>,
    /// The fields of the provider's `usage` that no count here names, as received: a cost, for one.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub vendor: Map<String, Value>,
}

/// The observer's `usage` (spec §6.5): a count that is not reported is `0` there.
impl From<&DecisionUsage> for TokenUsage {
    fn from(usage: &DecisionUsage) -> Self {
        Self {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens.unwrap_or(0),
            cached_tokens: usage.cached_input_tokens.unwrap_or(0),
            web_search_requests: None,
        }
    }
}

/// The provider's answer to one question, every field as sent: llm-client computes none of them. `vendor`
/// holds the fields of the answer that no field of the variant names, as received.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Answer {
    /// The probability of yes, from 0 to 1, and the provider's confidence.
    YesNo {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        probability: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        confidence: Option<f64>,
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        vendor: Map<String, Value>,
    },
    /// The option the provider picks, the probability of each option in the order of the question's options,
    /// and the provider's confidence.
    Choice {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        choice: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        probabilities: Option<Vec<ChoiceProbability>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        confidence: Option<f64>,
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        vendor: Map<String, Value>,
    },
    /// The provider's score, from 0 to the last level's index and possibly between two levels, the
    /// probability of each level in the order of the question's levels, and the provider's confidence.
    Score {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        score: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        probabilities: Option<Vec<f64>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        confidence: Option<f64>,
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        vendor: Map<String, Value>,
    },
    /// The provider declined this question.
    Refused {
        id: String,
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        vendor: Map<String, Value>,
    },
}

impl Answer {
    pub fn id(&self) -> &str {
        match self {
            Self::YesNo { id, .. }
            | Self::Choice { id, .. }
            | Self::Score { id, .. }
            | Self::Refused { id, .. } => id,
        }
    }

    pub fn vendor(&self) -> &Map<String, Value> {
        match self {
            Self::YesNo { vendor, .. }
            | Self::Choice { vendor, .. }
            | Self::Score { vendor, .. }
            | Self::Refused { vendor, .. } => vendor,
        }
    }
}

/// The probability of one option of a choice question.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceProbability {
    pub name: String,
    pub probability: f64,
}

/// The rules of a decision request, steps 1 to 4 of its pre-flight (`spec/v0.1.md` §7.6): a break, or a
/// question the `capabilities` cannot send, is `configuration`.
pub fn check_decision_request(
    request: &DecisionRequest,
    capabilities: &DecisionCapabilities,
) -> Result<(), LlmProviderError> {
    let refuse = |message: String| Err(LlmProviderError::configuration(message));
    if is_blank(&request.model) {
        return refuse("request.model must not be empty".into());
    }
    match &request.state {
        DecisionState::Text { text } if is_blank(text) => {
            return refuse("a text state must not be empty".into());
        }
        DecisionState::Text { .. } => {}
        // A serde_json `Value` cannot hold NaN or an infinity, so every number in it is finite.
        DecisionState::Json { value } => {
            if !value.is_object() && !value.is_array() {
                return refuse("a JSON state must be an object or an array".into());
            }
            if depth_exceeds(value, MAX_STATE_DEPTH) {
                return refuse(format!(
                    "a JSON state must not be nested more than {MAX_STATE_DEPTH} levels deep"
                ));
            }
        }
    }
    if request.questions.is_empty() {
        return refuse("request.questions must not be empty".into());
    }
    let mut ids = HashSet::with_capacity(request.questions.len());
    for question in &request.questions {
        check_question(question)?;
        if !ids.insert(question.id()) {
            return refuse(format!("two questions have the id {:?}", question.id()));
        }
    }
    for question in &request.questions {
        let kind = question.question_type();
        if !capabilities.question_types.contains(&kind) {
            return refuse(format!("this decider has no {} questions", kind.as_str()));
        }
        if let Question::YesNo {
            true_means,
            false_means,
            ..
        } = question
            && (true_means.is_some() || false_means.is_some())
            && !capabilities.yes_no_definitions
        {
            return refuse("this decider has no definitions for a yes/no question".into());
        }
    }
    Ok(())
}

/// The rules of one question, on its own.
fn check_question(question: &Question) -> Result<(), LlmProviderError> {
    let refuse = |message: String| Err(LlmProviderError::configuration(message));
    let id = question.id();
    if !is_valid_id(id) {
        return refuse(format!(
            "question id {id:?} must be 1 to {MAX_QUESTION_ID_LEN} of A-Z, a-z, 0-9, _ and -"
        ));
    }
    if is_blank(question.instructions()) {
        return refuse(format!("question {id:?} must have instructions"));
    }
    match question {
        Question::YesNo {
            true_means,
            false_means,
            ..
        } => {
            if [true_means, false_means]
                .into_iter()
                .any(|definition| definition.as_deref().is_some_and(is_blank))
            {
                return refuse(format!(
                    "question {id:?}: true_means and false_means must not be empty when given"
                ));
            }
        }
        Question::Choice { options, .. } => {
            if !(2..=MAX_CHOICE_OPTIONS).contains(&options.len()) {
                return refuse(format!(
                    "question {id:?} must have 2 to {MAX_CHOICE_OPTIONS} options"
                ));
            }
            let mut names = HashSet::with_capacity(options.len());
            for option in options {
                if is_blank(&option.name) || option.description.as_deref().is_some_and(is_blank) {
                    return refuse(format!(
                        "question {id:?}: an option's name, and its description when given, must not be empty"
                    ));
                }
                if !names.insert(option.name.as_str()) {
                    return refuse(format!(
                        "question {id:?} has the option {:?} twice",
                        option.name
                    ));
                }
            }
        }
        Question::Score { levels, .. } => {
            if !(2..=MAX_SCORE_LEVELS).contains(&levels.len()) {
                return refuse(format!(
                    "question {id:?} must have 2 to {MAX_SCORE_LEVELS} levels"
                ));
            }
            if levels.iter().any(|level| is_blank(level)) {
                return refuse(format!("question {id:?}: a level must not be empty"));
            }
        }
    }
    Ok(())
}

/// Empty, or Unicode whitespace only.
fn is_blank(text: &str) -> bool {
    text.trim().is_empty()
}

fn is_valid_id(id: &str) -> bool {
    (1..=MAX_QUESTION_ID_LEN).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Whether `value` is nested more than `max` levels deep: an object or an array is one level deeper than the
/// deepest object or array in it, and one that holds neither is one level. Walks without recursion.
fn depth_exceeds(value: &Value, max: usize) -> bool {
    let mut stack = vec![(value, 1_usize)];
    while let Some((value, depth)) = stack.pop() {
        let children: Box<dyn Iterator<Item = &Value>> = match value {
            Value::Object(map) => Box::new(map.values()),
            Value::Array(items) => Box::new(items.iter()),
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => continue,
        };
        if depth > max {
            return true;
        }
        stack.extend(children.map(|child| (child, depth + 1)));
    }
    false
}

/// The answer a provider of `kind` reads for `request` from the body of a `2xx` answer (`spec/v0.1.md` §7.6).
/// A body that breaks the rules is `parse`; a kind without a decider is `configuration`.
pub fn parse_decision(
    kind: ProviderKind,
    request: &DecisionRequest,
    body: &[u8],
) -> Result<DecisionResponse, LlmProviderError> {
    match kind {
        ProviderKind::SystemOne => crate::adapters::system_one::parse_answer(request, body),
        ProviderKind::Openai
        | ProviderKind::OpenaiCompatible
        | ProviderKind::Gemini
        | ProviderKind::Anthropic
        | ProviderKind::Openrouter => Err(LlmProviderError::configuration(format!(
            "a {} provider has no decider",
            kind.catalog_provider()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn all() -> DecisionCapabilities {
        DecisionCapabilities {
            question_types: QuestionType::ALL.into_iter().collect(),
            yes_no_definitions: true,
            state_json: true,
            refusal: true,
        }
    }

    fn request(questions: Vec<Question>) -> DecisionRequest {
        DecisionRequest::new("m", DecisionState::text("state"), questions)
    }

    #[test]
    fn builders_make_the_json_form() {
        let request = request(vec![
            Question::choice(
                "topic",
                "About?",
                [
                    ChoiceOption::new("a").with_description("A"),
                    ChoiceOption::from("b"),
                ],
            ),
            Question::yes_no("refund", "Refund?").with_definitions(Some("yes"), None::<String>),
            Question::score("urgency", "Urgent?", ["low", "high"]),
        ]);
        assert_eq!(
            serde_json::to_value(&request).unwrap(),
            json!({
                "model": "m",
                "state": {"kind": "text", "text": "state"},
                "questions": [
                    {"kind": "choice", "id": "topic", "instructions": "About?",
                     "options": [{"name": "a", "description": "A"}, {"name": "b"}]},
                    {"kind": "yes_no", "id": "refund", "instructions": "Refund?", "true_means": "yes"},
                    {"kind": "score", "id": "urgency", "instructions": "Urgent?", "levels": ["low", "high"]}
                ]
            })
        );
        assert!(check_decision_request(&request, &all()).is_ok());
    }

    #[test]
    fn depth_counts_containers_only() {
        assert!(!depth_exceeds(&json!({"a": 1}), 1));
        assert!(depth_exceeds(&json!({"a": []}), 1));
        assert!(!depth_exceeds(&json!([[], {}]), 2));
        let mut deep = json!([]);
        for _ in 0..MAX_STATE_DEPTH {
            deep = Value::Array(vec![deep]);
        }
        assert!(depth_exceeds(&deep, MAX_STATE_DEPTH));
        assert!(!depth_exceeds(&deep, MAX_STATE_DEPTH + 1));
    }

    #[test]
    fn structure_is_checked_before_capabilities() {
        let none = DecisionCapabilities {
            question_types: BTreeSet::new(),
            ..all()
        };
        let err = check_decision_request(&request(vec![Question::yes_no("a b", "x")]), &none)
            .unwrap_err();
        assert!(err.to_string().contains("question id"), "{err}");
        let err =
            check_decision_request(&request(vec![Question::yes_no("ab", "x")]), &none).unwrap_err();
        assert!(err.to_string().contains("no yes_no questions"), "{err}");
    }

    #[test]
    fn with_definitions_leaves_other_questions() {
        let score = Question::score("s", "x", ["a", "b"]);
        assert_eq!(score.clone().with_definitions(Some("y"), Some("n")), score);
    }

    #[test]
    fn usage_reports_absent_counts_as_zero_to_the_observer() {
        let usage = TokenUsage::from(&DecisionUsage {
            input_tokens: 7,
            output_tokens: None,
            cached_input_tokens: Some(2),
            vendor: Map::new(),
        });
        assert_eq!(
            (usage.input_tokens, usage.output_tokens, usage.cached_tokens),
            (7, 0, 2)
        );
    }

    #[test]
    fn kinds_without_a_decider_have_no_answer() {
        let request = request(vec![Question::yes_no("a", "x")]);
        for kind in ProviderKind::ALL {
            let result = parse_decision(kind, &request, b"{}");
            match kind {
                ProviderKind::SystemOne => {
                    assert!(matches!(result, Err(LlmProviderError::Parse { .. })));
                }
                ProviderKind::Openai
                | ProviderKind::OpenaiCompatible
                | ProviderKind::Gemini
                | ProviderKind::Anthropic
                | ProviderKind::Openrouter => {
                    assert!(matches!(
                        result,
                        Err(LlmProviderError::Configuration { .. })
                    ));
                }
            }
        }
    }
}
