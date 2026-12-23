//! Decisions (`spec/v0.3.md` §7.6): typed questions about one state, answered with probabilities. The request
//! and response types, the rules a request must keep, and [`parse_decision`], the answer a provider kind reads.

use crate::error::LlmProviderError;
use crate::profile::ProviderKind;
use crate::provider::{check_image_source, check_json_depth, depth_exceeds};
use crate::types::{MediaSource, TokenUsage, UpstreamRoute, null_as_default};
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

object_form!("DecisionRequest", {
    /// Questions about one state, asked in one call.
    #[derive(Debug, Clone, PartialEq)]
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
});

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

object_form!("DecisionState", {
    /// What the questions are about.
    #[derive(Debug, Clone, PartialEq)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    pub enum DecisionState {
        Text {
            text: String,
        },
        /// A JSON object or array.
        Json {
            value: Value,
        },
        /// Texts, JSON values and images together, in the order given; an image alone is one part. Refused where
        /// [`DecisionCapabilities::state_parts`] is `false`.
        Parts {
            parts: Vec<StatePart>,
        },
    }
});

impl DecisionState {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    pub fn json(value: Value) -> Self {
        Self::Json { value }
    }

    pub fn parts(parts: impl IntoIterator<Item = StatePart>) -> Self {
        Self::Parts {
            parts: parts.into_iter().collect(),
        }
    }
}

object_form!("StatePart", {
    /// One part of a [`DecisionState::Parts`].
    #[derive(Debug, Clone, PartialEq)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    pub enum StatePart {
        Text {
            text: String,
        },
        /// A JSON object or array.
        Json {
            value: Value,
        },
        /// An image, as its bytes or by its address.
        Image {
            source: MediaSource,
        },
    }
});

impl StatePart {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    pub fn json(value: Value) -> Self {
        Self::Json { value }
    }

    pub fn image(source: MediaSource) -> Self {
        Self::Image { source }
    }
}

object_form!("Question", {
    /// One question. Its `id` is the name its answer comes back under; `instructions` is the question, or the
    /// statement it asks about.
    #[derive(Debug, Clone, PartialEq)]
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
});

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

object_form!("ChoiceOption", {
    /// An option of a choice question.
    #[derive(Debug, Clone, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct ChoiceOption {
        pub name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub description: Option<String>,
    }
});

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

closed_names!(QuestionType, "question type", {
    YesNo => "yes_no",
    Choice => "choice",
    Score => "score",
});

object_form!("DecisionCapabilities", {
    /// What a provider's wire can send. The provider kind decides it, never a model name.
    #[derive(Debug, Clone, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct DecisionCapabilities {
        /// The kinds of question the wire has a form for.
        pub question_types: BTreeSet<QuestionType>,
        /// Whether a yes/no question can carry `true_means` and `false_means`.
        pub yes_no_definitions: bool,
        /// Whether a JSON state is sent as JSON; `false` means as its JSON text.
        pub state_json: bool,
        /// Whether the wire has a form for a state of parts; `false` means such a state is refused.
        pub state_parts: bool,
        /// Whether the wire can answer a question with a refusal.
        pub refusal: bool,
    }
});

object_form!("DecisionResponse", {
    /// The answers to a [`DecisionRequest`], one per question in the order asked.
    #[derive(Debug, Clone, PartialEq)]
    #[serde(deny_unknown_fields)]
    pub struct DecisionResponse {
        /// The model the provider names in its answer.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub model: Option<String>,
        pub answers: Vec<Answer>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub usage: Option<DecisionUsage>,
        /// OpenRouter's settled cost and receipt, read as on its chat; only the `openrouter` decider fills it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub upstream_route: Option<UpstreamRoute>,
        /// The fields of the answer's body that no field here names, as received.
        #[serde(
            default,
            deserialize_with = "null_as_default",
            skip_serializing_if = "Map::is_empty"
        )]
        pub vendor: Map<String, Value>,
    }
});

impl DecisionResponse {
    /// The answer to the question `id`.
    pub fn answer(&self, id: &str) -> Option<&Answer> {
        self.answers.iter().find(|answer| answer.id() == id)
    }
}

object_form!("DecisionUsage", {
    /// What the provider counted. A count it does not report is absent, never zero in its place.
    #[derive(Debug, Clone, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct DecisionUsage {
        #[serde(deserialize_with = "crate::types::integer")]
        pub input_tokens: u64,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "crate::types::optional_integer"
        )]
        pub output_tokens: Option<u64>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "crate::types::optional_integer"
        )]
        pub cached_input_tokens: Option<u64>,
        /// The fields of the provider's `usage` that no count here names, as received: a cost, for one.
        #[serde(
            default,
            deserialize_with = "null_as_default",
            skip_serializing_if = "Map::is_empty"
        )]
        pub vendor: Map<String, Value>,
    }
});

/// The observer's `usage` (spec §6.5).
impl From<&DecisionUsage> for TokenUsage {
    fn from(usage: &DecisionUsage) -> Self {
        Self {
            input_tokens: Some(usage.input_tokens),
            output_tokens: usage.output_tokens,
            cached_tokens: usage.cached_input_tokens,
            web_search_requests: None,
        }
    }
}

object_form!("Answer", {
    /// The provider's answer to one question, every field as sent: llm-client computes none of them. `vendor`
    /// holds the fields of the answer that no field of the variant names, as received.
    #[derive(Debug, Clone, PartialEq)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    pub enum Answer {
        /// The probability of yes, from 0 to 1, and the provider's confidence.
        YesNo {
            id: String,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            probability: Option<f64>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            confidence: Option<f64>,
            #[serde(
                default,
                deserialize_with = "null_as_default",
                skip_serializing_if = "Map::is_empty"
            )]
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
            #[serde(
                default,
                deserialize_with = "null_as_default",
                skip_serializing_if = "Map::is_empty"
            )]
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
            #[serde(
                default,
                deserialize_with = "null_as_default",
                skip_serializing_if = "Map::is_empty"
            )]
            vendor: Map<String, Value>,
        },
        /// The provider declined this question.
        Refused {
            id: String,
            #[serde(
                default,
                deserialize_with = "null_as_default",
                skip_serializing_if = "Map::is_empty"
            )]
            vendor: Map<String, Value>,
        },
    }
});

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

object_form!("ChoiceProbability", {
    /// The probability of one option of a choice question.
    #[derive(Debug, Clone, PartialEq)]
    #[serde(deny_unknown_fields)]
    pub struct ChoiceProbability {
        pub name: String,
        pub probability: f64,
    }
});

/// The rules of a decision request, steps 1 to 4 of its pre-flight (`spec/v0.3.md` §7.6): a break, or a
/// question or a state the `capabilities` cannot send, is `configuration`.
pub fn check_decision_request(
    request: &DecisionRequest,
    capabilities: &DecisionCapabilities,
) -> Result<(), LlmProviderError> {
    let refuse = |message: String| Err(LlmProviderError::configuration(message));
    if is_blank(&request.model) {
        return refuse("request.model must not be empty".into());
    }
    check_json_depth(
        "request.provider_options",
        request.provider_options.values(),
    )?;
    check_state(&request.state)?;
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
    match &request.state {
        DecisionState::Parts { .. } if !capabilities.state_parts => {
            refuse("this decider has no state made of parts".into())
        }
        DecisionState::Parts { .. } | DecisionState::Text { .. } | DecisionState::Json { .. } => {
            Ok(())
        }
    }
}

/// The rules of a state, whatever the decider can send.
fn check_state(state: &DecisionState) -> Result<(), LlmProviderError> {
    match state {
        DecisionState::Text { text } => check_state_text(text, "a text state"),
        DecisionState::Json { value } => check_state_json(value, "a JSON state"),
        DecisionState::Parts { parts } => {
            if parts.is_empty() {
                return Err(LlmProviderError::configuration(
                    "a state of parts must have at least one part",
                ));
            }
            parts.iter().try_for_each(|part| match part {
                StatePart::Text { text } => check_state_text(text, "a text part of the state"),
                StatePart::Json { value } => check_state_json(value, "a JSON part of the state"),
                StatePart::Image { source } => check_image_source(source),
            })
        }
    }
}

/// `what` names the text in the error.
fn check_state_text(text: &str, what: &str) -> Result<(), LlmProviderError> {
    if is_blank(text) {
        return Err(LlmProviderError::configuration(format!(
            "{what} must not be empty"
        )));
    }
    Ok(())
}

/// `what` names the value in the error. A serde_json `Value` cannot hold NaN or an infinity, so every number in
/// it is finite.
fn check_state_json(value: &Value, what: &str) -> Result<(), LlmProviderError> {
    if !value.is_object() && !value.is_array() {
        return Err(LlmProviderError::configuration(format!(
            "{what} must be an object or an array"
        )));
    }
    if depth_exceeds([value], MAX_STATE_DEPTH) {
        return Err(LlmProviderError::configuration(format!(
            "{what} must not be nested more than {MAX_STATE_DEPTH} levels deep"
        )));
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

/// The answer a provider of `kind` reads for `request` from the body of a `2xx` answer (`spec/v0.3.md` §7.6).
/// A body that breaks the rules is `parse`; a kind without a decider is `configuration`.
pub fn parse_decision(
    kind: ProviderKind,
    request: &DecisionRequest,
    body: &[u8],
) -> Result<DecisionResponse, LlmProviderError> {
    match kind {
        ProviderKind::SystemOne => crate::adapters::system_one::parse_answer(request, body),
        ProviderKind::Openrouter => {
            crate::adapters::openai_chat::parse_decision_answer(request, body)
        }
        ProviderKind::Openai => crate::adapters::openai_decisions::parse_answer(request, body),
        ProviderKind::OpenaiCompatible | ProviderKind::Gemini | ProviderKind::Anthropic => {
            Err(LlmProviderError::configuration(format!(
                "provider kind {} has no decider",
                kind.as_str()
            )))
        }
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
            state_parts: true,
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
            Question::YesNo {
                id: "refund".into(),
                instructions: "Refund?".into(),
                true_means: Some("yes".into()),
                false_means: None,
            },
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
    fn a_state_of_parts_has_its_json_form() {
        let state = DecisionState::parts([
            StatePart::text("a"),
            StatePart::json(json!({"b": 1})),
            StatePart::image(MediaSource::base64("image/png", "iVBORw0KGgo=")),
        ]);
        let form = json!({"kind": "parts", "parts": [
            {"kind": "text", "text": "a"},
            {"kind": "json", "value": {"b": 1}},
            {"kind": "image",
             "source": {"kind": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
        ]});
        assert_eq!(serde_json::to_value(&state).unwrap(), form);
        assert_eq!(
            serde_json::from_value::<DecisionState>(form).unwrap(),
            state
        );
    }

    #[test]
    fn a_state_of_parts_is_checked_before_it_is_refused_as_not_offered() {
        let none = DecisionCapabilities {
            state_parts: false,
            ..all()
        };
        let refusal = |state: DecisionState| {
            let request = DecisionRequest::new("m", state, vec![Question::yes_no("a", "x")]);
            check_decision_request(&request, &none)
                .unwrap_err()
                .to_string()
        };
        let err = refusal(DecisionState::parts([]));
        assert!(err.contains("at least one part"), "{err}");
        let err = refusal(DecisionState::parts([StatePart::text("x")]));
        assert!(err.contains("no state made of parts"), "{err}");
    }

    #[test]
    fn depth_counts_containers_only() {
        assert!(!depth_exceeds([&json!({"a": 1})], 1));
        assert!(depth_exceeds([&json!({"a": []})], 1));
        assert!(!depth_exceeds([&json!([[], {}])], 2));
        let mut deep = json!([]);
        for _ in 0..MAX_STATE_DEPTH {
            deep = Value::Array(vec![deep]);
        }
        assert!(depth_exceeds([&deep], MAX_STATE_DEPTH));
        assert!(!depth_exceeds([&deep], MAX_STATE_DEPTH + 1));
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
    fn an_absent_count_is_absent_for_the_observer() {
        let usage = TokenUsage::from(&DecisionUsage {
            input_tokens: 7,
            output_tokens: None,
            cached_input_tokens: Some(2),
            vendor: Map::new(),
        });
        assert_eq!(
            (usage.input_tokens, usage.output_tokens, usage.cached_tokens),
            (Some(7), None, Some(2))
        );
    }

    #[test]
    fn kinds_without_a_decider_have_no_answer() {
        let request = request(vec![Question::yes_no("a", "x")]);
        for kind in ProviderKind::ALL {
            let result = parse_decision(kind, &request, b"{}");
            match kind {
                ProviderKind::SystemOne | ProviderKind::Openrouter | ProviderKind::Openai => {
                    assert!(matches!(result, Err(LlmProviderError::Parse { .. })));
                }
                ProviderKind::OpenaiCompatible | ProviderKind::Gemini | ProviderKind::Anthropic => {
                    assert!(matches!(
                        result,
                        Err(LlmProviderError::Configuration { .. })
                    ));
                }
            }
        }
    }
}
