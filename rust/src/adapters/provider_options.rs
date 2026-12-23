//! Adds a request's `provider_options` to the body the adapter built (`spec/v0.3.md` §7, Provider options): an
//! option adds a field and never replaces one.

use crate::adapters::canonical_json;
use crate::error::LlmProviderError;
use serde_json::{Map, Value};

/// The JSON body with the options in it.
pub(crate) fn with_options(
    mut body: Value,
    options: &Map<String, Value>,
) -> Result<Value, LlmProviderError> {
    refuse_stream(options)?;
    if let Value::Object(fields) = &mut body {
        merge(fields, options, "")?;
    }
    Ok(body)
}

/// The options as the text parts of a `multipart/form-data` body, in order. `taken` are the names of the parts
/// the body already has.
pub(crate) fn option_parts<'a>(
    options: &'a Map<String, Value>,
    taken: &[&str],
) -> Result<Vec<(&'a str, String)>, LlmProviderError> {
    refuse_stream(options)?;
    let mut sorted: Vec<_> = options.iter().collect();
    sorted.sort_unstable_by_key(|(name, _)| *name);
    let mut parts = Vec::new();
    for (name, value) in sorted {
        if name.is_empty() || name.contains(['"', '\r', '\n']) {
            return Err(LlmProviderError::configuration(format!(
                "request.provider_options has the key {name:?}, which cannot name a part of a form"
            )));
        }
        if taken.contains(&name.as_str()) {
            return Err(taken_by_library(name));
        }
        match value {
            Value::Array(items) => {
                parts.extend(items.iter().map(|i| (name.as_str(), form_text(i))))
            }
            single => parts.push((name.as_str(), form_text(single))),
        }
    }
    Ok(parts)
}

/// A value as a text part: a string as it is, anything else as JSON.
pub(crate) fn form_text(value: &Value) -> String {
    value
        .as_str()
        .map_or_else(|| canonical_json(value.clone()), ToOwned::to_owned)
}

/// The call decides how the answer is read.
fn refuse_stream(options: &Map<String, Value>) -> Result<(), LlmProviderError> {
    if options.contains_key("stream") {
        return Err(LlmProviderError::configuration(
            "request.provider_options must not hold stream: the call decides whether it streams",
        ));
    }
    Ok(())
}

fn merge(
    body: &mut Map<String, Value>,
    options: &Map<String, Value>,
    path: &str,
) -> Result<(), LlmProviderError> {
    for (key, option) in options {
        match (body.get_mut(key), option) {
            (None, _) => {
                body.insert(key.clone(), option.clone());
            }
            (Some(Value::Object(inner)), Value::Object(option)) => {
                merge(inner, option, &format!("{path}{key}."))?;
            }
            (Some(_), _) => return Err(taken_by_library(&format!("{path}{key}"))),
        }
    }
    Ok(())
}

fn taken_by_library(key: &str) -> LlmProviderError {
    LlmProviderError::configuration(format!(
        "request.provider_options holds {key}, which the request already sets"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{LlmRequest, Message};
    use serde_json::json;

    #[test]
    fn a_refusal_names_the_key_with_its_path_and_never_the_value() {
        let body = json!({ "generationConfig": { "maxOutputTokens": 64 } });
        let options = json!({ "generationConfig": { "maxOutputTokens": "s3cret" } });
        let error = with_options(body, options.as_object().unwrap()).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("generationConfig.maxOutputTokens"));
        assert!(!message.contains("s3cret"));
    }

    #[test]
    fn empty_options_are_left_out_of_the_json_form() {
        let request = LlmRequest::new("m", vec![Message::user("hi")], 1);
        let form = serde_json::to_value(request).unwrap();
        assert!(form.get("provider_options").is_none());
    }
}
