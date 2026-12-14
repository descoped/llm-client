use crate::error::CoercionError;
use crate::types::{ContentBlock, LlmResponse, ToolChoice, ToolDefinition};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashSet};

pub const MAX_OPTIONAL_PARAMETERS: usize = 24;
pub const MAX_ANY_OF_PARAMETERS: usize = 16;

const ALLOWED_FORMATS: &[&str] = &[
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "uri",
    "ipv4",
    "ipv6",
    "uuid",
];

const OPENAI_STRICT_FORMATS: &[&str] = &[
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "ipv4",
    "ipv6",
    "uuid",
];

const DISALLOWED_DIALECT_KEYWORDS: &[&str] = &[
    "oneOf",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "pattern",
    "maxItems",
    "uniqueItems",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialectViolation {
    pub path: String,
    pub reason: String,
}

impl DialectViolation {
    fn new(path: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            reason: reason.into(),
        }
    }
}

fn escape_json_pointer(segment: &str) -> String {
    segment.replace('~', "~0").replace('/', "~1")
}

fn child_pointer(base: &str, segment: &str) -> String {
    format!("{base}/{}", escape_json_pointer(segment))
}

/// Cross-provider JSON Schema strict-output gate (`spec/v0.1.md` §5.2).
pub fn validate_dialect(schema: &Value) -> Result<(), DialectViolation> {
    let root = schema
        .as_object()
        .ok_or_else(|| DialectViolation::new("", "schema must be a JSON object"))?;

    let mut defs: BTreeMap<String, &Value> = BTreeMap::new();
    for container in ["$defs", "definitions"] {
        if let Some(map) = root.get(container).and_then(Value::as_object) {
            for (k, v) in map {
                defs.insert(format!("#/{container}/{}", escape_json_pointer(k)), v);
            }
        }
    }

    // 3-color iterative DFS for recursive $ref cycles among root definitions.
    check_ref_cycles(&defs)?;

    let mut optional_count = 0usize;
    let mut any_of_count = 0usize;
    walk_dialect(schema, "", &defs, &mut optional_count, &mut any_of_count)?;

    if optional_count > MAX_OPTIONAL_PARAMETERS {
        return Err(DialectViolation::new(
            "",
            format!(
                "optional parameter count {optional_count} exceeds limit {MAX_OPTIONAL_PARAMETERS}"
            ),
        ));
    }
    if any_of_count > MAX_ANY_OF_PARAMETERS {
        return Err(DialectViolation::new(
            "",
            format!("anyOf branch count {any_of_count} exceeds limit {MAX_ANY_OF_PARAMETERS}"),
        ));
    }
    Ok(())
}

fn collect_refs<'a>(node: &'a Value, out: &mut Vec<&'a str>) {
    match node {
        Value::Object(map) => {
            if let Some(r) = map.get("$ref").and_then(Value::as_str) {
                out.push(r);
            }
            for (k, v) in map {
                if k != "$defs" && k != "definitions" {
                    collect_refs(v, out);
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_refs(item, out);
            }
        }
        _ => {}
    }
}

fn check_ref_cycles(defs: &BTreeMap<String, &Value>) -> Result<(), DialectViolation> {
    // 0 = unvisited, 1 = visiting, 2 = visited
    let mut color: BTreeMap<&str, u8> = BTreeMap::new();
    for start_key in defs.keys() {
        let start = start_key.as_str();
        if color.get(start).copied().unwrap_or(0) != 0 {
            continue;
        }
        let mut stack: Vec<(&str, bool)> = vec![(start, false)];
        while let Some((node, expanded)) = stack.pop() {
            if expanded {
                color.insert(node, 2);
                continue;
            }
            match color.get(node).copied().unwrap_or(0) {
                1 => {
                    return Err(DialectViolation::new(
                        node.trim_start_matches('#'),
                        format!("recursive $ref cycle detected involving '{node}'"),
                    ));
                }
                2 => continue,
                _ => {
                    color.insert(node, 1);
                    stack.push((node, true));
                    if let Some(val) = defs.get(node) {
                        let mut refs = Vec::new();
                        collect_refs(val, &mut refs);
                        for target in refs {
                            if color.get(target).copied().unwrap_or(0) == 1 {
                                return Err(DialectViolation::new(
                                    node.trim_start_matches('#'),
                                    format!("recursive $ref cycle detected at '{target}'"),
                                ));
                            }
                            if defs.contains_key(target)
                                && color.get(target).copied().unwrap_or(0) == 0
                            {
                                stack.push((target, false));
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn walk_dialect(
    node: &Value,
    path: &str,
    defs: &BTreeMap<String, &Value>,
    optional_count: &mut usize,
    any_of_count: &mut usize,
) -> Result<(), DialectViolation> {
    let obj = node
        .as_object()
        .ok_or_else(|| DialectViolation::new(path, "schema node must be an object"))?;

    for kw in DISALLOWED_DIALECT_KEYWORDS {
        if obj.contains_key(*kw) {
            return Err(DialectViolation::new(
                path,
                format!("keyword '{kw}' is not allowed in cross-provider dialect"),
            ));
        }
    }

    if let Some(ref_val) = obj.get("$ref") {
        let r = ref_val
            .as_str()
            .ok_or_else(|| DialectViolation::new(path, "$ref must be a string"))?;
        if !r.starts_with("#/") {
            return Err(DialectViolation::new(
                path,
                format!("external $ref '{r}' is not allowed"),
            ));
        }
        if !defs.contains_key(r) {
            return Err(DialectViolation::new(
                path,
                format!("unresolved internal $ref '{r}'"),
            ));
        }
    }

    if let Some(fmt_val) = obj.get("format") {
        let fmt = fmt_val
            .as_str()
            .ok_or_else(|| DialectViolation::new(path, "format must be a string"))?;
        if !ALLOWED_FORMATS.contains(&fmt) {
            return Err(DialectViolation::new(
                path,
                format!("unsupported string format '{fmt}'"),
            ));
        }
    }

    if let Some(min_items) = obj.get("minItems") {
        match min_items.as_u64() {
            Some(0 | 1) => {}
            _ => {
                return Err(DialectViolation::new(
                    path,
                    "minItems must be 0 or 1 in cross-provider dialect",
                ));
            }
        }
    }

    if let Some(ty) = obj.get("type") {
        let ty_str = ty
            .as_str()
            .ok_or_else(|| DialectViolation::new(path, "type must be a string"))?;
        match ty_str {
            "object" | "array" | "string" | "integer" | "number" | "boolean" | "null" => {}
            other => {
                return Err(DialectViolation::new(
                    path,
                    format!("unsupported JSON Schema type '{other}'"),
                ));
            }
        }
        if ty_str == "object" {
            if obj.get("additionalProperties") != Some(&Value::Bool(false)) {
                return Err(DialectViolation::new(
                    path,
                    "object schema must specify additionalProperties: false",
                ));
            }
            let required: HashSet<&str> = obj
                .get("required")
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            if let Some(props) = obj.get("properties").and_then(Value::as_object) {
                for (prop_name, prop_schema) in props {
                    if !required.contains(prop_name.as_str()) {
                        *optional_count += 1;
                    }
                    let prop_path = child_pointer(&child_pointer(path, "properties"), prop_name);
                    walk_dialect(prop_schema, &prop_path, defs, optional_count, any_of_count)?;
                }
            }
        }
    }

    if let Some(items) = obj.get("items") {
        walk_dialect(
            items,
            &child_pointer(path, "items"),
            defs,
            optional_count,
            any_of_count,
        )?;
    }

    if let Some(any_of) = obj.get("anyOf").and_then(Value::as_array) {
        *any_of_count += any_of.len();
        for (idx, branch) in any_of.iter().enumerate() {
            let b_path = child_pointer(&child_pointer(path, "anyOf"), &idx.to_string());
            walk_dialect(branch, &b_path, defs, optional_count, any_of_count)?;
        }
    }

    if path.is_empty() {
        for container in ["$defs", "definitions"] {
            if let Some(map) = obj.get(container).and_then(Value::as_object) {
                for (name, def_schema) in map {
                    let d_path = child_pointer(&child_pointer(path, container), name);
                    walk_dialect(def_schema, &d_path, defs, optional_count, any_of_count)?;
                }
            }
        }
    }

    Ok(())
}

/// OpenAI strict function tool schema predicate (`spec/v0.1.md` §5.3).
pub fn is_strict_conformant(schema: &Value) -> bool {
    let Some(root) = schema.as_object() else {
        return false;
    };
    if root.get("type").and_then(Value::as_str) != Some("object") || root.contains_key("anyOf") {
        return false;
    }
    check_openai_strict_node(schema)
}

fn check_openai_strict_node(node: &Value) -> bool {
    let Some(obj) = node.as_object() else {
        return false;
    };

    const ANY_KEYS: &[&str] = &[
        "type",
        "description",
        "enum",
        "const",
        "anyOf",
        "$ref",
        "$defs",
    ];
    let ty = obj.get("type").and_then(Value::as_str);

    for key in obj.keys() {
        let allowed = ANY_KEYS.contains(&key.as_str())
            || match ty {
                Some("object") => {
                    matches!(
                        key.as_str(),
                        "properties" | "required" | "additionalProperties"
                    )
                }
                Some("array") => matches!(key.as_str(), "items" | "minItems" | "maxItems"),
                Some("string") => matches!(key.as_str(), "pattern" | "format"),
                Some("number" | "integer") => matches!(
                    key.as_str(),
                    "multipleOf" | "maximum" | "exclusiveMaximum" | "minimum" | "exclusiveMinimum"
                ),
                _ => false,
            };
        if !allowed {
            return false;
        }
    }

    if let Some(fmt) = obj.get("format") {
        let Some(s) = fmt.as_str() else {
            return false;
        };
        if !OPENAI_STRICT_FORMATS.contains(&s) {
            return false;
        }
    }

    if ty == Some("object") {
        if obj.get("additionalProperties") != Some(&Value::Bool(false)) {
            return false;
        }
        if let Some(props) = obj.get("properties").and_then(Value::as_object)
            && !props.is_empty()
        {
            let Some(req_arr) = obj.get("required").and_then(Value::as_array) else {
                return false;
            };
            let req: HashSet<&str> = req_arr.iter().filter_map(Value::as_str).collect();
            for (k, v) in props {
                if !req.contains(k.as_str()) || !check_openai_strict_node(v) {
                    return false;
                }
            }
        }
    }

    if let Some(items) = obj.get("items")
        && (!items.is_object() || !check_openai_strict_node(items))
    {
        return false;
    }

    if let Some(any_of) = obj.get("anyOf") {
        let Some(arr) = any_of.as_array() else {
            return false;
        };
        if !arr.iter().all(check_openai_strict_node) {
            return false;
        }
    }

    if let Some(defs) = obj.get("$defs") {
        let Some(map) = defs.as_object() else {
            return false;
        };
        if !map.values().all(check_openai_strict_node) {
            return false;
        }
    }

    true
}

/// Explicit opt-in tool-coercion helper (`spec/v0.1.md` §5.4). Deliberately bypasses `validate_dialect`.
pub fn coerce_via_tool_use(
    name: impl Into<String>,
    description: impl Into<String>,
    schema: Value,
) -> (ToolDefinition, ToolChoice) {
    let name = name.into();
    let def = ToolDefinition {
        name: name.clone(),
        description: description.into(),
        input_schema: schema,
    };
    let choice = ToolChoice::Tool { name };
    (def, choice)
}

/// Extracts the JSON object input of the first `ContentBlock::ToolUse` matching `expected_name`.
pub fn extract_coerced_response<'a>(
    response: &'a LlmResponse,
    expected_name: &str,
) -> Result<&'a Map<String, Value>, CoercionError> {
    let mut first_seen: Option<&str> = None;
    for block in &response.content {
        if let ContentBlock::ToolUse { name, input, .. } = block {
            if name == expected_name {
                return Ok(input);
            }
            if first_seen.is_none() {
                first_seen = Some(name.as_str());
            }
        }
    }
    match first_seen {
        Some(found) => Err(CoercionError::ToolNameMismatch {
            expected: expected_name.to_string(),
            found: found.to_string(),
        }),
        None => Err(CoercionError::NoToolUseBlock),
    }
}
