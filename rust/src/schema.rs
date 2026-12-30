use crate::error::CoercionError;
use crate::types::{ContentBlock, FinishReason, LlmResponse, ToolChoice, ToolDefinition};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// The deepest OpenAI's strict mode takes objects nested in each other, as the schema is written.
const MAX_STRICT_OBJECT_LEVELS: usize = 10;

const ALLOWED_TYPES: &[&str] = &[
    "object", "array", "string", "integer", "number", "boolean", "null",
];

/// The string formats OpenAI, Anthropic and Gemini all take.
const ALLOWED_FORMATS: &[&str] = &[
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

/// Checks a schema meant for several providers against the JSON Schema subset that OpenAI,
/// Anthropic and Gemini all take (`spec/v0.3.md` §5.2). No call runs it.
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

    walk_dialect(schema, "", &defs)
}

/// The `$ref`s of a schema node, its own first and then those below it in code-point order of its keys. A property
/// may have the name of a definition container, so names are not keywords.
fn collect_refs<'a>(node: &'a Value, out: &mut Vec<&'a str>) {
    match node {
        Value::Object(map) => {
            if let Some(r) = map.get("$ref").and_then(Value::as_str) {
                out.push(r);
            }
            for (key, value) in in_code_point_order(map) {
                match (key, value) {
                    ("properties", Value::Object(properties)) => {
                        for (_, property) in in_code_point_order(properties) {
                            collect_refs(property, out);
                        }
                    }
                    ("$defs" | "definitions", _) => {}
                    _ => collect_refs(value, out),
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

/// The entries of a JSON object in code-point order of their names. A `Map` keeps the order they came in.
fn in_code_point_order(map: &Map<String, Value>) -> BTreeMap<&str, &Value> {
    map.iter().map(|(k, v)| (k.as_str(), v)).collect()
}

/// Refuses a recursive `$ref`: an iterative depth-first search over the root's definitions.
fn check_ref_cycles(defs: &BTreeMap<String, &Value>) -> Result<(), DialectViolation> {
    let refs_of = |node: &str| {
        let mut refs = Vec::new();
        if let Some(definition) = defs.get(node) {
            collect_refs(definition, &mut refs);
        }
        refs.into_iter()
    };
    let mut open: BTreeSet<&str> = BTreeSet::new();
    let mut closed: BTreeSet<&str> = BTreeSet::new();
    for start in defs.keys() {
        if closed.contains(start.as_str()) {
            continue;
        }
        open.insert(start);
        let mut path = vec![(start.as_str(), refs_of(start))];
        while let Some((node, refs)) = path.last_mut() {
            let node = *node;
            let Some(target) = refs.next() else {
                path.pop();
                open.remove(node);
                closed.insert(node);
                continue;
            };
            if open.contains(target) {
                return Err(DialectViolation::new(
                    node.trim_start_matches('#'),
                    format!("recursive $ref cycle detected at '{target}'"),
                ));
            }
            if defs.contains_key(target) && !closed.contains(target) {
                open.insert(target);
                path.push((target, refs_of(target)));
            }
        }
    }
    Ok(())
}

/// Whether every dialect node but one with a `$ref` may have the keyword.
fn is_annotation(key: &str) -> bool {
    matches!(key, "title" | "description" | "default" | "examples")
}

/// Whether a dialect node that has one of `types` may have the keyword (`spec/v0.3.md` §5.2).
fn is_dialect_keyword(types: &[&str], key: &str) -> bool {
    is_annotation(key)
        || matches!(key, "type" | "enum" | "const")
        || types.iter().any(|ty| match *ty {
            "object" => matches!(key, "properties" | "required" | "additionalProperties"),
            "array" => matches!(key, "items" | "minItems"),
            "string" => matches!(key, "minLength" | "maxLength" | "pattern" | "format"),
            _ => false,
        })
}

/// The values of the keywords that only the root has.
fn check_dialect_root(root: &Map<String, Value>) -> Result<(), DialectViolation> {
    let refuse = |reason: String| Err(DialectViolation::new("", reason));
    for key in ["$defs", "definitions"] {
        if root.get(key).is_some_and(|value| !value.is_object()) {
            return refuse(format!("{key} must be a JSON object of schemas"));
        }
    }
    for key in ["$schema", "$id"] {
        if root.get(key).is_some_and(|value| !value.is_string()) {
            return refuse(format!("{key} must be a string"));
        }
    }
    Ok(())
}

/// A node's own keywords, which the traversal checks before it walks the node's children (`spec/v0.3.md` §5.2).
fn check_dialect_node(
    obj: &Map<String, Value>,
    path: &str,
    defs: &BTreeMap<String, &Value>,
) -> Result<(), DialectViolation> {
    let refuse = |reason: String| Err(DialectViolation::new(path, reason));
    let is_root = path.is_empty();
    if is_root && obj.get("type").and_then(Value::as_str) != Some("object") {
        return refuse("the root must be an object schema with type 'object'".into());
    }
    let keys = || {
        in_code_point_order(obj).into_keys().filter(move |key| {
            !(is_root && matches!(*key, "$defs" | "definitions" | "$schema" | "$id"))
        })
    };

    if is_root {
        check_dialect_root(obj)?;
    }

    if let Some(target) = obj.get("$ref") {
        if let Some(key) = keys().find(|key| *key != "$ref") {
            return refuse(format!("keyword '{key}' is not allowed beside $ref"));
        }
        return check_dialect_ref(target, path, defs);
    }
    for key in ["title", "description"] {
        if obj.get(key).is_some_and(|value| !value.is_string()) {
            return refuse(format!("{key} must be a string"));
        }
    }
    if obj.get("examples").is_some_and(|value| !value.is_array()) {
        return refuse("examples must be a list".into());
    }

    if let Some(branches) = obj.get("anyOf") {
        if let Some(key) = keys().find(|key| *key != "anyOf" && !is_annotation(key)) {
            return refuse(format!("keyword '{key}' is not allowed beside anyOf"));
        }
        if branches.as_array().is_none_or(Vec::is_empty) {
            return refuse("anyOf must be a non-empty list of schemas".into());
        }
        return Ok(());
    }

    let Some(types) = node_types(obj) else {
        return refuse("type must be a JSON Schema type or a list of them without a repeat".into());
    };
    if let Some(key) = keys().find(|key| !is_dialect_keyword(&types, key)) {
        return refuse(format!(
            "keyword '{key}' is not allowed here in cross-provider dialect"
        ));
    }
    if types.is_empty() && !obj.contains_key("enum") {
        return refuse("a schema node must have a type, an enum, an anyOf or a $ref".into());
    }
    if types.contains(&"object") && types.contains(&"array") {
        return refuse("a type list must not hold both object and array".into());
    }
    check_dialect_values(obj, &types, path)?;
    if types.contains(&"object") && !is_strict_object(obj) {
        return refuse(
            "object schema must have additionalProperties: false, properties, and each of them once in required".into(),
        );
    }
    if types.contains(&"array") && !obj.contains_key("items") {
        return refuse("array schema must have items".into());
    }
    check_dialect_sizes(obj, path)?;
    if let Some(format) = obj.get("format")
        && !format
            .as_str()
            .is_some_and(|f| ALLOWED_FORMATS.contains(&f))
    {
        return refuse(format!("unsupported string format {format}"));
    }
    if obj.get("pattern").is_some_and(|p| !is_dialect_pattern(p)) {
        return refuse(
            "pattern must be a string without a word boundary, a backreference, \
             a Unicode property and any (? but (?:"
                .into(),
        );
    }
    Ok(())
}

/// The values of the keywords that bound the size of an array or a string.
fn check_dialect_sizes(obj: &Map<String, Value>, path: &str) -> Result<(), DialectViolation> {
    let refuse = |reason: String| Err(DialectViolation::new(path, reason));
    if obj
        .get("minItems")
        .is_some_and(|n| !matches!(n.as_u64(), Some(0 | 1)))
    {
        return refuse("minItems must be 0 or 1 in cross-provider dialect".into());
    }
    for key in ["minLength", "maxLength"] {
        if obj.get(key).is_some_and(|value| !value.is_u64()) {
            return refuse(format!("{key} must be a whole number of 0 or more"));
        }
    }
    Ok(())
}

/// The values of `enum` and `const`, and the one type they have beside them.
fn check_dialect_values(
    obj: &Map<String, Value>,
    types: &[&str],
    path: &str,
) -> Result<(), DialectViolation> {
    let refuse = |reason: &str| Err(DialectViolation::new(path, reason));
    if !obj.contains_key("enum") && !obj.contains_key("const") {
        return Ok(());
    }
    if obj.get("type").is_some_and(Value::is_array) {
        return refuse(
            "enum and const take one type beside them, not a list; use anyOf for a value that may be null",
        );
    }
    if !is_strict_enum(obj, types) {
        return refuse(
            "enum must be a non-empty list of strings, numbers, booleans and null, each of the node's type",
        );
    }
    if let Some(value) = obj.get("const")
        && !types.iter().any(|ty| is_of_type(value, ty))
    {
        return refuse("const must be a string, number, boolean or null of the type beside it");
    }
    Ok(())
}

/// A `$ref` to a definition of the root, by a name every vendor finds.
fn check_dialect_ref(
    target: &Value,
    path: &str,
    defs: &BTreeMap<String, &Value>,
) -> Result<(), DialectViolation> {
    let refuse = |reason: String| Err(DialectViolation::new(path, reason));
    let Some(target) = target.as_str() else {
        return refuse("$ref must be a string".into());
    };
    let Some(name) = ["#/$defs/", "#/definitions/"]
        .iter()
        .find_map(|container| target.strip_prefix(container))
    else {
        return refuse(format!(
            "$ref '{target}' must name a definition of the root, as #/$defs/<name>"
        ));
    };
    if !is_definition_name(name) {
        return refuse(format!(
            "the name in $ref '{target}' must have only ASCII letters, digits, '.', '_' and '-'"
        ));
    }
    if !defs.contains_key(target) {
        return refuse(format!("unresolved internal $ref '{target}'"));
    }
    Ok(())
}

fn walk_dialect(
    node: &Value,
    path: &str,
    defs: &BTreeMap<String, &Value>,
) -> Result<(), DialectViolation> {
    let obj = node
        .as_object()
        .ok_or_else(|| DialectViolation::new(path, "schema node must be an object"))?;
    check_dialect_node(obj, path, defs)?;

    if let Some(props) = obj.get("properties").and_then(Value::as_object) {
        for (prop_name, prop_schema) in in_code_point_order(props) {
            let prop_path = child_pointer(&child_pointer(path, "properties"), prop_name);
            walk_dialect(prop_schema, &prop_path, defs)?;
        }
    }

    if let Some(items) = obj.get("items") {
        walk_dialect(items, &child_pointer(path, "items"), defs)?;
    }

    if let Some(any_of) = obj.get("anyOf").and_then(Value::as_array) {
        for (idx, branch) in any_of.iter().enumerate() {
            let b_path = child_pointer(&child_pointer(path, "anyOf"), &idx.to_string());
            walk_dialect(branch, &b_path, defs)?;
        }
    }

    if path.is_empty() {
        for container in ["$defs", "definitions"] {
            if let Some(map) = obj.get(container).and_then(Value::as_object) {
                for (name, def_schema) in in_code_point_order(map) {
                    let d_path = child_pointer(&child_pointer(path, container), name);
                    walk_dialect(def_schema, &d_path, defs)?;
                }
            }
        }
    }

    Ok(())
}

/// OpenAI strict function tool schema predicate (`spec/v0.3.md` §5.3).
pub fn is_strict_conformant(schema: &Value) -> bool {
    let Some(root) = schema.as_object() else {
        return false;
    };
    if root.get("type").and_then(Value::as_str) != Some("object") || root.contains_key("anyOf") {
        return false;
    }
    let no_definitions = Map::new();
    let definitions = root
        .get("$defs")
        .and_then(Value::as_object)
        .unwrap_or(&no_definitions);
    is_strict_node(schema, definitions, 0)
}

/// A keyword OpenAI allows in a strict schema node that has one of `types` (`spec/v0.3.md` §5.3).
fn is_strict_keyword(types: &[&str], key: &str) -> bool {
    matches!(
        key,
        "type" | "description" | "enum" | "const" | "anyOf" | "$ref" | "$defs"
    ) || types.iter().any(|ty| match *ty {
        "object" => matches!(key, "properties" | "required" | "additionalProperties"),
        "array" => matches!(key, "items" | "minItems" | "maxItems"),
        "string" => matches!(key, "minLength" | "maxLength" | "pattern" | "format"),
        "number" | "integer" => matches!(
            key,
            "multipleOf" | "maximum" | "exclusiveMaximum" | "minimum" | "exclusiveMinimum"
        ),
        _ => false,
    })
}

/// The types a node names, none when it has no `type`; `None` for a `type` that is not one.
fn node_types(node: &Map<String, Value>) -> Option<Vec<&str>> {
    let types: Vec<&str> = match node.get("type") {
        None => return Some(Vec::new()),
        Some(Value::String(name)) => vec![name],
        Some(Value::Array(names)) if !names.is_empty() => {
            names.iter().map(Value::as_str).collect::<Option<_>>()?
        }
        Some(_) => return None,
    };
    let known = types.iter().all(|ty| ALLOWED_TYPES.contains(ty));
    let distinct = types.iter().collect::<HashSet<_>>().len() == types.len();
    (known && distinct).then_some(types)
}

/// What a `pattern` has that a vendor may refuse.
#[derive(Default)]
struct PatternFeatures {
    /// `\b`, `\B`, `\1` to `\9` or `\k`, which OpenAI and Anthropic refuse.
    boundary_or_backreference: bool,
    /// `(?=`, `(?!`, `(?<=` or `(?<!`, which OpenAI and Anthropic refuse.
    lookaround: bool,
    /// `\p` or `\P`, or a group that starts with `(?` and is not `(?:`, which Anthropic refuses.
    property_or_special_group: bool,
}

/// Reads a `pattern`; `None` when it is not a string.
fn pattern_features(pattern: &Value) -> Option<PatternFeatures> {
    let pattern = pattern.as_str()?;
    let mut found = PatternFeatures::default();
    let mut in_class = false;
    let mut chars = pattern.char_indices();
    while let Some((at, c)) = chars.next() {
        match c {
            '\\' => match chars.next() {
                Some((_, 'b' | 'B' | 'k' | '1'..='9')) => found.boundary_or_backreference = true,
                Some((_, 'p' | 'P')) => found.property_or_special_group = true,
                _ => {}
            },
            '[' => in_class = true,
            ']' => in_class = false,
            '(' if !in_class => {
                let group = &pattern[at..];
                if ["(?=", "(?!", "(?<=", "(?<!"]
                    .iter()
                    .any(|lookaround| group.starts_with(lookaround))
                {
                    found.lookaround = true;
                } else if group.starts_with("(?") && !group.starts_with("(?:") {
                    found.property_or_special_group = true;
                }
            }
            _ => {}
        }
    }
    Some(found)
}

/// Whether OpenAI's strict mode takes a `pattern` (`spec/v0.3.md` §5.3).
fn is_strict_pattern(pattern: &Value) -> bool {
    pattern_features(pattern).is_some_and(|f| !f.boundary_or_backreference && !f.lookaround)
}

/// Whether OpenAI, Anthropic and Gemini all take a `pattern` (`spec/v0.3.md` §5.2).
fn is_dialect_pattern(pattern: &Value) -> bool {
    is_strict_pattern(pattern)
        && pattern_features(pattern).is_some_and(|f| !f.property_or_special_group)
}

/// Whether a value is a string, number, boolean or `null` of the JSON Schema type.
fn is_of_type(value: &Value, ty: &str) -> bool {
    match value {
        Value::String(_) => ty == "string",
        Value::Bool(_) => ty == "boolean",
        Value::Null => ty == "null",
        Value::Number(n) => {
            ty == "number"
                || ty == "integer"
                    && (n.is_i64() || n.is_u64() || n.as_f64().is_some_and(|f| f.fract() == 0.0))
        }
        Value::Array(_) | Value::Object(_) => false,
    }
}

/// Whether an `enum`, when there is one, is a non-empty list of plain values, each of one of `types` if there are any.
fn is_strict_enum(obj: &Map<String, Value>, types: &[&str]) -> bool {
    let Some(values) = obj.get("enum") else {
        return true;
    };
    values.as_array().is_some_and(|values| {
        !values.is_empty()
            && values.iter().all(|value| {
                !value.is_object()
                    && !value.is_array()
                    && (types.is_empty() || types.iter().any(|ty| is_of_type(value, ty)))
            })
    })
}

/// Whether OpenAI and Anthropic find a definition by the name as a `$ref` writes it.
fn is_definition_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Whether a node and all below it are in OpenAI's strict subset; `level` counts the objects around it.
fn is_strict_node(node: &Value, definitions: &Map<String, Value>, level: usize) -> bool {
    let Some(obj) = node.as_object() else {
        return false;
    };
    if let Some(target) = obj.get("$ref") {
        return obj.len() == 1 && is_strict_ref(target, definitions);
    }
    let Some(types) = node_types(obj) else {
        return false;
    };
    if types.is_empty() && !obj.contains_key("enum") && !obj.contains_key("anyOf") {
        return false;
    }
    let is_object = types.contains(&"object");
    let level = level + usize::from(is_object);
    if is_object && (level > MAX_STRICT_OBJECT_LEVELS || !is_strict_object(obj))
        || types.contains(&"array") && !obj.contains_key("items")
    {
        return false;
    }
    obj.iter().all(|(key, value)| {
        is_strict_keyword(&types, key)
            && match key.as_str() {
                "enum" => is_strict_enum(obj, &types),
                "const" => {
                    !value.is_object()
                        && !value.is_array()
                        && (types.is_empty() || types.iter().any(|ty| is_of_type(value, ty)))
                }
                "format" => value
                    .as_str()
                    .is_some_and(|name| ALLOWED_FORMATS.contains(&name)),
                "pattern" => is_strict_pattern(value),
                "items" => is_strict_node(value, definitions, level),
                "properties" => value.as_object().is_some_and(|props| {
                    props
                        .values()
                        .all(|p| is_strict_node(p, definitions, level))
                }),
                "anyOf" => value.as_array().is_some_and(|branches| {
                    !branches.is_empty()
                        && branches
                            .iter()
                            .all(|b| is_strict_node(b, definitions, level))
                }),
                "$defs" => value
                    .as_object()
                    .is_some_and(|defs| defs.values().all(|d| is_strict_node(d, definitions, 0))),
                _ => true,
            }
    })
}

/// Whether an object is closed and requires exactly the properties it has.
fn is_strict_object(obj: &Map<String, Value>) -> bool {
    let Some(props) = obj.get("properties").and_then(Value::as_object) else {
        return false;
    };
    if obj.get("additionalProperties") != Some(&Value::Bool(false)) {
        return false;
    }
    let Some(required) = obj.get("required") else {
        return props.is_empty();
    };
    required.as_array().is_some_and(|names| {
        let distinct: HashSet<&str> = names.iter().filter_map(Value::as_str).collect();
        distinct.len() == names.len()
            && names.len() == props.len()
            && props.keys().all(|name| distinct.contains(name.as_str()))
    })
}

/// Whether a `$ref` is the root or a definition of the root, by its name as written.
fn is_strict_ref(target: &Value, definitions: &Map<String, Value>) -> bool {
    target.as_str().is_some_and(|target| {
        target == "#"
            || target
                .strip_prefix("#/$defs/")
                .is_some_and(|name| is_definition_name(name) && definitions.contains_key(name))
    })
}

/// Explicit opt-in tool-coercion helper (`spec/v0.3.md` §5.4). It does not check the schema.
pub fn coerce_via_tool_use(
    name: impl Into<String>,
    description: impl Into<String>,
    schema: Value,
) -> (ToolDefinition, ToolChoice) {
    let name = name.into();
    let def = ToolDefinition::new(name.clone(), description, schema);
    let choice = ToolChoice::Tool { name };
    (def, choice)
}

/// Extracts the JSON object input of the first `ContentBlock::ToolUse` matching `expected_name`.
pub fn extract_coerced_response<'a>(
    response: &'a LlmResponse,
    expected_name: &str,
) -> Result<&'a Map<String, Value>, CoercionError> {
    if response.finish_reason == FinishReason::MalformedOutput {
        return Err(CoercionError::MalformedOutput);
    }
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
