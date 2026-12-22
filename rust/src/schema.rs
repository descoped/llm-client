use crate::error::CoercionError;
use crate::types::{ContentBlock, LlmResponse, ToolChoice, ToolDefinition};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashSet};

pub const MAX_OPTIONAL_PARAMETERS: usize = 24;
pub const MAX_ANY_OF_PARAMETERS: usize = 16;
/// The deepest OpenAI's strict mode takes objects nested in each other, as the schema is written.
const MAX_STRICT_OBJECT_LEVELS: usize = 10;

const ALLOWED_TYPES: &[&str] = &[
    "object", "array", "string", "integer", "number", "boolean", "null",
];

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

/// Cross-provider JSON Schema strict-output gate (`spec/v0.3.md` §5.2).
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

/// A node's own keywords, which the traversal checks before it walks the node's children (`spec/v0.3.md` §5.2).
fn check_dialect_keywords(
    obj: &Map<String, Value>,
    path: &str,
    defs: &BTreeMap<String, &Value>,
) -> Result<(), DialectViolation> {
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
            name if ALLOWED_TYPES.contains(&name) => {}
            other => {
                return Err(DialectViolation::new(
                    path,
                    format!("unsupported JSON Schema type '{other}'"),
                ));
            }
        }
        if ty_str == "object" && obj.get("additionalProperties") != Some(&Value::Bool(false)) {
            return Err(DialectViolation::new(
                path,
                "object schema must specify additionalProperties: false",
            ));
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
    check_dialect_keywords(obj, path, defs)?;

    // `properties` holds schema nodes whatever the node's `type` (or its absence).
    if let Some(props) = obj.get("properties").and_then(Value::as_object) {
        let required: HashSet<&str> = obj
            .get("required")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        for (prop_name, prop_schema) in in_code_point_order(props) {
            if !required.contains(prop_name) {
                *optional_count += 1;
            }
            let prop_path = child_pointer(&child_pointer(path, "properties"), prop_name);
            walk_dialect(prop_schema, &prop_path, defs, optional_count, any_of_count)?;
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
                for (name, def_schema) in in_code_point_order(map) {
                    let d_path = child_pointer(&child_pointer(path, container), name);
                    walk_dialect(def_schema, &d_path, defs, optional_count, any_of_count)?;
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

/// The types a node names, none when it has no `type`; `None` for a `type` OpenAI refuses.
fn strict_types(node: &Map<String, Value>) -> Option<Vec<&str>> {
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

/// Whether a node and all below it are in OpenAI's strict subset; `level` counts the objects around it.
fn is_strict_node(node: &Value, definitions: &Map<String, Value>, level: usize) -> bool {
    let Some(obj) = node.as_object() else {
        return false;
    };
    if let Some(target) = obj.get("$ref") {
        return obj.len() == 1 && is_strict_ref(target, definitions);
    }
    let Some(types) = strict_types(obj) else {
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
                "enum" => value.as_array().is_some_and(|values| {
                    !values.is_empty() && !values.iter().any(|v| v.is_object() || v.is_array())
                }),
                "format" => value
                    .as_str()
                    .is_some_and(|name| OPENAI_STRICT_FORMATS.contains(&name)),
                "pattern" => value.as_str().is_some_and(|pattern| {
                    !["(?=", "(?!", "(?<=", "(?<!"]
                        .iter()
                        .any(|lookaround| pattern.contains(lookaround))
                }),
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
                .is_some_and(|name| !name.contains(['/', '~']) && definitions.contains_key(name))
    })
}

/// Explicit opt-in tool-coercion helper (`spec/v0.3.md` §5.4). Deliberately bypasses `validate_dialect`.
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
