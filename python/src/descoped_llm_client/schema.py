from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from descoped_llm_client.error import (
    CoercionError,
    LlmProviderError,
    MalformedOutputDetail,
    NoToolUseBlockDetail,
    ToolNameMismatchDetail,
)
from descoped_llm_client.types import (
    FinishReasonMalformedOutput,
    LlmResponse,
    ToolChoiceTool,
    ToolDefinition,
    ToolUseBlock,
)

# The string formats OpenAI, Anthropic and Gemini all take.
_ALLOWED_FORMATS: frozenset[str] = frozenset(
    {
        "date-time",
        "time",
        "date",
        "duration",
        "email",
        "hostname",
        "ipv4",
        "ipv6",
        "uuid",
    }
)

_VALID_SCHEMA_TYPES: frozenset[str] = frozenset(
    {"object", "array", "string", "integer", "number", "boolean", "null"}
)

# The keyword that holds a schema's definitions, and the containers `$ref` may point into.
_DEFS = "$defs"
_DEFINITION_CONTAINERS: tuple[str, ...] = (_DEFS, "definitions")

_ANNOTATIONS: frozenset[str] = frozenset({"title", "description", "default", "examples"})
# The keywords only the root of a dialect schema has, beside those of an object.
_DIALECT_ROOT_KEYS: frozenset[str] = frozenset({*_DEFINITION_CONTAINERS, "$schema", "$id"})
_DIALECT_ANY_KEYS: frozenset[str] = _ANNOTATIONS | {"type", "enum", "const"}
# The keywords the dialect allows besides `_DIALECT_ANY_KEYS`, by the node's `type`.
_DIALECT_TYPE_KEYS: dict[str, frozenset[str]] = {
    "object": frozenset({"properties", "required", "additionalProperties"}),
    "array": frozenset({"items", "minItems"}),
    "string": frozenset({"minLength", "maxLength", "pattern", "format"}),
}

_OPENAI_ANY_KEYS: frozenset[str] = frozenset(
    {"type", "description", "enum", "const", "anyOf", "$ref", _DEFS}
)
_OPENAI_OBJECT_KEYS: frozenset[str] = frozenset({"properties", "required", "additionalProperties"})
_OPENAI_ARRAY_KEYS: frozenset[str] = frozenset({"items", "minItems", "maxItems"})
_OPENAI_STRING_KEYS: frozenset[str] = frozenset({"minLength", "maxLength", "pattern", "format"})
_OPENAI_NUMBER_KEYS: frozenset[str] = frozenset(
    {"multipleOf", "maximum", "exclusiveMaximum", "minimum", "exclusiveMinimum"}
)
# The deepest OpenAI's strict mode takes objects nested in each other, as the schema is written.
_OPENAI_MAX_OBJECT_LEVELS = 10
# A definition name that OpenAI and Anthropic find as a `$ref` writes it.
_DEFINITION_NAME = re.compile(r"[A-Za-z0-9._-]+")
# What a `pattern` escapes, and a character class once its escapes are gone.
_ESCAPE = re.compile(r"\\(.)", re.DOTALL)
_CHARACTER_CLASS = re.compile(r"\[[^\]]*\]?")
_LOOKAROUND = re.compile(r"\(\?<?[=!]")
_SPECIAL_GROUP = re.compile(r"\(\?(?!:)")
# The keywords OpenAI's strict subset allows besides `_OPENAI_ANY_KEYS`, by the node's `type`.
_OPENAI_TYPE_KEYS: dict[str, frozenset[str]] = {
    "object": _OPENAI_OBJECT_KEYS,
    "array": _OPENAI_ARRAY_KEYS,
    "string": _OPENAI_STRING_KEYS,
    "number": _OPENAI_NUMBER_KEYS,
    "integer": _OPENAI_NUMBER_KEYS,
}


@dataclass(frozen=True, slots=True)
class DialectViolation:
    path: str
    reason: str


class DialectViolationError(Exception):
    """Raised when a JSON Schema violates the cross-provider strict-output dialect."""

    def __init__(self, violation: DialectViolation) -> None:
        self.violation: DialectViolation = violation
        super().__init__(f"schema dialect violation at '{violation.path}': {violation.reason}")

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild from the violation, since args holds only the formatted message.

        pickle and copy keep the violation; __cause__, __context__ and __notes__ are not carried.
        """
        return (type(self), (self.violation,))


def _violation(path: str, reason: str) -> DialectViolationError:
    return DialectViolationError(DialectViolation(path=path, reason=reason))


def _escape_json_pointer(segment: str) -> str:
    return segment.replace("~", "~0").replace("/", "~1")


def _child_pointer(base: str, segment: str) -> str:
    return f"{base}/{_escape_json_pointer(segment)}"


def _names(node: Mapping[Any, Any]) -> list[str]:
    """The keys that JSON can have, in code-point order."""
    return sorted(key for key in node if isinstance(key, str))


def _nodes_below(node: Mapping[Any, Any]) -> Iterator[Any]:
    """What is below a schema node, in code-point order of its keys, without its definitions. A
    property may have the name of a definition container, so names are not keywords."""
    for key in _names(node):
        value = node[key]
        if key == "properties" and isinstance(value, Mapping):
            yield from (value[name] for name in _names(value))
        elif key not in _DEFINITION_CONTAINERS:
            yield value


def _collect_refs(node: Any, out: list[str]) -> None:
    """The `$ref`s of a schema node, its own first and then those below it."""
    if isinstance(node, Mapping):
        ref = node.get("$ref")
        if isinstance(ref, str):
            out.append(ref)
        below: Iterable[Any] = _nodes_below(node)
    elif isinstance(node, list):
        below = node
    else:
        return
    for child in below:
        _collect_refs(child, out)


def _check_ref_cycles(defs: dict[str, Any]) -> None:
    """Refuses a recursive `$ref`: an iterative depth-first search with the definitions of the path
    in `open_defs` and the finished ones in `closed`."""

    def refs_of(definition: str) -> Iterator[str]:
        refs: list[str] = []
        _collect_refs(defs[definition], refs)
        return iter(refs)

    closed: set[str] = set()
    for start in sorted(defs):
        if start in closed:
            continue
        open_defs = {start}
        path = [(start, refs_of(start))]
        while path:
            node, refs = path[-1]
            target = next(refs, None)
            if target is None:
                path.pop()
                open_defs.remove(node)
                closed.add(node)
            elif target in open_defs:
                raise _violation(node.lstrip("#"), f"recursive $ref cycle detected at '{target}'")
            elif target in defs and target not in closed:
                open_defs.add(target)
                path.append((target, refs_of(target)))


def _definitions(schema: Mapping[str, Any]) -> dict[str, Any]:
    """The schema's `$defs` and `definitions` entries, by the JSON Pointer a `$ref` names them
    with."""
    defs: dict[str, Any] = {}
    for container in _DEFINITION_CONTAINERS:
        sub = schema.get(container)
        if isinstance(sub, Mapping):
            for k, v in sub.items():
                if isinstance(k, str):
                    defs[f"#/{container}/{_escape_json_pointer(k)}"] = v
    return defs


def validate_dialect(schema: Any) -> None:
    """Check a schema meant for several providers against the JSON Schema subset that OpenAI,
    Anthropic and Gemini all take (spec/v0.3.md §5.2). No call runs it."""
    if not isinstance(schema, Mapping):
        raise _violation("", "schema must be a JSON object")

    defs = _definitions(schema)
    _check_ref_cycles(defs)

    _walk_dialect(schema, "", defs)
    # At the root, the definitions are walked last, in code-point order of their names.
    for container in _DEFINITION_CONTAINERS:
        sub = schema.get(container)
        if isinstance(sub, Mapping):
            for name in sorted(sub):
                d_path = _child_pointer(_child_pointer("", container), str(name))
                _walk_dialect(sub[name], d_path, defs)


def _node_violation(node: Mapping[str, Any], is_root: bool, defs: dict[str, Any]) -> str | None:
    """What the dialect refuses in a node's own keywords, without the schemas below it."""
    if is_root and node.get("type") != "object":
        return "the root must be an object schema with type 'object'"
    invalid = (_root_violation(node) if is_root else None) or _annotation_violation(node)
    if invalid is not None:
        return invalid
    keys = sorted(str(key) for key in node if not (is_root and key in _DIALECT_ROOT_KEYS))
    if "$ref" in node:
        beside = next((key for key in keys if key != "$ref"), None)
        if beside is not None:
            return f"keyword '{beside}' is not allowed beside $ref"
        return _ref_violation(node["$ref"], defs)
    if "anyOf" in node:
        return _any_of_violation(node["anyOf"], keys)
    types = _node_types(node)
    if types is None:
        return "type must be a JSON Schema type or a list of them without a repeat"
    allowed = _DIALECT_ANY_KEYS.union(*(_DIALECT_TYPE_KEYS.get(name, ()) for name in types))
    other = next((key for key in keys if key not in allowed), None)
    if other is not None:
        return f"keyword '{other}' is not allowed here in cross-provider dialect"
    if not types and "enum" not in node:
        return "a schema node must have a type, an enum, an anyOf or a $ref"
    return _values_violation(node, types) or _typed_violation(node, types)


def _any_of_violation(branches: Any, keys: list[str]) -> str | None:
    """`anyOf` is a list of schemas, with only annotations beside it; `keys` are those of its
    node."""
    beside = next((key for key in keys if key != "anyOf" and key not in _ANNOTATIONS), None)
    if beside is not None:
        return f"keyword '{beside}' is not allowed beside anyOf"
    if not isinstance(branches, list) or not branches:
        return "anyOf must be a non-empty list of schemas"
    return None


def _root_violation(root: Mapping[str, Any]) -> str | None:
    """The values of the keywords that only the root has."""
    for key in _DEFINITION_CONTAINERS:
        if key in root and not isinstance(root[key], Mapping):
            return f"{key} must be a JSON object of schemas"
    for key in ("$schema", "$id"):
        if key in root and not isinstance(root[key], str):
            return f"{key} must be a string"
    return None


def _annotation_violation(node: Mapping[str, Any]) -> str | None:
    """The values of the annotations; a `default` is any value."""
    for key in ("title", "description"):
        if key in node and not isinstance(node[key], str):
            return f"{key} must be a string"
    if "examples" in node and not isinstance(node["examples"], list):
        return "examples must be a list"
    return None


def _ref_violation(target: Any, defs: dict[str, Any]) -> str | None:
    """`$ref` names a definition of the root, by a name every vendor finds."""
    if not isinstance(target, str):
        return "$ref must be a string"
    prefixes = (f"#/{container}/" for container in _DEFINITION_CONTAINERS)
    prefix = next((prefix for prefix in prefixes if target.startswith(prefix)), None)
    if prefix is None:
        return f"$ref '{target}' must name a definition of the root, as #/$defs/<name>"
    if _DEFINITION_NAME.fullmatch(target.removeprefix(prefix)) is None:
        return f"the name in $ref '{target}' must have only ASCII letters, digits, '.', '_' and '-'"
    return None if target in defs else f"unresolved internal $ref '{target}'"


def _values_violation(node: Mapping[str, Any], types: list[str]) -> str | None:
    """The values of `enum` and `const`, and the one type they have beside them."""
    if "enum" not in node and "const" not in node:
        return None
    if isinstance(node.get("type"), list):
        return (
            "enum and const take one type beside them, not a list; "
            "use anyOf for a value that may be null"
        )
    if "enum" in node and not _is_plain_enum(node["enum"], types):
        return (
            "enum must be a non-empty list of strings, numbers, booleans and null, "
            "each of the node's type"
        )
    if "const" in node and not (types and _is_plain_value(node["const"], types)):
        return "const must be a string, number, boolean or null of the type beside it"
    return None


def _typed_violation(node: Mapping[str, Any], types: list[str]) -> str | None:
    """What an object, an array and a string must have, and the values of their keywords."""
    if "object" in types and "array" in types:
        return "a type list must not hold both object and array"
    if "object" in types and not _is_strict_object(node):
        return (
            "object schema must have additionalProperties: false, properties, "
            "and each of them once in required"
        )
    if "array" in types and "items" not in node:
        return "array schema must have items"
    if "minItems" in node and not (_is_count(node["minItems"]) and node["minItems"] <= 1):
        return "minItems must be 0 or 1 in cross-provider dialect"
    return _string_violation(node)


def _string_violation(node: Mapping[str, Any]) -> str | None:
    """The values of the keywords of a string."""
    for key in ("minLength", "maxLength"):
        if key in node and not _is_count(node[key]):
            return f"{key} must be a whole number of 0 or more"
    fmt = node.get("format")
    if "format" in node and not (isinstance(fmt, str) and fmt in _ALLOWED_FORMATS):
        return f"unsupported string format {fmt!r}"
    if "pattern" in node and not _is_dialect_pattern(node["pattern"]):
        return (
            "pattern must be a string without a word boundary, a backreference, "
            "a Unicode property and any (? but (?:"
        )
    return None


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _read_pattern(pattern: str) -> tuple[set[str], str]:
    """The characters a `pattern` escapes, and the pattern with an `x` for each escape and
    character class."""
    escaped = set(_ESCAPE.findall(pattern))
    return escaped, _CHARACTER_CLASS.sub("x", _ESCAPE.sub("x", pattern))


def _is_strict_pattern(pattern: Any) -> bool:
    """Whether OpenAI's strict mode takes a `pattern` (spec/v0.3.md §5.3)."""
    if not isinstance(pattern, str):
        return False
    escaped, groups = _read_pattern(pattern)
    return escaped.isdisjoint("bBk123456789") and _LOOKAROUND.search(groups) is None


def _is_dialect_pattern(pattern: Any) -> bool:
    """Whether OpenAI, Anthropic and Gemini all take a `pattern` (spec/v0.3.md §5.2)."""
    if not _is_strict_pattern(pattern):
        return False
    escaped, groups = _read_pattern(pattern)
    return escaped.isdisjoint("pP") and _SPECIAL_GROUP.search(groups) is None


def _is_of_type(value: Any, name: str) -> bool:
    """Whether a plain value is of a JSON Schema type; Python's `bool` is an `int`."""
    match name:
        case "string":
            return isinstance(value, str)
        case "boolean":
            return isinstance(value, bool)
        case "null":
            return value is None
        case "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        case "integer":
            whole = value.is_integer() if isinstance(value, float) else isinstance(value, int)
            return whole and not isinstance(value, bool)
        case _:
            return False


def _is_plain_value(value: Any, types: list[str]) -> bool:
    """Whether a value is no object or list, and of one of `types` if there are any."""
    if isinstance(value, (Mapping, list)):
        return False
    return not types or any(_is_of_type(value, name) for name in types)


def _is_plain_enum(values: Any, types: list[str]) -> bool:
    return (
        isinstance(values, list)
        and bool(values)
        and all(_is_plain_value(value, types) for value in values)
    )


def _walk_dialect(
    node: Any,
    path: str,
    defs: dict[str, Any],
) -> None:
    if not isinstance(node, Mapping):
        raise _violation(path, "schema node must be an object")

    reason = _node_violation(node, path == "", defs)
    if reason is not None:
        raise _violation(path, reason)

    props = node.get("properties")
    if isinstance(props, Mapping):
        _walk_properties(props, path, defs)

    if "items" in node:
        _walk_dialect(node["items"], _child_pointer(path, "items"), defs)

    any_of = node.get("anyOf")
    if isinstance(any_of, list):
        for idx, branch in enumerate(any_of):
            b_path = _child_pointer(_child_pointer(path, "anyOf"), str(idx))
            _walk_dialect(branch, b_path, defs)


def _walk_properties(
    props: Mapping[str, Any],
    path: str,
    defs: dict[str, Any],
) -> None:
    """Walks the property schemas in code-point order of their names (spec §5.2; Python orders
    str by code point)."""
    for prop_name in sorted(props):
        prop_path = _child_pointer(_child_pointer(path, "properties"), str(prop_name))
        _walk_dialect(props[prop_name], prop_path, defs)


def is_strict_conformant(schema: Any) -> bool:
    """OpenAI strict function tool schema predicate (spec/v0.3.md §5.3)."""
    if not isinstance(schema, Mapping):
        return False
    if schema.get("type") != "object" or "anyOf" in schema:
        return False
    definitions = schema.get(_DEFS)
    try:
        return _is_strict_node(schema, definitions if isinstance(definitions, Mapping) else {}, 0)
    except RecursionError:
        pass
    raise LlmProviderError.configuration("a tool schema is nested too deeply")


def _node_types(node: Mapping[str, Any]) -> list[str] | None:
    """The types a node names, none when it has no ``type``; ``None`` for a wrong ``type``."""
    if "type" not in node:
        return []
    named = node["type"]
    types = named if isinstance(named, list) else [named]
    known = all(isinstance(name, str) and name in _VALID_SCHEMA_TYPES for name in types)
    return types if known and types and len(set(types)) == len(types) else None


def _is_strict_node(node: Any, definitions: Mapping[str, Any], level: int) -> bool:
    """Whether a node and all below it are in OpenAI's strict subset; ``level`` counts the
    objects around it."""
    if not isinstance(node, Mapping):
        return False
    if "$ref" in node:
        return len(node) == 1 and _is_strict_ref(node["$ref"], definitions)
    types = _node_types(node)
    if types is None or not (types or "enum" in node or "anyOf" in node):
        return False
    if "array" in types and "items" not in node:
        return False
    if "object" in types:
        level += 1
        if level > _OPENAI_MAX_OBJECT_LEVELS or not _is_strict_object(node):
            return False
    allowed = _OPENAI_ANY_KEYS.union(*(_OPENAI_TYPE_KEYS.get(name, ()) for name in types))
    return all(
        key in allowed and _is_strict_value(key, value, types, definitions, level)
        for key, value in node.items()
    )


def _is_strict_value(
    key: str, value: Any, types: list[str], definitions: Mapping[str, Any], level: int
) -> bool:
    """Whether OpenAI's strict mode takes the value of a keyword; ``level`` counts the objects
    around it."""

    def strict(nodes: Iterable[Any], at: int) -> bool:
        return all(_is_strict_node(node, definitions, at) for node in nodes)

    match key:
        case "enum":
            return _is_plain_enum(value, types)
        case "const":
            return _is_plain_value(value, types)
        case "format":
            return isinstance(value, str) and value in _ALLOWED_FORMATS
        case "pattern":
            return _is_strict_pattern(value)
        case "items":
            return _is_strict_node(value, definitions, level)
        case "anyOf":
            return isinstance(value, list) and bool(value) and strict(value, level)
        case "properties":
            return isinstance(value, Mapping) and strict(value.values(), level)
        case "$defs":
            return isinstance(value, Mapping) and strict(value.values(), 0)
        case _:
            return True


def _is_strict_object(node: Mapping[str, Any]) -> bool:
    """Whether an object is closed and requires exactly the properties it has."""
    props = node.get("properties")
    if not isinstance(props, Mapping) or node.get("additionalProperties") is not False:
        return False
    if "required" not in node:
        return not props
    required = node["required"]
    return (
        isinstance(required, list)
        and len(required) == len(props)
        and all(name in required for name in props)
    )


def _is_strict_ref(target: Any, definitions: Mapping[str, Any]) -> bool:
    """Whether a ``$ref`` is the root or a definition of the root, by its name as written."""
    if not isinstance(target, str):
        return False
    prefix, _, name = target.partition("#/$defs/")
    return target == "#" or (
        not prefix and _DEFINITION_NAME.fullmatch(name) is not None and name in definitions
    )


def coerce_via_tool_use(
    name: str,
    description: str,
    schema: dict[str, Any],
) -> tuple[ToolDefinition, ToolChoiceTool]:
    """Explicit opt-in tool-coercion helper (spec/v0.3.md §5.4). Bypasses validate_dialect."""
    tool_def = ToolDefinition(name=name, description=description, input_schema=schema)
    tool_choice = ToolChoiceTool(name=name)
    return tool_def, tool_choice


def extract_coerced_response(response: LlmResponse, expected_name: str) -> dict[str, Any]:
    """Extract the JSON object input of the first ToolUseBlock matching expected_name."""
    if isinstance(response.finish_reason, FinishReasonMalformedOutput):
        raise CoercionError(MalformedOutputDetail())
    first_seen: str | None = None
    for block in response.content:
        if isinstance(block, ToolUseBlock):
            if block.name == expected_name:
                return block.input
            if first_seen is None:
                first_seen = block.name
    if first_seen is not None:
        raise CoercionError(ToolNameMismatchDetail(expected=expected_name, found=first_seen))
    raise CoercionError(NoToolUseBlockDetail())
