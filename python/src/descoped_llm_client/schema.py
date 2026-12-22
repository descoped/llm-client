from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from descoped_llm_client.error import (
    CoercionError,
    NoToolUseBlockDetail,
    ToolNameMismatchDetail,
)
from descoped_llm_client.types import (
    LlmResponse,
    ToolChoiceTool,
    ToolDefinition,
    ToolUseBlock,
)

MAX_OPTIONAL_PARAMETERS = 24
MAX_ANY_OF_PARAMETERS = 16

_ALLOWED_FORMATS: frozenset[str] = frozenset(
    {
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
    }
)

_OPENAI_STRICT_FORMATS: frozenset[str] = frozenset(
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

_DISALLOWED_DIALECT_KEYWORDS: tuple[str, ...] = (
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
)

_VALID_SCHEMA_TYPES: frozenset[str] = frozenset(
    {"object", "array", "string", "integer", "number", "boolean", "null"}
)

# The keyword that holds a schema's definitions, and the containers `$ref` may point into.
_DEFS = "$defs"
_DEFINITION_CONTAINERS: tuple[str, ...] = (_DEFS, "definitions")

_OPENAI_ANY_KEYS: frozenset[str] = frozenset(
    {"type", "description", "enum", "const", "anyOf", "$ref", _DEFS}
)
_OPENAI_OBJECT_KEYS: frozenset[str] = frozenset({"properties", "required", "additionalProperties"})
_OPENAI_ARRAY_KEYS: frozenset[str] = frozenset({"items", "minItems", "maxItems"})
_OPENAI_STRING_KEYS: frozenset[str] = frozenset({"pattern", "format"})
_OPENAI_NUMBER_KEYS: frozenset[str] = frozenset(
    {"multipleOf", "maximum", "exclusiveMaximum", "minimum", "exclusiveMinimum"}
)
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


def _collect_refs(node: Any, out: list[str]) -> None:
    """The `$ref`s of a schema node, its own first and then those below it in code-point order of
    its keys. A property may have the name of a definition container, so names are not keywords."""
    if isinstance(node, Mapping):
        ref = node.get("$ref")
        if isinstance(ref, str):
            out.append(ref)
        for key in sorted(k for k in node if isinstance(k, str)):
            value = node[key]
            if key == "properties" and isinstance(value, Mapping):
                for name in sorted(k for k in value if isinstance(k, str)):
                    _collect_refs(value[name], out)
            elif key not in _DEFINITION_CONTAINERS:
                _collect_refs(value, out)
    elif isinstance(node, list):
        for item in node:
            _collect_refs(item, out)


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
    """Cross-provider JSON Schema strict-output gate (spec/v0.3.md §5.2)."""
    if not isinstance(schema, Mapping):
        raise _violation("", "schema must be a JSON object")

    defs = _definitions(schema)
    _check_ref_cycles(defs)

    counts = [0, 0]  # [optional_count, any_of_count]
    _walk_dialect(schema, "", defs, counts)
    # At the root, the definitions are walked last, in code-point order of their names.
    for container in _DEFINITION_CONTAINERS:
        sub = schema.get(container)
        if isinstance(sub, Mapping):
            for name in sorted(sub):
                d_path = _child_pointer(_child_pointer("", container), str(name))
                _walk_dialect(sub[name], d_path, defs, counts)

    if counts[0] > MAX_OPTIONAL_PARAMETERS:
        raise _violation(
            "", f"optional parameter count {counts[0]} exceeds limit {MAX_OPTIONAL_PARAMETERS}"
        )
    if counts[1] > MAX_ANY_OF_PARAMETERS:
        raise _violation(
            "", f"anyOf branch count {counts[1]} exceeds limit {MAX_ANY_OF_PARAMETERS}"
        )


def _check_ref(ref_val: Any, path: str, defs: dict[str, Any]) -> None:
    """`$ref` is a string naming one of the schema's own definitions."""
    if not isinstance(ref_val, str):
        raise _violation(path, "$ref must be a string")
    if not ref_val.startswith("#/"):
        raise _violation(path, f"external $ref '{ref_val}' is not allowed")
    if ref_val not in defs:
        raise _violation(path, f"unresolved internal $ref '{ref_val}'")


def _check_format(fmt_val: Any, path: str) -> None:
    """`format` is one of the string formats every provider supports."""
    if not isinstance(fmt_val, str):
        raise _violation(path, "format must be a string")
    if fmt_val not in _ALLOWED_FORMATS:
        raise _violation(path, f"unsupported string format '{fmt_val}'")


def _check_min_items(min_items: Any, path: str) -> None:
    """`minItems` is 0 or 1."""
    if not isinstance(min_items, int) or isinstance(min_items, bool) or min_items not in (0, 1):
        raise _violation(path, "minItems must be 0 or 1 in cross-provider dialect")


def _check_type(node: Mapping[str, Any], path: str) -> None:
    """`type` is one JSON Schema type; an object closes its properties."""
    ty = node["type"]
    if not isinstance(ty, str):
        raise _violation(path, "type must be a string")
    if ty not in _VALID_SCHEMA_TYPES:
        raise _violation(path, f"unsupported JSON Schema type '{ty}'")
    if ty == "object" and node.get("additionalProperties") is not False:
        raise _violation(path, "object schema must specify additionalProperties: false")


def _walk_dialect(
    node: Any,
    path: str,
    defs: dict[str, Any],
    counts: list[int],
) -> None:
    if not isinstance(node, Mapping):
        raise _violation(path, "schema node must be an object")

    # The node's own keywords.
    for kw in _DISALLOWED_DIALECT_KEYWORDS:
        if kw in node:
            raise _violation(path, f"keyword '{kw}' is not allowed in cross-provider dialect")
    if "$ref" in node:
        _check_ref(node["$ref"], path, defs)
    if "format" in node:
        _check_format(node["format"], path)
    if "minItems" in node:
        _check_min_items(node["minItems"], path)
    if "type" in node:
        _check_type(node, path)

    # `properties` holds schema nodes whatever the node's `type` (or its absence).
    props = node.get("properties")
    if isinstance(props, Mapping):
        _walk_properties(node, props, path, defs, counts)

    if "items" in node:
        _walk_dialect(node["items"], _child_pointer(path, "items"), defs, counts)

    any_of = node.get("anyOf")
    if isinstance(any_of, list):
        counts[1] += len(any_of)
        for idx, branch in enumerate(any_of):
            b_path = _child_pointer(_child_pointer(path, "anyOf"), str(idx))
            _walk_dialect(branch, b_path, defs, counts)


def _walk_properties(
    node: Mapping[str, Any],
    props: Mapping[str, Any],
    path: str,
    defs: dict[str, Any],
    counts: list[int],
) -> None:
    """Walks the property schemas in code-point order of their names (spec §5.2; Python orders
    str by code point), counting each one the node does not require as optional."""
    req_raw = node.get("required")
    required: set[str] = (
        {item for item in req_raw if isinstance(item, str)} if isinstance(req_raw, list) else set()
    )
    for prop_name in sorted(props):
        if prop_name not in required:
            counts[0] += 1
        prop_path = _child_pointer(_child_pointer(path, "properties"), str(prop_name))
        _walk_dialect(props[prop_name], prop_path, defs, counts)


def is_strict_conformant(schema: Any) -> bool:
    """OpenAI strict function tool schema predicate (spec/v0.3.md §5.3)."""
    if not isinstance(schema, Mapping):
        return False
    if schema.get("type") != "object" or "anyOf" in schema:
        return False
    return _check_openai_strict_node(schema)


def _check_openai_strict_node(node: Any) -> bool:
    if not isinstance(node, Mapping):
        return False

    ty = node.get("type")
    ty_str = ty if isinstance(ty, str) else ""
    allowed = _OPENAI_TYPE_KEYS.get(ty_str, frozenset())
    if any(key not in _OPENAI_ANY_KEYS and key not in allowed for key in node):
        return False

    fmt = node.get("format")
    if "format" in node and not (isinstance(fmt, str) and fmt in _OPENAI_STRICT_FORMATS):
        return False

    if ty_str == "object" and not _openai_strict_object(node):
        return False
    if "items" in node and not _check_openai_strict_node(node["items"]):
        return False
    any_of = node.get("anyOf", [])
    if not isinstance(any_of, list) or not all(map(_check_openai_strict_node, any_of)):
        return False
    defs = node.get(_DEFS, {})
    return isinstance(defs, Mapping) and all(map(_check_openai_strict_node, defs.values()))


def _openai_strict_object(node: Mapping[str, Any]) -> bool:
    """An object in OpenAI's strict subset: closed, and every property required and strict."""
    if node.get("additionalProperties") is not False:
        return False
    props = node.get("properties")
    if not isinstance(props, Mapping) or len(props) == 0:
        return True
    req_arr = node.get("required")
    if not isinstance(req_arr, list):
        return False
    req = {item for item in req_arr if isinstance(item, str)}
    return all(k in req and _check_openai_strict_node(v) for k, v in props.items())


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
