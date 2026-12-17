from __future__ import annotations

from collections.abc import Mapping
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

_OPENAI_ANY_KEYS: frozenset[str] = frozenset(
    {"type", "description", "enum", "const", "anyOf", "$ref", "$defs"}
)
_OPENAI_OBJECT_KEYS: frozenset[str] = frozenset({"properties", "required", "additionalProperties"})
_OPENAI_ARRAY_KEYS: frozenset[str] = frozenset({"items", "minItems", "maxItems"})
_OPENAI_STRING_KEYS: frozenset[str] = frozenset({"pattern", "format"})
_OPENAI_NUMBER_KEYS: frozenset[str] = frozenset(
    {"multipleOf", "maximum", "exclusiveMaximum", "minimum", "exclusiveMinimum"}
)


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


def _escape_json_pointer(segment: str) -> str:
    return segment.replace("~", "~0").replace("/", "~1")


def _child_pointer(base: str, segment: str) -> str:
    return f"{base}/{_escape_json_pointer(segment)}"


def _collect_refs(node: Any, out: list[str]) -> None:
    if isinstance(node, Mapping):
        ref = node.get("$ref")
        if isinstance(ref, str):
            out.append(ref)
        for k, v in node.items():
            if k not in ("$defs", "definitions"):
                _collect_refs(v, out)
    elif isinstance(node, list):
        for item in node:
            _collect_refs(item, out)


def _check_ref_cycles(defs: dict[str, Any]) -> None:
    # Iterative 3-color DFS: 0 = unvisited, 1 = visiting, 2 = visited
    color: dict[str, int] = {}
    for start in sorted(defs.keys()):
        if color.get(start, 0) != 0:
            continue
        stack: list[tuple[str, bool]] = [(start, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                color[node] = 2
                continue
            state = color.get(node, 0)
            if state == 1:
                raise DialectViolationError(
                    DialectViolation(
                        path=node.lstrip("#"),
                        reason=f"recursive $ref cycle detected involving '{node}'",
                    )
                )
            if state == 2:
                continue
            color[node] = 1
            stack.append((node, True))
            val = defs.get(node)
            if val is not None:
                refs: list[str] = []
                _collect_refs(val, refs)
                for target in refs:
                    if color.get(target, 0) == 1:
                        raise DialectViolationError(
                            DialectViolation(
                                path=node.lstrip("#"),
                                reason=f"recursive $ref cycle detected at '{target}'",
                            )
                        )
                    if target in defs and color.get(target, 0) == 0:
                        stack.append((target, False))


def validate_dialect(schema: Any) -> None:
    """Cross-provider JSON Schema strict-output gate (spec/v0.1.md §5.2)."""
    if not isinstance(schema, Mapping):
        raise DialectViolationError(
            DialectViolation(path="", reason="schema must be a JSON object")
        )

    defs: dict[str, Any] = {}
    for container in ("$defs", "definitions"):
        sub = schema.get(container)
        if isinstance(sub, Mapping):
            for k, v in sub.items():
                if isinstance(k, str):
                    defs[f"#/{container}/{_escape_json_pointer(k)}"] = v

    _check_ref_cycles(defs)

    counts = [0, 0]  # [optional_count, any_of_count]
    _walk_dialect(schema, "", defs, counts)

    if counts[0] > MAX_OPTIONAL_PARAMETERS:
        raise DialectViolationError(
            DialectViolation(
                path="",
                reason=(
                    f"optional parameter count {counts[0]} exceeds limit {MAX_OPTIONAL_PARAMETERS}"
                ),
            )
        )
    if counts[1] > MAX_ANY_OF_PARAMETERS:
        raise DialectViolationError(
            DialectViolation(
                path="",
                reason=f"anyOf branch count {counts[1]} exceeds limit {MAX_ANY_OF_PARAMETERS}",
            )
        )


def _walk_dialect(
    node: Any,
    path: str,
    defs: dict[str, Any],
    counts: list[int],
) -> None:
    if not isinstance(node, Mapping):
        raise DialectViolationError(
            DialectViolation(path=path, reason="schema node must be an object")
        )

    for kw in _DISALLOWED_DIALECT_KEYWORDS:
        if kw in node:
            raise DialectViolationError(
                DialectViolation(
                    path=path,
                    reason=f"keyword '{kw}' is not allowed in cross-provider dialect",
                )
            )

    if "$ref" in node:
        ref_val = node["$ref"]
        if not isinstance(ref_val, str):
            raise DialectViolationError(DialectViolation(path=path, reason="$ref must be a string"))
        if not ref_val.startswith("#/"):
            raise DialectViolationError(
                DialectViolation(path=path, reason=f"external $ref '{ref_val}' is not allowed")
            )
        if ref_val not in defs:
            raise DialectViolationError(
                DialectViolation(path=path, reason=f"unresolved internal $ref '{ref_val}'")
            )

    if "format" in node:
        fmt_val = node["format"]
        if not isinstance(fmt_val, str):
            raise DialectViolationError(
                DialectViolation(path=path, reason="format must be a string")
            )
        if fmt_val not in _ALLOWED_FORMATS:
            raise DialectViolationError(
                DialectViolation(path=path, reason=f"unsupported string format '{fmt_val}'")
            )

    if "minItems" in node:
        min_items = node["minItems"]
        if not isinstance(min_items, int) or isinstance(min_items, bool) or min_items not in (0, 1):
            raise DialectViolationError(
                DialectViolation(
                    path=path, reason="minItems must be 0 or 1 in cross-provider dialect"
                )
            )

    if "type" in node:
        ty = node["type"]
        if not isinstance(ty, str):
            raise DialectViolationError(DialectViolation(path=path, reason="type must be a string"))
        if ty not in _VALID_SCHEMA_TYPES:
            raise DialectViolationError(
                DialectViolation(path=path, reason=f"unsupported JSON Schema type '{ty}'")
            )
        if ty == "object" and node.get("additionalProperties") is not False:
            raise DialectViolationError(
                DialectViolation(
                    path=path,
                    reason="object schema must specify additionalProperties: false",
                )
            )

    # `properties` holds schema nodes whatever the node's `type` (or its absence).
    props = node.get("properties")
    if isinstance(props, Mapping):
        req_raw = node.get("required")
        required: set[str] = (
            {item for item in req_raw if isinstance(item, str)}
            if isinstance(req_raw, list)
            else set()
        )
        # Names in code-point order (spec §5.2); Python orders str by code point.
        for prop_name in sorted(props):
            if prop_name not in required:
                counts[0] += 1
            prop_path = _child_pointer(_child_pointer(path, "properties"), str(prop_name))
            _walk_dialect(props[prop_name], prop_path, defs, counts)

    if "items" in node:
        _walk_dialect(node["items"], _child_pointer(path, "items"), defs, counts)

    any_of = node.get("anyOf")
    if isinstance(any_of, list):
        counts[1] += len(any_of)
        for idx, branch in enumerate(any_of):
            b_path = _child_pointer(_child_pointer(path, "anyOf"), str(idx))
            _walk_dialect(branch, b_path, defs, counts)

    if path == "":
        for container in ("$defs", "definitions"):
            sub = node.get(container)
            if isinstance(sub, Mapping):
                for name in sorted(sub):
                    d_path = _child_pointer(_child_pointer(path, container), str(name))
                    _walk_dialect(sub[name], d_path, defs, counts)


def is_strict_conformant(schema: Any) -> bool:
    """OpenAI strict function tool schema predicate (spec/v0.1.md §5.3)."""
    if not isinstance(schema, Mapping):
        return False
    if schema.get("type") != "object" or "anyOf" in schema:
        return False
    return _check_openai_strict_node(schema)


def _check_openai_strict_node(node: Any) -> bool:
    if not isinstance(node, Mapping):
        return False

    ty = node.get("type")
    ty_str = ty if isinstance(ty, str) else None

    for key in node:
        if key in _OPENAI_ANY_KEYS:
            continue
        if ty_str == "object" and key in _OPENAI_OBJECT_KEYS:
            continue
        if ty_str == "array" and key in _OPENAI_ARRAY_KEYS:
            continue
        if ty_str == "string" and key in _OPENAI_STRING_KEYS:
            continue
        if ty_str in ("number", "integer") and key in _OPENAI_NUMBER_KEYS:
            continue
        return False

    if "format" in node:
        fmt = node["format"]
        if not isinstance(fmt, str) or fmt not in _OPENAI_STRICT_FORMATS:
            return False

    if ty_str == "object":
        if node.get("additionalProperties") is not False:
            return False
        props = node.get("properties")
        if isinstance(props, Mapping) and len(props) > 0:
            req_arr = node.get("required")
            if not isinstance(req_arr, list):
                return False
            req = {item for item in req_arr if isinstance(item, str)}
            for k, v in props.items():
                if k not in req or not _check_openai_strict_node(v):
                    return False

    if "items" in node:
        items = node["items"]
        if not isinstance(items, Mapping) or not _check_openai_strict_node(items):
            return False

    if "anyOf" in node:
        any_of = node["anyOf"]
        if not isinstance(any_of, list):
            return False
        if not all(_check_openai_strict_node(branch) for branch in any_of):
            return False

    if "$defs" in node:
        defs = node["$defs"]
        if not isinstance(defs, Mapping):
            return False
        if not all(_check_openai_strict_node(val) for val in defs.values()):
            return False

    return True


def coerce_via_tool_use(
    name: str,
    description: str,
    schema: dict[str, Any],
) -> tuple[ToolDefinition, ToolChoiceTool]:
    """Explicit opt-in tool-coercion helper (spec/v0.1.md §5.4). Bypasses validate_dialect."""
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
