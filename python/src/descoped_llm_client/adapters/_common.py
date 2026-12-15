from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, assert_never
from urllib.parse import quote

from descoped_llm_client.error import LlmProviderError
from descoped_llm_client.types import (
    Message,
    RedactedThinkingBlock,
    Role,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)


def extract_single_system_text(messages: Sequence[Message]) -> str | None:
    """Extract at most one text-only Role.SYSTEM message (spec/v0.1.md §7)."""
    found: str | None = None
    for msg in messages:
        if msg.role is not Role.SYSTEM:
            continue
        if found is not None:
            raise LlmProviderError.internal("at most one system message is allowed")
        parts: list[str] = []
        for block in msg.content:
            match block:
                case TextBlock(text=text):
                    parts.append(text)
                case ToolUseBlock() | ToolResultBlock() | ThinkingBlock() | RedactedThinkingBlock():
                    raise LlmProviderError.internal(
                        "system message may contain only text content blocks"
                    )
                case _:
                    assert_never(block)
        found = "".join(parts)
    return found


def encode_path_segment(segment: str) -> str:
    """Percent-encode a single URL path segment per RFC 3986, escaping dot-segments."""
    if segment == ".":
        return "%2E"
    if segment == "..":
        return "%2E%2E"
    return quote(segment, safe="-._~")


def as_nonneg_int(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    return 0


def parse_openai_error(status: int, body: bytes, model: str) -> LlmProviderError | str:
    """Classify OpenAI-family `{ error: { code, type, message } }` error bodies."""
    raw = body.decode("utf-8", errors="replace")
    try:
        val = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if not isinstance(val, dict):
        return raw

    err_obj = val.get("error")
    err_dict = err_obj if isinstance(err_obj, dict) else {}
    raw_code = err_dict.get("code")
    code = raw_code if isinstance(raw_code, str) else None
    raw_ty = err_dict.get("type")
    ty = raw_ty if isinstance(raw_ty, str) else None
    raw_msg = err_dict.get("message")
    message = raw_msg if isinstance(raw_msg, str) else raw

    if status == 400:
        lower = message.lower()
        is_overflow = (
            code == "context_length_exceeded"
            or ty == "exceed_context_size_error"
            or (
                code is None
                and ty is None
                and (
                    "exceeds the available context size" in lower
                    or "maximum context length" in lower
                    or "context window" in lower
                    or "n_ctx" in lower
                )
            )
        )
        if is_overflow:
            return LlmProviderError.context_exceeded(model=model)

    if code:
        return f"{code}: {message}"
    return message
