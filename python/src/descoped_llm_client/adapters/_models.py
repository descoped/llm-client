"""The model list of OpenAI's dialect (`spec/v0.3.md` §7.1)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from descoped_llm_client.adapters._common import as_token_count_or_none
from descoped_llm_client.adapters._errors import openai_dialect_error, refuse_upstream_error
from descoped_llm_client.error import LlmProviderError
from descoped_llm_client.types import (
    ModelInfo,
    ProviderKind,
    ReasoningEffort,
    _loads_strict_json,
)


def parse_openai_models_list(
    kind: ProviderKind,
    raw_body: bytes,
) -> list[ModelInfo]:
    """Parse an OpenAI-family `{ data: [{ id, ... }] }` model listing body (spec/v0.3.md §7.1)."""
    try:
        val = _loads_strict_json(raw_body)
    except (ValueError, RecursionError) as exc:
        raise LlmProviderError.parse(f"invalid models list JSON: {exc}") from exc
    if not isinstance(val, dict):
        raise LlmProviderError.parse("models list response missing 'data' array")
    refuse_upstream_error(kind, val.get("error"), lambda resp: openai_dialect_error(resp, ""))
    data = val.get("data")
    if not isinstance(data, list):
        raise LlmProviderError.parse("models list response missing 'data' array")

    models: list[ModelInfo] = []
    for item in data:
        if not isinstance(item, dict):
            raise LlmProviderError.parse("models list entry must be an object")
        raw_id = item.get("id")
        if not isinstance(raw_id, str) or not raw_id:
            raise LlmProviderError.parse("models list entry missing non-empty 'id'")

        models.append(
            _openrouter_model(raw_id, item)
            if kind is ProviderKind.OPENROUTER
            else ModelInfo(id=raw_id)
        )
    return models


def _openrouter_model(model_id: str, item: Mapping[str, Any]) -> ModelInfo:
    """The facts OpenRouter publishes about a model (spec/v0.3.md §7.1)."""

    def part(key: str) -> dict[str, Any]:
        value = item.get(key)
        return value if isinstance(value, dict) else {}

    name = item.get("name")
    levels = part("reasoning").get("supported_efforts")
    parameters = item.get("supported_parameters")
    return ModelInfo(
        id=model_id,
        display_name=name if isinstance(name, str) and name else None,
        context_window=as_token_count_or_none(item.get("context_length")),
        max_output=as_token_count_or_none(part("top_provider").get("max_completion_tokens")),
        input_modalities=_openrouter_modalities(part("architecture").get("input_modalities")),
        output_modalities=_openrouter_modalities(part("architecture").get("output_modalities")),
        reasoning_efforts=tuple(
            ReasoningEffort(level)
            for level in levels
            if isinstance(level, str) and level in _REASONING_EFFORTS
        )
        if isinstance(levels, list)
        else None,
        tool_use="tools" in parameters if isinstance(parameters, list) else None,
        structured_outputs="structured_outputs" in parameters
        if isinstance(parameters, list)
        else None,
    )


_REASONING_EFFORTS = frozenset(effort.value for effort in ReasoningEffort)


def _openrouter_modalities(names: Any) -> tuple[str, ...] | None:
    """OpenRouter's kinds of data under their standard names, in its order."""
    if not isinstance(names, list):
        return None
    return tuple("document" if n == "file" else n for n in names if isinstance(n, str))
