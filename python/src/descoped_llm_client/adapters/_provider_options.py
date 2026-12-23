"""Adds a request's `provider_options` to the body the adapter built (`spec/v0.3.md` §7, Provider
options): an option adds a field and never replaces one."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from descoped_llm_client.adapters._common import json_in_string
from descoped_llm_client.error import LlmProviderError


def with_options(body: Mapping[str, Any], options: Mapping[str, Any] | None) -> dict[str, Any]:
    """The JSON body with the options in it."""
    return _merge(body, _checked(options), "")


def option_parts(
    options: Mapping[str, Any] | None, taken: Collection[str]
) -> list[tuple[str, str]]:
    """The options as the text parts of a `multipart/form-data` body, in order; ``taken`` are the
    names of the parts the body already has."""
    parts: list[tuple[str, str]] = []
    for name, value in sorted(_checked(options).items()):
        if not name or any(char in name for char in '"\r\n'):
            raise LlmProviderError.configuration(
                f"request.provider_options has the key {name!r}, which cannot name a part of a form"
            )
        if name in taken:
            raise _taken_by_library(name)
        values = value if isinstance(value, (list, tuple)) else (value,)
        parts += [(name, v if isinstance(v, str) else json_in_string(v)) for v in values]
    return parts


def _checked(options: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if options is None:
        return {}
    if not isinstance(options, Mapping) or not all(isinstance(key, str) for key in options):
        raise LlmProviderError.configuration("request.provider_options must be a JSON object")
    if "stream" in options:
        raise LlmProviderError.configuration(
            "request.provider_options must not hold stream: the call decides whether it streams"
        )
    return options


def _merge(body: Mapping[str, Any], options: Mapping[str, Any], path: str) -> dict[str, Any]:
    merged = dict(body)
    for key, option in options.items():
        if key not in merged:
            merged[key] = option
        elif isinstance(merged[key], Mapping) and isinstance(option, Mapping):
            merged[key] = _merge(merged[key], option, f"{path}{key}.")
        else:
            raise _taken_by_library(f"{path}{key}")
    return merged


def _taken_by_library(key: str) -> LlmProviderError:
    return LlmProviderError.configuration(
        f"request.provider_options holds {key}, which the request already sets"
    )
