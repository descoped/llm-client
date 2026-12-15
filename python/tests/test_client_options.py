"""ClientOptions validation (spec §6.1): unusable options fail closed before any provider exists."""

from __future__ import annotations

import math
from typing import Any

import pytest

from descoped_llm_client import ClientOptions, LlmProviderError
from descoped_llm_client.error import ConfigurationErrorDetail


@pytest.mark.parametrize(
    "kwargs",
    [
        {"connect_timeout": 0},
        {"unary_deadline": 0.0},
        {"awaiting_response": -1},
        {"stream_idle": math.inf},
        {"stream_idle": math.nan},
        {"connect_timeout": True},
        {"retry_backoff_base": -0.1},
        {"retry_backoff_ceiling": -0.1},
        {"max_retry_after": math.inf},
        {"max_rate_limit_retries": -1},
        {"max_rate_limit_retries": 1.5},
        {"openrouter_referer": ""},
        {"openrouter_referer": "   "},
        {"openrouter_title": "a\nb"},
        {"openrouter_title": "café"},
    ],
)
def test_unusable_options_are_refused(kwargs: dict[str, Any]) -> None:
    with pytest.raises(LlmProviderError) as info:
        ClientOptions(**kwargs)
    assert isinstance(info.value.detail, ConfigurationErrorDetail)


def test_defaults_and_zero_backoff_are_accepted() -> None:
    ClientOptions()
    ClientOptions(
        retry_backoff_base=0,
        max_rate_limit_retries=0,
        openrouter_referer="https://example.test/app",
        openrouter_title="My App",
    )


class _NoopObserver:
    def on_attempt_end(self, event: object) -> None:
        pass

    def on_call_end(self, event: object) -> None:
        pass


def test_concrete_adapter_refuses_an_observer_instead_of_dropping_it() -> None:
    from descoped_llm_client import ApiKeyCredential, ProviderKind, ProviderProfile
    from descoped_llm_client.adapters import OpenAiResponsesProvider
    from descoped_llm_client.profile import ProviderProfileParams

    profile = ProviderProfile.create(ProviderProfileParams(id="p", kind=ProviderKind.OPENAI))
    with pytest.raises(LlmProviderError) as info:
        OpenAiResponsesProvider(
            profile=profile,
            credential=ApiKeyCredential("sk-test"),
            options=ClientOptions(observer=_NoopObserver()),
        )
    assert isinstance(info.value.detail, ConfigurationErrorDetail)
