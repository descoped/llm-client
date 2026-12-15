from __future__ import annotations

from dataclasses import replace
from typing import assert_never

from descoped_llm_client.adapters.anthropic import (
    ANTHROPIC_DEFAULT_BASE_URL,
    ANTHROPIC_OAUTH_BETA,
    ANTHROPIC_VERSION,
    AnthropicProvider,
)
from descoped_llm_client.adapters.gemini import GEMINI_DEFAULT_BASE_URL, GeminiProvider
from descoped_llm_client.adapters.openai_chat import (
    OPENROUTER_DEFAULT_BASE_URL,
    OpenAiChatProvider,
)
from descoped_llm_client.adapters.openai_responses import (
    OPENAI_DEFAULT_BASE_URL,
    OpenAiResponsesProvider,
)
from descoped_llm_client.credential import ProviderCredential
from descoped_llm_client.observed import ObservedProvider
from descoped_llm_client.profile import ProviderProfile
from descoped_llm_client.provider import ClientOptions, LlmProvider
from descoped_llm_client.types import ProviderKind


def create_provider(
    profile: ProviderProfile,
    credential: ProviderCredential | None = None,
    options: ClientOptions | None = None,
) -> LlmProvider:
    """Construct the concrete LlmProvider for any validated ProviderProfile and credential.

    With ``options.observer`` set, the provider reports every call to it (spec §6.5).
    """
    if options is None or options.observer is None:
        return _build_provider(profile, credential, options)
    provider = _build_provider(profile, credential, replace(options, observer=None))
    return ObservedProvider(provider, options.observer)


def _build_provider(
    profile: ProviderProfile,
    credential: ProviderCredential | None,
    options: ClientOptions | None,
) -> LlmProvider:
    kind = profile.kind
    match kind:
        case ProviderKind.OPENAI:
            return OpenAiResponsesProvider(profile=profile, credential=credential, options=options)
        case ProviderKind.OPENAI_COMPATIBLE:
            return OpenAiChatProvider.new_compatible(
                profile=profile, credential=credential, options=options
            )
        case ProviderKind.OPENROUTER:
            return OpenAiChatProvider.new_openrouter(
                profile=profile, credential=credential, options=options
            )
        case ProviderKind.GEMINI:
            return GeminiProvider(profile=profile, credential=credential, options=options)
        case ProviderKind.ANTHROPIC:
            return AnthropicProvider(profile=profile, credential=credential, options=options)
        case _:
            assert_never(kind)


__all__ = [
    "ANTHROPIC_DEFAULT_BASE_URL",
    "ANTHROPIC_OAUTH_BETA",
    "ANTHROPIC_VERSION",
    "GEMINI_DEFAULT_BASE_URL",
    "OPENAI_DEFAULT_BASE_URL",
    "OPENROUTER_DEFAULT_BASE_URL",
    "AnthropicProvider",
    "GeminiProvider",
    "OpenAiChatProvider",
    "OpenAiResponsesProvider",
    "create_provider",
]
