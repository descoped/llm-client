from __future__ import annotations

from descoped_llm_client.adapters import create_provider
from descoped_llm_client.credential import ApiKeyCredential, GcpAdcCredential
from descoped_llm_client.error import LlmProviderError, ProfileError
from descoped_llm_client.profile import ProviderProfile, ProviderProfileParams
from descoped_llm_client.provider import ClientOptions, LlmProvider
from descoped_llm_client.types import ProviderKind


def _build_profile(params: ProviderProfileParams) -> ProviderProfile:
    try:
        return ProviderProfile.create(params)
    except ProfileError as exc:
        raise LlmProviderError.configuration(str(exc)) from exc


def openai(
    api_key: str,
    *,
    base_url: str | None = None,
    options: ClientOptions | None = None,
) -> LlmProvider:
    """Direct factory for OpenAI (Responses API)."""
    profile = _build_profile(
        ProviderProfileParams(
            id="openai",
            kind=ProviderKind.OPENAI,
            credential_ref="openai",
            base_url=base_url,
        )
    )
    cred = ApiKeyCredential(api_key)
    try:
        return create_provider(profile, cred, options)
    finally:
        cred.close()


def gemini(
    api_key: str,
    *,
    base_url: str | None = None,
    options: ClientOptions | None = None,
) -> LlmProvider:
    """Direct factory for Google Gemini (Developer API)."""
    profile = _build_profile(
        ProviderProfileParams(
            id="gemini",
            kind=ProviderKind.GEMINI,
            credential_ref="gemini",
            base_url=base_url,
        )
    )
    cred = ApiKeyCredential(api_key)
    try:
        return create_provider(profile, cred, options)
    finally:
        cred.close()


def gemini_vertex(
    project: str,
    location: str,
    access_token: str,
    *,
    base_url: str | None = None,
    options: ClientOptions | None = None,
) -> LlmProvider:
    """Direct factory for Google Gemini on Vertex AI (requires non-empty access_token)."""
    if not isinstance(access_token, str) or not access_token.strip():
        raise LlmProviderError.configuration("gemini_vertex requires a non-empty access_token")
    profile = _build_profile(
        ProviderProfileParams(
            id="gemini-vertex",
            kind=ProviderKind.GEMINI,
            credential_ref="gemini-vertex",
            base_url=base_url,
        )
    )
    cred = GcpAdcCredential(project=project, location=location, access_token=access_token)
    try:
        return create_provider(profile, cred, options)
    finally:
        cred.close()


def anthropic(
    api_key: str,
    *,
    base_url: str | None = None,
    options: ClientOptions | None = None,
) -> LlmProvider:
    """Direct factory for Anthropic (Messages API)."""
    profile = _build_profile(
        ProviderProfileParams(
            id="anthropic",
            kind=ProviderKind.ANTHROPIC,
            credential_ref="anthropic",
            base_url=base_url,
        )
    )
    cred = ApiKeyCredential(api_key)
    try:
        return create_provider(profile, cred, options)
    finally:
        cred.close()


def openrouter(
    api_key: str,
    *,
    base_url: str | None = None,
    options: ClientOptions | None = None,
) -> LlmProvider:
    """Direct factory for OpenRouter (Chat Completions dialect)."""
    profile = _build_profile(
        ProviderProfileParams(
            id="openrouter",
            kind=ProviderKind.OPENROUTER,
            credential_ref="openrouter",
            base_url=base_url,
        )
    )
    cred = ApiKeyCredential(api_key)
    try:
        return create_provider(profile, cred, options)
    finally:
        cred.close()


def openai_compatible(
    base_url: str,
    *,
    api_key: str | None = None,
    options: ClientOptions | None = None,
) -> LlmProvider:
    """Direct factory for OpenAI-compatible endpoints (keyless allowed on loopback only)."""
    profile = _build_profile(
        ProviderProfileParams(
            id="openai-compatible",
            kind=ProviderKind.OPENAI_COMPATIBLE,
            credential_ref="openai-compatible" if api_key is not None else None,
            base_url=base_url,
        )
    )
    if api_key is None:
        return create_provider(profile, None, options)
    cred = ApiKeyCredential(api_key)
    try:
        return create_provider(profile, cred, options)
    finally:
        cred.close()


def azure_openai(
    endpoint: str,
    deployment: str,
    api_version: str,
    api_key: str,
    *,
    options: ClientOptions | None = None,
) -> LlmProvider:
    """Direct factory for Azure OpenAI (Chat Completions + /openai/models)."""
    profile = _build_profile(
        ProviderProfileParams(
            id="azure-openai",
            kind=ProviderKind.OPENAI_COMPATIBLE,
            credential_ref="azure-openai",
            base_url=endpoint,
            api_version=api_version,
            deployment=deployment,
        )
    )
    cred = ApiKeyCredential(api_key)
    try:
        return create_provider(profile, cred, options)
    finally:
        cred.close()


__all__ = [
    "anthropic",
    "azure_openai",
    "gemini",
    "gemini_vertex",
    "openai",
    "openai_compatible",
    "openrouter",
]
