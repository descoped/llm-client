from __future__ import annotations

import pytest

from descoped_llm_client import (
    ApiKeyCredential,
    LlmProviderError,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    create_provider,
)


def _profile(kind: ProviderKind, base_url: str | None = None) -> ProviderProfile:
    return ProviderProfile.create(ProviderProfileParams(id="p", kind=kind, base_url=base_url))


@pytest.mark.parametrize(
    "kind",
    [ProviderKind.OPENAI, ProviderKind.GEMINI, ProviderKind.ANTHROPIC, ProviderKind.OPENROUTER],
)
def test_hosted_kind_without_credential_is_refused(kind: ProviderKind) -> None:
    with pytest.raises(LlmProviderError) as err:
        create_provider(_profile(kind))
    assert err.value.kind == "configuration"


def test_remote_openai_compatible_without_credential_is_refused() -> None:
    profile = _profile(ProviderKind.OPENAI_COMPATIBLE, "https://gw.example.com")
    assert not profile.allows_authless
    with pytest.raises(LlmProviderError) as err:
        create_provider(profile)
    assert err.value.kind == "configuration"


async def test_loopback_openai_compatible_without_credential_builds() -> None:
    profile = _profile(ProviderKind.OPENAI_COMPATIBLE, "http://127.0.0.1:11434")
    assert profile.allows_authless
    async with create_provider(profile):
        pass


async def test_one_credential_builds_two_providers() -> None:
    credential = ApiKeyCredential("sk-test")
    first = _profile(ProviderKind.OPENROUTER)
    second = ProviderProfile.create(
        ProviderProfileParams(id="q", kind=ProviderKind.OPENROUTER, serves=("a/b",))
    )
    async with create_provider(first, credential), create_provider(second, credential):
        pass
