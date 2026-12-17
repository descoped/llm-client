"""Error text must never echo caller-supplied URLs, identifiers, or response bytes."""

from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest

from descoped_llm_client import (
    ApiKeyCredential,
    GcpAdcCredential,
    LlmProviderError,
    OauthBearerCredential,
    ProfileError,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    credential_from_dict,
    openai_compatible,
)
from descoped_llm_client.adapters._common import parse_openai_models_list
from descoped_llm_client.egress import _transport_error_text
from descoped_llm_client.error import ParseErrorDetail

CANARY = "pw-canary-4711"


@pytest.mark.parametrize(
    "raw",
    [
        f"https://user:{CANARY}@host:99999",
        f"https://user:{CANARY}@",
        f"https://user:{CANARY}@exa mple.com",
    ],
)
def test_malformed_base_url_error_does_not_echo_the_url(raw: str) -> None:
    with pytest.raises(ProfileError) as info:
        ProviderProfile.create(
            ProviderProfileParams(
                id="p",
                kind=ProviderKind.OPENAI_COMPATIBLE,
                base_url=raw,
            )
        )
    assert CANARY not in f"{info.value} {info.value!r}"


def test_invalid_identifiers_are_not_echoed() -> None:
    bad = f"sk-{CANARY} "
    with pytest.raises(ProfileError) as info:
        ProviderProfile.create(ProviderProfileParams(id=bad, kind=ProviderKind.OPENAI))
    assert CANARY not in f"{info.value} {info.value!r}"


@pytest.mark.parametrize("key", [f"sk-{CANARY} ", f" sk-{CANARY}"])
def test_header_secret_with_edge_space_is_refused_without_echo(key: str) -> None:
    with pytest.raises(LlmProviderError) as info:
        ApiKeyCredential(key)
    assert CANARY not in f"{info.value} {info.value!r}"


# On POSIX, os.environ decodes a byte that is not UTF-8 as a lone surrogate (PEP 383), so a key
# read from the environment can carry one. It is refused as configuration, and no exception holds
# the key.
@pytest.mark.parametrize(
    "build",
    [
        ApiKeyCredential,
        OauthBearerCredential,
        lambda secret: GcpAdcCredential("demo-proj", "us-central1", access_token=secret),
        lambda secret: credential_from_dict({"kind": "api_key", "key": secret}),
    ],
)
def test_header_secret_with_lone_surrogate_is_refused_without_echo(
    build: Callable[[str], object],
) -> None:
    secret = f"sk-{CANARY}\udcff-tail"
    with pytest.raises(LlmProviderError) as info:
        build(secret)
    err = info.value
    assert err.kind == "configuration"
    assert CANARY not in f"{err} {err!r}"
    assert err.__context__ is None
    assert err.__cause__ is None


@pytest.mark.parametrize("body", [b"\xff\xfe\x00not-utf8", b"[" * 100_000])
async def test_undecodable_success_body_maps_to_parse(body: bytes) -> None:
    provider = openai_compatible("http://127.0.0.1:9")
    try:
        with pytest.raises(LlmProviderError) as info:
            parse_openai_models_list(provider, body, include_openrouter_fields=False)
        assert isinstance(info.value.detail, ParseErrorDetail)
    finally:
        await provider.aclose()


def test_local_protocol_error_text_does_not_echo_the_request() -> None:
    exc = httpx.LocalProtocolError(f"Illegal header value b'Bearer sk-{CANARY} '")
    assert CANARY not in _transport_error_text(exc)
    assert _transport_error_text(httpx.ConnectError("All connection attempts failed")) == (
        "All connection attempts failed"
    )


@pytest.mark.asyncio
async def test_transport_failure_does_not_echo_the_request_url() -> None:
    from descoped_llm_client import LlmRequest, Message

    provider = openai_compatible("http://127.0.0.1:1")
    try:
        with pytest.raises(LlmProviderError) as raised:
            await provider.dispatch(
                LlmRequest(model="m", messages=(Message.user("hi"),), max_tokens=16)
            )
    finally:
        await provider.aclose()
    assert "/v1/chat/completions" not in f"{raised.value} {raised.value!r}"
