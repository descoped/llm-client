"""ClientOptions validation (spec §6.1): unusable options fail closed before any provider exists."""

from __future__ import annotations

import math
import socket
from typing import Any

import pytest

from descoped_llm_client import (
    AimdParams,
    ApiKeyCredential,
    ClientOptions,
    GcpAdcCredential,
    LlmProviderError,
    LlmRequest,
    Message,
    ProfileError,
    ProviderCredential,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    RateLimitRetry,
    ResilientRetry,
    UpstreamTimeoutErrorDetail,
    UpstreamTimeoutPhase,
    create_provider,
    openai_compatible,
)
from descoped_llm_client.adapters._call_body import form_call_body
from descoped_llm_client.error import ConfigurationErrorDetail, InsecureBaseUrlErrorDetail


@pytest.mark.parametrize(
    "kwargs",
    [
        {"connect_timeout": 0},
        {"unary_deadline": 0.0},
        {"awaiting_response": -1},
        {"stream_idle": math.inf},
        {"stream_idle": math.nan},
        {"connect_timeout": True},
        {"retry_policy": object()},
        {"limiter": object()},
        {"openrouter_referer": ""},
        {"openrouter_referer": "   "},
        {"openrouter_title": "a\nb"},
        {"openrouter_title": "café"},
        {"trust_anchors_pem": b"-----BEGIN CERTIFICATE-----"},
        {"client_identity": ("chain.pem", "key.pem")},
        {"trace_context": {"traceparent": "00"}},
    ],
)
def test_unusable_options_are_refused(kwargs: dict[str, Any]) -> None:
    with pytest.raises(LlmProviderError) as info:
        ClientOptions(**kwargs)
    assert isinstance(info.value.detail, ConfigurationErrorDetail)


def test_defaults_and_zero_backoff_are_accepted() -> None:
    ClientOptions()
    ClientOptions(
        retry_policy=RateLimitRetry(backoff_base=0, max_retries=0),
        openrouter_referer="https://example.test/app",
        openrouter_title="My App",
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"backoff_base": -0.1},
        {"backoff_ceiling": -0.1},
        {"max_retry_after": math.inf},
        {"backoff_base": math.nan},
        {"backoff_base": True},
        {"backoff_base": 2.0, "backoff_ceiling": 1.0},
        {"max_retries": -1},
        {"max_retries": 1.5},
        {"max_retries": True},
        {"random": 0.5},
    ],
)
def test_unusable_retry_parameters_are_refused(kwargs: dict[str, Any]) -> None:
    for policy in (RateLimitRetry, ResilientRetry):
        with pytest.raises(LlmProviderError) as info:
            policy(**kwargs)
        assert isinstance(info.value.detail, ConfigurationErrorDetail)
    with pytest.raises(LlmProviderError) as info:
        ResilientRetry(max_elapsed=-1)
    assert isinstance(info.value.detail, ConfigurationErrorDetail)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"key": "provider"},
        {"min_limit": 0, "initial_limit": 1},
        {"initial_limit": 8, "max_limit": 4},
        {"initial_limit": 1.5},
        {"decrease_factor": 1.0},
        {"hinted_decrease_factor": 0.0},
        {"decrease_factor": math.nan},
        {"max_pause": -1},
        {"max_queue_wait": math.inf},
    ],
)
def test_unusable_aimd_parameters_are_refused(kwargs: dict[str, Any]) -> None:
    with pytest.raises(LlmProviderError) as info:
        AimdParams(**kwargs)
    assert isinstance(info.value.detail, ConfigurationErrorDetail)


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
    credential = ApiKeyCredential("sk-test")
    options = ClientOptions(observer=_NoopObserver())
    with pytest.raises(LlmProviderError) as info:
        OpenAiResponsesProvider(profile=profile, credential=credential, options=options)
    assert isinstance(info.value.detail, ConfigurationErrorDetail)


@pytest.mark.parametrize(
    ("module", "kind", "cls"),
    [
        ("openai_responses", "OPENAI", "OpenAiResponsesProvider"),
        ("openai_chat", "OPENAI_COMPATIBLE", "OpenAiChatProvider"),
        ("openai_chat", "OPENROUTER", "OpenAiChatProvider"),
        ("anthropic", "ANTHROPIC", "AnthropicProvider"),
        ("gemini", "GEMINI", "GeminiProvider"),
    ],
)
def test_adapter_refusing_an_observer_leaves_no_unwiped_secret(
    monkeypatch: pytest.MonkeyPatch, module: str, kind: str, cls: str
) -> None:
    """A provider refused for its observer wipes the copy of the secret it made, so none is left
    behind unwiped. Without an observer the same build makes exactly one copy, still open, so the
    recording hook is shown to be live."""
    import importlib

    from descoped_llm_client import (
        ApiKeyCredential,
        ProviderKind,
        ProviderProfile,
    )
    from descoped_llm_client.profile import ProviderProfileParams

    adapter_module = importlib.import_module(f"descoped_llm_client.adapters.{module}")
    real_clone = adapter_module._clone_credential
    clones: list[ProviderCredential] = []

    def recording_clone(credential: ProviderCredential) -> ProviderCredential:
        cloned = real_clone(credential)
        clones.append(cloned)
        return cloned

    monkeypatch.setattr(adapter_module, "_clone_credential", recording_clone)
    params: dict[str, Any] = {"id": "p", "kind": ProviderKind[kind]}
    if kind == "OPENAI_COMPATIBLE":
        params["base_url"] = "https://example.test/v1"
    profile = ProviderProfile.create(ProviderProfileParams(**params))
    provider_cls = getattr(adapter_module, cls)

    credential = ApiKeyCredential("sk-test")
    options = ClientOptions(observer=_NoopObserver())
    with pytest.raises(LlmProviderError) as info:
        provider_cls(profile=profile, credential=credential, options=options)
    assert isinstance(info.value.detail, ConfigurationErrorDetail)
    assert clones, "the recording hook saw no copy"
    assert all(c.is_closed for c in clones)

    clones.clear()
    provider_cls(profile=profile, credential=ApiKeyCredential("sk-test"), options=ClientOptions())
    assert len(clones) == 1
    assert not clones[0].is_closed


@pytest.mark.parametrize(
    ("kind", "credential", "more"),
    [
        (
            "openai",
            ApiKeyCredential("k"),
            "prompt_caching web_search code_execution file_search mcp tool_search computer_use "
            "later_system_message",
        ),
        ("openai_compatible", ApiKeyCredential("k"), "later_system_message"),
        (
            "gemini",
            ApiKeyCredential("k"),
            "prompt_caching web_search web_fetch code_execution file_search mcp computer_use",
        ),
        (
            "gemini",
            GcpAdcCredential("project", "global", "token"),
            "prompt_caching web_search web_fetch code_execution file_search computer_use",
        ),
        (
            "anthropic",
            ApiKeyCredential("k"),
            "prompt_caching web_search web_fetch code_execution mcp tool_search computer_use "
            "later_system_message",
        ),
        ("openrouter", ApiKeyCredential("k"), "web_search web_fetch later_system_message"),
    ],
)
async def test_every_kind_advertises_its_own_capabilities(
    kind: str, credential: ProviderCredential, more: str
) -> None:
    """What the chat of each kind advertises when the caller says nothing (spec §2.5)."""
    base_url = "http://127.0.0.1:1" if kind == "openai_compatible" else None
    params = ProviderProfileParams(id="p", kind=ProviderKind(kind), base_url=base_url)
    async with create_provider(ProviderProfile.create(params), credential) as provider:
        chat = provider.chat()
        assert chat is not None
        every = "streaming tool_use structured_outputs multiple_opening_system_messages"
        assert {c.value for c in chat.capabilities()} == {*every.split(), *more.split()}


def test_an_insecure_base_url_is_named_in_its_error() -> None:
    """The error names the address as the caller wrote it (spec §2.3)."""
    url = "http://Models.example.com/v1/"
    with pytest.raises(ProfileError) as info:
        ProviderProfile.create(
            ProviderProfileParams(id="p", kind=ProviderKind.OPENAI_COMPATIBLE, base_url=url)
        )
    assert info.value.detail == InsecureBaseUrlErrorDetail(url=url)


def test_every_form_has_a_random_boundary() -> None:
    """At least 128 random bits in letters and digits, new for every form (spec §7.3)."""
    one, two = (
        form_call_body([("model", "m")], [], None).content_type.split("boundary=")[1]
        for _ in range(2)
    )
    assert one != two
    assert len(one) >= 32
    assert one.isascii()
    assert one.isalnum()


async def test_connect_timeout_ends_a_stalled_handshake() -> None:
    """A server that takes the connection and never answers the TLS handshake (spec §6.1)."""
    with socket.create_server(("127.0.0.1", 0)) as server:
        base_url = f"https://127.0.0.1:{server.getsockname()[1]}"
        options = ClientOptions(connect_timeout=0.1)
        async with openai_compatible(base_url, api_key="k", options=options) as provider:
            chat = provider.chat()
            assert chat is not None
            request = LlmRequest("m", [Message.user("hi")], 16)
            with pytest.raises(LlmProviderError) as unary:
                await chat.dispatch(request)
            with pytest.raises(LlmProviderError) as stream:
                async for _ in await chat.dispatch_stream(request):
                    pass
    phase = UpstreamTimeoutPhase
    assert unary.value.detail == UpstreamTimeoutErrorDetail(phase.REQUEST_DEADLINE)
    assert stream.value.detail == UpstreamTimeoutErrorDetail(phase.AWAITING_RESPONSE)


def test_a_number_no_double_can_hold_is_refused() -> None:
    """``math.isfinite`` raises ``OverflowError`` for such an ``int``."""
    huge = 10**400
    for build in (
        lambda: openai_compatible("http://127.0.0.1:1", options=ClientOptions(unary_deadline=huge)),
        lambda: RateLimitRetry(max_retry_after=huge),
        lambda: AimdParams(max_queue_wait=huge),
    ):
        with pytest.raises(LlmProviderError) as refused:
            build()
        assert isinstance(refused.value.detail, ConfigurationErrorDetail)
