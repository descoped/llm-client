from __future__ import annotations

import http.server
import json
import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import pytest

import descoped_llm_client
from descoped_llm_client import (
    ANTHROPIC_OAUTH_BETA,
    AnthropicProvider,
    ApiKeyCredential,
    Base64Source,
    CancellationToken,
    CancelledErrorDetail,
    Chat,
    ChunkStream,
    ClientOptions,
    ConfigurationErrorDetail,
    EmbeddingRequest,
    GcpAdcCredential,
    GeminiProvider,
    ImageRequest,
    LlmProviderError,
    LlmRequest,
    Message,
    OauthBearerCredential,
    OpenAiChatProvider,
    OpenAiResponsesProvider,
    Provider,
    ProviderCredential,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    RecordingProvider,
    ReplayProvider,
    Role,
    StreamAggregator,
    TextBlock,
    TranscriptionRequest,
    create_provider,
)
from descoped_llm_client.credential import _clone_credential


def _chat(provider: Provider) -> Chat:
    """The provider's chat, which every adapter gives out."""
    chat = provider.chat()
    assert chat is not None
    return chat


_SECRET_MARKER = "sk-secret-ownership-sentinel-9f8e7d6c"


@dataclass
class _RecordedRequest:
    method: str
    path: str
    headers: dict[str, str]


@dataclass
class _LoopbackState:
    requests: list[_RecordedRequest] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, method: str, path: str, headers: dict[str, str]) -> None:
        with self.lock:
            self.requests.append(_RecordedRequest(method=method, path=path, headers=headers))

    def count(self) -> int:
        with self.lock:
            return len(self.requests)

    def last(self) -> _RecordedRequest:
        with self.lock:
            return self.requests[-1]


def _sse_event(data: Any, event: str | None = None) -> str:
    body = data if isinstance(data, str) else json.dumps(data)
    if event is not None:
        return f"event: {event}\ndata: {body}\n\n"
    return f"data: {body}\n\n"


def _make_handler(state: _LoopbackState) -> type[http.server.BaseHTTPRequestHandler]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            lower_headers = {k.lower(): v for k, v in self.headers.items()}
            state.record("POST", self.path, lower_headers)

            is_stream = bool(payload.get("stream")) or "streamGenerateContent" in self.path

            if self.path.startswith("/v1/responses"):
                if is_stream:
                    sse = _sse_event(
                        {"type": "response.output_text.delta", "delta": "ok-resp"},
                        event="response.output_text.delta",
                    ) + _sse_event(
                        {
                            "type": "response.completed",
                            "response": {
                                "model": "gpt-4.1",
                                "status": "completed",
                                "usage": {"input_tokens": 1, "output_tokens": 1},
                            },
                        },
                        event="response.completed",
                    )
                    self._send_sse(sse)
                else:
                    self._send_json(
                        {
                            "model": "gpt-4.1",
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "content": [{"type": "output_text", "text": "ok-resp"}],
                                }
                            ],
                            "usage": {"input_tokens": 1, "output_tokens": 1},
                        }
                    )
            elif "chat/completions" in self.path:
                if is_stream:
                    sse = (
                        _sse_event(
                            {
                                "model": "gpt-4o",
                                "choices": [
                                    {"delta": {"content": "ok-chat"}, "finish_reason": None}
                                ],
                            }
                        )
                        + _sse_event(
                            {
                                "model": "gpt-4o",
                                "choices": [{"delta": {}, "finish_reason": "stop"}],
                            }
                        )
                        + _sse_event("[DONE]")
                    )
                    self._send_sse(sse)
                else:
                    self._send_json(
                        {
                            "model": "gpt-4o",
                            "choices": [
                                {
                                    "message": {"role": "assistant", "content": "ok-chat"},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                        }
                    )
            elif ":generateContent" in self.path or ":streamGenerateContent" in self.path:
                if is_stream:
                    sse = _sse_event(
                        {
                            "modelVersion": "gemini-2.5-flash",
                            "candidates": [
                                {
                                    "content": {"parts": [{"text": "ok-gem"}]},
                                    "finishReason": "STOP",
                                }
                            ],
                            "usageMetadata": {
                                "promptTokenCount": 1,
                                "candidatesTokenCount": 1,
                            },
                        }
                    )
                    self._send_sse(sse)
                else:
                    self._send_json(
                        {
                            "modelVersion": "gemini-2.5-flash",
                            "candidates": [
                                {
                                    "content": {"parts": [{"text": "ok-gem"}]},
                                    "finishReason": "STOP",
                                }
                            ],
                            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1},
                        }
                    )
            elif self.path.startswith("/v1/messages"):
                if is_stream:
                    sse = (
                        _sse_event(
                            {
                                "type": "message_start",
                                "message": {
                                    "model": "claude-sonnet-4-6",
                                    "usage": {"input_tokens": 1, "output_tokens": 0},
                                },
                            },
                            event="message_start",
                        )
                        + _sse_event(
                            {
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": {"type": "text", "text": ""},
                            },
                            event="content_block_start",
                        )
                        + _sse_event(
                            {
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": {"type": "text_delta", "text": "ok-anth"},
                            },
                            event="content_block_delta",
                        )
                        + _sse_event(
                            {"type": "content_block_stop", "index": 0},
                            event="content_block_stop",
                        )
                        + _sse_event(
                            {
                                "type": "message_delta",
                                "delta": {"stop_reason": "end_turn"},
                                "usage": {"output_tokens": 1},
                            },
                            event="message_delta",
                        )
                    )
                    self._send_sse(sse)
                else:
                    self._send_json(
                        {
                            "model": "claude-sonnet-4-6",
                            "content": [{"type": "text", "text": "ok-anth"}],
                            "stop_reason": "end_turn",
                            "usage": {"input_tokens": 1, "output_tokens": 1},
                        }
                    )
            else:
                self.send_response(404)
                self.end_headers()

        def do_GET(self) -> None:
            lower_headers = {k.lower(): v for k, v in self.headers.items()}
            state.record("GET", self.path, lower_headers)
            if self.path.startswith("/v1beta/models"):
                self._send_json({"models": [{"name": "models/m-gem"}]})
            elif (
                self.path.startswith("/v1/models")
                or self.path.startswith("/models")
                or self.path.startswith("/openai/models")
            ):
                self._send_json({"data": [{"id": "m-1"}]})
            else:
                self.send_response(404)
                self.end_headers()

        def _send_json(self, obj: dict[str, Any]) -> None:
            encoded = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _send_sse(self, body: str) -> None:
            encoded = body.encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return _Handler


@contextmanager
def _loopback_server() -> Generator[tuple[str, _LoopbackState], None, None]:
    state = _LoopbackState()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _sample_request(model: str = "test-model") -> LlmRequest:
    return LlmRequest(
        model=model,
        messages=(Message(role=Role.USER, content=(TextBlock(text="hello"),)),),
        max_tokens=32,
    )


def _secret_buf_len(cred: ProviderCredential) -> int:
    if isinstance(cred, ApiKeyCredential):
        return len(cred._key_buf)
    if isinstance(cred, OauthBearerCredential):
        return len(cred._token_buf)
    assert isinstance(cred, GcpAdcCredential)
    return 0 if cred._access_token_buf is None else len(cred._access_token_buf)


def _provider_owned_cred(provider: Provider) -> ProviderCredential | None:
    if isinstance(
        provider,
        (OpenAiResponsesProvider, OpenAiChatProvider, GeminiProvider, AnthropicProvider),
    ):
        return provider._credential
    raise AssertionError(f"unexpected provider type: {type(provider)!r}")


def _assert_no_secret_leak(exc: BaseException, secret: str) -> None:
    assert secret not in str(exc)
    assert secret not in repr(exc)
    if isinstance(exc, LlmProviderError) and isinstance(exc.detail, ConfigurationErrorDetail):
        assert secret not in exc.detail.message


def test_clone_credential_is_internal_and_independent() -> None:
    assert not hasattr(descoped_llm_client, "_clone_credential")
    assert "_clone_credential" not in descoped_llm_client.__all__

    # ApiKeyCredential
    api = ApiKeyCredential(_SECRET_MARKER)
    api_clone = _clone_credential(api)
    assert api_clone is not api
    assert api_clone._key_buf is not api._key_buf
    api.close()
    assert api.is_closed
    assert len(api._key_buf) == 0
    assert not api_clone.is_closed
    assert api_clone._expose_key() == _SECRET_MARKER
    api_clone.close()
    assert api_clone.is_closed
    assert len(api_clone._key_buf) == 0

    # OauthBearerCredential
    oauth = OauthBearerCredential(_SECRET_MARKER)
    oauth_clone = _clone_credential(oauth)
    assert oauth_clone is not oauth
    assert oauth_clone._token_buf is not oauth._token_buf
    oauth.close()
    assert oauth.is_closed
    assert not oauth_clone.is_closed
    assert oauth_clone._expose_token() == _SECRET_MARKER
    oauth_clone.close()
    assert oauth_clone.is_closed
    assert len(oauth_clone._token_buf) == 0

    # GcpAdcCredential with token
    gcp = GcpAdcCredential(project="demo-proj", location="us-central1", access_token=_SECRET_MARKER)
    gcp_clone = _clone_credential(gcp)
    assert gcp_clone is not gcp
    assert gcp_clone.project == "demo-proj"
    assert gcp_clone.location == "us-central1"
    assert gcp_clone._access_token_buf is not gcp._access_token_buf
    gcp.close()
    assert gcp.is_closed
    assert not gcp_clone.is_closed
    assert gcp_clone._expose_access_token() == _SECRET_MARKER
    gcp_clone.close()
    assert gcp_clone.is_closed
    assert gcp_clone._access_token_buf is not None
    assert len(gcp_clone._access_token_buf) == 0

    # GcpAdcCredential without token
    gcp_no_tok = GcpAdcCredential(project="demo-proj", location="global")
    gcp_no_tok_clone = _clone_credential(gcp_no_tok)
    assert gcp_no_tok_clone.project == "demo-proj"
    assert gcp_no_tok_clone.location == "global"
    assert gcp_no_tok_clone._expose_access_token() is None
    gcp_no_tok.close()
    assert not gcp_no_tok_clone.is_closed
    gcp_no_tok_clone.close()

    # Closed credential raises configuration error with zero secret leak
    for closed_cred in (api, oauth, gcp, gcp_no_tok):
        with pytest.raises(LlmProviderError) as exc_info:
            _clone_credential(closed_cred)
        assert isinstance(exc_info.value.detail, ConfigurationErrorDetail)
        assert "closed" in exc_info.value.detail.message
        _assert_no_secret_leak(exc_info.value, _SECRET_MARKER)


@pytest.mark.parametrize(
    ("profile_params", "cred_factory"),
    [
        (
            ProviderProfileParams(
                id="oa",
                kind=ProviderKind.OPENAI,
                base_url="http://127.0.0.1:9",
            ),
            lambda: ApiKeyCredential(_SECRET_MARKER),
        ),
        (
            ProviderProfileParams(
                id="compat",
                kind=ProviderKind.OPENAI_COMPATIBLE,
                base_url="http://127.0.0.1:9",
            ),
            lambda: ApiKeyCredential(_SECRET_MARKER),
        ),
        (
            ProviderProfileParams(
                id="azure",
                kind=ProviderKind.OPENAI_COMPATIBLE,
                base_url="http://127.0.0.1:9",
                deployment="gpt4o",
                api_version="2024-10-21",
            ),
            lambda: ApiKeyCredential(_SECRET_MARKER),
        ),
        (
            ProviderProfileParams(
                id="or",
                kind=ProviderKind.OPENROUTER,
                base_url="http://127.0.0.1:9",
            ),
            lambda: ApiKeyCredential(_SECRET_MARKER),
        ),
        (
            ProviderProfileParams(
                id="gem-key",
                kind=ProviderKind.GEMINI,
                base_url="http://127.0.0.1:9",
            ),
            lambda: ApiKeyCredential(_SECRET_MARKER),
        ),
        (
            ProviderProfileParams(
                id="gem-oauth",
                kind=ProviderKind.GEMINI,
                base_url="http://127.0.0.1:9",
            ),
            lambda: OauthBearerCredential(_SECRET_MARKER),
        ),
        (
            ProviderProfileParams(
                id="gem-adc",
                kind=ProviderKind.GEMINI,
                base_url="http://127.0.0.1:9",
            ),
            lambda: GcpAdcCredential(
                project="demo-proj", location="us-central1", access_token=_SECRET_MARKER
            ),
        ),
        (
            ProviderProfileParams(
                id="anth-key",
                kind=ProviderKind.ANTHROPIC,
                base_url="http://127.0.0.1:9",
            ),
            lambda: ApiKeyCredential(_SECRET_MARKER),
        ),
        (
            ProviderProfileParams(
                id="anth-oauth",
                kind=ProviderKind.ANTHROPIC,
                base_url="http://127.0.0.1:9",
            ),
            lambda: OauthBearerCredential(_SECRET_MARKER),
        ),
    ],
)
def test_create_provider_rejects_already_closed_credential(
    profile_params: ProviderProfileParams,
    cred_factory: Any,
) -> None:
    profile = ProviderProfile.create(profile_params)
    cred: ProviderCredential = cred_factory()
    cred.close()
    assert cred.is_closed

    with pytest.raises(LlmProviderError) as exc_info:
        create_provider(profile, cred, ClientOptions())

    assert isinstance(exc_info.value.detail, ConfigurationErrorDetail)
    assert "closed" in exc_info.value.detail.message
    _assert_no_secret_leak(exc_info.value, _SECRET_MARKER)


def test_incompatible_credential_kind_checked_before_closed() -> None:
    oa_profile = ProviderProfile.create(
        ProviderProfileParams(
            id="oa",
            kind=ProviderKind.OPENAI,
            base_url="http://127.0.0.1:9",
        )
    )
    bad_cred = OauthBearerCredential(_SECRET_MARKER)
    bad_cred.close()

    with pytest.raises(LlmProviderError) as exc_info:
        create_provider(oa_profile, bad_cred, ClientOptions())
    assert isinstance(exc_info.value.detail, ConfigurationErrorDetail)
    assert "api_key" in exc_info.value.detail.message
    _assert_no_secret_leak(exc_info.value, _SECRET_MARKER)


@pytest.mark.parametrize(
    ("case_id", "kind", "cred_kind", "expected_header", "expected_text"),
    [
        (
            "openai",
            ProviderKind.OPENAI,
            "api_key",
            ("authorization", f"Bearer {_SECRET_MARKER}"),
            "ok-resp",
        ),
        (
            "compat-key",
            ProviderKind.OPENAI_COMPATIBLE,
            "api_key",
            ("authorization", f"Bearer {_SECRET_MARKER}"),
            "ok-chat",
        ),
        ("compat-keyless", ProviderKind.OPENAI_COMPATIBLE, "none", None, "ok-chat"),
        (
            "azure",
            ProviderKind.OPENAI_COMPATIBLE,
            "azure_api_key",
            ("api-key", _SECRET_MARKER),
            "ok-chat",
        ),
        (
            "openrouter",
            ProviderKind.OPENROUTER,
            "api_key",
            ("authorization", f"Bearer {_SECRET_MARKER}"),
            "ok-chat",
        ),
        (
            "gemini-key",
            ProviderKind.GEMINI,
            "api_key",
            ("x-goog-api-key", _SECRET_MARKER),
            "ok-gem",
        ),
        (
            "gemini-oauth",
            ProviderKind.GEMINI,
            "oauth_bearer",
            ("authorization", f"Bearer {_SECRET_MARKER}"),
            "ok-gem",
        ),
        (
            "gemini-adc",
            ProviderKind.GEMINI,
            "gcp_adc",
            ("authorization", f"Bearer {_SECRET_MARKER}"),
            "ok-gem",
        ),
        (
            "anthropic-key",
            ProviderKind.ANTHROPIC,
            "api_key",
            ("x-api-key", _SECRET_MARKER),
            "ok-anth",
        ),
        (
            "anthropic-oauth",
            ProviderKind.ANTHROPIC,
            "oauth_bearer",
            ("authorization", f"Bearer {_SECRET_MARKER}"),
            "ok-anth",
        ),
    ],
)
async def test_provider_owns_secret_and_wipes_on_aclose(
    case_id: str,
    kind: ProviderKind,
    cred_kind: str,
    expected_header: tuple[str, str] | None,
    expected_text: str,
) -> None:
    with _loopback_server() as (base_url, state):
        if cred_kind == "azure_api_key":
            profile = ProviderProfile.create(
                ProviderProfileParams(
                    id=case_id,
                    kind=kind,
                    base_url=base_url,
                    deployment="dep-1",
                    api_version="2024-10-21",
                )
            )
            caller_cred: ProviderCredential | None = ApiKeyCredential(_SECRET_MARKER)
        elif cred_kind == "none":
            profile = ProviderProfile.create(
                ProviderProfileParams(
                    id=case_id,
                    kind=kind,
                    base_url=base_url,
                )
            )
            caller_cred = None
        else:
            profile = ProviderProfile.create(
                ProviderProfileParams(
                    id=case_id,
                    kind=kind,
                    base_url=base_url,
                )
            )
            if cred_kind == "api_key":
                caller_cred = ApiKeyCredential(_SECRET_MARKER)
            elif cred_kind == "oauth_bearer":
                caller_cred = OauthBearerCredential(_SECRET_MARKER)
            elif cred_kind == "gcp_adc":
                caller_cred = GcpAdcCredential(
                    project="demo-proj", location="us-central1", access_token=_SECRET_MARKER
                )
            else:
                raise AssertionError(f"unexpected cred_kind: {cred_kind}")

        async with create_provider(profile, caller_cred, ClientOptions()) as provider:
            # Immediately close caller's credential after constructing provider.
            if caller_cred is not None:
                caller_cred.close()
                assert caller_cred.is_closed
                assert _secret_buf_len(caller_cred) == 0

            owned = _provider_owned_cred(provider)
            if caller_cred is not None:
                assert owned is not None
                assert owned is not caller_cred
                assert not owned.is_closed
                assert _secret_buf_len(owned) == len(_SECRET_MARKER.encode("utf-8"))
            else:
                assert owned is None

            # 1. Unary dispatch succeeds despite caller's credential being closed.
            req = _sample_request()
            resp = await _chat(provider).dispatch(req)
            assert resp.content == (TextBlock(text=expected_text),)
            last = state.last()
            if expected_header is not None:
                assert last.headers.get(expected_header[0]) == expected_header[1]
                if case_id == "anthropic-oauth":
                    assert last.headers.get("anthropic-beta") == ANTHROPIC_OAUTH_BETA
            else:
                assert "authorization" not in last.headers
                assert "api-key" not in last.headers

            # 2. Streaming dispatch_stream succeeds despite caller's credential being closed.
            agg = StreamAggregator()
            stream = await _chat(provider).dispatch_stream(req)
            assert isinstance(stream, ChunkStream)
            async with stream:
                async for chunk in stream:
                    agg.push(chunk)
            streamed = agg.finalize()
            assert streamed.content == (TextBlock(text=expected_text),)
            last_stream = state.last()
            if expected_header is not None:
                assert last_stream.headers.get(expected_header[0]) == expected_header[1]

            # 3. list_models works while open (or refuses Vertex gcp_adc pre-flight).
            if case_id == "gemini-adc":
                count_before_lm = state.count()
                with pytest.raises(LlmProviderError) as exc_lm:
                    await provider.list_models()
                assert isinstance(exc_lm.value.detail, ConfigurationErrorDetail)
                assert state.count() == count_before_lm
            else:
                listed = await provider.list_models()
                assert len(listed) == 1
                last_lm = state.last()
                assert last_lm.method == "GET"
                if expected_header is not None:
                    assert last_lm.headers.get(expected_header[0]) == expected_header[1]
                    if case_id == "anthropic-oauth":
                        assert last_lm.headers.get("anthropic-beta") == ANTHROPIC_OAUTH_BETA
                else:
                    assert "authorization" not in last_lm.headers
                    assert "api-key" not in last_lm.headers

        # Exiting async with called aclose(); verify idempotent second aclose().
        await provider.aclose()

        owned_after = _provider_owned_cred(provider)
        if owned_after is not None:
            assert owned_after.is_closed
            assert _secret_buf_len(owned_after) == 0

        count_before_closed_calls = state.count()

        # Subsequent dispatch, dispatch_stream, and list_models all fail closed with configuration.
        request = _sample_request()
        with pytest.raises(LlmProviderError) as exc_unary:
            await _chat(provider).dispatch(request)
        assert isinstance(exc_unary.value.detail, ConfigurationErrorDetail)
        assert "closed" in exc_unary.value.detail.message
        _assert_no_secret_leak(exc_unary.value, _SECRET_MARKER)

        with pytest.raises(LlmProviderError) as exc_stream:
            await _chat(provider).dispatch_stream(request)
        assert isinstance(exc_stream.value.detail, ConfigurationErrorDetail)
        assert "closed" in exc_stream.value.detail.message
        _assert_no_secret_leak(exc_stream.value, _SECRET_MARKER)

        with pytest.raises(LlmProviderError) as exc_models:
            await provider.list_models()
        assert isinstance(exc_models.value.detail, ConfigurationErrorDetail)
        assert "closed" in exc_models.value.detail.message
        _assert_no_secret_leak(exc_models.value, _SECRET_MARKER)

        # Cancellation wins over closed state on all three methods.
        cancelled = CancellationToken()
        cancelled.cancel()
        with pytest.raises(LlmProviderError) as exc_c1:
            await _chat(provider).dispatch(request, cancel=cancelled)
        assert isinstance(exc_c1.value.detail, CancelledErrorDetail)

        with pytest.raises(LlmProviderError) as exc_c2:
            await _chat(provider).dispatch_stream(request, cancel=cancelled)
        assert isinstance(exc_c2.value.detail, CancelledErrorDetail)

        with pytest.raises(LlmProviderError) as exc_c3:
            await provider.list_models(cancel=cancelled)
        assert isinstance(exc_c3.value.detail, CancelledErrorDetail)

        # Zero network requests were sent after aclose().
        assert state.count() == count_before_closed_calls


async def test_aclose_runs_egress_close_even_if_credential_close_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = ProviderProfile.create(
        ProviderProfileParams(
            id="oa-err",
            kind=ProviderKind.OPENAI,
            base_url="http://127.0.0.1:9",
        )
    )
    cred = ApiKeyCredential(_SECRET_MARKER)
    provider = OpenAiResponsesProvider(profile=profile, credential=cred, options=ClientOptions())
    cred.close()

    egress_closed = False
    orig_egress_aclose = provider._egress.aclose

    async def _track_egress_aclose() -> None:
        nonlocal egress_closed
        egress_closed = True
        await orig_egress_aclose()

    orig_cred_close = ApiKeyCredential.close

    def _boom(self: ApiKeyCredential) -> None:
        del self
        raise RuntimeError("synthetic close failure")

    monkeypatch.setattr(ApiKeyCredential, "close", _boom)
    monkeypatch.setattr(provider._egress, "aclose", _track_egress_aclose)

    try:
        with pytest.raises(RuntimeError, match="synthetic close failure"):
            await provider.aclose()
    finally:
        monkeypatch.undo()
        orig_cred_close(provider._credential)

    assert provider._closed is True
    assert egress_closed is True


async def test_recording_provider_aclose_closes_inner_provider() -> None:
    with _loopback_server() as (base_url, state):
        profile = ProviderProfile.create(
            ProviderProfileParams(
                id="rec-oa",
                kind=ProviderKind.OPENAI,
                base_url=base_url,
            )
        )
        caller_cred = ApiKeyCredential(_SECRET_MARKER)
        inner = create_provider(profile, caller_cred, ClientOptions())
        caller_cred.close()

        async with RecordingProvider(inner) as recorder:
            embedder = recorder.embedder()
            assert embedder is not None
            transcriber = recorder.transcriber()
            assert transcriber is not None
            generator = recorder.image_generator()
            assert generator is not None
            resp = await _chat(recorder).dispatch(_sample_request())
            assert resp.content == (TextBlock(text="ok-resp"),)
            cassette = recorder.into_cassette("secret-ownership")
            assert len(cassette.entries) == 1

        # Second aclose() is idempotent.
        await recorder.aclose()

        owned = _provider_owned_cred(inner)
        assert owned is not None
        assert owned.is_closed
        assert _secret_buf_len(owned) == 0

        count_before = state.count()
        for call in (
            _chat(recorder).dispatch(_sample_request()),
            _chat(recorder).dispatch_stream(_sample_request()),
            recorder.list_models(),
            embedder.embed(EmbeddingRequest("m", ["hi"])),
            transcriber.transcribe(
                TranscriptionRequest("m", Base64Source(media_type="audio/wav", data="UklGRg=="))
            ),
            generator.generate_image(ImageRequest("m", "a circle")),
        ):
            with pytest.raises(LlmProviderError) as exc_info:
                await call
            assert isinstance(exc_info.value.detail, ConfigurationErrorDetail)
            assert "closed" in exc_info.value.detail.message
            _assert_no_secret_leak(exc_info.value, _SECRET_MARKER)

        assert state.count() == count_before


async def test_replay_provider_aclose_fails_closed_and_cancel_wins() -> None:
    with _loopback_server() as (base_url, _state):
        profile = ProviderProfile.create(
            ProviderProfileParams(
                id="rec-replay",
                kind=ProviderKind.OPENAI,
                base_url=base_url,
            )
        )
        caller_cred = ApiKeyCredential(_SECRET_MARKER)
        inner = create_provider(profile, caller_cred, ClientOptions())
        caller_cred.close()
        async with RecordingProvider(inner) as recorder:
            await _chat(recorder).dispatch(_sample_request())
            cassette = recorder.into_cassette("replay-closed")

    replay = ReplayProvider.from_cassette(ProviderKind.OPENAI, cassette)
    await replay.aclose()
    # Second aclose() is idempotent.
    await replay.aclose()

    for call in (
        _chat(replay).dispatch(_sample_request()),
        _chat(replay).dispatch_stream(_sample_request()),
        replay.list_models(),
    ):
        with pytest.raises(LlmProviderError) as exc_info:
            await call
        assert isinstance(exc_info.value.detail, ConfigurationErrorDetail)
        assert "closed" in exc_info.value.detail.message

    # Cancellation still wins after close.
    token = CancellationToken()
    token.cancel()
    for call in (
        _chat(replay).dispatch(_sample_request(), cancel=token),
        _chat(replay).dispatch_stream(_sample_request(), cancel=token),
        replay.list_models(cancel=token),
    ):
        with pytest.raises(LlmProviderError) as exc_info:
            await call
        assert isinstance(exc_info.value.detail, CancelledErrorDetail)
