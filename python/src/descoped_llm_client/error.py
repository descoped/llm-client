from __future__ import annotations

from dataclasses import dataclass, fields
from enum import StrEnum
from typing import Any, Literal, TypeAlias, assert_never

from descoped_llm_client.types import (
    ChatCapability,
    ProviderKind,
    SafetyCategory,
    safety_category_to_dict,
)


class UpstreamTimeoutPhase(StrEnum):
    REQUEST_DEADLINE = "request_deadline"
    AWAITING_RESPONSE = "awaiting_response"
    STREAM_IDLE = "stream_idle"


class RateLimitReason(StrEnum):
    """Why a call ended as `rate_limited` (spec/v0.3.md §2.6, §6.2.4)."""

    #: The vendor's rate limit answered `429`; retrying later can succeed.
    RATE = "rate"
    #: The answer says the account's credit, spend or billing limit is reached; retrying cannot
    #: succeed until the account changes.
    QUOTA = "quota"
    #: The caller's `Limiter` refused to admit the attempt.
    LIMITER = "limiter"


#: The message of the `configuration` error that every operation on a closed provider fails with.
_PROVIDER_CLOSED = "provider has been closed"


# --- Closed LlmProviderError variants (12) ---


@dataclass(frozen=True, slots=True)
class CancelledErrorDetail:
    kind: Literal["cancelled"] = "cancelled"


@dataclass(frozen=True, slots=True)
class ConfigurationErrorDetail:
    message: str
    kind: Literal["configuration"] = "configuration"


@dataclass(frozen=True, slots=True)
class CapabilityUnsupportedErrorDetail:
    capability: ChatCapability
    kind: Literal["capability_unsupported"] = "capability_unsupported"


@dataclass(frozen=True, slots=True)
class ContextExceededErrorDetail:
    model: str
    kind: Literal["context_exceeded"] = "context_exceeded"


@dataclass(frozen=True, slots=True)
class FilteredErrorDetail:
    reason: SafetyCategory
    kind: Literal["filtered"] = "filtered"


@dataclass(frozen=True, slots=True)
class RateLimitedErrorDetail:
    reason: RateLimitReason
    retry_after_seconds: int | None = None
    kind: Literal["rate_limited"] = "rate_limited"
    #: The provider's own error text, as a ``status`` error has it; None for ``limiter`` and when
    #: the provider sent none.
    message: str | None = None


@dataclass(frozen=True, slots=True)
class TransientErrorDetail:
    #: The HTTP status; None for an error inside a ``2xx`` answer or stream that states none.
    status: int | None
    detail: str
    kind: Literal["transient"] = "transient"


@dataclass(frozen=True, slots=True)
class UpstreamTimeoutErrorDetail:
    phase: UpstreamTimeoutPhase
    kind: Literal["upstream_timeout"] = "upstream_timeout"


@dataclass(frozen=True, slots=True)
class StatusErrorDetail:
    #: The HTTP status; None for an error inside a ``2xx`` answer or stream that states none.
    status: int | None
    message: str
    kind: Literal["status"] = "status"


@dataclass(frozen=True, slots=True)
class ParseErrorDetail:
    detail: str
    kind: Literal["parse"] = "parse"


@dataclass(frozen=True, slots=True)
class HttpErrorDetail:
    detail: str
    kind: Literal["http"] = "http"


@dataclass(frozen=True, slots=True)
class InternalErrorDetail:
    detail: str
    kind: Literal["internal"] = "internal"


LlmProviderErrorDetail: TypeAlias = (
    CancelledErrorDetail
    | ConfigurationErrorDetail
    | CapabilityUnsupportedErrorDetail
    | ContextExceededErrorDetail
    | FilteredErrorDetail
    | RateLimitedErrorDetail
    | TransientErrorDetail
    | UpstreamTimeoutErrorDetail
    | StatusErrorDetail
    | ParseErrorDetail
    | HttpErrorDetail
    | InternalErrorDetail
)


def _format_provider_error(detail: LlmProviderErrorDetail) -> str:
    match detail:
        case CancelledErrorDetail():
            return "request cancelled"
        case ConfigurationErrorDetail(message=msg):
            return f"configuration error: {msg}"
        case CapabilityUnsupportedErrorDetail(capability=cap):
            return f"capability unsupported: {cap.value}"
        case ContextExceededErrorDetail(model=model):
            return f"context window exceeded for model {model}"
        case FilteredErrorDetail(reason=reason):
            return f"request filtered: {reason}"
        case RateLimitedErrorDetail(reason=reason, message=text):
            return f"rate limited ({reason.value})" + ("" if text is None else f": {text}")
        case TransientErrorDetail(status=status, detail=msg):
            number = "" if status is None else f" ({status})"
            return f"transient upstream error{number}: {msg}"
        case UpstreamTimeoutErrorDetail(phase=phase):
            return f"upstream timeout during {phase.value}"
        case StatusErrorDetail(status=status, message=msg):
            what = "upstream error" if status is None else f"unexpected HTTP status {status}"
            return f"{what}: {msg}"
        case ParseErrorDetail(detail=msg):
            return f"parse error: {msg}"
        case HttpErrorDetail(detail=msg):
            return f"HTTP transport error: {msg}"
        case InternalErrorDetail(detail=msg):
            return f"internal invariant error: {msg}"
        case _:
            assert_never(detail)


class LlmProviderError(Exception):
    """Closed 12-variant error raised by LLM providers."""

    def __init__(self, detail: LlmProviderErrorDetail) -> None:
        self.detail: LlmProviderErrorDetail = detail
        super().__init__(_format_provider_error(detail))

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild from the detail, since args holds only the formatted message.

        pickle and copy keep the detail; __cause__, __context__ and __notes__ are not carried.
        """
        return (type(self), (self.detail,))

    @property
    def kind(self) -> str:
        match self.detail:
            case (
                CancelledErrorDetail()
                | ConfigurationErrorDetail()
                | CapabilityUnsupportedErrorDetail()
                | ContextExceededErrorDetail()
                | FilteredErrorDetail()
                | RateLimitedErrorDetail()
                | TransientErrorDetail()
                | UpstreamTimeoutErrorDetail()
                | StatusErrorDetail()
                | ParseErrorDetail()
                | HttpErrorDetail()
                | InternalErrorDetail()
            ):
                return self.detail.kind
            case _:
                assert_never(self.detail)

    def to_dict(self) -> dict[str, Any]:
        """The JSON form (`spec/v0.3.md` §1.5): ``kind``, and the fields of the detail that have a
        value. Nothing reads it back."""
        out: dict[str, Any] = {"kind": self.kind}
        for field in fields(self.detail):
            value = getattr(self.detail, field.name)
            if value is not None:
                out[field.name] = value.value if isinstance(value, StrEnum) else value
        if isinstance(self.detail, FilteredErrorDetail):
            out["reason"] = safety_category_to_dict(self.detail.reason)
        return out

    @classmethod
    def cancelled(cls) -> LlmProviderError:
        return cls(CancelledErrorDetail())

    @classmethod
    def configuration(cls, message: str) -> LlmProviderError:
        return cls(ConfigurationErrorDetail(message=message))

    @classmethod
    def capability_unsupported(cls, capability: ChatCapability) -> LlmProviderError:
        return cls(CapabilityUnsupportedErrorDetail(capability=capability))

    @classmethod
    def context_exceeded(cls, model: str) -> LlmProviderError:
        return cls(ContextExceededErrorDetail(model=model))

    @classmethod
    def filtered(cls, reason: SafetyCategory) -> LlmProviderError:
        return cls(FilteredErrorDetail(reason=reason))

    @classmethod
    def rate_limited(
        cls,
        reason: RateLimitReason,
        retry_after_seconds: int | None = None,
        message: str | None = None,
    ) -> LlmProviderError:
        """An empty ``message`` counts as absent."""
        return cls(
            RateLimitedErrorDetail(
                reason=reason, retry_after_seconds=retry_after_seconds, message=message or None
            )
        )

    @classmethod
    def transient(cls, status: int | None, detail: str) -> LlmProviderError:
        return cls(TransientErrorDetail(status=status, detail=detail))

    @classmethod
    def upstream_timeout(cls, phase: UpstreamTimeoutPhase) -> LlmProviderError:
        return cls(UpstreamTimeoutErrorDetail(phase=phase))

    @classmethod
    def status_error(cls, status: int | None, message: str) -> LlmProviderError:
        return cls(StatusErrorDetail(status=status, message=message))

    @classmethod
    def parse(cls, detail: str) -> LlmProviderError:
        return cls(ParseErrorDetail(detail=detail))

    @classmethod
    def http(cls, detail: str) -> LlmProviderError:
        return cls(HttpErrorDetail(detail=detail))

    @classmethod
    def internal(cls, detail: str) -> LlmProviderError:
        return cls(InternalErrorDetail(detail=detail))


# --- Closed ProfileError variants ---


@dataclass(frozen=True, slots=True)
class UnknownFieldErrorDetail:
    field: str
    kind: Literal["unknown_field"] = "unknown_field"


@dataclass(frozen=True, slots=True)
class InvalidIdErrorDetail:
    detail: str
    kind: Literal["invalid_id"] = "invalid_id"


@dataclass(frozen=True, slots=True)
class MissingBaseUrlErrorDetail:
    profile_id: str
    kind: Literal["missing_base_url"] = "missing_base_url"


@dataclass(frozen=True, slots=True)
class InvalidBaseUrlErrorDetail:
    detail: str
    kind: Literal["invalid_base_url"] = "invalid_base_url"


@dataclass(frozen=True, slots=True)
class InsecureBaseUrlErrorDetail:
    url: str
    kind: Literal["insecure_base_url"] = "insecure_base_url"


@dataclass(frozen=True, slots=True)
class InvalidAzureConfigErrorDetail:
    detail: str
    kind: Literal["invalid_azure_config"] = "invalid_azure_config"


@dataclass(frozen=True, slots=True)
class FieldNotHonouredErrorDetail:
    field: str
    provider_kind: ProviderKind
    kind: Literal["field_not_honoured"] = "field_not_honoured"


ProfileErrorDetail: TypeAlias = (
    UnknownFieldErrorDetail
    | InvalidIdErrorDetail
    | MissingBaseUrlErrorDetail
    | InvalidBaseUrlErrorDetail
    | InsecureBaseUrlErrorDetail
    | InvalidAzureConfigErrorDetail
    | FieldNotHonouredErrorDetail
)


def _format_profile_error(detail: ProfileErrorDetail) -> str:
    match detail:
        case UnknownFieldErrorDetail(field=field):
            return f"unknown profile field '{field}'"
        case InvalidIdErrorDetail(detail=msg):
            return f"invalid profile id: {msg}"
        case MissingBaseUrlErrorDetail(profile_id=pid):
            return f"profile '{pid}' requires base_url"
        case InvalidBaseUrlErrorDetail(detail=msg):
            return f"invalid base_url: {msg}"
        case InsecureBaseUrlErrorDetail(url=url):
            return f"insecure non-loopback http base_url: {url}"
        case InvalidAzureConfigErrorDetail(detail=msg):
            return f"invalid Azure configuration: {msg}"
        case FieldNotHonouredErrorDetail(field=field, provider_kind=pk):
            return f"field '{field}' is not honoured for provider kind {pk.value}"
        case _:
            assert_never(detail)


class ProfileError(Exception):
    """Closed profile validation error."""

    def __init__(self, detail: ProfileErrorDetail) -> None:
        self.detail: ProfileErrorDetail = detail
        super().__init__(_format_profile_error(detail))

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild from the detail, since args holds only the formatted message.

        pickle and copy keep the detail; __cause__, __context__ and __notes__ are not carried.
        """
        return (type(self), (self.detail,))

    @property
    def kind(self) -> str:
        match self.detail:
            case (
                UnknownFieldErrorDetail()
                | InvalidIdErrorDetail()
                | MissingBaseUrlErrorDetail()
                | InvalidBaseUrlErrorDetail()
                | InsecureBaseUrlErrorDetail()
                | InvalidAzureConfigErrorDetail()
                | FieldNotHonouredErrorDetail()
            ):
                return self.detail.kind
            case _:
                assert_never(self.detail)

    @classmethod
    def unknown_field(cls, field: str) -> ProfileError:
        return cls(UnknownFieldErrorDetail(field=field))

    @classmethod
    def invalid_id(cls, detail: str) -> ProfileError:
        return cls(InvalidIdErrorDetail(detail=detail))

    @classmethod
    def missing_base_url(cls, profile_id: str) -> ProfileError:
        return cls(MissingBaseUrlErrorDetail(profile_id=profile_id))

    @classmethod
    def invalid_base_url(cls, detail: str) -> ProfileError:
        return cls(InvalidBaseUrlErrorDetail(detail=detail))

    @classmethod
    def insecure_base_url(cls, url: str) -> ProfileError:
        return cls(InsecureBaseUrlErrorDetail(url=url))

    @classmethod
    def invalid_azure_config(cls, detail: str) -> ProfileError:
        return cls(InvalidAzureConfigErrorDetail(detail=detail))

    @classmethod
    def field_not_honoured(cls, field: str, provider_kind: ProviderKind) -> ProfileError:
        return cls(FieldNotHonouredErrorDetail(field=field, provider_kind=provider_kind))


# --- Closed ModelRouteError variants (3) ---


@dataclass(frozen=True, slots=True)
class NotInCatalogErrorDetail:
    model: str
    kind: Literal["not_in_catalog"] = "not_in_catalog"


@dataclass(frozen=True, slots=True)
class NoConfiguredProviderErrorDetail:
    model: str
    providers: tuple[str, ...]
    kind: Literal["no_configured_provider"] = "no_configured_provider"


@dataclass(frozen=True, slots=True)
class AmbiguousProviderErrorDetail:
    model: str
    profiles: tuple[str, ...]
    kind: Literal["ambiguous_provider"] = "ambiguous_provider"


ModelRouteErrorDetail: TypeAlias = (
    NotInCatalogErrorDetail | NoConfiguredProviderErrorDetail | AmbiguousProviderErrorDetail
)


def _format_route_error(detail: ModelRouteErrorDetail) -> str:
    match detail:
        case NotInCatalogErrorDetail(model=model):
            return f"model '{model}' not found in catalog"
        case NoConfiguredProviderErrorDetail(model=model, providers=providers):
            return f"no configured provider for model '{model}' (providers: {list(providers)})"
        case AmbiguousProviderErrorDetail(model=model, profiles=profiles):
            return f"ambiguous provider route for model '{model}' (profiles: {list(profiles)})"
        case _:
            assert_never(detail)


class ModelRouteError(Exception):
    """Closed 3-variant model routing error."""

    def __init__(self, detail: ModelRouteErrorDetail) -> None:
        self.detail: ModelRouteErrorDetail = detail
        super().__init__(_format_route_error(detail))

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild from the detail, since args holds only the formatted message.

        pickle and copy keep the detail; __cause__, __context__ and __notes__ are not carried.
        """
        return (type(self), (self.detail,))

    @property
    def kind(self) -> str:
        match self.detail:
            case (
                NotInCatalogErrorDetail()
                | NoConfiguredProviderErrorDetail()
                | AmbiguousProviderErrorDetail()
            ):
                return self.detail.kind
            case _:
                assert_never(self.detail)

    @classmethod
    def not_in_catalog(cls, model: str) -> ModelRouteError:
        return cls(NotInCatalogErrorDetail(model=model))

    @classmethod
    def no_configured_provider(cls, model: str, providers: tuple[str, ...]) -> ModelRouteError:
        return cls(NoConfiguredProviderErrorDetail(model=model, providers=providers))

    @classmethod
    def ambiguous_provider(cls, model: str, profiles: tuple[str, ...]) -> ModelRouteError:
        return cls(AmbiguousProviderErrorDetail(model=model, profiles=profiles))


# --- Closed AggregatorError variants (7) ---


@dataclass(frozen=True, slots=True)
class OverlappingToolUseStartDetail:
    kind: Literal["overlapping_tool_use_start"] = "overlapping_tool_use_start"


@dataclass(frozen=True, slots=True)
class UnstartedToolUseDeltaDetail:
    kind: Literal["unstarted_tool_use_delta"] = "unstarted_tool_use_delta"


@dataclass(frozen=True, slots=True)
class UnstartedToolUseSignatureDetail:
    kind: Literal["unstarted_tool_use_signature"] = "unstarted_tool_use_signature"


@dataclass(frozen=True, slots=True)
class UnstartedToolUseStopDetail:
    kind: Literal["unstarted_tool_use_stop"] = "unstarted_tool_use_stop"


@dataclass(frozen=True, slots=True)
class InvalidToolArgsDetail:
    detail: str
    kind: Literal["invalid_tool_args"] = "invalid_tool_args"


@dataclass(frozen=True, slots=True)
class MissingFinishReasonDetail:
    kind: Literal["missing_finish_reason"] = "missing_finish_reason"


@dataclass(frozen=True, slots=True)
class UnterminatedToolUseDetail:
    kind: Literal["unterminated_tool_use"] = "unterminated_tool_use"


AggregatorErrorDetail: TypeAlias = (
    OverlappingToolUseStartDetail
    | UnstartedToolUseDeltaDetail
    | UnstartedToolUseSignatureDetail
    | UnstartedToolUseStopDetail
    | InvalidToolArgsDetail
    | MissingFinishReasonDetail
    | UnterminatedToolUseDetail
)


def _format_aggregator_error(detail: AggregatorErrorDetail) -> str:
    match detail:
        case OverlappingToolUseStartDetail():
            return "overlapping tool_use_start while previous tool_use is still open"
        case UnstartedToolUseDeltaDetail():
            return "tool_use_delta arrived without an open tool_use"
        case UnstartedToolUseSignatureDetail():
            return "tool_use_signature arrived without an open tool_use"
        case UnstartedToolUseStopDetail():
            return "tool_use_stop arrived without an open tool_use"
        case InvalidToolArgsDetail(detail=msg):
            return f"invalid tool arguments JSON: {msg}"
        case MissingFinishReasonDetail():
            return "stream finalized without a finish_reason"
        case UnterminatedToolUseDetail():
            return "stream finalized with an unterminated tool_use block"
        case _:
            assert_never(detail)


class AggregatorError(Exception):
    """Closed 7-variant StreamAggregator structural violation error."""

    def __init__(self, detail: AggregatorErrorDetail) -> None:
        self.detail: AggregatorErrorDetail = detail
        super().__init__(_format_aggregator_error(detail))

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild from the detail, since args holds only the formatted message.

        pickle and copy keep the detail; __cause__, __context__ and __notes__ are not carried.
        """
        return (type(self), (self.detail,))

    @property
    def kind(self) -> str:
        match self.detail:
            case (
                OverlappingToolUseStartDetail()
                | UnstartedToolUseDeltaDetail()
                | UnstartedToolUseSignatureDetail()
                | UnstartedToolUseStopDetail()
                | InvalidToolArgsDetail()
                | MissingFinishReasonDetail()
                | UnterminatedToolUseDetail()
            ):
                return self.detail.kind
            case _:
                assert_never(self.detail)

    def to_provider_error(self) -> LlmProviderError:
        return LlmProviderError.parse(str(self))


# --- Closed CoercionError variants (3) ---


@dataclass(frozen=True, slots=True)
class NoToolUseBlockDetail:
    kind: Literal["no_tool_use_block"] = "no_tool_use_block"


@dataclass(frozen=True, slots=True)
class ToolNameMismatchDetail:
    expected: str
    found: str
    kind: Literal["tool_name_mismatch"] = "tool_name_mismatch"


@dataclass(frozen=True, slots=True)
class MalformedOutputDetail:
    kind: Literal["malformed_output"] = "malformed_output"


CoercionErrorDetail: TypeAlias = (
    NoToolUseBlockDetail | ToolNameMismatchDetail | MalformedOutputDetail
)


def _format_coercion_error(detail: CoercionErrorDetail) -> str:
    match detail:
        case NoToolUseBlockDetail():
            return "response contained no tool_use block"
        case ToolNameMismatchDetail(expected=exp, found=found):
            return f"expected tool '{exp}', found '{found}'"
        case MalformedOutputDetail():
            return "the provider says that the output is malformed"
        case _:
            assert_never(detail)


class CoercionError(Exception):
    """Closed 3-variant explicit tool-coercion extraction error."""

    def __init__(self, detail: CoercionErrorDetail) -> None:
        self.detail: CoercionErrorDetail = detail
        super().__init__(_format_coercion_error(detail))

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild from the detail, since args holds only the formatted message.

        pickle and copy keep the detail; __cause__, __context__ and __notes__ are not carried.
        """
        return (type(self), (self.detail,))

    @property
    def kind(self) -> str:
        match self.detail:
            case NoToolUseBlockDetail() | ToolNameMismatchDetail() | MalformedOutputDetail():
                return self.detail.kind
            case _:
                assert_never(self.detail)
