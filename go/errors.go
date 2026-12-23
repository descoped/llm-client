package llmclient

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

// UpstreamTimeoutPhase identifies the phase in which an upstream timeout occurred.
type UpstreamTimeoutPhase string

const (
	TimeoutPhaseRequestDeadline  UpstreamTimeoutPhase = "request_deadline"
	TimeoutPhaseAwaitingResponse UpstreamTimeoutPhase = "awaiting_response"
	TimeoutPhaseStreamIdle       UpstreamTimeoutPhase = "stream_idle"
)

// AllUpstreamTimeoutPhases returns every closed variant of UpstreamTimeoutPhase.
func AllUpstreamTimeoutPhases() []UpstreamTimeoutPhase {
	return []UpstreamTimeoutPhase{
		TimeoutPhaseRequestDeadline,
		TimeoutPhaseAwaitingResponse,
		TimeoutPhaseStreamIdle,
	}
}

// IsValid reports whether p is a valid closed UpstreamTimeoutPhase variant.
func (p UpstreamTimeoutPhase) IsValid() bool {
	switch p {
	case TimeoutPhaseRequestDeadline, TimeoutPhaseAwaitingResponse, TimeoutPhaseStreamIdle:
		return true
	}
	return false
}

// RateLimitReason says why a call ended as rate_limited (spec §2.6, §6.2.4).
type RateLimitReason string

const (
	// RateLimitReasonRate: the vendor's rate limit answered 429; retrying later can succeed.
	RateLimitReasonRate RateLimitReason = "rate"
	// RateLimitReasonQuota: the answer says the account's credit, spend or billing limit is reached;
	// retrying cannot succeed until the account changes.
	RateLimitReasonQuota RateLimitReason = "quota"
	// RateLimitReasonLimiter: the caller's Limiter refused to admit the attempt.
	RateLimitReasonLimiter RateLimitReason = "limiter"
)

// AllRateLimitReasons returns every closed variant of RateLimitReason.
func AllRateLimitReasons() []RateLimitReason {
	return []RateLimitReason{RateLimitReasonRate, RateLimitReasonQuota, RateLimitReasonLimiter}
}

// IsValid reports whether r is a valid closed RateLimitReason variant.
func (r RateLimitReason) IsValid() bool {
	switch r {
	case RateLimitReasonRate, RateLimitReasonQuota, RateLimitReasonLimiter:
		return true
	}
	return false
}

// LlmProviderErrorKind is the closed discriminator for LlmProviderError (12 variants).
type LlmProviderErrorKind string

const (
	ErrKindCancelled             LlmProviderErrorKind = "cancelled"
	ErrKindConfiguration         LlmProviderErrorKind = "configuration"
	ErrKindCapabilityUnsupported LlmProviderErrorKind = "capability_unsupported"
	ErrKindContextExceeded       LlmProviderErrorKind = "context_exceeded"
	ErrKindFiltered              LlmProviderErrorKind = "filtered"
	ErrKindRateLimited           LlmProviderErrorKind = "rate_limited"
	ErrKindTransient             LlmProviderErrorKind = "transient"
	ErrKindUpstreamTimeout       LlmProviderErrorKind = "upstream_timeout"
	ErrKindStatus                LlmProviderErrorKind = "status"
	ErrKindParse                 LlmProviderErrorKind = "parse"
	ErrKindHTTP                  LlmProviderErrorKind = "http"
	ErrKindInternal              LlmProviderErrorKind = "internal"
)

// AllLlmProviderErrorKinds returns all 12 closed LlmProviderErrorKind variants.
func AllLlmProviderErrorKinds() []LlmProviderErrorKind {
	return []LlmProviderErrorKind{
		ErrKindCancelled,
		ErrKindConfiguration,
		ErrKindCapabilityUnsupported,
		ErrKindContextExceeded,
		ErrKindFiltered,
		ErrKindRateLimited,
		ErrKindTransient,
		ErrKindUpstreamTimeout,
		ErrKindStatus,
		ErrKindParse,
		ErrKindHTTP,
		ErrKindInternal,
	}
}

// LlmProviderError is the closed 12-variant error type returned by the operations of a Provider and of the
// call interfaces it gives out.
type LlmProviderError struct {
	Kind LlmProviderErrorKind
	// Message is the text of the error. On rate_limited it is the provider's own, empty when it sent none.
	Message    string
	Capability ChatCapability
	Model      string
	Reason     SafetyCategory
	// RateLimitReason is set on rate_limited only (its spec field reason; Reason is filtered's).
	RateLimitReason   RateLimitReason
	RetryAfterSeconds *uint64
	// Status is the HTTP status of a status or a transient error, 0 for an error inside a 2xx answer or stream that
	// states none.
	Status uint16
	Phase  UpstreamTimeoutPhase
}

func NewCancelledError() *LlmProviderError {
	return &LlmProviderError{Kind: ErrKindCancelled}
}

// refuseAsConfiguration turns the error of a strict decoder of what into configuration (spec §1.5).
func refuseAsConfiguration(what string, err *error) {
	if refused := new(LlmProviderError); *err != nil && !errors.As(*err, &refused) {
		*err = NewConfigurationError(fmt.Sprintf("%s: %v", what, *err))
	}
}

func NewConfigurationError(message string) *LlmProviderError {
	return &LlmProviderError{Kind: ErrKindConfiguration, Message: message}
}

func NewCapabilityUnsupportedError(capability ChatCapability) *LlmProviderError {
	return &LlmProviderError{Kind: ErrKindCapabilityUnsupported, Capability: capability}
}

func NewContextExceededError(model string) *LlmProviderError {
	return &LlmProviderError{Kind: ErrKindContextExceeded, Model: model}
}

func NewFilteredError(reason SafetyCategory) *LlmProviderError {
	return &LlmProviderError{Kind: ErrKindFiltered, Reason: reason}
}

// NewRateLimitedError is a rate_limited error with reason rate: the vendor's rate limit answered.
func NewRateLimitedError(retryAfterSeconds *uint64) *LlmProviderError {
	return NewRateLimitedErrorWithReason(RateLimitReasonRate, retryAfterSeconds)
}

// NewRateLimitedErrorWithReason is a rate_limited error with the given reason (spec §2.6). Its Message is empty: only
// an error of a provider that sent a text has one.
func NewRateLimitedErrorWithReason(reason RateLimitReason, retryAfterSeconds *uint64) *LlmProviderError {
	return &LlmProviderError{Kind: ErrKindRateLimited, RateLimitReason: reason, RetryAfterSeconds: retryAfterSeconds}
}

// NewTransientError is a transient error; status 0 is none.
func NewTransientError(status uint16, detail string) *LlmProviderError {
	return &LlmProviderError{Kind: ErrKindTransient, Status: status, Message: detail}
}

func NewUpstreamTimeoutError(phase UpstreamTimeoutPhase) *LlmProviderError {
	return &LlmProviderError{Kind: ErrKindUpstreamTimeout, Phase: phase}
}

// NewStatusError is a status error; status 0 is none.
func NewStatusError(status uint16, message string) *LlmProviderError {
	return &LlmProviderError{Kind: ErrKindStatus, Status: status, Message: message}
}

func NewParseError(detail string) *LlmProviderError {
	return &LlmProviderError{Kind: ErrKindParse, Message: detail}
}

func NewHTTPError(detail string) *LlmProviderError {
	return &LlmProviderError{Kind: ErrKindHTTP, Message: detail}
}

func NewInternalError(detail string) *LlmProviderError {
	return &LlmProviderError{Kind: ErrKindInternal, Message: detail}
}

// KindStr returns the canonical snake_case error kind string.
func (e *LlmProviderError) KindStr() string {
	return string(e.Kind)
}

func (e *LlmProviderError) Error() string {
	switch e.Kind {
	case ErrKindCancelled:
		return "request cancelled"
	case ErrKindConfiguration:
		return fmt.Sprintf("configuration error: %s", e.Message)
	case ErrKindCapabilityUnsupported:
		return fmt.Sprintf("capability unsupported: %s", e.Capability)
	case ErrKindContextExceeded:
		return fmt.Sprintf("context window exceeded for model %s", e.Model)
	case ErrKindFiltered:
		if e.Reason == nil {
			return "request filtered"
		}
		if other, ok := e.Reason.(SafetyCategoryOther); ok {
			return fmt.Sprintf("request filtered: %s (%s)", other.SafetyCategoryKind(), other.Reason)
		}
		return fmt.Sprintf("request filtered: %s", e.Reason.SafetyCategoryKind())
	case ErrKindRateLimited:
		if e.Message != "" {
			return fmt.Sprintf("rate limited (%s): %s", e.RateLimitReason, e.Message)
		}
		return fmt.Sprintf("rate limited (%s)", e.RateLimitReason)
	case ErrKindTransient:
		if e.Status == 0 {
			return fmt.Sprintf("transient upstream error: %s", e.Message)
		}
		return fmt.Sprintf("transient upstream error (%d): %s", e.Status, e.Message)
	case ErrKindUpstreamTimeout:
		return fmt.Sprintf("upstream timeout during %s", e.Phase)
	case ErrKindStatus:
		if e.Status == 0 {
			return fmt.Sprintf("upstream error: %s", e.Message)
		}
		return fmt.Sprintf("unexpected HTTP status %d: %s", e.Status, e.Message)
	case ErrKindParse:
		return fmt.Sprintf("parse error: %s", e.Message)
	case ErrKindHTTP:
		return fmt.Sprintf("HTTP transport error: %s", e.Message)
	case ErrKindInternal:
		return fmt.Sprintf("internal invariant error: %s", e.Message)
	}
	return fmt.Sprintf("unknown provider error kind: %s", e.Kind)
}

func (e *LlmProviderError) MarshalJSON() ([]byte, error) {
	m := map[string]any{"kind": string(e.Kind)}
	switch e.Kind {
	case ErrKindCancelled:
	case ErrKindConfiguration:
		m["message"] = e.Message
	case ErrKindCapabilityUnsupported:
		m["capability"] = string(e.Capability)
	case ErrKindContextExceeded:
		m["model"] = e.Model
	case ErrKindFiltered:
		m["reason"] = e.Reason
	case ErrKindRateLimited:
		m["reason"] = string(e.RateLimitReason)
		if e.RetryAfterSeconds != nil {
			m["retry_after_seconds"] = *e.RetryAfterSeconds
		}
		if e.Message != "" {
			m["message"] = e.Message
		}
	case ErrKindTransient:
		if e.Status != 0 {
			m["status"] = e.Status
		}
		m["detail"] = e.Message
	case ErrKindUpstreamTimeout:
		m["phase"] = string(e.Phase)
	case ErrKindStatus:
		if e.Status != 0 {
			m["status"] = e.Status
		}
		m["message"] = e.Message
	case ErrKindParse:
		m["detail"] = e.Message
	case ErrKindHTTP:
		m["detail"] = e.Message
	case ErrKindInternal:
		m["detail"] = e.Message
	}
	return json.Marshal(m)
}

// ProfileErrorKind is the closed discriminator for ProfileError.
type ProfileErrorKind string

const (
	ProfileErrUnknownField       ProfileErrorKind = "unknown_field"
	ProfileErrInvalidID          ProfileErrorKind = "invalid_id"
	ProfileErrMissingBaseURL     ProfileErrorKind = "missing_base_url"
	ProfileErrInvalidBaseURL     ProfileErrorKind = "invalid_base_url"
	ProfileErrInsecureBaseURL    ProfileErrorKind = "insecure_base_url"
	ProfileErrInvalidAzureConfig ProfileErrorKind = "invalid_azure_config"
	ProfileErrFieldNotHonoured   ProfileErrorKind = "field_not_honoured"
)

// AllProfileErrorKinds returns every closed ProfileErrorKind variant.
func AllProfileErrorKinds() []ProfileErrorKind {
	return []ProfileErrorKind{
		ProfileErrUnknownField,
		ProfileErrInvalidID,
		ProfileErrMissingBaseURL,
		ProfileErrInvalidBaseURL,
		ProfileErrInsecureBaseURL,
		ProfileErrInvalidAzureConfig,
		ProfileErrFieldNotHonoured,
	}
}

// ProfileError is the closed 9-variant error type returned during ProviderProfile validation.
type ProfileError struct {
	Kind         ProfileErrorKind
	Field        string
	Detail       string
	ProfileID    string
	URL          string
	ProviderKind ProviderKind
}

func (e *ProfileError) KindStr() string {
	return string(e.Kind)
}

func (e *ProfileError) Error() string {
	switch e.Kind {
	case ProfileErrUnknownField:
		return fmt.Sprintf("unknown profile field %q", e.Field)
	case ProfileErrInvalidID:
		return fmt.Sprintf("invalid profile id: %s", e.Detail)
	case ProfileErrMissingBaseURL:
		return fmt.Sprintf("profile %q requires base_url", e.ProfileID)
	case ProfileErrInvalidBaseURL:
		return fmt.Sprintf("invalid base_url: %s", e.Detail)
	case ProfileErrInsecureBaseURL:
		return fmt.Sprintf("insecure non-loopback http base_url: %s", e.URL)
	case ProfileErrInvalidAzureConfig:
		return fmt.Sprintf("invalid Azure configuration: %s", e.Detail)
	case ProfileErrFieldNotHonoured:
		return fmt.Sprintf("field %q is not honoured for provider kind %s", e.Field, e.ProviderKind)
	}
	return fmt.Sprintf("unknown profile error kind: %s", e.Kind)
}

// ModelRouteErrorKind is the closed discriminator for ModelRouteError (3 variants).
type ModelRouteErrorKind string

const (
	RouteErrNotInCatalog         ModelRouteErrorKind = "not_in_catalog"
	RouteErrNoConfiguredProvider ModelRouteErrorKind = "no_configured_provider"
	RouteErrAmbiguousProvider    ModelRouteErrorKind = "ambiguous_provider"
)

// AllModelRouteErrorKinds returns all 3 closed ModelRouteErrorKind variants.
func AllModelRouteErrorKinds() []ModelRouteErrorKind {
	return []ModelRouteErrorKind{
		RouteErrNotInCatalog,
		RouteErrNoConfiguredProvider,
		RouteErrAmbiguousProvider,
	}
}

// ModelRouteError is the closed 3-variant error type returned by model routing functions.
type ModelRouteError struct {
	Kind      ModelRouteErrorKind
	Model     string
	Providers []string
	Profiles  []string
}

func (e *ModelRouteError) KindStr() string {
	return string(e.Kind)
}

func (e *ModelRouteError) Error() string {
	switch e.Kind {
	case RouteErrNotInCatalog:
		return fmt.Sprintf("model %q not found in catalog", e.Model)
	case RouteErrNoConfiguredProvider:
		return fmt.Sprintf("no configured provider for model %q (providers: [%s])", e.Model, strings.Join(e.Providers, ", "))
	case RouteErrAmbiguousProvider:
		return fmt.Sprintf("ambiguous provider route for model %q (profiles: [%s])", e.Model, strings.Join(e.Profiles, ", "))
	}
	return fmt.Sprintf("unknown model route error kind: %s", e.Kind)
}

// AggregatorErrorKind is the closed discriminator for AggregatorError (7 variants).
type AggregatorErrorKind string

const (
	AggErrOverlappingToolUseStart   AggregatorErrorKind = "overlapping_tool_use_start"
	AggErrUnstartedToolUseDelta     AggregatorErrorKind = "unstarted_tool_use_delta"
	AggErrUnstartedToolUseSignature AggregatorErrorKind = "unstarted_tool_use_signature"
	AggErrUnstartedToolUseStop      AggregatorErrorKind = "unstarted_tool_use_stop"
	AggErrInvalidToolArgs           AggregatorErrorKind = "invalid_tool_args"
	AggErrMissingFinishReason       AggregatorErrorKind = "missing_finish_reason"
	AggErrUnterminatedToolUse       AggregatorErrorKind = "unterminated_tool_use"
)

// AllAggregatorErrorKinds returns all 7 closed AggregatorErrorKind variants.
func AllAggregatorErrorKinds() []AggregatorErrorKind {
	return []AggregatorErrorKind{
		AggErrOverlappingToolUseStart,
		AggErrUnstartedToolUseDelta,
		AggErrUnstartedToolUseSignature,
		AggErrUnstartedToolUseStop,
		AggErrInvalidToolArgs,
		AggErrMissingFinishReason,
		AggErrUnterminatedToolUse,
	}
}

// AggregatorError is the closed 7-variant error type returned by StreamAggregator.
type AggregatorError struct {
	Kind   AggregatorErrorKind
	Detail string
}

func (e *AggregatorError) KindStr() string {
	return string(e.Kind)
}

func (e *AggregatorError) Error() string {
	switch e.Kind {
	case AggErrOverlappingToolUseStart:
		return "overlapping tool_use_start while previous tool_use is still open"
	case AggErrUnstartedToolUseDelta:
		return "tool_use_delta arrived without an open tool_use"
	case AggErrUnstartedToolUseSignature:
		return "tool_use_signature arrived without an open tool_use"
	case AggErrUnstartedToolUseStop:
		return "tool_use_stop arrived without an open tool_use"
	case AggErrInvalidToolArgs:
		return fmt.Sprintf("invalid tool arguments JSON: %s", e.Detail)
	case AggErrMissingFinishReason:
		return "stream finalized without a finish_reason"
	case AggErrUnterminatedToolUse:
		return "stream finalized with an unterminated tool_use block"
	}
	return fmt.Sprintf("unknown aggregator error kind: %s", e.Kind)
}

// ToProviderError maps any AggregatorError to LlmProviderError with kind "parse".
func (e *AggregatorError) ToProviderError() *LlmProviderError {
	return NewParseError(e.Error())
}

// CoercionErrorKind is the closed discriminator for CoercionError (3 variants).
type CoercionErrorKind string

const (
	CoercionErrNoToolUseBlock   CoercionErrorKind = "no_tool_use_block"
	CoercionErrToolNameMismatch CoercionErrorKind = "tool_name_mismatch"
	CoercionErrMalformedOutput  CoercionErrorKind = "malformed_output"
)

// CoercionError is returned by ExtractCoercedResponse when no matching tool call is present, or when the
// provider says that the output is malformed.
type CoercionError struct {
	Kind     CoercionErrorKind
	Expected string
	Found    string
}

func (e *CoercionError) KindStr() string {
	return string(e.Kind)
}

func (e *CoercionError) Error() string {
	switch e.Kind {
	case CoercionErrNoToolUseBlock:
		return "response contained no tool_use block"
	case CoercionErrToolNameMismatch:
		return fmt.Sprintf("expected tool %q, found %q", e.Expected, e.Found)
	case CoercionErrMalformedOutput:
		return "the provider says that the output is malformed"
	}
	return fmt.Sprintf("unknown coercion error kind: %s", e.Kind)
}
